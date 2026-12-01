"""Label preparation, participant-grouped folds, and challenge-aligned scoring."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

CLASS_ORDER = ("Stress", "Activity", "Rest")
DEFAULT_ARCHIVE = Path(__file__).with_name("data-20261201T143433Z-1-001.zip")
DEFAULT_PHASE_MAP = Path(__file__).with_name("phases_to_activity.txt")
DEFAULT_SUBJECT_INFO = Path(__file__).with_name("subject-info.csv")


def list_parquet_paths(archive: zipfile.ZipFile) -> list[str]:
    """Return protocol/participant Parquet paths from the supplied data archive."""
    paths = []
    for name in archive.namelist():
        parts = PurePosixPath(name).parts
        if len(parts) == 3 and parts[0] == "data" and parts[-1].endswith(".parquet"):
            paths.append(name)
    return sorted(paths)


def load_phase_mapping(path: Path | str = DEFAULT_PHASE_MAP) -> dict[str, str]:
    """Parse the supplied phase mapping, including its RPM activity wildcard."""
    mapping: dict[str, str] = {}
    for line_number, raw_line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if ":" not in raw_line:
            continue
        state, phases = raw_line.split(":", 1)
        state = state.strip()
        if state not in CLASS_ORDER:
            raise ValueError(f"Unknown activity state on line {line_number}: {state!r}")

        for phase in phases.split(","):
            normalized = phase.strip().casefold()
            if not normalized:
                continue
            if "rpm" in normalized and ("any" in normalized or "column" in normalized):
                continue
            previous = mapping.get(normalized)
            if previous is not None and previous != state:
                raise ValueError(f"Conflicting mapping for phase {phase.strip()!r}")
            mapping[normalized] = state
    if not mapping:
        raise ValueError(f"No phase mappings found in {path}")
    return mapping


def map_phase_values(
    phases: pd.Series,
    phase_mapping: dict[str, str],
) -> pd.Series:
    """Map named phases and any phase containing 'rpm' to an allowed state."""
    normalized = phases.astype("string").str.strip().str.casefold()
    normalized_mapping = {key.casefold(): value for key, value in phase_mapping.items()}
    mapped = normalized.map(normalized_mapping).astype("string")
    rpm_mask = normalized.str.contains("rpm", regex=False, na=False)
    mapped.loc[rpm_mask] = "Activity"
    return mapped


def prepare_window_targets(
    frame: pd.DataFrame,
    phase_mapping: dict[str, str],
    *,
    session_id: str = "session",
    participant_id: str = "unknown",
    window_seconds: int = 10,
) -> pd.DataFrame:
    """Create one target per time window; omit unlabelled and tied-label windows."""
    if "Phase" not in frame.columns:
        raise ValueError("The input frame must contain a 'Phase' column")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("The input frame must have a DatetimeIndex")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be a positive integer")
    if len(frame) == 0:
        return _empty_window_frame()

    mapped = map_phase_values(frame["Phase"].reset_index(drop=True), phase_mapping)
    buckets = frame.index.floor(f"{window_seconds}s")
    rows = pd.DataFrame({"window_start": buckets, "target": mapped.to_numpy()})
    rows = rows.loc[rows["window_start"].notna()]
    labeled_rows = rows.dropna(subset=["target"])
    if labeled_rows.empty:
        return _empty_window_frame()

    counts = (
        labeled_rows.groupby(["window_start", "target"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASS_ORDER, fill_value=0)
    )
    max_counts = counts.max(axis=1)
    tied = counts.eq(max_counts, axis=0).sum(axis=1).gt(1)
    target = counts.idxmax(axis=1).mask(tied)

    total_rows = rows.groupby("window_start", sort=True).size().rename("total_rows")
    valid_rows = labeled_rows.groupby("window_start", sort=True).size().rename("labeled_rows")
    result = pd.DataFrame(
        {
            "target": target,
            "labeled_rows": valid_rows.reindex(counts.index, fill_value=0),
            "total_rows": total_rows.reindex(counts.index, fill_value=0),
        }
    )
    result["label_coverage"] = result["labeled_rows"] / result["total_rows"]
    result = result.dropna(subset=["target"]).reset_index()
    result["session_id"] = session_id
    result["participant_id"] = participant_id
    return result[
        [
            "session_id",
            "participant_id",
            "window_start",
            "target",
            "labeled_rows",
            "total_rows",
            "label_coverage",
        ]
    ]


def _empty_window_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_id": pd.Series(dtype="string"),
            "participant_id": pd.Series(dtype="string"),
            "window_start": pd.Series(dtype="datetime64[ns]"),
            "target": pd.Series(dtype="string"),
            "labeled_rows": pd.Series(dtype="int64"),
            "total_rows": pd.Series(dtype="int64"),
            "label_coverage": pd.Series(dtype="float64"),
        }
    )


def load_window_dataset(
    archive_path: Path | str = DEFAULT_ARCHIVE,
    phase_map_path: Path | str = DEFAULT_PHASE_MAP,
    *,
    window_seconds: int = 10,
) -> pd.DataFrame:
    """Load label-only windows from every Parquet file in the dataset archive."""
    phase_mapping = load_phase_mapping(phase_map_path)
    window_frames = []
    with zipfile.ZipFile(archive_path) as archive:
        parquet_paths = list_parquet_paths(archive)
        if not parquet_paths:
            raise ValueError(f"No data/<protocol>/<participant>.parquet files in {archive_path}")
        for path in parquet_paths:
            with archive.open(path) as file_handle:
                frame = pd.read_parquet(file_handle, columns=["Phase", "user_id"])
            participants = frame["user_id"].dropna().astype(str).unique()
            if len(participants) > 1:
                raise ValueError(f"Expected one user_id in {path}, found {participants.tolist()}")
            participant_id = participants[0] if len(participants) else PurePosixPath(path).stem
            windows = prepare_window_targets(
                frame,
                phase_mapping,
                session_id="/".join(PurePosixPath(path).parts[1:]),
                participant_id=participant_id,
                window_seconds=window_seconds,
            )
            if not windows.empty:
                window_frames.append(windows)
    if not window_frames:
        raise ValueError("No labelled windows found in the dataset")
    return pd.concat(window_frames, ignore_index=True)


def grouped_cv_splits(
    windows: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    target_column: str = "target",
    group_column: str = "participant_id",
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield stratified folds that keep every participant in exactly one test fold."""
    required = {target_column, group_column}
    missing = required.difference(windows.columns)
    if missing:
        raise ValueError(f"Missing columns required for grouped CV: {sorted(missing)}")
    if windows[[target_column, group_column]].isna().any().any():
        raise ValueError("Targets and participant IDs must not contain missing values")
    group_count = windows[group_column].nunique()
    if n_splits < 2 or n_splits > group_count:
        raise ValueError(f"n_splits must be between 2 and the {group_count} available participants")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    dummy_features = np.zeros((len(windows), 1), dtype=np.uint8)
    targets = windows[target_column].astype(str).to_numpy()
    groups = windows[group_column].astype(str).to_numpy()
    for train_indices, test_indices in splitter.split(dummy_features, targets, groups):
        overlap = set(groups[train_indices]).intersection(groups[test_indices])
        if overlap:
            raise RuntimeError(f"Participant leakage across fold: {sorted(overlap)}")
        yield train_indices, test_indices


def score_window_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, object]:
    """Return macro-F1 and per-class metrics over already aggregated windows."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Prediction length {len(y_pred)} != target length {len(y_true)}")
    truth = pd.Series(y_true, dtype="string")
    prediction = pd.Series(y_pred, dtype="string")
    if truth.isna().any() or prediction.isna().any():
        raise ValueError("Window targets and predictions must not contain missing values")
    invalid_truth = sorted(set(truth.astype(str)) - set(CLASS_ORDER))
    invalid_prediction = sorted(set(prediction.astype(str)) - set(CLASS_ORDER))
    if invalid_truth or invalid_prediction:
        raise ValueError(
            f"Only {CLASS_ORDER} are valid; invalid targets={invalid_truth}, "
            f"invalid predictions={invalid_prediction}"
        )

    truth_values = truth.astype(str).to_numpy()
    prediction_values = prediction.astype(str).to_numpy()
    per_class = f1_score(
        truth_values,
        prediction_values,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0,
    )
    return {
        "n_windows": len(truth_values),
        "macro_f1": float(
            f1_score(
                truth_values,
                prediction_values,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_f1": dict(zip(CLASS_ORDER, map(float, per_class))),
        "confusion_matrix": confusion_matrix(
            truth_values,
            prediction_values,
            labels=CLASS_ORDER,
        ).tolist(),
    }


def score_timeseries_predictions(
    frame: pd.DataFrame,
    predictions: Sequence[str] | pd.Series,
    phase_mapping: dict[str, str],
    *,
    window_seconds: int = 10,
) -> dict[str, object]:
    """Aggregate row predictions into labelled 10-second windows and score them.

    Rows with unmapped ground-truth phases are excluded from both the target
    and prediction votes. Windows tied on ground truth are omitted.
    """
    if "Phase" not in frame.columns or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Expected a frame with a 'Phase' column and a DatetimeIndex")
    if len(frame) != len(predictions):
        raise ValueError("Predictions must have exactly one value per input row")
    if isinstance(predictions, pd.Series) and not predictions.index.equals(frame.index):
        raise ValueError("Prediction Series index must exactly match the input index")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be a positive integer")

    truth = map_phase_values(frame["Phase"].reset_index(drop=True), phase_mapping)
    prediction = pd.Series(predictions, dtype="string").reset_index(drop=True)
    valid = truth.notna()
    if prediction.loc[valid].isna().any():
        raise ValueError("Predictions for labelled rows must not be missing")
    invalid = sorted(set(prediction.loc[valid].astype(str)) - set(CLASS_ORDER))
    if invalid:
        raise ValueError(f"Predictions contain invalid activity labels: {invalid}")

    rows = pd.DataFrame(
        {
            "window_start": frame.index.floor(f"{window_seconds}s"),
            "target": truth.to_numpy(),
            "prediction": prediction.to_numpy(),
        }
    )
    rows = rows.loc[valid.to_numpy() & rows["window_start"].notna()]
    truth_by_window: list[str] = []
    prediction_by_window: list[str] = []
    for _, group in rows.groupby("window_start", sort=True):
        true_counts = group["target"].value_counts()
        true_max = true_counts.max()
        true_modes = true_counts[true_counts == true_max].index.tolist()
        if len(true_modes) != 1:
            continue

        pred_counts = group["prediction"].value_counts()
        pred_max = pred_counts.max()
        pred_modes = set(pred_counts[pred_counts == pred_max].index)
        prediction_mode = next(label for label in CLASS_ORDER if label in pred_modes)
        truth_by_window.append(str(true_modes[0]))
        prediction_by_window.append(prediction_mode)
    if not truth_by_window:
        raise ValueError("No unambiguous labelled windows available to score")
    return score_window_predictions(truth_by_window, prediction_by_window)


def _write_validation_reports(
    windows: pd.DataFrame,
    output_dir: Path,
    *,
    n_splits: int,
    random_state: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    participant_fold_rows = []
    distribution_rows = []
    for fold_number, (train_indices, test_indices) in enumerate(
        grouped_cv_splits(windows, n_splits=n_splits, random_state=random_state),
        1,
    ):
        train = windows.iloc[train_indices]
        test = windows.iloc[test_indices]
        for participant in sorted(test["participant_id"].unique()):
            participant_fold_rows.append(
                {"fold": fold_number, "participant_id": participant}
            )
        for partition, subset in (("train", train), ("validation", test)):
            subject_count = subset["participant_id"].nunique()
            session_count = subset["session_id"].nunique()
            counts = subset["target"].value_counts()
            for label in CLASS_ORDER:
                distribution_rows.append(
                    {
                        "fold": fold_number,
                        "partition": partition,
                        "activity": label,
                        "window_count": int(counts.get(label, 0)),
                        "participant_count": int(subject_count),
                        "session_count": int(session_count),
                    }
                )

    pd.DataFrame(participant_fold_rows).to_csv(
        output_dir / "participant_folds.csv",
        index=False,
    )
    pd.DataFrame(distribution_rows).to_csv(
        output_dir / "class_distribution.csv",
        index=False,
    )
    summary = {
        "status": "folds_prepared_no_classifier_evaluated",
        "window_seconds": 10,
        "n_splits": n_splits,
        "random_state": random_state,
        "participants": int(windows["participant_id"].nunique()),
        "sessions": int(windows["session_id"].nunique()),
        "labelled_windows": int(len(windows)),
        "windows_by_activity": {
            label: int(windows["target"].eq(label).sum()) for label in CLASS_ORDER
        },
        "mean_label_coverage": float(windows["label_coverage"].mean()),
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build participant-grouped validation folds from the dataset labels."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/validation"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    windows = load_window_dataset(args.archive, args.phase_map)
    _write_validation_reports(
        windows,
        args.output_dir,
        n_splits=args.folds,
        random_state=args.seed,
    )
    print(
        f"Prepared {len(windows):,} labelled 10-second windows from "
        f"{windows['participant_id'].nunique()} participants and "
        f"{windows['session_id'].nunique()} sessions."
    )
    print(f"Fold manifests written to {args.output_dir}")
    print("No classifier was trained or scored in this stage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
