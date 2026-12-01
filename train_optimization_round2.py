"""Temporal-alignment, XGBoost, physiology, and runtime experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import resource
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import onnxmltools
import pandas as pd
import xgboost
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklearnFloatTensorType
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from round2_model import (
    CLASS_LABELS,
    FEATURE_MODES,
    LABEL_TO_ID,
    Round2Model,
    build_feature_bundle,
    build_features,
)
from validation import (
    DEFAULT_ARCHIVE,
    DEFAULT_PHASE_MAP,
    grouped_cv_splits,
    list_parquet_paths,
    load_phase_mapping,
    prepare_window_targets,
)

DEFAULT_REPORT_DIR = Path(__file__).with_name("reports") / "optimization_round2"
DEFAULT_ONNX_PATH = Path(__file__).with_name("round2_model.onnx")
DEFAULT_ZIP_PATH = Path(__file__).with_name("round2_submission.zip")
PRESERVED_PATHS = (
    Path(__file__).with_name("round1_submission.zip"),
    Path(__file__).with_name("round1_model.onnx"),
    Path(__file__).with_name("baseline_submission.zip"),
    Path(__file__).with_name("baseline_model.onnx"),
)
CLASS_IDS = np.arange(len(CLASS_LABELS), dtype=np.int64)
DATA_COLUMNS = (
    "BVP",
    "HR",
    "IBI_dt",
    "IBI_duration",
    "EDA",
    "Temperature",
    "Phase",
    "user_id",
)
XGB_CONFIGS = {
    "compact": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 1.0,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
    },
    "capacity": {
        "n_estimators": 140,
        "max_depth": 4,
        "learning_rate": 0.04,
        "min_child_weight": 3.0,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 3.0,
    },
}


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    hasher = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _candidate_specs() -> list[dict[str, str]]:
    specs = [
        {
            "feature_mode": feature_mode,
            "model_family": "extra_trees",
            "class_weight": "balanced",
            "hyperparameters": "round1_fixed",
        }
        for feature_mode in ("start_60", "window_current", "rolling_60")
    ]
    specs.append(
        {
            "feature_mode": "rolling_1s",
            "model_family": "extra_trees",
            "class_weight": "balanced",
            "hyperparameters": "round1_fixed",
        }
    )
    specs.extend(
        {
            "feature_mode": feature_mode,
            "model_family": "xgboost",
            "class_weight": weight,
            "hyperparameters": config_name,
        }
        for feature_mode in (
            "rolling_60",
            "rolling_multiscale",
            "rolling_multiscale_relative",
        )
        for weight in ("balanced", "stress_x2")
        for config_name in XGB_CONFIGS
    )
    specs.append(
        {
            "feature_mode": "rolling_multiscale_relative",
            "model_family": "random_forest",
            "class_weight": "stress_x2",
            "hyperparameters": "round1_fixed",
        }
    )
    specs.extend(
        {
            "feature_mode": feature_mode,
            "model_family": model_family,
            "class_weight": weight,
            "hyperparameters": hyperparameters,
        }
        for feature_mode, model_family, weight, hyperparameters in (
            ("rolling_multiscale_relative", "extra_trees", "balanced", "round1_fixed"),
            (
                "rolling_multiscale_relative_physio",
                "extra_trees",
                "balanced",
                "round1_fixed",
            ),
            ("rolling_multiscale_relative_physio", "xgboost", "balanced", "compact"),
            ("rolling_multiscale_relative_physio", "xgboost", "stress_x2", "compact"),
        )
    )
    for spec in specs:
        spec["candidate_id"] = "|".join(
            (
                spec["feature_mode"],
                spec["model_family"],
                spec["class_weight"],
                spec["hyperparameters"],
            )
        )
    return specs


def build_experiment_datasets(
    archive_path: Path,
    phase_map_path: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, float], pd.DataFrame]:
    phase_mapping = load_phase_mapping(phase_map_path)
    modes = tuple(dict.fromkeys(spec["feature_mode"] for spec in _candidate_specs()))
    records: dict[str, list[pd.DataFrame]] = {mode: [] for mode in modes}
    extraction_seconds = {mode: 0.0 for mode in modes}
    benchmark_frame: pd.DataFrame | None = None
    benchmark_rows = -1

    with zipfile.ZipFile(archive_path) as archive:
        paths = list_parquet_paths(archive)
        if not paths:
            raise ValueError(f"No data/<protocol>/<participant>.parquet files in {archive_path}")
        for path in paths:
            with archive.open(path) as file_handle:
                frame = pd.read_parquet(file_handle, columns=DATA_COLUMNS)
            participants = frame["user_id"].dropna().astype(str).unique()
            if len(participants) > 1:
                raise ValueError(f"Expected one user_id in {path}, got {participants.tolist()}")
            participant_id = participants[0] if len(participants) else PurePosixPath(path).stem
            session_id = "/".join(PurePosixPath(path).parts[1:])
            targets = prepare_window_targets(
                frame[["Phase"]],
                phase_mapping,
                session_id=session_id,
                participant_id=participant_id,
            )
            if targets.empty:
                continue
            if len(frame) > benchmark_rows:
                benchmark_frame = frame
                benchmark_rows = len(frame)

            bundle_modes = tuple(mode for mode in modes if mode != "rolling_1s")
            feature_sets, timings = build_feature_bundle(frame, bundle_modes)
            if "rolling_1s" in modes:
                started = time.perf_counter()
                feature_sets["rolling_1s"] = build_features(frame, "rolling_1s")
                timings["rolling_1s"] = time.perf_counter() - started
            for mode in modes:
                all_features = feature_sets[mode]
                if mode == "rolling_1s":
                    target_lookup = targets.set_index("window_start")
                    positions = target_lookup.index.get_indexer(
                        all_features.index.floor("10s")
                    )
                    valid = positions >= 0
                    if not valid.any():
                        continue
                    selected_targets = target_lookup.iloc[positions[valid]].reset_index()
                    features = all_features.iloc[np.flatnonzero(valid)]
                    second_buckets = frame.index.floor("1s")
                    first_rows = np.flatnonzero(
                        np.r_[True, second_buckets[1:] != second_buckets[:-1]]
                    )
                    decision_times = pd.Series(
                        frame.index[first_rows].to_numpy(),
                        index=second_buckets[first_rows],
                    )
                    selected_targets["decision_time"] = decision_times.reindex(
                        features.index
                    ).to_numpy()
                else:
                    window_positions = all_features.index.get_indexer(
                        pd.DatetimeIndex(targets["window_start"])
                    )
                    if np.any(window_positions < 0):
                        raise RuntimeError(f"Feature/label alignment failed for {path}: {mode}")
                    selected_targets = targets.reset_index(drop=True)
                    features = all_features.iloc[window_positions]
                extraction_seconds[mode] += timings[mode]
                records[mode].append(
                    pd.concat(
                        [
                            selected_targets,
                            features.reset_index(drop=True),
                        ],
                        axis=1,
                    )
                )

    if benchmark_frame is None:
        raise ValueError("No labelled sessions found in the archive")
    return (
        {
            mode: pd.concat(session_records, ignore_index=True)
            for mode, session_records in records.items()
        },
        extraction_seconds,
        benchmark_frame,
    )


def _sample_weights(
    targets: np.ndarray,
    class_weight: str,
) -> np.ndarray:
    if class_weight not in ("balanced", "stress_x2"):
        raise ValueError(f"Unsupported class weight: {class_weight}")
    counts = np.bincount(targets, minlength=len(CLASS_LABELS))
    if np.any(counts == 0):
        raise ValueError("Each training fold must contain all classes")
    class_values = len(targets) / (len(CLASS_LABELS) * counts)
    if class_weight == "stress_x2":
        class_values[0] *= 2.0
    return class_values[targets]


def _make_model(
    model_family: str,
    class_weight: str,
    hyperparameters: str,
    targets: np.ndarray,
    seed: int,
):
    if model_family in ("extra_trees", "random_forest"):
        counts = np.bincount(targets, minlength=len(CLASS_LABELS))
        if np.any(counts == 0):
            raise ValueError("Every training fold must contain all three classes")
        base_weights = len(targets) / (len(CLASS_LABELS) * counts)
        if class_weight == "stress_x2":
            base_weights[0] *= 2.0
        elif class_weight != "balanced":
            raise ValueError(f"Unsupported ensemble class weight: {class_weight}")
        weights = {
            class_id: float(weight)
            for class_id, weight in enumerate(base_weights)
        }
        ensemble = (
            ExtraTreesClassifier
            if model_family == "extra_trees"
            else RandomForestClassifier
        )
        classifier = ensemble(
            n_estimators=100,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight=weights,
            n_jobs=1,
            random_state=seed,
        )
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=False,
                        keep_empty_features=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
    if model_family != "xgboost":
        raise ValueError(f"Unsupported model family: {model_family}")
    if hyperparameters not in XGB_CONFIGS:
        raise ValueError(f"Unknown XGBoost configuration: {hyperparameters}")
    parameters = {
        **XGB_CONFIGS[hyperparameters],
        "objective": "multi:softprob",
        "num_class": len(CLASS_LABELS),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
        "verbosity": 0,
    }
    return XGBClassifier(**parameters)


def _fit_model(model, family: str, class_weight: str, x, y) -> None:
    if family == "xgboost":
        model.fit(x, y, sample_weight=_sample_weights(y, class_weight))
    else:
        model.fit(x, y)


def _classifier(model, family: str):
    return (
        model.named_steps["classifier"]
        if family in ("extra_trees", "random_forest")
        else model
    )


def _collapse_scored_windows(
    dataset: pd.DataFrame,
    indices: np.ndarray,
    row_predictions: np.ndarray,
) -> pd.DataFrame:
    rows = dataset.iloc[indices][
        ["session_id", "participant_id", "window_start", "target"]
    ].copy()
    rows["prediction"] = [CLASS_LABELS[value] for value in row_predictions]
    if not rows.duplicated(["session_id", "window_start"]).any():
        return rows
    collapsed = []
    for _, group in rows.groupby(
        ["session_id", "participant_id", "window_start"],
        sort=False,
    ):
        counts = group["prediction"].value_counts()
        maximum = counts.max()
        winning_labels = set(counts[counts.eq(maximum)].index)
        prediction = next(label for label in CLASS_LABELS if label in winning_labels)
        if group["target"].nunique() != 1:
            raise RuntimeError("Per-timestamp samples in a scoring window have mixed targets")
        collapsed.append(
            {
                "session_id": group["session_id"].iloc[0],
                "participant_id": group["participant_id"].iloc[0],
                "window_start": group["window_start"].iloc[0],
                "target": group["target"].iloc[0],
                "prediction": prediction,
            }
        )
    return pd.DataFrame(collapsed)


def _evaluate_candidates(
    datasets: dict[str, pd.DataFrame],
    *,
    n_splits: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    oof_predictions: dict[str, np.ndarray] = {}
    specs = _candidate_specs()

    for spec in specs:
        candidate_id = spec["candidate_id"]
        feature_mode = spec["feature_mode"]
        family = spec["model_family"]
        weight_name = spec["class_weight"]
        hyperparameters = spec["hyperparameters"]
        dataset = datasets[feature_mode]
        columns = [
            column
            for column in dataset.columns
            if column not in {
                "session_id",
                "participant_id",
                "window_start",
                "decision_time",
                "target",
                "labeled_rows",
                "total_rows",
                "label_coverage",
            }
        ]
        x_values = dataset[columns].to_numpy(dtype=np.float32)
        y_values = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        splits = list(
            grouped_cv_splits(dataset, n_splits=n_splits, random_state=seed)
        )
        predictions = np.full(len(dataset), -1, dtype=np.int64)
        macro_scores: list[float] = []
        class_scores: dict[str, list[tuple[float, float, float]]] = {
            label: [] for label in CLASS_LABELS
        }
        fit_seconds = 0.0
        predict_seconds = 0.0

        for fold_number, (train_indices, test_indices) in enumerate(splits, 1):
            model = _make_model(
                family,
                weight_name,
                hyperparameters,
                y_values[train_indices],
                seed,
            )
            started = time.perf_counter()
            _fit_model(
                model,
                family,
                weight_name,
                x_values[train_indices],
                y_values[train_indices],
            )
            fit_seconds += time.perf_counter() - started
            started = time.perf_counter()
            fold_prediction = model.predict(x_values[test_indices]).astype(np.int64)
            predict_seconds += time.perf_counter() - started
            predictions[test_indices] = fold_prediction
            scored_rows = _collapse_scored_windows(
                dataset,
                test_indices,
                fold_prediction,
            )
            y_true = scored_rows["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
            y_pred = scored_rows["prediction"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=CLASS_IDS,
                zero_division=0,
            )
            macro_f1 = float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            )
            macro_scores.append(macro_f1)
            for class_id, label in enumerate(CLASS_LABELS):
                class_scores[label].append(
                    (
                        float(precision[class_id]),
                        float(recall[class_id]),
                        float(f1[class_id]),
                    )
                )
                fold_rows.append(
                    {
                        **spec,
                        "fold": fold_number,
                        "activity": label,
                        "precision": float(precision[class_id]),
                        "recall": float(recall[class_id]),
                        "f1": float(f1[class_id]),
                        "support": int(support[class_id]),
                        "macro_f1": macro_f1,
                    }
                )
            fold_rows.append(
                {
                    **spec,
                    "fold": fold_number,
                    "activity": "Macro Avg",
                    "precision": float(np.mean(precision)),
                    "recall": float(np.mean(recall)),
                    "f1": macro_f1,
                    "support": int(len(y_true)),
                    "macro_f1": macro_f1,
                }
            )
            matrix = confusion_matrix(
                y_true,
                y_pred,
                labels=CLASS_IDS,
            )
            for actual_id, actual_label in enumerate(CLASS_LABELS):
                confusion_rows.append(
                    {
                        **spec,
                        "fold": fold_number,
                        "actual_activity": actual_label,
                        **{
                            f"predicted_{label}": int(matrix[actual_id, pred_id])
                            for pred_id, label in enumerate(CLASS_LABELS)
                        },
                    }
                )
            classifier = _classifier(model, family)
            if hasattr(classifier, "feature_importances_"):
                importance_rows.extend(
                    {
                        **spec,
                        "fold": fold_number,
                        "feature": column,
                        "importance": float(importance),
                    }
                    for column, importance in zip(
                        columns,
                        classifier.feature_importances_,
                    )
                )
        if np.any(predictions < 0):
            raise RuntimeError(f"Incomplete out-of-fold predictions for {candidate_id}")
        oof_predictions[candidate_id] = predictions
        summary: dict[str, object] = {
            **spec,
            "macro_f1_mean": float(np.mean(macro_scores)),
            "macro_f1_std": float(np.std(macro_scores, ddof=1)),
            "cv_fit_seconds_total": fit_seconds,
            "cv_predict_seconds_total": predict_seconds,
            "cv_predict_mean_ms_per_prediction": predict_seconds / len(dataset) * 1000,
            "window_count": int(
                dataset[["session_id", "window_start"]].drop_duplicates().shape[0]
            ),
            "participant_count": int(dataset["participant_id"].nunique()),
            "session_count": int(dataset["session_id"].nunique()),
        }
        for label, scores in class_scores.items():
            values = np.asarray(scores)
            prefix = label.casefold()
            summary[f"{prefix}_precision_mean"] = float(values[:, 0].mean())
            summary[f"{prefix}_recall_mean"] = float(values[:, 1].mean())
            summary[f"{prefix}_f1_mean"] = float(values[:, 2].mean())
        summary_rows.append(summary)
        print(
            f"CV {candidate_id}: Macro-F1 {summary['macro_f1_mean']:.4f} "
            f"+/- {summary['macro_f1_std']:.4f}; Stress F1 "
            f"{summary['stress_f1_mean']:.4f}"
        )

    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(summary_rows),
        oof_predictions,
        pd.DataFrame(importance_rows),
    )


def _export_onnx(
    model,
    spec: dict[str, str],
    columns: list[str],
    benchmark_features: pd.DataFrame,
) -> tuple[bytes, dict[str, object]]:
    family = spec["model_family"]
    classifier = _classifier(model, family)
    if family in ("extra_trees", "random_forest"):
        proto = convert_sklearn(
            model,
            initial_types=[
                ("features", SklearnFloatTensorType([None, len(columns)]))
            ],
            options={id(classifier): {"zipmap": False}},
            target_opset=15,
        )
        reference = model.predict(benchmark_features.to_numpy(dtype=np.float32))
    else:
        proto = convert_xgboost(
            model,
            initial_types=[("features", FloatTensorType([None, len(columns)]))],
            target_opset=15,
        )
        reference = model.predict(benchmark_features.to_numpy(dtype=np.float32))

    metadata = {
        "feature_mode": spec["feature_mode"],
        "model_family": family,
        "class_weight": spec["class_weight"],
        "hyperparameters": spec["hyperparameters"],
        "class_labels": json.dumps(CLASS_LABELS),
        "feature_columns": json.dumps(columns),
    }
    for key, value in metadata.items():
        prop = proto.metadata_props.add()
        prop.key = key
        prop.value = value
    onnx.checker.check_model(proto)
    serialized = proto.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        serialized,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    raw_output = session.run(
        None,
        {input_name: benchmark_features.to_numpy(dtype=np.float32)},
    )[0]
    predicted = np.asarray(raw_output).reshape(-1).astype(np.int64)
    reference = np.asarray(reference).reshape(-1).astype(np.int64)
    mismatches = int(np.count_nonzero(predicted != reference))
    if mismatches:
        raise AssertionError(
            f"ONNX parity failed for {spec['candidate_id']}: {mismatches} mismatches"
        )

    for _ in range(5):
        session.run(None, {input_name: benchmark_features.to_numpy(dtype=np.float32)})
    durations = []
    input_values = benchmark_features.to_numpy(dtype=np.float32)
    for _ in range(50):
        started = time.perf_counter()
        session.run(None, {input_name: input_values})
        durations.append(time.perf_counter() - started)
    return serialized, {
        "onnx_model_size_bytes": len(serialized),
        "onnx_model_inference_mean_ms_50_runs": float(np.mean(durations) * 1000),
        "onnx_parity_mismatch_count": mismatches,
        "onnx_export_status": "passed",
    }


def _max_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(value / (1024 * 1024))
    return float(value / 1024)


def _participant_metrics(dataset: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    positions = np.arange(len(dataset), dtype=np.int64)
    scored = _collapse_scored_windows(dataset, positions, predictions)
    truth = scored["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    rows = []
    for participant, participant_positions in scored.groupby(
        "participant_id",
        sort=True,
    ).indices.items():
        precision, recall, f1, support = precision_recall_fscore_support(
            truth[participant_positions],
            scored["prediction"].iloc[participant_positions].map(LABEL_TO_ID).to_numpy(),
            labels=CLASS_IDS,
            zero_division=0,
        )
        rows.append(
            {
                "participant_id": participant,
                "window_count": len(participant_positions),
                "stress_support": int(support[0]),
                "activity_support": int(support[1]),
                "rest_support": int(support[2]),
                "macro_f1_fixed_three_classes": float(
                    f1_score(
                        truth[participant_positions],
                        scored["prediction"]
                        .iloc[participant_positions]
                        .map(LABEL_TO_ID)
                        .to_numpy(),
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "stress_precision": float(precision[0]),
                "stress_recall": float(recall[0]),
                "stress_f1": float(f1[0]),
            }
        )
    return pd.DataFrame(rows)


def _run_package_smoke(
    submission_zip: Path,
    benchmark_frame: pd.DataFrame,
    expected: pd.DataFrame,
) -> None:
    with zipfile.ZipFile(submission_zip) as zipped:
        expected_names = ["round2_model.onnx", "round2_model.py"]
        if sorted(zipped.namelist()) != expected_names:
            raise AssertionError(f"Unexpected ZIP contents: {zipped.namelist()}")
        with tempfile.TemporaryDirectory() as temp_dir:
            zipped.extractall(temp_dir)
            source = Path(temp_dir) / "round2_model.py"
            spec = importlib.util.spec_from_file_location("round2_package_smoke", source)
            if spec is None or spec.loader is None:
                raise ImportError("Could not load round-2 source from extracted ZIP")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
                wrapper = module.get_model()
                result = wrapper.run(benchmark_frame)
            finally:
                sys.modules.pop(spec.name, None)
    if not result.index.equals(benchmark_frame.index):
        raise AssertionError("Extracted ZIP output index does not match input")
    if result.columns.tolist() != ["Activity"]:
        raise AssertionError("Extracted ZIP returned an unexpected output schema")
    if not set(result["Activity"].unique()).issubset(CLASS_LABELS):
        raise AssertionError("Extracted ZIP returned an invalid activity label")
    if not result.equals(expected):
        raise AssertionError("Extracted ZIP predictions differ from the selected model")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run round-2 temporal alignment, XGBoost, and feature experiments."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--submission-zip", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    protected_digests = {path: _digest(path) for path in PRESERVED_PATHS}
    protected = {path.resolve() for path in PRESERVED_PATHS}
    if args.onnx_path.resolve() in protected or args.submission_zip.resolve() in protected:
        raise ValueError("Round-2 outputs must not overwrite an existing submission artifact")
    args.report_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        print("Building shared per-session temporal and physiology features...")
        datasets, extraction_seconds, benchmark_frame = build_experiment_datasets(
            args.archive,
            args.phase_map,
        )
        print("Running five-fold participant-isolated candidate comparisons...")
        fold_metrics, confusion_rows, summary, oof, importances = _evaluate_candidates(
            datasets,
            n_splits=args.folds,
            seed=args.seed,
        )
        fold_metrics.to_csv(args.report_dir / "fold_metrics.csv", index=False)
        confusion_rows.to_csv(args.report_dir / "confusion_matrices.csv", index=False)
        importances.to_csv(args.report_dir / "feature_importance_by_fold.csv", index=False)
        importance_summary = (
            importances.groupby(
                [
                    "candidate_id",
                    "feature_mode",
                    "model_family",
                    "class_weight",
                    "hyperparameters",
                    "feature",
                ],
                as_index=False,
            )["importance"]
            .agg(importance_mean="mean", importance_std="std")
        )
        importance_summary.to_csv(
            args.report_dir / "feature_importance_summary.csv",
            index=False,
        )

        print("Profiling all candidate feature modes on the benchmark session...")
        benchmark_bundle_modes = tuple(
            mode for mode in datasets if mode != "rolling_1s"
        )
        benchmark_sets, benchmark_feature_seconds = build_feature_bundle(
            benchmark_frame,
            benchmark_bundle_modes,
        )
        if "rolling_1s" in datasets:
            started = time.perf_counter()
            benchmark_sets["rolling_1s"] = build_features(
                benchmark_frame,
                "rolling_1s",
            )
            benchmark_feature_seconds["rolling_1s"] = time.perf_counter() - started
        export_rows: list[dict[str, object]] = []
        exported_models: dict[str, bytes] = {}
        candidate_specs = _candidate_specs()
        for spec in candidate_specs:
            candidate_id = spec["candidate_id"]
            dataset = datasets[spec["feature_mode"]]
            columns = [
                column
                for column in dataset.columns
                if column not in {
                    "session_id",
                    "participant_id",
                    "window_start",
                    "decision_time",
                    "target",
                    "labeled_rows",
                    "total_rows",
                    "label_coverage",
                }
            ]
            x_values = dataset[columns].to_numpy(dtype=np.float32)
            y_values = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
            model = _make_model(
                spec["model_family"],
                spec["class_weight"],
                spec["hyperparameters"],
                y_values,
                args.seed,
            )
            _fit_model(model, spec["model_family"], spec["class_weight"], x_values, y_values)
            serialized, onnx_metrics = _export_onnx(
                model,
                spec,
                columns,
                benchmark_sets[spec["feature_mode"]],
            )
            exported_models[candidate_id] = serialized
            with tempfile.TemporaryDirectory() as model_dir:
                model_path = Path(model_dir) / "candidate.onnx"
                model_path.write_bytes(serialized)
                wrapper = Round2Model()
                wrapper.load_model(model_path)
                output = wrapper.run(benchmark_frame)
                if not output.index.equals(benchmark_frame.index):
                    raise AssertionError(f"ADM output index mismatch for {candidate_id}")
                if output.columns.tolist() != ["Activity"]:
                    raise AssertionError(f"ADM output schema mismatch for {candidate_id}")
                durations = []
                for _ in range(50):
                    started = time.perf_counter()
                    output = wrapper.run(benchmark_frame)
                    durations.append(time.perf_counter() - started)
                if not output.index.equals(benchmark_frame.index):
                    raise AssertionError(f"Repeated ADM output index mismatch for {candidate_id}")
            mean_run_ms = float(np.mean(durations) * 1000)
            cv_quality_score = float(
                summary.loc[
                    summary["candidate_id"].eq(candidate_id),
                    "macro_f1_mean",
                ].iloc[0]
                * 80.0
            )
            speed_score = max(0.0, (1.0 - mean_run_ms / 300.0) * 20.0)
            row = summary.loc[summary["candidate_id"].eq(candidate_id)].iloc[0].to_dict()
            row.update(
                {
                    **onnx_metrics,
                    "benchmark_feature_extraction_ms": (
                        benchmark_feature_seconds[spec["feature_mode"]] * 1000
                    ),
                    "adm_run_mean_ms_50_runs": mean_run_ms,
                    "adm_run_max_ms_50_runs": float(np.max(durations) * 1000),
                    "estimated_quality_score": cv_quality_score,
                    "estimated_speed_score": speed_score,
                    "estimated_total_score": cv_quality_score + speed_score,
                    "process_peak_rss_mb": _max_rss_mb(),
                }
            )
            export_rows.append(row)
            print(
                f"Measured {candidate_id}: {mean_run_ms:.2f}ms; "
                f"ONNX {onnx_metrics['onnx_model_size_bytes']:,} bytes"
            )

        comparison = pd.DataFrame(export_rows).sort_values(
            ["estimated_total_score", "macro_f1_mean", "stress_f1_mean"],
            ascending=False,
        ).reset_index(drop=True)
        comparison.to_csv(args.report_dir / "model_comparison.csv", index=False)
        selected = comparison.iloc[0]
        selected_id = str(selected["candidate_id"])
        selected_spec = next(
            spec for spec in candidate_specs if spec["candidate_id"] == selected_id
        )
        selected_dataset = datasets[selected_spec["feature_mode"]]
        selected_oof = oof[selected_id]
        oof_rows = selected_dataset[
            [
                column
                for column in [
                    "session_id",
                    "participant_id",
                    "window_start",
                    "decision_time",
                    "target",
                ]
                if column in selected_dataset.columns
            ]
        ].copy()
        oof_rows["prediction"] = [CLASS_LABELS[value] for value in selected_oof]
        oof_rows["candidate_id"] = selected_id
        oof_rows.to_csv(args.report_dir / "selected_oof_predictions.csv", index=False)
        _participant_metrics(selected_dataset, selected_oof).to_csv(
            args.report_dir / "participant_metrics.csv",
            index=False,
        )

        args.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        args.onnx_path.write_bytes(exported_models[selected_id])
        selected_wrapper = Round2Model()
        selected_wrapper.load_model(args.onnx_path)
        expected_output = selected_wrapper.run(benchmark_frame)
        run_durations = []
        for _ in range(50):
            started = time.perf_counter()
            expected_output = selected_wrapper.run(benchmark_frame)
            run_durations.append(time.perf_counter() - started)
        exact_mean_ms = float(np.mean(run_durations) * 1000)
        exact_speed_score = max(0.0, (1.0 - exact_mean_ms / 300.0) * 20.0)
        exact_total_score = float(selected["estimated_quality_score"]) + exact_speed_score

        with zipfile.ZipFile(
            args.submission_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as zipped:
            zipped.write(Path(__file__).with_name("round2_model.py"), "round2_model.py")
            zipped.write(args.onnx_path, "round2_model.onnx")
        if args.submission_zip.stat().st_size > 50 * 1024 * 1024:
            raise ValueError("Round-2 submission ZIP exceeds the 50 MB limit")
        _run_package_smoke(args.submission_zip, benchmark_frame, expected_output)

        selected_summary = {
            "candidate_id": selected_id,
            "selection_rule": (
                "Highest estimated official score: mean participant-grouped CV macro-F1 "
                "times 80 plus speed score from 50 single-core ADM run() measurements."
            ),
            "temporal_alignment": {
                "start_60": {
                    "definition": (
                        "Trailing 60 seconds ending at the first input sample of each "
                        "10-second scoring window; predicts the following window."
                    ),
                    "causal": True,
                    "detection_latency_seconds": 0,
                },
                "window_current": {
                    "definition": (
                        "Uses samples within the scored 10-second window and produces "
                        "the window label after that window closes."
                    ),
                    "causal_at_window_end": True,
                    "detection_latency_seconds": "up to 10",
                    "uses_samples_after_scored_window": False,
                },
                "rolling_end": {
                    "definition": (
                        "Trailing history ending at the last available sample within "
                        "the scored 10-second window."
                    ),
                    "causal_at_window_end": True,
                    "detection_latency_seconds": "up to 10",
                    "uses_samples_after_scored_window": False,
                },
                "rolling_1s": {
                    "definition": (
                        "Produces a prediction every second using only the preceding "
                        "60 seconds available at that timestamp; predictions are "
                        "aggregated by modal label within each official 10-second bin."
                    ),
                    "causal": True,
                    "detection_latency_seconds": "0–1",
                    "uses_samples_after_scored_window": False,
                },
            },
            "official_rule_interpretation": (
                "Topic description accepts a full timestamped DataFrame and scores "
                "10-second modal states; it does not require forecasting the next "
                "window. Window-end outputs are assigned to rows in their scored bin "
                "and become available when that bin closes."
            ),
            "model_family": str(selected["model_family"]),
            "feature_mode": str(selected["feature_mode"]),
            "class_weight": str(selected["class_weight"]),
            "hyperparameters": str(selected["hyperparameters"]),
            "folds": args.folds,
            "seed": args.seed,
            "participant_count": int(selected_dataset["participant_id"].nunique()),
            "session_count": int(selected_dataset["session_id"].nunique()),
            "window_count": int(
                selected_dataset[
                    ["session_id", "window_start"]
                ].drop_duplicates().shape[0]
            ),
            "macro_f1_mean": float(selected["macro_f1_mean"]),
            "macro_f1_std": float(selected["macro_f1_std"]),
            "stress_precision_mean": float(selected["stress_precision_mean"]),
            "stress_recall_mean": float(selected["stress_recall_mean"]),
            "stress_f1_mean": float(selected["stress_f1_mean"]),
            "activity_f1_mean": float(selected["activity_f1_mean"]),
            "rest_f1_mean": float(selected["rest_f1_mean"]),
            "onnx_path": str(args.onnx_path),
            "submission_zip_path": str(args.submission_zip),
            "submission_zip_size_bytes": int(args.submission_zip.stat().st_size),
        }
        (args.report_dir / "model_selection.json").write_text(
            json.dumps(selected_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        peak_rss = _max_rss_mb()
        performance = {
            "package_smoke_test": "passed",
            "onnx_xgboost_or_sklearn_parity_mismatch_count": int(
                selected["onnx_parity_mismatch_count"]
            ),
            "benchmark_rows": int(len(benchmark_frame)),
            "benchmark_prediction_rows": int(
                len(benchmark_sets[selected_spec["feature_mode"]])
            ),
            "feature_extraction_seconds_by_mode_all_sessions": extraction_seconds,
            "feature_extraction_ms_by_mode_benchmark_session": {
                mode: float(value * 1000)
                for mode, value in benchmark_feature_seconds.items()
            },
            "selected_adm_run_mean_ms_50_runs": exact_mean_ms,
            "selected_adm_run_max_ms_50_runs": float(np.max(run_durations) * 1000),
            "selected_onnx_size_bytes": int(args.onnx_path.stat().st_size),
            "selected_zip_size_bytes": int(args.submission_zip.stat().st_size),
            "process_peak_rss_mb": peak_rss,
            "estimated_quality_score": float(selected["estimated_quality_score"]),
            "estimated_speed_score": exact_speed_score,
            "estimated_total_score": exact_total_score,
            "score_note": (
                "Local estimate only; the official score depends on the hidden evaluation "
                "set and evaluation hardware."
            ),
            "xgboost_version": xgboost.__version__,
            "onnxmltools_version": onnxmltools.__version__,
            "onnxruntime_version": ort.__version__,
            "onnx_opset": 15,
        }
        (args.report_dir / "performance.json").write_text(
            json.dumps(performance, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        preserved_changed = [
            str(path)
            for path, digest in protected_digests.items()
            if _digest(path) != digest
        ]
        if preserved_changed:
            raise RuntimeError(f"Preserved submission artifacts changed: {preserved_changed}")
        print(
            f"\nSelected {selected_id}: Macro-F1 {selected['macro_f1_mean']:.4f} "
            f"+/- {selected['macro_f1_std']:.4f}, Stress F1 "
            f"{selected['stress_f1_mean']:.4f}, run {exact_mean_ms:.2f}ms, "
            f"estimated score {exact_total_score:.2f}/100."
        )
        print(f"Independent ZIP: {args.submission_zip}")
        print(f"Round-2 reports: {args.report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
