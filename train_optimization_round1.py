"""Compare multi-scale causal features and lightweight tree models."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from threadpoolctl import threadpool_limits

from round1_model import (
    CLASS_LABELS,
    FEATURE_MODES,
    HORIZONS_SECONDS,
    LABEL_TO_ID,
    OptimizedModel,
    _absolute_features,
    _causal_relative_features,
    build_features_for_mode,
    feature_set_columns,
)
from validation import (
    DEFAULT_ARCHIVE,
    DEFAULT_PHASE_MAP,
    grouped_cv_splits,
    list_parquet_paths,
    load_phase_mapping,
    prepare_window_targets,
)

SIGNAL_COLUMNS = ("HR", "IBI_dt", "IBI_duration", "EDA", "Temperature")
MODEL_FAMILIES = ("decision_tree", "random_forest", "extra_trees")
CLASS_WEIGHT_OPTIONS = ("unweighted", "balanced", "stress_x2", "stress_x4")
CLASS_IDS = np.arange(len(CLASS_LABELS), dtype=np.int64)
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("reports") / "optimization_round1"
DEFAULT_ONNX_PATH = Path(__file__).with_name("round1_candidate_model.onnx")
DEFAULT_SUBMISSION_ZIP = Path(__file__).with_name("round1_candidate_submission.zip")
BASELINE_ZIP = Path(__file__).with_name("baseline_submission.zip")
XGBOOST_STATUS = {
    "import_tested": True,
    "model_evaluation_performed": False,
    "result": "excluded",
    "versions_attempted": {
        "xgboost": "3.4.1",
        "onnxmltools": "1.16.0",
    },
    "reason": (
        "XGBoost import failed because libomp.dylib is unavailable on this macOS host. "
        "Therefore no grouped-CV or ONNX conversion test was run, and the optional "
        "dependencies were removed rather than adding an unverified system dependency."
    ),
}


def _baseline_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pipeline(
    model_family: str,
    class_weight: str,
    targets: np.ndarray,
    random_state: int,
) -> Pipeline:
    """Create a deterministic, single-threaded classifier with fold-local imputation."""
    if class_weight == "unweighted":
        weights: str | dict[int, float] | None = None
    elif class_weight == "balanced":
        weights = "balanced"
    elif class_weight in ("stress_x2", "stress_x4"):
        counts = np.bincount(targets, minlength=len(CLASS_LABELS))
        if np.any(counts == 0):
            raise ValueError("Every training fold must contain all three classes")
        base = len(targets) / (len(CLASS_LABELS) * counts)
        stress_multiplier = 2.0 if class_weight == "stress_x2" else 4.0
        weights = {
            class_id: float(value * (stress_multiplier if class_id == 0 else 1.0))
            for class_id, value in enumerate(base)
        }
    else:
        raise ValueError(f"Unknown class-weight setting: {class_weight}")

    if model_family == "decision_tree":
        classifier = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight=weights,
            random_state=random_state,
        )
    elif model_family == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight=weights,
            n_jobs=1,
            random_state=random_state,
        )
    elif model_family == "extra_trees":
        classifier = ExtraTreesClassifier(
            n_estimators=100,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight=weights,
            n_jobs=1,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model family: {model_family}")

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


def build_experiment_datasets(
    archive_path: Path,
    phase_map_path: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, float], pd.DataFrame]:
    """Extract aligned features per session; no history is shared between files."""
    phase_mapping = load_phase_mapping(phase_map_path)
    records: dict[str, list[pd.DataFrame]] = {mode: [] for mode in FEATURE_MODES}
    extraction_seconds = {mode: 0.0 for mode in FEATURE_MODES}
    benchmark_frame: pd.DataFrame | None = None
    benchmark_rows = -1

    with zipfile.ZipFile(archive_path) as archive:
        paths = list_parquet_paths(archive)
        if not paths:
            raise ValueError(f"No data/<protocol>/<participant>.parquet files in {archive_path}")
        for path in paths:
            with archive.open(path) as file_handle:
                frame = pd.read_parquet(
                    file_handle,
                    columns=[*SIGNAL_COLUMNS, "Phase", "user_id"],
                )
            participants = frame["user_id"].dropna().astype(str).unique()
            if len(participants) > 1:
                raise ValueError(f"Expected one user_id in {path}, found {participants.tolist()}")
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

            absolute_by_horizon: dict[int, pd.DataFrame] = {}
            session_horizon_seconds: dict[int, float] = {}
            for horizon in HORIZONS_SECONDS:
                started = time.perf_counter()
                features = _absolute_features(
                    frame,
                    horizon,
                    window_starts=targets["window_start"],
                )
                elapsed = time.perf_counter() - started
                extraction_seconds[f"single_{horizon}"] += elapsed
                session_horizon_seconds[horizon] = elapsed
                if not features.index.equals(pd.DatetimeIndex(targets["window_start"])):
                    raise RuntimeError(f"Feature/label window alignment failed for {path}")
                absolute_by_horizon[horizon] = features

            multiscale = pd.concat(
                [absolute_by_horizon[horizon] for horizon in HORIZONS_SECONDS],
                axis=1,
            )
            relative_started = time.perf_counter()
            relative = _causal_relative_features(
                frame,
                multiscale,
                HORIZONS_SECONDS,
                window_starts=targets["window_start"],
            )
            relative_seconds = time.perf_counter() - relative_started
            extraction_seconds["multiscale"] += sum(session_horizon_seconds.values())
            extraction_seconds["multiscale_relative"] += (
                sum(session_horizon_seconds.values()) + relative_seconds
            )

            by_mode = {
                f"single_{horizon}": absolute_by_horizon[horizon]
                for horizon in HORIZONS_SECONDS
            }
            by_mode["multiscale"] = multiscale
            by_mode["multiscale_relative"] = pd.concat([multiscale, relative], axis=1)[
                feature_set_columns("multiscale_relative")
            ]
            for mode, features in by_mode.items():
                records[mode].append(
                    pd.concat(
                        [
                            targets.reset_index(drop=True),
                            features.reset_index(drop=True),
                        ],
                        axis=1,
                    )
                )

    if benchmark_frame is None:
        raise ValueError("No labelled sessions found in the archive")
    datasets = {
        mode: pd.concat(session_records, ignore_index=True)
        for mode, session_records in records.items()
    }
    return datasets, extraction_seconds, benchmark_frame


def _weight_description(class_weight: str) -> str:
    if class_weight == "stress_x2":
        return "balanced weights with Stress x2"
    if class_weight == "stress_x4":
        return "balanced weights with Stress x4"
    return class_weight


def _evaluate_candidates(
    datasets: dict[str, pd.DataFrame],
    *,
    n_splits: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    fold_metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    oof_predictions: dict[str, np.ndarray] = {}

    for feature_mode, dataset in datasets.items():
        columns = feature_set_columns(feature_mode)
        x_values = dataset[columns].to_numpy(dtype=np.float32)
        y_values = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        splits = list(
            grouped_cv_splits(dataset, n_splits=n_splits, random_state=random_state)
        )
        for model_family in MODEL_FAMILIES:
            for weight_name in CLASS_WEIGHT_OPTIONS:
                candidate_id = f"{feature_mode}|{model_family}|{weight_name}"
                predictions = np.full(len(dataset), -1, dtype=np.int64)
                macro_scores: list[float] = []
                class_scores: dict[str, list[tuple[float, float, float]]] = {
                    label: [] for label in CLASS_LABELS
                }
                fit_seconds = 0.0
                predict_seconds = 0.0

                for fold_number, (train_indices, test_indices) in enumerate(splits, 1):
                    estimator = build_pipeline(
                        model_family,
                        weight_name,
                        y_values[train_indices],
                        random_state,
                    )
                    started = time.perf_counter()
                    estimator.fit(x_values[train_indices], y_values[train_indices])
                    fit_seconds += time.perf_counter() - started

                    started = time.perf_counter()
                    fold_prediction = estimator.predict(x_values[test_indices]).astype(np.int64)
                    predict_seconds += time.perf_counter() - started
                    predictions[test_indices] = fold_prediction
                    precision, recall, f1, support = precision_recall_fscore_support(
                        y_values[test_indices],
                        fold_prediction,
                        labels=CLASS_IDS,
                        zero_division=0,
                    )
                    macro_f1 = float(
                        f1_score(
                            y_values[test_indices],
                            fold_prediction,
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
                        fold_metric_rows.append(
                            {
                                "candidate_id": candidate_id,
                                "feature_mode": feature_mode,
                                "model_family": model_family,
                                "class_weight": weight_name,
                                "fold": fold_number,
                                "activity": label,
                                "precision": float(precision[class_id]),
                                "recall": float(recall[class_id]),
                                "f1": float(f1[class_id]),
                                "support": int(support[class_id]),
                                "macro_f1": macro_f1,
                            }
                        )
                    fold_metric_rows.append(
                        {
                            "candidate_id": candidate_id,
                            "feature_mode": feature_mode,
                            "model_family": model_family,
                            "class_weight": weight_name,
                            "fold": fold_number,
                            "activity": "Macro Avg",
                            "precision": float(np.mean(precision)),
                            "recall": float(np.mean(recall)),
                            "f1": macro_f1,
                            "support": int(len(test_indices)),
                            "macro_f1": macro_f1,
                        }
                    )
                    matrix = confusion_matrix(
                        y_values[test_indices],
                        fold_prediction,
                        labels=CLASS_IDS,
                    )
                    for actual_id, actual_label in enumerate(CLASS_LABELS):
                        row: dict[str, object] = {
                            "candidate_id": candidate_id,
                            "feature_mode": feature_mode,
                            "model_family": model_family,
                            "class_weight": weight_name,
                            "fold": fold_number,
                            "actual_activity": actual_label,
                        }
                        row.update(
                            {
                                f"predicted_{label}": int(matrix[actual_id, pred_id])
                                for pred_id, label in enumerate(CLASS_LABELS)
                            }
                        )
                        confusion_rows.append(row)

                    classifier = estimator.named_steps["classifier"]
                    if hasattr(classifier, "feature_importances_"):
                        importance_rows.extend(
                            {
                                "candidate_id": candidate_id,
                                "feature_mode": feature_mode,
                                "model_family": model_family,
                                "class_weight": weight_name,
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
                    raise RuntimeError(f"OOF predictions are incomplete for {candidate_id}")
                oof_predictions[candidate_id] = predictions
                summary: dict[str, object] = {
                    "candidate_id": candidate_id,
                    "feature_mode": feature_mode,
                    "model_family": model_family,
                    "class_weight": weight_name,
                    "class_weight_description": _weight_description(weight_name),
                    "macro_f1_mean": float(np.mean(macro_scores)),
                    "macro_f1_std": float(np.std(macro_scores, ddof=1)),
                    "cv_fit_seconds_total": fit_seconds,
                    "cv_predict_seconds_total": predict_seconds,
                    "cv_predict_mean_ms_per_window": (
                        predict_seconds / len(dataset) * 1000
                    ),
                    "window_count": int(len(dataset)),
                    "participant_count": int(dataset["participant_id"].nunique()),
                    "session_count": int(dataset["session_id"].nunique()),
                }
                for label, scores in class_scores.items():
                    score_values = np.asarray(scores)
                    prefix = label.casefold()
                    summary[f"{prefix}_precision_mean"] = float(score_values[:, 0].mean())
                    summary[f"{prefix}_recall_mean"] = float(score_values[:, 1].mean())
                    summary[f"{prefix}_f1_mean"] = float(score_values[:, 2].mean())
                summary_rows.append(summary)
                print(
                    f"CV {candidate_id}: Macro-F1 {summary['macro_f1_mean']:.4f} "
                    f"+/- {summary['macro_f1_std']:.4f}"
                )

    return (
        pd.DataFrame(fold_metric_rows),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(summary_rows),
        oof_predictions,
        pd.DataFrame(importance_rows),
    )


def _export_candidate(
    estimator: Pipeline,
    feature_mode: str,
    model_family: str,
    class_weight: str,
    columns: list[str],
    benchmark_features: pd.DataFrame,
) -> tuple[bytes, dict[str, object]]:
    classifier = estimator.named_steps["classifier"]
    model_proto = convert_sklearn(
        estimator,
        initial_types=[("features", FloatTensorType([None, len(columns)]))],
        options={id(classifier): {"zipmap": False}},
        target_opset=21,
    )
    metadata = {
        "feature_mode": feature_mode,
        "model_family": model_family,
        "class_weight": class_weight,
        "class_labels": json.dumps(CLASS_LABELS),
        "feature_columns": json.dumps(columns),
        "horizons_seconds": json.dumps(
            [int(feature_mode.split("_", maxsplit=1)[1])]
            if feature_mode.startswith("single_")
            else list(HORIZONS_SECONDS)
        ),
    }
    for key, value in metadata.items():
        property_value = model_proto.metadata_props.add()
        property_value.key = key
        property_value.value = value
    onnx.checker.check_model(model_proto)
    serialized = model_proto.SerializeToString()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        serialized,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    feature_values = benchmark_features.to_numpy(dtype=np.float32)
    onnx_predictions = session.run(None, {input_name: feature_values})[0]
    reference_predictions = estimator.predict(feature_values)
    mismatch_count = int(np.count_nonzero(onnx_predictions != reference_predictions))
    if mismatch_count:
        raise AssertionError(
            f"ONNX/sklearn prediction mismatch for {feature_mode}/{model_family}/"
            f"{class_weight}: {mismatch_count} windows"
        )

    for _ in range(5):
        session.run(None, {input_name: feature_values})
    durations = []
    for _ in range(50):
        started = time.perf_counter()
        session.run(None, {input_name: feature_values})
        durations.append(time.perf_counter() - started)
    return serialized, {
        "onnx_model_size_bytes": len(serialized),
        "onnx_inference_mean_ms_50_runs": float(np.mean(durations) * 1000),
        "onnx_sklearn_prediction_mismatch_count": mismatch_count,
        "onnx_export_status": "passed",
    }


def _participant_metrics(
    dataset: pd.DataFrame,
    predictions: np.ndarray,
) -> pd.DataFrame:
    rows = []
    truth = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    for participant_id, indices in dataset.groupby("participant_id", sort=True).indices.items():
        participant_truth = truth[indices]
        participant_prediction = predictions[indices]
        precision, recall, f1, support = precision_recall_fscore_support(
            participant_truth,
            participant_prediction,
            labels=CLASS_IDS,
            zero_division=0,
        )
        rows.append(
            {
                "participant_id": participant_id,
                "window_count": int(len(indices)),
                "stress_support": int(support[0]),
                "activity_support": int(support[1]),
                "rest_support": int(support[2]),
                "macro_f1": float(
                    f1_score(
                        participant_truth,
                        participant_prediction,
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


def _write_selected_reports(
    output_dir: Path,
    selected: pd.Series,
    dataset: pd.DataFrame,
    predictions: np.ndarray,
) -> None:
    rows = dataset[
        ["session_id", "participant_id", "window_start", "target"]
    ].copy()
    rows["protocol"] = rows["session_id"].str.split("/").str[0]
    rows["prediction"] = [CLASS_LABELS[value] for value in predictions]
    rows["candidate_id"] = str(selected["candidate_id"])
    rows.to_csv(output_dir / "selected_oof_predictions.csv", index=False)
    _participant_metrics(dataset, predictions).to_csv(
        output_dir / "participant_metrics.csv",
        index=False,
    )

    protocol_rows = []
    for protocol, group in rows.groupby("protocol", sort=True):
        truth = group["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        predicted = group["prediction"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        matrix = confusion_matrix(truth, predicted, labels=CLASS_IDS)
        for actual_id, actual_label in enumerate(CLASS_LABELS):
            protocol_rows.append(
                {
                    "protocol": protocol,
                    "actual_activity": actual_label,
                    **{
                        f"predicted_{label}": int(matrix[actual_id, pred_id])
                        for pred_id, label in enumerate(CLASS_LABELS)
                    },
                }
            )
    pd.DataFrame(protocol_rows).to_csv(
        output_dir / "confusion_by_protocol.csv",
        index=False,
    )


def _benchmark_feature_modes(
    frame: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    features: dict[str, pd.DataFrame] = {}
    seconds: dict[str, float] = {}
    for mode in FEATURE_MODES:
        started = time.perf_counter()
        features[mode] = build_features_for_mode(frame, mode)
        seconds[mode] = time.perf_counter() - started
    return features, seconds


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare grouped-CV tree models and causal multi-scale features."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--submission-zip", type=Path, default=DEFAULT_SUBMISSION_ZIP)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.onnx_path.resolve() == Path(__file__).with_name("baseline_model.onnx").resolve():
        raise ValueError("The optimized model path must not overwrite the baseline ONNX model")
    if args.submission_zip.resolve() == BASELINE_ZIP.resolve():
        raise ValueError("The optimized submission ZIP path must not overwrite the baseline ZIP")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_digest_before = _baseline_digest(BASELINE_ZIP)

    with threadpool_limits(limits=1):
        print("Extracting per-session features for five feature sets...")
        datasets, extraction_seconds, benchmark_frame = build_experiment_datasets(
            args.archive,
            args.phase_map,
        )
        print("Running participant-grouped model comparisons...")
        fold_metrics, confusion_rows, comparison, oof_predictions, importances = (
            _evaluate_candidates(
                datasets,
                n_splits=args.folds,
                random_state=args.seed,
            )
        )
        fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
        confusion_rows.to_csv(args.output_dir / "confusion_matrices.csv", index=False)
        importances.to_csv(args.output_dir / "feature_importance_by_fold.csv", index=False)
        importance_summary = (
            importances.groupby(
                ["candidate_id", "feature_mode", "model_family", "class_weight", "feature"],
                as_index=False,
            )["importance"]
            .agg(importance_mean="mean", importance_std="std")
        )
        importance_summary.to_csv(
            args.output_dir / "feature_importance_summary.csv",
            index=False,
        )

        print("Measuring feature extraction and exporting candidates to ONNX...")
        benchmark_features, benchmark_feature_seconds = _benchmark_feature_modes(
            benchmark_frame
        )
        export_rows: list[dict[str, object]] = []
        model_bytes: dict[str, bytes] = {}
        for row in comparison.to_dict(orient="records"):
            feature_mode = str(row["feature_mode"])
            model_family = str(row["model_family"])
            weight_name = str(row["class_weight"])
            candidate_id = str(row["candidate_id"])
            dataset = datasets[feature_mode]
            columns = feature_set_columns(feature_mode)
            x_values = dataset[columns].to_numpy(dtype=np.float32)
            y_values = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
            estimator = build_pipeline(model_family, weight_name, y_values, args.seed)
            started = time.perf_counter()
            estimator.fit(x_values, y_values)
            full_fit_seconds = time.perf_counter() - started
            serialized, onnx_metrics = _export_candidate(
                estimator,
                feature_mode,
                model_family,
                weight_name,
                columns,
                benchmark_features[feature_mode],
            )
            feature_ms = benchmark_feature_seconds[feature_mode] * 1000
            model_ms = float(onnx_metrics["onnx_inference_mean_ms_50_runs"])
            estimated_met_ms = feature_ms + model_ms
            quality_score = float(row["macro_f1_mean"]) * 80.0
            speed_score = max(0.0, (1.0 - estimated_met_ms / 300.0) * 20.0)
            export_row = {
                **row,
                **onnx_metrics,
                "full_fit_seconds": full_fit_seconds,
                "feature_extraction_seconds_total": extraction_seconds[feature_mode],
                "benchmark_feature_extraction_ms": feature_ms,
                "estimated_run_met_ms": estimated_met_ms,
                "estimated_quality_score": quality_score,
                "estimated_speed_score": speed_score,
                "estimated_total_score": quality_score + speed_score,
            }
            export_rows.append(export_row)
            model_bytes[candidate_id] = serialized
            print(
                f"ONNX {candidate_id}: {onnx_metrics['onnx_model_size_bytes']:,} bytes, "
                f"estimated score {quality_score + speed_score:.2f}"
            )

        comparison = pd.DataFrame(export_rows).sort_values(
            ["estimated_total_score", "macro_f1_mean", "stress_f1_mean"],
            ascending=False,
        ).reset_index(drop=True)
        comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
        selected = comparison.iloc[0]
        selected_id = str(selected["candidate_id"])
        selected_mode = str(selected["feature_mode"])
        selected_dataset = datasets[selected_mode]
        selected_predictions = oof_predictions[selected_id]
        _write_selected_reports(
            args.output_dir,
            selected,
            selected_dataset,
            selected_predictions,
        )

        args.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        args.onnx_path.write_bytes(model_bytes[selected_id])
        wrapper = OptimizedModel()
        wrapper.load_model(args.onnx_path)
        output = wrapper.run(benchmark_frame)
        if not output.index.equals(benchmark_frame.index):
            raise AssertionError("ADM output index does not match the input index")
        if output.columns.tolist() != ["Activity"]:
            raise AssertionError(f"Unexpected ADM output columns: {output.columns.tolist()}")
        if not set(output["Activity"].unique()).issubset(CLASS_LABELS):
            raise AssertionError("ADM returned a label outside the allowed class set")

        run_durations = []
        for _ in range(50):
            started = time.perf_counter()
            output = wrapper.run(benchmark_frame)
            run_durations.append(time.perf_counter() - started)
        if not output.index.equals(benchmark_frame.index):
            raise AssertionError("ADM output index changed during repeated runs")
        mean_run_ms = float(np.mean(run_durations) * 1000)
        exact_speed_score = max(0.0, (1.0 - mean_run_ms / 300.0) * 20.0)
        exact_total_score = float(selected["estimated_quality_score"]) + exact_speed_score

        with zipfile.ZipFile(
            args.submission_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as submission:
            submission.write(Path(__file__).with_name("round1_model.py"), "round1_model.py")
            submission.write(args.onnx_path, "round1_model.onnx")
        if args.submission_zip.stat().st_size > 50 * 1024 * 1024:
            raise ValueError("Optimized submission ZIP exceeds the 50 MB limit")

        selected_summary = {
            "selection_rule": (
                "Highest estimated total score using mean participant-grouped CV macro-F1 "
                "and benchmark feature-extraction plus ONNX inference time; final speed "
                "score is recalculated from 50 ADM run() measurements."
            ),
            "candidate_id": selected_id,
            "feature_mode": selected_mode,
            "model_family": str(selected["model_family"]),
            "class_weight": str(selected["class_weight"]),
            "class_weight_description": str(selected["class_weight_description"]),
            "feature_columns": feature_set_columns(selected_mode),
            "folds": args.folds,
            "seed": args.seed,
            "participant_count": int(selected_dataset["participant_id"].nunique()),
            "session_count": int(selected_dataset["session_id"].nunique()),
            "window_count": int(len(selected_dataset)),
            "cv_macro_f1_mean": float(selected["macro_f1_mean"]),
            "cv_macro_f1_std": float(selected["macro_f1_std"]),
            "cv_stress_precision_mean": float(selected["stress_precision_mean"]),
            "cv_stress_recall_mean": float(selected["stress_recall_mean"]),
            "cv_stress_f1_mean": float(selected["stress_f1_mean"]),
            "model_parameters": {
                "decision_tree": {
                    "max_depth": 5,
                    "min_samples_leaf": 20,
                },
                "random_forest": {
                    "n_estimators": 100,
                    "min_samples_leaf": 5,
                    "max_features": "sqrt",
                    "n_jobs": 1,
                },
                "extra_trees": {
                    "n_estimators": 100,
                    "min_samples_leaf": 5,
                    "max_features": "sqrt",
                    "n_jobs": 1,
                },
            }[str(selected["model_family"])],
            "onnx_path": str(args.onnx_path),
            "submission_zip_path": str(args.submission_zip),
            "submission_zip_size_bytes": int(args.submission_zip.stat().st_size),
        }
        (args.output_dir / "model_selection.json").write_text(
            json.dumps(selected_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        performance = {
            "interface_test": "passed",
            "onnx_sklearn_prediction_mismatch_count": int(
                selected["onnx_sklearn_prediction_mismatch_count"]
            ),
            "benchmark_session_rows": int(len(benchmark_frame)),
            "benchmark_windows": int(len(benchmark_features[selected_mode])),
            "feature_extraction_ms_for_benchmark_session": float(
                benchmark_feature_seconds[selected_mode] * 1000
            ),
            "onnx_model_inference_mean_ms_50_runs": float(
                selected["onnx_inference_mean_ms_50_runs"]
            ),
            "adm_run_mean_ms_50_runs": mean_run_ms,
            "adm_run_max_ms_50_runs": float(np.max(run_durations) * 1000),
            "onnx_model_size_bytes": int(args.onnx_path.stat().st_size),
            "estimated_quality_score": float(selected["estimated_quality_score"]),
            "estimated_speed_score_before_final_benchmark": float(
                selected["estimated_speed_score"]
            ),
            "final_speed_score_from_adm_runs": exact_speed_score,
            "estimated_total_score_with_final_speed": exact_total_score,
            "score_note": (
                "Local estimate only; the official score depends on the hidden evaluation "
                "set and its execution environment."
            ),
            "feature_extraction_seconds_by_mode_all_sessions": extraction_seconds,
            "feature_extraction_seconds_by_mode_benchmark_session": {
                mode: float(value) for mode, value in benchmark_feature_seconds.items()
            },
            "xgboost_compatibility": XGBOOST_STATUS,
        }
        (args.output_dir / "performance.json").write_text(
            json.dumps(performance, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "xgboost_compatibility.json").write_text(
            json.dumps(XGBOOST_STATUS, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if _baseline_digest(BASELINE_ZIP) != baseline_digest_before:
            raise RuntimeError("The preserved baseline submission ZIP changed during optimization")
        print(
            f"\nSelected {selected_id}: CV Macro-F1 "
            f"{selected['macro_f1_mean']:.4f} +/- {selected['macro_f1_std']:.4f}; "
            f"Stress F1 {selected['stress_f1_mean']:.4f}."
        )
        print(
            f"ADM interface passed; mean run {mean_run_ms:.2f} ms; "
            f"ONNX {args.onnx_path.stat().st_size:,} bytes; "
            f"estimated total score {exact_total_score:.2f}/100."
        )
        print(f"Independent optimized ZIP: {args.submission_zip}")
        print(f"Reports written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
