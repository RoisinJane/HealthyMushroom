"""Train, compare, export, and benchmark the interpretable baseline."""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from baseline_model import (
    CLASS_LABELS,
    HISTORY_HORIZONS_SECONDS,
    LABEL_TO_ID,
    BaselineModel,
    extract_window_features,
    feature_columns,
    get_model,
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
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("reports") / "baseline"
DEFAULT_ONNX_PATH = Path(__file__).with_name("baseline_model.onnx")
DEFAULT_SUBMISSION_ZIP = Path(__file__).with_name("baseline_submission.zip")
CLASS_IDS = np.arange(len(CLASS_LABELS), dtype=np.int64)
CLASS_WEIGHT_OPTIONS = (("unweighted", None), ("balanced", "balanced"))


def build_pipeline(class_weight: str | None, random_state: int) -> Pipeline:
    """Create the fold-local imputation and a compact, interpretable tree."""
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            (
                "tree",
                DecisionTreeClassifier(
                    max_depth=5,
                    min_samples_leaf=20,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_feature_datasets(
    archive_path: Path,
    phase_map_path: Path,
) -> tuple[dict[int, pd.DataFrame], dict[int, float], pd.DataFrame]:
    """Extract each session independently and return aligned windows per horizon."""
    phase_mapping = load_phase_mapping(phase_map_path)
    records: dict[int, list[pd.DataFrame]] = {
        horizon: [] for horizon in HISTORY_HORIZONS_SECONDS
    }
    extraction_seconds = {horizon: 0.0 for horizon in HISTORY_HORIZONS_SECONDS}
    benchmark_frame: pd.DataFrame | None = None
    benchmark_rows = -1

    with zipfile.ZipFile(archive_path) as archive:
        paths = list_parquet_paths(archive)
        if not paths:
            raise ValueError(f"No data/<protocol>/<participant>.parquet files in {archive_path}")
        for path in paths:
            with archive.open(path) as file_handle:
                frame = pd.read_parquet(file_handle, columns=[*SIGNAL_COLUMNS, "Phase", "user_id"])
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

            for horizon in HISTORY_HORIZONS_SECONDS:
                started = time.perf_counter()
                features = extract_window_features(
                    frame,
                    horizon,
                    window_starts=targets["window_start"],
                )
                extraction_seconds[horizon] += time.perf_counter() - started
                if not features.index.equals(pd.DatetimeIndex(targets["window_start"])):
                    raise RuntimeError(f"Feature/label window alignment failed for {path}")
                combined = pd.concat(
                    [
                        targets.reset_index(drop=True),
                        features.reset_index(drop=True),
                    ],
                    axis=1,
                )
                records[horizon].append(combined)

    if benchmark_frame is None:
        raise ValueError("No labelled sessions found in the archive")
    datasets = {
        horizon: pd.concat(session_records, ignore_index=True)
        for horizon, session_records in records.items()
    }
    return datasets, extraction_seconds, benchmark_frame


def _evaluate_candidates(
    datasets: dict[int, pd.DataFrame],
    extraction_seconds: dict[int, float],
    *,
    n_splits: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for horizon, dataset in datasets.items():
        columns = feature_columns(horizon)
        x_values = dataset[columns].to_numpy(dtype=np.float32)
        y_values = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        if np.isnan(x_values).all(axis=0).any():
            all_missing = [
                columns[index]
                for index, is_missing in enumerate(np.isnan(x_values).all(axis=0))
                if is_missing
            ]
            print(f"Warning: all training-fold values missing for some features: {all_missing}")
        splits = list(grouped_cv_splits(dataset, n_splits=n_splits, random_state=random_state))

        for weight_name, class_weight in CLASS_WEIGHT_OPTIONS:
            fit_seconds = 0.0
            predict_seconds = 0.0
            macro_scores: list[float] = []
            stress_precision: list[float] = []
            stress_recall: list[float] = []
            stress_f1: list[float] = []

            for fold_number, (train_indices, test_indices) in enumerate(splits, 1):
                estimator = build_pipeline(class_weight, random_state)
                started = time.perf_counter()
                estimator.fit(x_values[train_indices], y_values[train_indices])
                fit_seconds += time.perf_counter() - started

                started = time.perf_counter()
                predictions = estimator.predict(x_values[test_indices])
                predict_seconds += time.perf_counter() - started

                precision, recall, f1, support = precision_recall_fscore_support(
                    y_values[test_indices],
                    predictions,
                    labels=CLASS_IDS,
                    zero_division=0,
                )
                macro_f1 = float(
                    f1_score(
                        y_values[test_indices],
                        predictions,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    )
                )
                macro_scores.append(macro_f1)
                stress_precision.append(float(precision[0]))
                stress_recall.append(float(recall[0]))
                stress_f1.append(float(f1[0]))

                for class_id, label in enumerate(CLASS_LABELS):
                    fold_metric_rows.append(
                        {
                            "horizon_seconds": horizon,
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
                        "horizon_seconds": horizon,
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
                    predictions,
                    labels=CLASS_IDS,
                )
                for actual_id, actual_label in enumerate(CLASS_LABELS):
                    row: dict[str, object] = {
                        "horizon_seconds": horizon,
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

            summary_rows.append(
                {
                    "horizon_seconds": horizon,
                    "class_weight": weight_name,
                    "macro_f1_mean": float(np.mean(macro_scores)),
                    "macro_f1_std": float(np.std(macro_scores, ddof=1)),
                    "stress_precision_mean": float(np.mean(stress_precision)),
                    "stress_recall_mean": float(np.mean(stress_recall)),
                    "stress_f1_mean": float(np.mean(stress_f1)),
                    "feature_extraction_seconds": extraction_seconds[horizon],
                    "cv_fit_seconds_total": fit_seconds,
                    "cv_predict_seconds_total": predict_seconds,
                    "cv_predict_mean_ms_per_window": (
                        predict_seconds / len(datasets[horizon]) * 1000
                    ),
                }
            )

    return (
        pd.DataFrame(fold_metric_rows),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(summary_rows),
    )


def _export_onnx(
    estimator: Pipeline,
    horizon: int,
    class_weight: str,
    output_path: Path,
) -> None:
    columns = feature_columns(horizon)
    model_proto = convert_sklearn(
        estimator,
        initial_types=[("features", FloatTensorType([None, len(columns)]))],
        options={id(estimator.named_steps["tree"]): {"zipmap": False}},
        target_opset=21,
    )
    metadata = {
        "history_seconds": str(horizon),
        "prediction_window_seconds": "10",
        "class_labels": json.dumps(CLASS_LABELS),
        "class_weight": class_weight,
        "feature_columns": json.dumps(columns),
    }
    for key, value in metadata.items():
        property_value = model_proto.metadata_props.add()
        property_value.key = key
        property_value.value = value
    onnx.checker.check_model(model_proto)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model_proto, output_path)


def _write_feature_importances(
    estimator: Pipeline,
    columns: list[str],
    output_path: Path,
) -> None:
    transformed_names = estimator.named_steps["imputer"].get_feature_names_out(columns)
    importances = estimator.named_steps["tree"].feature_importances_
    pd.DataFrame(
        {"feature": transformed_names, "importance": importances}
    ).sort_values("importance", ascending=False).to_csv(output_path, index=False)


def _benchmark_export(
    estimator: Pipeline,
    onnx_path: Path,
    benchmark_frame: pd.DataFrame,
    horizon: int,
) -> dict[str, object]:
    expected_onnx_path = Path(__file__).with_suffix(".onnx").resolve()
    if onnx_path.resolve() == expected_onnx_path:
        wrapper = get_model()
    else:
        wrapper = BaselineModel()
        wrapper.load_model(onnx_path)
    if not isinstance(wrapper, BaselineModel):
        raise TypeError("get_model() did not return the baseline ADM implementation")

    started = time.perf_counter()
    benchmark_features = extract_window_features(benchmark_frame, horizon)
    feature_seconds = time.perf_counter() - started
    input_name = wrapper.session.get_inputs()[0].name
    feature_values = benchmark_features.to_numpy(dtype=np.float32)

    onnx_predictions = wrapper.session.run(
        None,
        {input_name: feature_values},
    )[0]
    reference_predictions = estimator.predict(feature_values)
    if not np.array_equal(onnx_predictions, reference_predictions):
        mismatch_count = int(np.count_nonzero(onnx_predictions != reference_predictions))
        raise AssertionError(f"ONNX/sklearn prediction mismatch for {mismatch_count} windows")

    model_only_durations = []
    for _ in range(50):
        started = time.perf_counter()
        wrapper.session.run(None, {input_name: feature_values})
        model_only_durations.append(time.perf_counter() - started)

    output = wrapper.run(benchmark_frame)
    if not output.index.equals(benchmark_frame.index):
        raise AssertionError("ADM output index does not match the input index")
    if output.columns.tolist() != ["Activity"]:
        raise AssertionError(f"Unexpected ADM output columns: {output.columns.tolist()}")
    if not set(output["Activity"].unique()).issubset(CLASS_LABELS):
        raise AssertionError("ADM returned an activity outside the allowed class set")

    end_to_end_durations = []
    for _ in range(50):
        started = time.perf_counter()
        output = wrapper.run(benchmark_frame)
        end_to_end_durations.append(time.perf_counter() - started)

    if not output.index.equals(benchmark_frame.index):
        raise AssertionError("ADM output index changed during repeated runs")
    return {
        "interface_test": "passed",
        "benchmark_session_rows": int(len(benchmark_frame)),
        "benchmark_windows": int(len(benchmark_features)),
        "feature_extraction_seconds_for_benchmark_session": feature_seconds,
        "onnx_model_inference_mean_ms_50_runs": float(
            np.mean(model_only_durations) * 1000
        ),
        "adm_run_mean_ms_50_runs": float(np.mean(end_to_end_durations) * 1000),
        "adm_run_max_ms_50_runs": float(np.max(end_to_end_durations) * 1000),
        "onnx_model_size_bytes": int(onnx_path.stat().st_size),
        "onnx_sklearn_prediction_mismatch_count": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare causal decision-tree baselines and export the best ONNX model."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Extracting causal features for 10s, 30s and 60s horizons...")
    datasets, extraction_seconds, benchmark_frame = build_feature_datasets(
        args.archive,
        args.phase_map,
    )
    fold_metrics, confusion_rows, comparison = _evaluate_candidates(
        datasets,
        extraction_seconds,
        n_splits=args.folds,
        random_state=args.seed,
    )
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    confusion_rows.to_csv(args.output_dir / "confusion_matrices.csv", index=False)

    comparison = comparison.sort_values(
        ["macro_f1_mean", "stress_f1_mean", "stress_recall_mean"],
        ascending=False,
    ).reset_index(drop=True)
    selected = comparison.iloc[0]
    best_horizon = int(selected["horizon_seconds"])
    best_weight_name = str(selected["class_weight"])
    best_class_weight = None if best_weight_name == "unweighted" else "balanced"
    best_dataset = datasets[best_horizon]
    columns = feature_columns(best_horizon)
    x_values = best_dataset[columns].to_numpy(dtype=np.float32)
    y_values = best_dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    final_estimator = build_pipeline(best_class_weight, args.seed)
    final_fit_started = time.perf_counter()
    final_estimator.fit(x_values, y_values)
    final_fit_seconds = time.perf_counter() - final_fit_started

    _export_onnx(
        final_estimator,
        best_horizon,
        best_weight_name,
        args.onnx_path,
    )
    with zipfile.ZipFile(
        DEFAULT_SUBMISSION_ZIP,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as submission:
        submission.write(Path(__file__).with_name("baseline_model.py"), "baseline_model.py")
        submission.write(args.onnx_path, "baseline_model.onnx")
    if DEFAULT_SUBMISSION_ZIP.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Submission ZIP exceeds the 50 MB limit")
    _write_feature_importances(
        final_estimator,
        columns,
        args.output_dir / "feature_importances.csv",
    )
    performance = _benchmark_export(
        final_estimator,
        args.onnx_path,
        benchmark_frame,
        best_horizon,
    )
    performance["final_fit_seconds"] = final_fit_seconds
    performance["selected_history_seconds"] = best_horizon
    performance["selected_class_weight"] = best_weight_name
    performance["selected_cv_macro_f1_mean"] = float(selected["macro_f1_mean"])
    performance["selected_cv_macro_f1_std"] = float(selected["macro_f1_std"])
    performance["selected_cv_stress_precision_mean"] = float(
        selected["stress_precision_mean"]
    )
    performance["selected_cv_stress_recall_mean"] = float(selected["stress_recall_mean"])
    performance["selected_cv_stress_f1_mean"] = float(selected["stress_f1_mean"])
    performance["submission_zip_path"] = str(DEFAULT_SUBMISSION_ZIP)
    performance["submission_zip_size_bytes"] = int(DEFAULT_SUBMISSION_ZIP.stat().st_size)
    performance["feature_extraction_seconds_by_horizon"] = {
        str(horizon): float(seconds)
        for horizon, seconds in extraction_seconds.items()
    }
    (args.output_dir / "performance.json").write_text(
        json.dumps(performance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    comparison["selected_for_export"] = (
        comparison["horizon_seconds"].eq(best_horizon)
        & comparison["class_weight"].eq(best_weight_name)
    )
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    model_selection = {
        "selection_rule": "Highest mean 5-fold macro-F1; ties use Stress F1 then Stress recall.",
        "selected_history_seconds": best_horizon,
        "selected_class_weight": best_weight_name,
        "feature_columns": columns,
        "tree": {"max_depth": 5, "min_samples_leaf": 20, "random_state": args.seed},
        "validation_folds": args.folds,
        "validation_seed": args.seed,
        "session_count": int(best_dataset["session_id"].nunique()),
        "participant_count": int(best_dataset["participant_id"].nunique()),
        "window_count": int(len(best_dataset)),
        "onnx_path": str(args.onnx_path),
    }
    (args.output_dir / "model_selection.json").write_text(
        json.dumps(model_selection, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nCross-validation comparison:")
    print(
        comparison[
            [
                "horizon_seconds",
                "class_weight",
                "macro_f1_mean",
                "stress_precision_mean",
                "stress_recall_mean",
                "stress_f1_mean",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(
        f"\nSelected {best_horizon}s / {best_weight_name}; "
        f"ONNX written to {args.onnx_path}"
    )
    print(
        f"ADM interface test: {performance['interface_test']}; "
        f"model {performance['onnx_model_size_bytes']:,} bytes; "
        f"mean run {performance['adm_run_mean_ms_50_runs']:.2f} ms"
    )
    print(
        f"Two-file submission ZIP: {DEFAULT_SUBMISSION_ZIP} "
        f"({performance['submission_zip_size_bytes']:,} bytes)"
    )
    print(f"Reports written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
