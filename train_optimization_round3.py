"""Focused fast-feature and nested probability-postprocessing experiments."""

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
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnxruntime as ort
import onnxmltools
import pandas as pd
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklearnFloatTensorType
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from round3_model import (
    CLASS_LABELS,
    FEATURE_MODES,
    Round3Model,
    _postprocess_probabilities,
    build_fast_features,
)
from validation import (
    DEFAULT_ARCHIVE,
    DEFAULT_PHASE_MAP,
    grouped_cv_splits,
    list_parquet_paths,
    load_phase_mapping,
    prepare_window_targets,
)

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "optimization_round3"
FINAL_MODEL = ROOT / "round3_model.onnx"
FINAL_ZIP = ROOT / "final_submission.zip"
LABEL_TO_ID = {label: index for index, label in enumerate(CLASS_LABELS)}
CLASS_IDS = np.arange(len(CLASS_LABELS), dtype=np.int64)
DATA_COLUMNS = (
    "BVP",
    "EDA",
    "HR",
    "IBI_dt",
    "IBI_duration",
    "Temperature",
    "Phase",
    "user_id",
)
PRESERVED_PATHS = (
    ROOT / "round1_submission.zip",
    ROOT / "round2_submission.zip",
    ROOT / "round1_model.onnx",
    ROOT / "round2_model.onnx",
    ROOT / "baseline_submission.zip",
    ROOT / "baseline_model.onnx",
)
XGB_PARAMETERS = {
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
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _candidate_specs() -> list[dict[str, str]]:
    definitions = (
        ("fast_multiscale", "extra_trees", "balanced", "fixed"),
        ("fast_multiscale_relative", "extra_trees", "balanced", "fixed"),
        ("fast_multiscale_relative", "random_forest", "stress_x2", "fixed"),
        ("fast_multiscale_relative", "xgboost", "balanced", "capacity"),
        ("fast_multiscale_relative_physio", "extra_trees", "balanced", "fixed"),
        ("fast_multiscale_relative_physio", "extra_trees", "stress_x2", "fixed"),
        ("fast_multiscale_relative_physio", "random_forest", "stress_x2", "fixed"),
        ("fast_multiscale_relative_physio", "xgboost", "balanced", "compact"),
    )
    specs = []
    for mode, family, weight, hyperparameters in definitions:
        specs.append(
            {
                "feature_mode": mode,
                "model_family": family,
                "class_weight": weight,
                "hyperparameters": hyperparameters,
                "candidate_id": "|".join((mode, family, weight, hyperparameters)),
            }
        )
    return specs


def _postprocess_configs() -> list[dict[str, object]]:
    smoothing = (
        {"smoothing": "none"},
        {"smoothing": "ewma", "alpha": 0.75},
        {"smoothing": "majority", "window": 3},
        {"smoothing": "stable", "margin": 0.08},
    )
    configs = []
    decisions = (
        (1.0, None),
        (1.15, None),
        (1.0, 0.25),
        (1.0, 0.30),
        (1.0, 0.35),
    )
    for stress_weight, threshold in decisions:
        for smoother in smoothing:
            configs.append(
                {
                    "class_weights": [stress_weight, 1.0, 1.0],
                    "stress_threshold": threshold,
                    **smoother,
                }
            )
    return configs


def build_round3_datasets(
    archive_path: Path,
    phase_map_path: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, float], pd.DataFrame]:
    mapping = load_phase_mapping(phase_map_path)
    sessions: dict[str, list[pd.DataFrame]] = {mode: [] for mode in FEATURE_MODES}
    elapsed = dict.fromkeys(FEATURE_MODES, 0.0)
    benchmark_frame: pd.DataFrame | None = None
    benchmark_rows = -1

    with zipfile.ZipFile(archive_path) as archive:
        paths = list_parquet_paths(archive)
        if not paths:
            raise ValueError(f"No session Parquet files in {archive_path}")
        for path in paths:
            with archive.open(path) as stream:
                frame = pd.read_parquet(stream, columns=DATA_COLUMNS)
            users = frame["user_id"].dropna().astype(str).unique()
            if len(users) > 1:
                raise ValueError(f"Expected one participant in {path}, got {users.tolist()}")
            participant = users[0] if len(users) else PurePosixPath(path).stem
            session = "/".join(PurePosixPath(path).parts[1:])
            targets = prepare_window_targets(
                frame[["Phase"]],
                mapping,
                session_id=session,
                participant_id=participant,
            )
            if targets.empty:
                continue
            if len(frame) > benchmark_rows:
                benchmark_frame, benchmark_rows = frame, len(frame)
            for mode in FEATURE_MODES:
                started = time.perf_counter()
                features = build_fast_features(frame, mode)
                elapsed[mode] += time.perf_counter() - started
                positions = features.index.get_indexer(
                    pd.DatetimeIndex(targets["window_start"])
                )
                if np.any(positions < 0):
                    raise RuntimeError(f"Feature/label alignment failed in {path}: {mode}")
                rows = pd.concat(
                    [
                        targets.reset_index(drop=True),
                        features.iloc[positions].reset_index(drop=True),
                    ],
                    axis=1,
                )
                sessions[mode].append(rows)
    if benchmark_frame is None:
        raise ValueError("No labelled sessions were found")
    return (
        {
            mode: pd.concat(parts, ignore_index=True)
            for mode, parts in sessions.items()
        },
        elapsed,
        benchmark_frame,
    )


def _class_sample_weights(y: np.ndarray, name: str) -> np.ndarray:
    counts = np.bincount(y, minlength=len(CLASS_LABELS))
    if np.any(counts == 0):
        raise ValueError("Training fold is missing a target class")
    weights = len(y) / (len(CLASS_LABELS) * counts)
    if name == "stress_x2":
        weights[0] *= 2.0
    elif name != "balanced":
        raise ValueError(f"Unsupported class weight: {name}")
    return weights[y]


def _make_model(spec: dict[str, str], targets: np.ndarray, seed: int):
    family = spec["model_family"]
    weight_name = spec["class_weight"]
    if family in ("extra_trees", "random_forest"):
        counts = np.bincount(targets, minlength=len(CLASS_LABELS))
        if np.any(counts == 0):
            raise ValueError("Training fold is missing a target class")
        class_values = len(targets) / (len(CLASS_LABELS) * counts)
        if weight_name == "stress_x2":
            class_values[0] *= 2.0
        elif weight_name != "balanced":
            raise ValueError(f"Unsupported class weight: {weight_name}")
        weights = {index: float(value) for index, value in enumerate(class_values)}
        classifier = (
            ExtraTreesClassifier
            if family == "extra_trees"
            else RandomForestClassifier
        )(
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
                        keep_empty_features=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
    if family != "xgboost":
        raise ValueError(f"Unsupported model family: {family}")
    params = {
        **XGB_PARAMETERS[spec["hyperparameters"]],
        "objective": "multi:softprob",
        "num_class": len(CLASS_LABELS),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
        "verbosity": 0,
    }
    return XGBClassifier(**params)


def _fit(model, spec: dict[str, str], x: np.ndarray, y: np.ndarray) -> None:
    if spec["model_family"] == "xgboost":
        model.fit(x, y, sample_weight=_class_sample_weights(y, spec["class_weight"]))
    else:
        model.fit(x, y)


def _probabilities(model, x: np.ndarray) -> np.ndarray:
    values = np.asarray(model.predict_proba(x), dtype=np.float64)
    if values.shape != (len(x), len(CLASS_LABELS)):
        raise RuntimeError(f"Unexpected probability shape: {values.shape}")
    return values


def _session_groups(metadata: pd.DataFrame) -> list[np.ndarray]:
    times = metadata["window_start"].to_numpy()
    groups = []
    for positions in metadata.groupby("session_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) > 1:
            positions = positions[np.argsort(times[positions], kind="stable")]
        groups.append(positions)
    return groups


def _apply_by_groups(
    probabilities: np.ndarray,
    groups: list[np.ndarray],
    config: dict[str, object],
) -> np.ndarray:
    predictions = np.full(len(probabilities), -1, dtype=np.int64)
    for positions in groups:
        predictions[positions] = _postprocess_probabilities(probabilities[positions], config)
    if np.any(predictions < 0):
        raise RuntimeError("Postprocessing did not predict every scoring window")
    return predictions


def _apply_by_session(
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
    config: dict[str, object],
) -> np.ndarray:
    return _apply_by_groups(probabilities, _session_groups(metadata), config)


def _score_config(
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
    groups: list[np.ndarray],
    config: dict[str, object],
) -> float:
    predicted = _apply_by_groups(probabilities, groups, config)
    truth = metadata["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    return float(
        f1_score(
            truth,
            predicted,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        )
    )


def _tune_postprocess(
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
    groups: list[np.ndarray],
    configs: list[dict[str, object]],
) -> tuple[dict[str, object], float]:
    best_config = configs[0]
    best_score = -1.0
    for config in configs:
        score = _score_config(probabilities, metadata, groups, config)
        if score > best_score + 1e-12:
            best_config, best_score = config, score
    return best_config, best_score


def _feature_columns(dataset: pd.DataFrame) -> list[str]:
    metadata = {
        "session_id",
        "participant_id",
        "window_start",
        "target",
        "labeled_rows",
        "total_rows",
        "label_coverage",
    }
    return [column for column in dataset.columns if column not in metadata]


def evaluate_nested_cv(
    datasets: dict[str, pd.DataFrame],
    *,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, list[dict[str, object]]]]:
    summary_rows = []
    fold_rows = []
    confusion_rows = []
    oof_predictions: dict[str, np.ndarray] = {}
    configs_by_candidate: dict[str, list[dict[str, object]]] = {}
    config_grid = _postprocess_configs()

    for spec in _candidate_specs():
        dataset = datasets[spec["feature_mode"]].reset_index(drop=True)
        columns = _feature_columns(dataset)
        x = dataset[columns].to_numpy(dtype=np.float32)
        y = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        raw_oof = np.full((len(dataset), len(CLASS_LABELS)), np.nan, dtype=np.float64)
        tuned_oof = np.full(len(dataset), -1, dtype=np.int64)
        fold_configs = []
        fold_raw_scores = []
        fold_scores = []
        fold_class_metrics: dict[str, list[tuple[float, float, float]]] = {
            label: [] for label in CLASS_LABELS
        }

        for fold_number, (train_positions, test_positions) in enumerate(
            grouped_cv_splits(dataset, n_splits=folds, random_state=seed),
            1,
        ):
            training = dataset.iloc[train_positions].reset_index(drop=True)
            inner_groups = _session_groups(training)
            inner_x = x[train_positions]
            inner_y = y[train_positions]
            inner_probabilities = np.full(
                (len(training), len(CLASS_LABELS)),
                np.nan,
                dtype=np.float64,
            )
            for inner_train, inner_valid in grouped_cv_splits(
                training,
                n_splits=min(3, training["participant_id"].nunique()),
                random_state=seed + fold_number,
            ):
                inner_model = _make_model(spec, inner_y[inner_train], seed)
                _fit(inner_model, spec, inner_x[inner_train], inner_y[inner_train])
                inner_probabilities[inner_valid] = _probabilities(
                    inner_model,
                    inner_x[inner_valid],
                )
            if np.isnan(inner_probabilities).any():
                raise RuntimeError(f"Incomplete inner OOF probabilities for {spec['candidate_id']}")

            config, inner_score = _tune_postprocess(
                inner_probabilities,
                training,
                inner_groups,
                config_grid,
            )
            fold_configs.append(config)
            model = _make_model(spec, y[train_positions], seed)
            _fit(model, spec, x[train_positions], y[train_positions])
            test_probabilities = _probabilities(model, x[test_positions])
            raw_oof[test_positions] = test_probabilities
            test_metadata = dataset.iloc[test_positions].reset_index(drop=True)
            tuned_predictions = _apply_by_session(
                test_probabilities,
                test_metadata,
                config,
            )
            tuned_oof[test_positions] = tuned_predictions
            test_truth = y[test_positions]
            raw_predictions = np.argmax(test_probabilities, axis=1)
            raw_score = float(
                f1_score(
                    test_truth,
                    raw_predictions,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            )
            tuned_score = float(
                f1_score(
                    test_truth,
                    tuned_predictions,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            )
            fold_raw_scores.append(raw_score)
            fold_scores.append(tuned_score)
            precision, recall, f1, support = precision_recall_fscore_support(
                test_truth,
                tuned_predictions,
                labels=CLASS_IDS,
                zero_division=0,
            )
            for class_id, label in enumerate(CLASS_LABELS):
                fold_class_metrics[label].append(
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
                        "raw_macro_f1": raw_score,
                        "tuned_macro_f1": tuned_score,
                        "inner_tuning_macro_f1": inner_score,
                        "activity": label,
                        "precision": float(precision[class_id]),
                        "recall": float(recall[class_id]),
                        "f1": float(f1[class_id]),
                        "support": int(support[class_id]),
                        "postprocess": json.dumps(config, sort_keys=True),
                    }
                )
            matrix = confusion_matrix(test_truth, tuned_predictions, labels=CLASS_IDS)
            for actual, actual_label in enumerate(CLASS_LABELS):
                confusion_rows.append(
                    {
                        **spec,
                        "fold": fold_number,
                        "actual_activity": actual_label,
                        **{
                            f"predicted_{label}": int(matrix[actual, predicted])
                            for predicted, label in enumerate(CLASS_LABELS)
                        },
                    }
                )
            print(
                f"CV {spec['candidate_id']} fold {fold_number}: "
                f"raw {raw_score:.4f}, tuned {tuned_score:.4f}",
                flush=True,
            )

        if np.isnan(raw_oof).any() or np.any(tuned_oof < 0):
            raise RuntimeError(f"Incomplete outer OOF predictions for {spec['candidate_id']}")
        oof_predictions[spec["candidate_id"]] = tuned_oof
        configs_by_candidate[spec["candidate_id"]] = fold_configs
        pooled_truth = y
        raw_pooled = float(
            f1_score(
                pooled_truth,
                np.argmax(raw_oof, axis=1),
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        )
        tuned_pooled = float(
            f1_score(
                pooled_truth,
                tuned_oof,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        )
        row: dict[str, object] = {
            **spec,
            "feature_count": len(columns),
            "window_count": len(dataset),
            "participant_count": dataset["participant_id"].nunique(),
            "session_count": dataset["session_id"].nunique(),
            "raw_macro_f1_mean": float(np.mean(fold_raw_scores)),
            "raw_macro_f1_std": float(np.std(fold_raw_scores, ddof=1)),
            "raw_pooled_oof_macro_f1": raw_pooled,
            "macro_f1_mean": float(np.mean(fold_scores)),
            "macro_f1_std": float(np.std(fold_scores, ddof=1)),
            "pooled_oof_macro_f1": tuned_pooled,
            "postprocess_selected_by_fold": json.dumps(fold_configs, sort_keys=True),
        }
        for label, scores in fold_class_metrics.items():
            values = np.asarray(scores)
            prefix = label.casefold()
            row[f"{prefix}_precision_mean"] = float(values[:, 0].mean())
            row[f"{prefix}_recall_mean"] = float(values[:, 1].mean())
            row[f"{prefix}_f1_mean"] = float(values[:, 2].mean())
        summary_rows.append(row)
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(fold_rows),
        oof_predictions,
        configs_by_candidate,
    )


def evaluate_fixed_postprocessing(
    dataset: pd.DataFrame,
    spec: dict[str, str],
    folds: int,
    seed: int,
) -> pd.DataFrame:
    columns = _feature_columns(dataset)
    x = dataset[columns].to_numpy(dtype=np.float32)
    y = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    probabilities = np.full((len(dataset), len(CLASS_LABELS)), np.nan, dtype=np.float64)
    splits = list(grouped_cv_splits(dataset, n_splits=folds, random_state=seed))
    for train_positions, test_positions in splits:
        model = _make_model(spec, y[train_positions], seed)
        _fit(model, spec, x[train_positions], y[train_positions])
        probabilities[test_positions] = _probabilities(model, x[test_positions])
    if np.isnan(probabilities).any():
        raise RuntimeError("Fixed postprocessing OOF probabilities are incomplete")

    configurations = (
        ("none", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": None, "smoothing": "none"}, "0 s additional"),
        ("ewma_alpha_075", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": None, "smoothing": "ewma", "alpha": 0.75}, "~3.3 s effective lag; no hard cutoff"),
        ("majority_3", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": None, "smoothing": "majority", "window": 3}, "up to 10 s additional for sustained changes"),
        ("stable_margin_008", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": None, "smoothing": "stable", "margin": 0.08}, "state-dependent; no fixed upper bound"),
        ("stress_weight_115", {"class_weights": [1.15, 1.0, 1.0], "stress_threshold": None, "smoothing": "none"}, "0 s additional"),
        ("stress_threshold_025", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": 0.25, "smoothing": "none"}, "0 s additional"),
        ("stress_threshold_030", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": 0.30, "smoothing": "none"}, "0 s additional"),
        ("stress_threshold_035", {"class_weights": [1.0, 1.0, 1.0], "stress_threshold": 0.35, "smoothing": "none"}, "0 s additional"),
    )
    rows = []
    for name, config, additional_delay in configurations:
        predictions = _apply_by_session(probabilities, dataset, config)
        fold_scores = []
        fold_stress = []
        for fold, (_, test_positions) in enumerate(splits, 1):
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[test_positions],
                predictions[test_positions],
                labels=CLASS_IDS,
                zero_division=0,
            )
            fold_scores.append(float(np.mean(f1)))
            fold_stress.append((float(precision[0]), float(recall[0]), float(f1[0])))
        pooled_precision, pooled_recall, pooled_f1, _ = precision_recall_fscore_support(
            y,
            predictions,
            labels=CLASS_IDS,
            zero_division=0,
        )
        rows.append(
            {
                "candidate_id": spec["candidate_id"],
                "postprocess": name,
                "macro_f1_mean": float(np.mean(fold_scores)),
                "macro_f1_std": float(np.std(fold_scores, ddof=1)),
                "pooled_oof_macro_f1": float(
                    f1_score(
                        y,
                        predictions,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "stress_precision_mean": float(np.mean([values[0] for values in fold_stress])),
                "stress_recall_mean": float(np.mean([values[1] for values in fold_stress])),
                "stress_f1_mean": float(np.mean([values[2] for values in fold_stress])),
                "pooled_stress_precision": float(pooled_precision[0]),
                "pooled_stress_recall": float(pooled_recall[0]),
                "pooled_stress_f1": float(pooled_f1[0]),
                "incremental_detection_delay": additional_delay,
                "selection_note": (
                    "Fixed, predeclared transform evaluated on outer-fold OOF probabilities; "
                    "not tuned on these OOF labels."
                ),
            }
        )
    return pd.DataFrame(rows)


def _final_config(configs: list[dict[str, object]]) -> dict[str, object]:
    serialized = [json.dumps(config, sort_keys=True) for config in configs]
    chosen = Counter(serialized).most_common(1)[0][0]
    return json.loads(chosen)


def _find_probabilities(outputs: list[np.ndarray]) -> np.ndarray:
    for output in outputs:
        values = np.asarray(output)
        if values.ndim == 2 and values.shape[1] == len(CLASS_LABELS):
            return values.astype(np.float64, copy=False)
    raise RuntimeError("ONNX conversion did not produce class probabilities")


def _export_onnx(
    model,
    spec: dict[str, str],
    columns: list[str],
    sample: np.ndarray,
    postprocess: dict[str, object],
) -> tuple[bytes, dict[str, object]]:
    family = spec["model_family"]
    if family in ("extra_trees", "random_forest"):
        classifier = model.named_steps["classifier"]
        proto = convert_sklearn(
            model,
            initial_types=[("features", SklearnFloatTensorType([None, len(columns)]))],
            options={id(classifier): {"zipmap": False}},
            target_opset=15,
        )
    else:
        proto = convert_xgboost(
            model,
            initial_types=[("features", FloatTensorType([None, len(columns)]))],
            target_opset=15,
        )
    metadata = {
        "feature_mode": spec["feature_mode"],
        "feature_columns": json.dumps(columns),
        "class_labels": json.dumps(CLASS_LABELS),
        "model_family": family,
        "postprocess": json.dumps(postprocess, sort_keys=True),
    }
    for key, value in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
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
    values = sample.astype(np.float32, copy=False)
    expected = _probabilities(model, values)
    outputs = session.run(None, {input_name: values})
    actual = _find_probabilities(outputs)
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, atol=2e-5, rtol=2e-4):
        raise AssertionError(
            f"ONNX probability parity failed for {spec['candidate_id']}: {max_error}"
        )
    for _ in range(5):
        session.run(None, {input_name: values})
    elapsed = []
    for _ in range(50):
        started = time.perf_counter()
        session.run(None, {input_name: values})
        elapsed.append(time.perf_counter() - started)
    return serialized, {
        "onnx_model_size_bytes": len(serialized),
        "onnx_probability_max_abs_error": max_error,
        "onnx_inference_mean_ms_50_runs": float(np.mean(elapsed) * 1000),
        "onnx_export_status": "passed",
    }


def _max_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 * 1024) if sys.platform == "darwin" else value / 1024)


def _package_smoke(
    zip_path: Path,
    frame: pd.DataFrame,
    expected: pd.DataFrame,
) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(archive.namelist())
        if names != ["round3_model.onnx", "round3_model.py"]:
            raise AssertionError(f"Unexpected final package files: {names}")
        with tempfile.TemporaryDirectory() as temporary:
            archive.extractall(temporary)
            source = Path(temporary) / "round3_model.py"
            spec = importlib.util.spec_from_file_location("round3_smoke_package", source)
            if spec is None or spec.loader is None:
                raise ImportError("Could not import extracted final model")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
                model = module.get_model()
                actual = model.run(frame)
            finally:
                sys.modules.pop(spec.name, None)
    if not actual.index.equals(frame.index):
        raise AssertionError("Final package output index differs from input")
    if actual.columns.tolist() != ["Activity"]:
        raise AssertionError("Final package output schema is invalid")
    if not actual.equals(expected):
        raise AssertionError("Extracted final package predictions differ from source model")


def run_experiments(
    archive_path: Path,
    phase_map_path: Path,
    report_dir: Path,
    final_model_path: Path,
    final_zip_path: Path,
    *,
    folds: int,
    seed: int,
) -> None:
    preserved = {path: _digest(path) for path in PRESERVED_PATHS}
    if final_model_path.resolve() in {path.resolve() for path in PRESERVED_PATHS}:
        raise ValueError("Final model path would overwrite a preserved submission artifact")
    if final_zip_path.resolve() in {path.resolve() for path in PRESERVED_PATHS}:
        raise ValueError("Final ZIP path would overwrite a preserved submission artifact")
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError(f"Expected Python 3.13, running {sys.version.split()[0]}")
    report_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        print("Building fast multi-scale features for all labelled sessions...")
        datasets, extraction_seconds, benchmark_frame = build_round3_datasets(
            archive_path,
            phase_map_path,
        )
        feature_rows = []
        for mode, dataset in datasets.items():
            feature_rows.extend(
                {"feature_mode": mode, "feature": column}
                for column in _feature_columns(dataset)
            )
        pd.DataFrame(feature_rows).to_csv(report_dir / "feature_manifest.csv", index=False)
        (report_dir / "feature_extraction.json").write_text(
            json.dumps(
                {
                    "all_session_feature_seconds": extraction_seconds,
                    "feature_counts": {
                        mode: len(_feature_columns(dataset))
                        for mode, dataset in datasets.items()
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        print("Running nested participant-grouped CV and fold-local tuning...")
        summary, fold_metrics, oof, fold_configs = evaluate_nested_cv(
            datasets,
            folds=folds,
            seed=seed,
        )
        summary.to_csv(report_dir / "nested_candidate_metrics.csv", index=False)
        fold_metrics.to_csv(report_dir / "fold_metrics.csv", index=False)

        print("Profiling ONNX export and end-to-end ADM runtime...")
        benchmark_features: dict[str, pd.DataFrame] = {}
        benchmark_feature_seconds: dict[str, float] = {}
        for mode in FEATURE_MODES:
            started = time.perf_counter()
            benchmark_features[mode] = build_fast_features(benchmark_frame, mode)
            benchmark_feature_seconds[mode] = time.perf_counter() - started
        profiles = []
        exported_models: dict[str, bytes] = {}
        for spec in _candidate_specs():
            candidate_id = spec["candidate_id"]
            dataset = datasets[spec["feature_mode"]]
            columns = _feature_columns(dataset)
            x = dataset[columns].to_numpy(dtype=np.float32)
            y = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
            model = _make_model(spec, y, seed)
            _fit(model, spec, x, y)
            config = _final_config(fold_configs[candidate_id])
            sample = benchmark_features[spec["feature_mode"]].to_numpy(dtype=np.float32)
            serialized, onnx_metrics = _export_onnx(
                model,
                spec,
                columns,
                sample,
                config,
            )
            exported_models[candidate_id] = serialized
            with tempfile.TemporaryDirectory() as temporary:
                model_path = Path(temporary) / "candidate.onnx"
                model_path.write_bytes(serialized)
                wrapper = Round3Model()
                wrapper.load_model(model_path)
                expected = wrapper.run(benchmark_frame)
                if not expected.index.equals(benchmark_frame.index):
                    raise AssertionError(f"ADM index mismatch for {candidate_id}")
                durations = []
                for _ in range(50):
                    started = time.perf_counter()
                    output = wrapper.run(benchmark_frame)
                    durations.append(time.perf_counter() - started)
                if not output.index.equals(benchmark_frame.index):
                    raise AssertionError(f"Repeated ADM index mismatch for {candidate_id}")
            row = summary.loc[summary["candidate_id"].eq(candidate_id)].iloc[0].to_dict()
            run_ms = float(np.mean(durations) * 1000)
            row.update(
                {
                    **onnx_metrics,
                    "benchmark_feature_extraction_ms": (
                        benchmark_feature_seconds[spec["feature_mode"]] * 1000
                    ),
                    "adm_run_mean_ms_50_runs": run_ms,
                    "adm_run_max_ms_50_runs": float(np.max(durations) * 1000),
                    "estimated_quality_score": float(row["macro_f1_mean"] * 80),
                    "estimated_speed_score": max(0.0, (1.0 - run_ms / 300.0) * 20.0),
                    "estimated_total_score": float(
                        row["macro_f1_mean"] * 80
                        + max(0.0, (1.0 - run_ms / 300.0) * 20.0)
                    ),
                    "process_peak_rss_mb": _max_rss_mb(),
                }
            )
            profiles.append(row)
            print(
                f"{candidate_id}: Macro-F1 {row['macro_f1_mean']:.4f}, "
                f"run {run_ms:.2f} ms, features {row['benchmark_feature_extraction_ms']:.2f} ms"
            )
            del model

        comparison = pd.DataFrame(profiles)
        feasible = comparison[
            comparison["adm_run_mean_ms_50_runs"].lt(300)
            & comparison["onnx_model_size_bytes"].lt(50 * 1024 * 1024)
        ].copy()
        if feasible.empty:
            raise RuntimeError("No candidate meets inference-time and ONNX-size limits")
        frontier = []
        for _, candidate in feasible.iterrows():
            dominated = (
                feasible["macro_f1_mean"].ge(candidate["macro_f1_mean"])
                & feasible["adm_run_mean_ms_50_runs"].le(
                    candidate["adm_run_mean_ms_50_runs"]
                )
                & (
                    feasible["macro_f1_mean"].gt(candidate["macro_f1_mean"])
                    | feasible["adm_run_mean_ms_50_runs"].lt(
                        candidate["adm_run_mean_ms_50_runs"]
                    )
                )
            ).any()
            frontier.append(not dominated)
        feasible["pareto_frontier"] = frontier
        comparison = comparison.merge(
            feasible[["candidate_id", "pareto_frontier"]],
            on="candidate_id",
            how="left",
        )
        comparison["pareto_frontier"] = comparison["pareto_frontier"].fillna(False)
        comparison.sort_values(
            ["pareto_frontier", "macro_f1_mean", "stress_f1_mean"],
            ascending=[False, False, False],
        ).to_csv(report_dir / "candidate_comparison.csv", index=False)

        selected = feasible.sort_values(
            ["macro_f1_mean", "macro_f1_std", "stress_f1_mean", "adm_run_mean_ms_50_runs"],
            ascending=[False, True, False, True],
        ).iloc[0]
        selected_id = str(selected["candidate_id"])
        selected_spec = next(
            spec for spec in _candidate_specs() if spec["candidate_id"] == selected_id
        )
        final_config = _final_config(fold_configs[selected_id])
        selected_dataset = datasets[selected_spec["feature_mode"]]
        evaluate_fixed_postprocessing(
            selected_dataset,
            selected_spec,
            folds,
            seed,
        ).to_csv(report_dir / "postprocessing_ablation.csv", index=False)
        y_all = selected_dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        columns = _feature_columns(selected_dataset)
        final_model_path.parent.mkdir(parents=True, exist_ok=True)
        final_model_path.write_bytes(exported_models[selected_id])

        final_wrapper = Round3Model()
        final_wrapper.load_model(final_model_path)
        expected_output = final_wrapper.run(benchmark_frame)
        durations = []
        for _ in range(50):
            started = time.perf_counter()
            expected_output = final_wrapper.run(benchmark_frame)
            durations.append(time.perf_counter() - started)
        run_mean_ms = float(np.mean(durations) * 1000)
        final_zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(
            final_zip_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            archive.write(ROOT / "round3_model.py", "round3_model.py")
            archive.write(final_model_path, "round3_model.onnx")
        if final_zip_path.stat().st_size >= 50 * 1024 * 1024:
            raise ValueError("Final submission ZIP exceeds the 50 MB limit")
        _package_smoke(final_zip_path, benchmark_frame, expected_output)

        selected_oof = oof[selected_id]
        oof_rows = selected_dataset[
            ["session_id", "participant_id", "window_start", "target"]
        ].copy()
        oof_rows["prediction"] = [CLASS_LABELS[value] for value in selected_oof]
        oof_rows.to_csv(report_dir / "selected_oof_predictions.csv", index=False)
        fold_rows = fold_metrics.loc[fold_metrics["candidate_id"].eq(selected_id)]
        raw_confusions = []
        for fold, (train_pos, test_pos) in enumerate(
            grouped_cv_splits(selected_dataset, n_splits=folds, random_state=seed),
            1,
        ):
            del train_pos
            truth = y_all[test_pos]
            predictions = selected_oof[test_pos]
            matrix = confusion_matrix(truth, predictions, labels=CLASS_IDS)
            raw_confusions.extend(
                {
                    "fold": fold,
                    "actual_activity": CLASS_LABELS[actual],
                    **{
                        f"predicted_{label}": int(matrix[actual, predicted])
                        for predicted, label in enumerate(CLASS_LABELS)
                    },
                }
                for actual in range(len(CLASS_LABELS))
            )
        pd.DataFrame(raw_confusions).to_csv(
            report_dir / "selected_confusion_matrices.csv",
            index=False,
        )

        selected_row = comparison.loc[comparison["candidate_id"].eq(selected_id)].iloc[0]
        performance = {
            "python_version": sys.version.split()[0],
            "package_smoke_test": "passed",
            "onnx_probability_parity_max_abs_error": float(
                selected_row["onnx_probability_max_abs_error"]
            ),
            "benchmark_rows": int(len(benchmark_frame)),
            "benchmark_scoring_windows": int(
                len(benchmark_features[selected_spec["feature_mode"]])
            ),
            "feature_extraction_ms_by_mode": {
                mode: value * 1000 for mode, value in benchmark_feature_seconds.items()
            },
            "selected_feature_extraction_ms": float(
                selected_row["benchmark_feature_extraction_ms"]
            ),
            "selected_onnx_inference_mean_ms_50_runs": float(
                selected_row["onnx_inference_mean_ms_50_runs"]
            ),
            "selected_adm_run_mean_ms_50_runs": run_mean_ms,
            "selected_adm_run_max_ms_50_runs": float(np.max(durations) * 1000),
            "selected_onnx_size_bytes": int(final_model_path.stat().st_size),
            "selected_zip_size_bytes": int(final_zip_path.stat().st_size),
            "process_peak_rss_mb": _max_rss_mb(),
            "estimated_total_score": float(
                selected_row["macro_f1_mean"] * 80
                + max(0.0, (1.0 - run_mean_ms / 300.0) * 20.0)
            ),
            "onnx_opset": 15,
            "cpu_threads": 1,
            "memory_limit_mb": 4096,
            "zip_limit_mb": 50,
            "onnxruntime_version": ort.__version__,
            "onnxmltools_version": onnxmltools.__version__,
        }
        (report_dir / "performance.json").write_text(
            json.dumps(performance, indent=2) + "\n",
            encoding="utf-8",
        )
        selection = {
            "candidate_id": selected_id,
            "selection_rule": (
                "Choose the best nested-CV Macro-F1 among candidates meeting the 300 ms "
                "inference and 50 MB ONNX limits; use fold-local postprocessing settings."
            ),
            "feature_mode": selected_spec["feature_mode"],
            "model_family": selected_spec["model_family"],
            "class_weight": selected_spec["class_weight"],
            "hyperparameters": selected_spec["hyperparameters"],
            "postprocess": final_config,
            "postprocess_by_outer_fold": fold_configs[selected_id],
            "detection_latency": {
                "window_alignment": (
                    "Rolling features use samples through the end of each scored 10-second "
                    "window; the label is available at window close (up to 10 seconds)."
                ),
                "postprocess_additional": {
                    "stable": (
                        "State-dependent; the previous label is retained until the new "
                        "class exceeds it by the configured margin, so there is no fixed "
                        "maximum additional delay."
                    ),
                    "ewma": (
                        "For alpha 0.75, about 3.3 seconds of effective probability lag "
                        "at 10-second decision intervals; no hard cutoff."
                    ),
                    "majority": (
                        "A 3-window causal vote adds at most one 10-second interval for a "
                        "sustained transition (plus the current window close)."
                    ),
                },
            },
            "macro_f1_mean": float(selected_row["macro_f1_mean"]),
            "macro_f1_std": float(selected_row["macro_f1_std"]),
            "pooled_oof_macro_f1": float(selected_row["pooled_oof_macro_f1"]),
            "stress_precision_mean": float(selected_row["stress_precision_mean"]),
            "stress_recall_mean": float(selected_row["stress_recall_mean"]),
            "stress_f1_mean": float(selected_row["stress_f1_mean"]),
            "activity_f1_mean": float(selected_row["activity_f1_mean"]),
            "rest_f1_mean": float(selected_row["rest_f1_mean"]),
            "fold_count": folds,
            "participants": int(selected_dataset["participant_id"].nunique()),
            "sessions": int(selected_dataset["session_id"].nunique()),
            "final_model": str(final_model_path),
            "final_submission": str(final_zip_path),
            "final_zip_size_bytes": int(final_zip_path.stat().st_size),
        }
        (report_dir / "model_selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        changed = [str(path) for path, digest in preserved.items() if _digest(path) != digest]
        if changed:
            raise RuntimeError(f"Previously submitted artifacts changed: {changed}")
        if _max_rss_mb() >= 4096:
            raise RuntimeError(f"Peak memory exceeded 4 GB: {_max_rss_mb():.1f} MB")
        print(
            f"Selected {selected_id}: Macro-F1 {selected_row['macro_f1_mean']:.4f} "
            f"+/- {selected_row['macro_f1_std']:.4f}, Stress F1 "
            f"{selected_row['stress_f1_mean']:.4f}, run {run_mean_ms:.2f} ms."
        )
        print(f"Final submission: {final_zip_path}")
        print(f"Round-3 reports: {report_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--final-model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--final-zip", type=Path, default=FINAL_ZIP)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiments(
        args.archive,
        args.phase_map,
        args.report_dir,
        args.final_model,
        args.final_zip,
        folds=args.folds,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
