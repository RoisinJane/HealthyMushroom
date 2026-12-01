"""OOF soft-voting experiments using preserved Round 2/3 candidates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import resource
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import compose, helper, numpy_helper
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from round2_model import build_feature_bundle as build_round2_bundle
from round3_model import _postprocess_probabilities, build_fast_features
from round4_model import Round4Model
from validation import (
    DEFAULT_ARCHIVE,
    DEFAULT_PHASE_MAP,
    grouped_cv_splits,
    list_parquet_paths,
    load_phase_mapping,
    prepare_window_targets,
)

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "optimization_round4"
FINAL_MODEL = ROOT / "round4_model.onnx"
FINAL_ZIP = ROOT / "round4_submission.zip"
CLASS_LABELS = ("Stress", "Activity", "Rest")
CLASS_IDS = np.arange(3, dtype=np.int64)
LABEL_TO_ID = {label: index for index, label in enumerate(CLASS_LABELS)}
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
WEIGHTS = (0.25, 0.50, 0.75)
PRESERVED_PATHS = tuple(
    ROOT / name
    for name in (
        "baseline_submission.zip",
        "round1_submission.zip",
        "round2_submission.zip",
        "baseline_model.onnx",
        "round1_model.onnx",
        "round2_model.onnx",
        "round3_model.onnx",
        "round3_model.py",
        "final_model.onnx",
    )
)
MODEL_SPECS = {
    "r2_et_rolling60": {
        "feature_mode": "rolling_60",
        "feature_family": "round2",
        "model_family": "extra_trees",
        "class_weight": "balanced",
        "hyperparameters": "round2_fixed",
    },
    "r2_et_physio": {
        "feature_mode": "rolling_multiscale_relative_physio",
        "feature_family": "round2",
        "model_family": "extra_trees",
        "class_weight": "balanced",
        "hyperparameters": "round2_fixed",
    },
    "r2_rf_relative": {
        "feature_mode": "rolling_multiscale_relative",
        "feature_family": "round2",
        "model_family": "random_forest",
        "class_weight": "stress_x2",
        "hyperparameters": "round2_fixed",
    },
    "r3_xgb": {
        "feature_mode": "fast_multiscale_relative",
        "feature_family": "round3",
        "model_family": "xgboost",
        "class_weight": "balanced",
        "hyperparameters": "capacity",
    },
}
PAIRS = {
    "ensemble_r2_roll60_xgb": ("r2_et_rolling60", "r3_xgb"),
    "ensemble_r2_physio_xgb": ("r2_et_physio", "r3_xgb"),
}


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _model_metadata(path: Path) -> dict[str, str]:
    model = onnx.load(path)
    return {entry.key: entry.value for entry in model.metadata_props}


def _read_model_metadata(path: Path) -> dict[str, object]:
    metadata = _model_metadata(path)
    return {
        **metadata,
        "feature_columns": json.loads(metadata["feature_columns"]),
        "class_labels": json.loads(metadata["class_labels"]),
    }


def build_datasets(
    archive_path: Path,
    phase_map_path: Path,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    mapping = load_phase_mapping(phase_map_path)
    records: dict[str, list[pd.DataFrame]] = {name: [] for name in MODEL_SPECS}
    benchmark_frame = None
    benchmark_size = -1
    round2_metadata = _read_model_metadata(ROOT / "round2_model.onnx")
    round3_metadata = _read_model_metadata(ROOT / "round3_model.onnx")
    round2_modes = tuple(
        dict.fromkeys(
            spec["feature_mode"]
            for spec in MODEL_SPECS.values()
            if spec["feature_family"] == "round2"
        )
    )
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
            if len(frame) > benchmark_size:
                benchmark_frame, benchmark_size = frame, len(frame)
            round2_features, _ = build_round2_bundle(frame, round2_modes)
            features_by_name = {
                name: round2_features[spec["feature_mode"]]
                for name, spec in MODEL_SPECS.items()
                if spec["feature_family"] == "round2"
            }
            features_by_name["r3_xgb"] = build_fast_features(
                frame,
                "fast_multiscale_relative",
            )
            for name, features in features_by_name.items():
                feature_columns = (
                    round3_metadata["feature_columns"]
                    if name == "r3_xgb"
                    else (
                        round2_metadata["feature_columns"]
                        if name == "r2_et_rolling60"
                        else features.columns.tolist()
                    )
                )
                if features.columns.tolist() != feature_columns:
                    raise RuntimeError(f"Feature order mismatch for {name} in {path}")
                positions = features.index.get_indexer(
                    pd.DatetimeIndex(targets["window_start"])
                )
                if np.any(positions < 0):
                    raise RuntimeError(f"Feature/label alignment failed in {path}: {name}")
                records[name].append(
                    pd.concat(
                        [
                            targets.reset_index(drop=True),
                            features.iloc[positions].reset_index(drop=True),
                        ],
                        axis=1,
                    )
                )
    if benchmark_frame is None:
        raise ValueError("No labelled sessions in the archive")
    datasets = {
        name: pd.concat(parts, ignore_index=True)
        for name, parts in records.items()
    }
    reference = datasets["r2_et_rolling60"][
        ["session_id", "participant_id", "window_start", "target"]
    ].reset_index(drop=True)
    for name, dataset in datasets.items():
        aligned = dataset[
            ["session_id", "participant_id", "window_start", "target"]
        ].reset_index(drop=True)
        if not aligned.equals(reference):
            raise RuntimeError(f"OOF windows are misaligned for {name}")
    return datasets, reference, benchmark_frame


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


def _make_model(name: str, targets: np.ndarray, seed: int):
    spec = MODEL_SPECS[name]
    family = spec["model_family"]
    if family in ("extra_trees", "random_forest"):
        counts = np.bincount(targets, minlength=3)
        if np.any(counts == 0):
            raise ValueError("Training fold is missing a target class")
        weights = len(targets) / (3 * counts)
        if spec["class_weight"] == "stress_x2":
            weights[0] *= 2.0
        class_weight = {class_id: float(value) for class_id, value in enumerate(weights)}
        ensemble = ExtraTreesClassifier if family == "extra_trees" else RandomForestClassifier
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                (
                    "classifier",
                    ensemble(
                        n_estimators=100,
                        max_features="sqrt",
                        min_samples_leaf=5,
                        class_weight=class_weight,
                        n_jobs=1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    return XGBClassifier(
        n_estimators=140,
        max_depth=4,
        learning_rate=0.04,
        min_child_weight=3.0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=3.0,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=1,
        random_state=seed,
        verbosity=0,
    )


def _fit(model, name: str, x: np.ndarray, y: np.ndarray) -> None:
    if MODEL_SPECS[name]["model_family"] != "xgboost":
        model.fit(x, y)
        return
    counts = np.bincount(y, minlength=3)
    weights = len(y) / (3 * counts)
    model.fit(x, y, sample_weight=weights[y])


def _predict_proba(model, values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
    if probabilities.shape != (len(values), 3):
        raise RuntimeError(f"Invalid class probability shape {probabilities.shape}")
    return probabilities


def _session_groups(metadata: pd.DataFrame) -> list[np.ndarray]:
    times = metadata["window_start"].to_numpy()
    groups = []
    for positions in metadata.groupby("session_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) > 1:
            positions = positions[np.argsort(times[positions], kind="stable")]
        groups.append(positions)
    return groups


def _apply_blend(
    first: np.ndarray,
    second: np.ndarray,
    groups: list[np.ndarray],
    first_weight: float,
    smoothing: str,
) -> np.ndarray:
    blended = first_weight * first + (1.0 - first_weight) * second
    predictions = np.full(len(blended), -1, dtype=np.int64)
    for positions in groups:
        local = blended[positions]
        if smoothing == "stable":
            predictions[positions] = _postprocess_probabilities(
                local,
                {
                    "class_weights": [1.0, 1.0, 1.0],
                    "stress_threshold": None,
                    "smoothing": "stable",
                    "margin": 0.08,
                },
            )
        else:
            predictions[positions] = np.argmax(local, axis=1)
    if np.any(predictions < 0):
        raise RuntimeError("Blend inference did not cover all windows")
    return predictions


def _tune_pair(
    first: np.ndarray,
    second: np.ndarray,
    metadata: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[float, str, float]:
    groups = _session_groups(metadata)
    best = None
    for weight in (0.50, 0.25, 0.75):
        for smoothing in ("none", "stable"):
            pred = _apply_blend(first, second, groups, weight, smoothing)
            score = float(
                f1_score(labels, pred, labels=CLASS_IDS, average="macro", zero_division=0)
            )
            choice = (score, smoothing == "none", weight == 0.50)
            if best is None or choice > best[0]:
                best = (choice, weight, smoothing, score)
    assert best is not None
    return best[1], best[2], best[3]


def _candidate_names() -> list[str]:
    names = list(MODEL_SPECS)
    names.append("r3_xgb_stable")
    for pair in PAIRS:
        for weight in WEIGHTS:
            for smoothing in ("none", "stable"):
                names.append(f"{pair}|r2={weight:.2f}|{smoothing}")
        names.append(f"{pair}|nested")
    return names


def _metrics_for_candidate(
    name: str,
    predictions: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    oof_metadata: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    fold_macro = []
    per_class = {label: [] for label in CLASS_LABELS}
    fold_rows = []
    for fold_number, (_, test_positions) in enumerate(splits, 1):
        truth = labels[test_positions]
        pred = predictions[test_positions]
        precision, recall, f1, support = precision_recall_fscore_support(
            truth,
            pred,
            labels=CLASS_IDS,
            zero_division=0,
        )
        macro = float(np.mean(f1))
        fold_macro.append(macro)
        for class_id, label in enumerate(CLASS_LABELS):
            per_class[label].append(
                (float(precision[class_id]), float(recall[class_id]), float(f1[class_id]))
            )
            fold_rows.append(
                {
                    "candidate_id": name,
                    "fold": fold_number,
                    "activity": label,
                    "precision": float(precision[class_id]),
                    "recall": float(recall[class_id]),
                    "f1": float(f1[class_id]),
                    "support": int(support[class_id]),
                    "macro_f1": macro,
                }
            )
    pooled_precision, pooled_recall, pooled_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=CLASS_IDS,
        zero_division=0,
    )
    row: dict[str, object] = {
        "candidate_id": name,
        "macro_f1_mean": float(np.mean(fold_macro)),
        "macro_f1_std": float(np.std(fold_macro, ddof=1)),
        "pooled_oof_macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),
        "window_count": int(len(labels)),
        "participant_count": int(oof_metadata["participant_id"].nunique()),
        "session_count": int(oof_metadata["session_id"].nunique()),
    }
    for class_id, label in enumerate(CLASS_LABELS):
        values = np.asarray(per_class[label])
        prefix = label.casefold()
        row[f"{prefix}_precision_mean"] = float(values[:, 0].mean())
        row[f"{prefix}_recall_mean"] = float(values[:, 1].mean())
        row[f"{prefix}_f1_mean"] = float(values[:, 2].mean())
        row[f"pooled_{prefix}_precision"] = float(pooled_precision[class_id])
        row[f"pooled_{prefix}_recall"] = float(pooled_recall[class_id])
        row[f"pooled_{prefix}_f1"] = float(pooled_f1[class_id])
    return row, fold_rows


def run_oof_experiments(
    datasets: dict[str, pd.DataFrame],
    metadata: pd.DataFrame,
    *,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, list[dict[str, object]]]]:
    labels = metadata["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    x_by_model = {
        name: datasets[name][_feature_columns(datasets[name])].to_numpy(dtype=np.float32)
        for name in MODEL_SPECS
    }
    candidate_predictions = {
        name: np.full(len(labels), -1, dtype=np.int64)
        for name in _candidate_names()
    }
    probabilities_oof = {
        name: np.full((len(labels), 3), np.nan, dtype=np.float64)
        for name in MODEL_SPECS
    }
    nested_weights: dict[str, list[dict[str, object]]] = {
        pair: [] for pair in PAIRS
    }
    splits = list(grouped_cv_splits(metadata, n_splits=folds, random_state=seed))

    for fold_number, (train_positions, test_positions) in enumerate(splits, 1):
        training_metadata = metadata.iloc[train_positions].reset_index(drop=True)
        train_labels = labels[train_positions]
        inner_probabilities = {
            name: np.full((len(training_metadata), 3), np.nan, dtype=np.float64)
            for name in MODEL_SPECS
        }
        inner_splits = list(
            grouped_cv_splits(
                training_metadata,
                n_splits=min(3, training_metadata["participant_id"].nunique()),
                random_state=seed + fold_number,
            )
        )
        for inner_train, inner_valid in inner_splits:
            for name in MODEL_SPECS:
                model = _make_model(name, train_labels[inner_train], seed)
                _fit(
                    model,
                    name,
                    x_by_model[name][train_positions][inner_train],
                    train_labels[inner_train],
                )
                inner_probabilities[name][inner_valid] = _predict_proba(
                    model,
                    x_by_model[name][train_positions][inner_valid],
                )
                del model
        for name, probabilities in inner_probabilities.items():
            if np.isnan(probabilities).any():
                raise RuntimeError(f"Incomplete inner OOF probability matrix for {name}")

        chosen = {}
        for pair, (first_name, second_name) in PAIRS.items():
            weight, smoothing, inner_score = _tune_pair(
                inner_probabilities[first_name],
                inner_probabilities[second_name],
                training_metadata,
                train_labels,
            )
            chosen[pair] = (weight, smoothing)
            nested_weights[pair].append(
                {
                    "fold": fold_number,
                    "round2_weight": weight,
                    "round3_weight": 1.0 - weight,
                    "smoothing": smoothing,
                    "inner_macro_f1": inner_score,
                }
            )

        outer_probabilities = {}
        for name in MODEL_SPECS:
            model = _make_model(name, labels[train_positions], seed)
            _fit(model, name, x_by_model[name][train_positions], labels[train_positions])
            probabilities = _predict_proba(model, x_by_model[name][test_positions])
            outer_probabilities[name] = probabilities
            probabilities_oof[name][test_positions] = probabilities
            candidate_predictions[name][test_positions] = np.argmax(probabilities, axis=1)
            del model

        candidate_predictions["r3_xgb_stable"][test_positions] = _apply_blend(
            outer_probabilities["r3_xgb"],
            outer_probabilities["r3_xgb"],
            _session_groups(metadata.iloc[test_positions].reset_index(drop=True)),
            1.0,
            "stable",
        )
        test_metadata = metadata.iloc[test_positions].reset_index(drop=True)
        groups = _session_groups(test_metadata)
        for pair, (first_name, second_name) in PAIRS.items():
            first_probs = outer_probabilities[first_name]
            second_probs = outer_probabilities[second_name]
            for weight in WEIGHTS:
                for smoothing in ("none", "stable"):
                    key = f"{pair}|r2={weight:.2f}|{smoothing}"
                    candidate_predictions[key][test_positions] = _apply_blend(
                        first_probs,
                        second_probs,
                        groups,
                        weight,
                        smoothing,
                    )
            weight, smoothing = chosen[pair]
            key = f"{pair}|nested"
            candidate_predictions[key][test_positions] = _apply_blend(
                first_probs,
                second_probs,
                groups,
                weight,
                smoothing,
            )
        print(f"Completed outer fold {fold_number}/{folds}", flush=True)

    summary_rows = []
    fold_rows = []
    for name, predictions in candidate_predictions.items():
        if np.any(predictions < 0):
            raise RuntimeError(f"Incomplete OOF predictions for {name}")
        summary, per_fold = _metrics_for_candidate(
            name,
            predictions,
            labels,
            splits,
            metadata,
        )
        summary_rows.append(summary)
        fold_rows.extend(per_fold)

    error_rows = []
    for pair, (first_name, second_name) in PAIRS.items():
        first_pred = np.argmax(probabilities_oof[first_name], axis=1)
        second_pred = np.argmax(probabilities_oof[second_name], axis=1)
        first_error, second_error = first_pred != labels, second_pred != labels
        error_rows.append(
            {
                "pair": pair,
                "window_count": len(labels),
                "round2_error_rate": float(first_error.mean()),
                "round3_error_rate": float(second_error.mean()),
                "both_wrong_rate": float((first_error & second_error).mean()),
                "round2_only_wrong_rate": float((first_error & ~second_error).mean()),
                "round3_only_wrong_rate": float((~first_error & second_error).mean()),
                "prediction_disagreement_rate": float((first_pred != second_pred).mean()),
                "oracle_union_error_rate": float((first_error & second_error).mean()),
            }
        )
    pd.DataFrame(error_rows).to_csv(
        REPORT_DIR / "error_complementarity.csv",
        index=False,
    )
    pd.DataFrame(nested_weights["ensemble_r2_roll60_xgb"]).to_csv(
        REPORT_DIR / "nested_weights_r2_roll60_xgb.csv",
        index=False,
    )
    pd.DataFrame(nested_weights["ensemble_r2_physio_xgb"]).to_csv(
        REPORT_DIR / "nested_weights_r2_physio_xgb.csv",
        index=False,
    )
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(fold_rows),
        candidate_predictions,
        nested_weights,
    )


def _add_metadata(model: onnx.ModelProto, metadata: dict[str, object]) -> onnx.ModelProto:
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return model


def _single_model_onnx(
    name: str,
    model: onnx.ModelProto,
    feature_columns: list[str],
    mode: str,
    smoothing: str = "none",
) -> onnx.ModelProto:
    inputs = [
        {
            "input_name": model.graph.input[0].name,
            "mode": mode,
            "columns": feature_columns,
        }
    ]
    return _add_metadata(
        model,
        {
            "architecture": "single",
            "model_key": name,
            "class_labels": CLASS_LABELS,
            "postprocess": (
                {"smoothing": "stable", "margin": 0.08}
                if smoothing == "stable"
                else {"smoothing": "none"}
            ),
            "inputs_config": inputs,
        },
    )


def _convert_ensemble(model, name: str, columns: list[str]) -> onnx.ModelProto:
    classifier = model.named_steps["classifier"]
    proto = convert_sklearn(
        model,
        initial_types=[("features", FloatTensorType([None, len(columns)]))],
        options={id(classifier): {"zipmap": False}},
        target_opset=15,
    )
    return proto


def _export_sklearn_onnx(
    model,
    model_family: str,
    columns: list[str],
) -> onnx.ModelProto:
    classifier = model.named_steps["classifier"]
    proto = convert_sklearn(
        model,
        initial_types=[("features", FloatTensorType([None, len(columns)]))],
        options={id(classifier): {"zipmap": False}},
        target_opset=15,
    )
    return proto


def _merge_soft_voting(
    first_model: onnx.ModelProto,
    second_model: onnx.ModelProto,
    first_weight: float,
    model_key: str,
    first_mode: str,
    second_mode: str,
    first_columns: list[str],
    second_columns: list[str],
    smoothing: str,
) -> onnx.ModelProto:
    first = copy.deepcopy(first_model)
    second = copy.deepcopy(second_model)
    del first.metadata_props[:]
    del second.metadata_props[:]
    first = compose.add_prefix(first, "r2__")
    second = compose.add_prefix(second, "r3__")
    merged = compose.merge_models(first, second, io_map=[], name="round4_soft_vote")
    merged.graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.asarray([first_weight], dtype=np.float32),
                name="round4_r2_weight",
            ),
            numpy_helper.from_array(
                np.asarray([1.0 - first_weight], dtype=np.float32),
                name="round4_r3_weight",
            ),
        ]
    )
    merged.graph.node.extend(
        [
            helper.make_node(
                "Mul",
                ["r2__probabilities", "round4_r2_weight"],
                ["round4_r2_scaled"],
            ),
            helper.make_node(
                "Mul",
                ["r3__probabilities", "round4_r3_weight"],
                ["round4_r3_scaled"],
            ),
            helper.make_node(
                "Add",
                ["round4_r2_scaled", "round4_r3_scaled"],
                ["round4_fused_probabilities"],
            ),
        ]
    )
    del merged.graph.output[:]
    merged.graph.output.append(
        helper.make_tensor_value_info(
            "round4_fused_probabilities",
            onnx.TensorProto.FLOAT,
            ["N", 3],
        )
    )
    _add_metadata(
        merged,
        {
            "architecture": "ensemble",
            "model_key": model_key,
            "class_labels": CLASS_LABELS,
            "postprocess": (
                {"smoothing": "stable", "margin": 0.08}
                if smoothing == "stable"
                else {"smoothing": "none"}
            ),
            "inputs_config": [
                {
                    "input_name": "r2__features",
                    "mode": first_mode,
                    "columns": first_columns,
                },
                {
                    "input_name": "r3__features",
                    "mode": second_mode,
                    "columns": second_columns,
                },
            ],
            "round2_weight": first_weight,
            "round3_weight": 1.0 - first_weight,
        },
    )
    onnx.checker.check_model(merged)
    return merged


def _probability_output(session, feeds) -> np.ndarray:
    values = session.run(None, feeds)
    for output in values:
        array = np.asarray(output)
        if array.ndim == 2 and array.shape[1] == len(CLASS_LABELS):
            return array.astype(np.float64, copy=False)
    raise RuntimeError("ONNX candidate did not return class probabilities")


def _profile_graph(
    proto: onnx.ModelProto,
    benchmark_frame: pd.DataFrame,
    candidate_id: str,
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "candidate.onnx"
        path.write_bytes(proto.SerializeToString())
        wrapper = Round4Model()
        wrapper.load_model(path)
        from round4_model import build_round2_features, build_round3_features

        def build_features():
            return [
                (
                    build_round2_features(
                        benchmark_frame,
                        spec["mode"].split(":", 1)[1],
                    )
                    if spec["mode"].startswith("round2:")
                    else build_round3_features(benchmark_frame)
                )
                for spec in wrapper.inputs_config
            ]

        feature_times = []
        features_list = []
        for _ in range(5):
            feature_start = time.perf_counter()
            features_list = build_features()
            feature_times.append(time.perf_counter() - feature_start)
        feeds = {
            spec["input_name"]: features.to_numpy(dtype=np.float32)
            for spec, features in zip(wrapper.inputs_config, features_list)
        }
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        for _ in range(5):
            session.run(None, feeds)
        inference_times = []
        for _ in range(50):
            started = time.perf_counter()
            session.run(None, feeds)
            inference_times.append(time.perf_counter() - started)
        expected = wrapper.run(benchmark_frame)
        elapsed = []
        for _ in range(50):
            started = time.perf_counter()
            output = wrapper.run(benchmark_frame)
            elapsed.append(time.perf_counter() - started)
        if not output.index.equals(benchmark_frame.index):
            raise AssertionError(f"ADM output index mismatch for {candidate_id}")
        if not set(output["Activity"].unique()).issubset(CLASS_LABELS):
            raise AssertionError(f"Invalid class from {candidate_id}")
        return {
            "onnx_model_size_bytes": path.stat().st_size,
            "onnx_inference_mean_ms_50_runs": float(np.mean(inference_times) * 1000),
            "feature_extraction_mean_ms_5_runs": float(np.mean(feature_times) * 1000),
            "adm_run_mean_ms_50_runs": float(np.mean(elapsed) * 1000),
            "adm_run_max_ms_50_runs": float(np.max(elapsed) * 1000),
            "benchmark_feature_rows": int(len(features_list[0])),
            "output_rows": int(len(expected)),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }


def _fresh_single_graph(name: str, feature_columns: list[str]) -> onnx.ModelProto:
    if name == "r2_et_rolling60":
        graph = onnx.load(ROOT / "round2_model.onnx")
        return _single_model_onnx(
            name,
            graph,
            feature_columns,
            "round2:rolling_60",
        )
    if name == "r3_xgb":
        graph = onnx.load(ROOT / "round3_model.onnx")
        return _single_model_onnx(
            name,
            graph,
            feature_columns,
            "round3:fast_multiscale_relative",
            smoothing="stable",
        )
    raise ValueError(f"No preserved ONNX graph for {name}")


def _fit_full_models(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[str, object], dict[str, list[str]]]:
    models = {}
    columns = {}
    for name in ("r2_et_physio", "r2_rf_relative"):
        dataset = datasets[name]
        columns[name] = _feature_columns(dataset)
        x = dataset[columns[name]].to_numpy(dtype=np.float32)
        y = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        model = _make_model(name, y, seed=42)
        _fit(model, name, x, y)
        models[name] = model
    return models, columns


def _candidate_graphs(
    models: dict[str, object],
    columns_by_model: dict[str, list[str]],
    metadata: pd.DataFrame,
    nested_weights: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, onnx.ModelProto], dict[str, object]]:
    round2_metadata = _read_model_metadata(ROOT / "round2_model.onnx")
    round3_metadata = _read_model_metadata(ROOT / "round3_model.onnx")
    r2_columns = round2_metadata["feature_columns"]
    r3_columns = round3_metadata["feature_columns"]
    graphs: dict[str, onnx.ModelProto] = {
        "r2_et_rolling60": _fresh_single_graph("r2_et_rolling60", r2_columns),
        "r3_xgb": _fresh_single_graph("r3_xgb", r3_columns),
    }
    for name in ("r2_et_physio", "r2_rf_relative"):
        family = MODEL_SPECS[name]["model_family"]
        proto = _export_sklearn_onnx(models[name], family, columns_by_model[name])
        onnx.checker.check_model(proto)
        graphs[name] = _single_model_onnx(
            name,
            proto,
            columns_by_model[name],
            f"round2:{MODEL_SPECS[name]['feature_mode']}",
        )

    modal_settings = {}
    for pair, (first_name, _) in PAIRS.items():
        fold_settings = nested_weights[pair]
        weights = [float(item["round2_weight"]) for item in fold_settings]
        smoothing = [str(item["smoothing"]) for item in fold_settings]
        modal_weight = max(WEIGHTS, key=lambda value: (weights.count(value), value == 0.5))
        modal_smoothing = max(("none", "stable"), key=lambda value: smoothing.count(value))
        modal_settings[pair] = {
            "round2_weight": modal_weight,
            "round3_weight": 1.0 - modal_weight,
            "smoothing": modal_smoothing,
            "fold_weights": weights,
            "fold_smoothing": smoothing,
        }
        second_name = PAIRS[pair][1]
        graph = _merge_soft_voting(
            graphs[first_name],
            graphs[second_name],
            modal_weight,
            f"{pair}_nested_modal",
            (
                f"round2:{MODEL_SPECS[first_name]['feature_mode']}"
                if first_name in MODEL_SPECS
                else "round2:rolling_60"
            ),
            "round3:fast_multiscale_relative",
            (
                r2_columns
                if first_name == "r2_et_rolling60"
                else columns_by_model[first_name]
            ),
            r3_columns,
            modal_smoothing,
        )
        graphs[f"{pair}_nested_modal"] = graph

    selected_pair = "ensemble_r2_physio_xgb"
    setting = modal_settings[selected_pair]
    chosen_graph = graphs[f"{selected_pair}_nested_modal"]
    no_smoothing = copy.deepcopy(chosen_graph)
    graph_metadata = {item.key: item.value for item in no_smoothing.metadata_props}
    graph_metadata["model_key"] = f"{selected_pair}_nested_modal_no_smoothing"
    graph_metadata["postprocess"] = json.dumps({"smoothing": "none"}, sort_keys=True)
    _add_metadata(no_smoothing, graph_metadata)
    graphs[f"{selected_pair}_nested_modal_no_smoothing"] = no_smoothing

    roll_pair = "ensemble_r2_roll60_xgb"
    roll_weight = modal_settings[roll_pair]["round2_weight"]
    roll_graph = _merge_soft_voting(
        graphs["r2_et_rolling60"],
        graphs["r3_xgb"],
        roll_weight,
        f"{roll_pair}_nested_modal",
        "round2:rolling_60",
        "round3:fast_multiscale_relative",
        r2_columns,
        r3_columns,
        modal_settings[roll_pair]["smoothing"],
    )
    graphs[f"{roll_pair}_nested_modal"] = roll_graph
    return graphs, {
        "selected_pair": selected_pair,
        "selected_graph": chosen_graph,
        "modal_settings": modal_settings,
    }


def _verify_ensemble_graph(
    graph: onnx.ModelProto,
    first_graph: onnx.ModelProto,
    second_graph: onnx.ModelProto,
    first_features: pd.DataFrame,
    second_features: pd.DataFrame,
    first_weight: float,
) -> dict[str, float]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    ensemble_session = ort.InferenceSession(
        graph.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    first_session = ort.InferenceSession(
        first_graph.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    second_session = ort.InferenceSession(
        second_graph.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    first_input = first_session.get_inputs()[0].name
    second_input = second_session.get_inputs()[0].name
    ensemble_inputs = {item.name for item in ensemble_session.get_inputs()}
    round2_input = next(name for name in ensemble_inputs if name.startswith("r2__"))
    round3_input = next(name for name in ensemble_inputs if name.startswith("r3__"))
    first_values = first_features.to_numpy(dtype=np.float32)
    second_values = second_features.to_numpy(dtype=np.float32)
    first_probabilities = _probability_output(first_session, {first_input: first_values})
    second_probabilities = _probability_output(second_session, {second_input: second_values})
    expected = first_weight * first_probabilities + (1 - first_weight) * second_probabilities
    observed = _probability_output(
        ensemble_session,
        {round2_input: first_values, round3_input: second_values},
    )
    if expected.shape != observed.shape:
        raise AssertionError(f"Ensemble probability shapes differ: {expected.shape} {observed.shape}")
    maximum_error = float(np.max(np.abs(expected - observed))) if len(expected) else 0.0
    if not np.allclose(expected, observed, rtol=1e-5, atol=1e-6):
        raise AssertionError(f"Ensemble ONNX output mismatch, max abs error={maximum_error}")
    return {"max_probability_absolute_error": maximum_error}


def _package_and_smoke_test(
    model_path: Path,
    zip_path: Path,
    output_dir: Path,
    test_frame: pd.DataFrame,
) -> dict[str, object]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(onnx.load_from_string(model_path.read_bytes()).SerializeToString())
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "round4_model.py", arcname="round4_model.py")
        archive.write(model_path, arcname="round4_model.onnx")
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(archive.namelist())
        if names != ["round4_model.onnx", "round4_model.py"]:
            raise AssertionError(f"Unexpected submission members: {names}")
        if zip_path.stat().st_size >= 50 * 1024 * 1024:
            raise AssertionError(f"Submission ZIP exceeds 50 MB: {zip_path.stat().st_size}")
        archive.extractall(output_dir)
    (output_dir / "adm_base_class.py").write_bytes(
        (ROOT / "adm_base_class.py").read_bytes()
    )
    test_code = """
import importlib.util
import pathlib
import pandas as pd
import numpy as np
spec = importlib.util.spec_from_file_location('round4_model', 'round4_model.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.get_model()
frame = pd.read_parquet('smoke_frame.parquet')
output = model.run(frame)
assert list(output.columns) == ['Activity']
assert output.index.equals(frame.index)
assert set(output['Activity'].dropna().unique()) <= {'Stress', 'Activity', 'Rest'}
print('isolated ADM smoke OK', len(output), model.model_key)
"""
    test_frame.to_parquet(output_dir / "smoke_frame.parquet")
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-c", test_code],
        cwd=output_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {
        "submission_zip_bytes": zip_path.stat().st_size,
        "zip_members": names,
        "isolated_smoke_stdout": completed.stdout.strip(),
        "extracted_files": sorted(
            path.name for path in output_dir.iterdir() if path.is_file()
        ),
    }


def run(args: argparse.Namespace) -> None:
    global REPORT_DIR, FINAL_MODEL, FINAL_ZIP
    REPORT_DIR = args.report_dir.resolve()
    FINAL_MODEL = args.final_model.resolve()
    FINAL_ZIP = args.final_zip.resolve()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    protected = {str(path): _digest(path) for path in PRESERVED_PATHS}
    print(f"Python: {sys.version.split()[0]}", flush=True)
    print(f"Loading participant sessions from {args.archive}", flush=True)
    with threadpool_limits(limits=1):
        datasets, metadata, benchmark_frame = build_datasets(
            args.archive,
            args.phase_map,
        )
        print(
            f"Loaded {len(metadata)} aligned 10-second windows from "
            f"{metadata['participant_id'].nunique()} participants and "
            f"{metadata['session_id'].nunique()} sessions",
            flush=True,
        )
        if args.reuse_oof:
            oof_frame = pd.read_csv(REPORT_DIR / "oof_predictions.csv")
            stored_metadata = oof_frame[
                ["session_id", "participant_id", "window_start", "target"]
            ].astype(str)
            rebuilt_metadata = metadata[
                ["session_id", "participant_id", "window_start", "target"]
            ].reset_index(drop=True).astype(str)
            if not stored_metadata.equals(rebuilt_metadata):
                raise RuntimeError("Stored OOF metadata no longer matches rebuilt datasets")
            predictions = {
                name: oof_frame[f"pred__{name}"].to_numpy(dtype=np.int64)
                for name in _candidate_names()
            }
            labels_for_summary = metadata["target"].map(LABEL_TO_ID).to_numpy(
                dtype=np.int64
            )
            cv_splits = list(
                grouped_cv_splits(
                    metadata,
                    n_splits=args.folds,
                    random_state=args.seed,
                )
            )
            summary_rows = []
            fold_rows = []
            for candidate_id, predicted in predictions.items():
                candidate_summary, candidate_folds = _metrics_for_candidate(
                    candidate_id,
                    predicted,
                    labels_for_summary,
                    cv_splits,
                    metadata,
                )
                summary_rows.append(candidate_summary)
                fold_rows.extend(candidate_folds)
            summary = pd.DataFrame(summary_rows)
            fold_metrics = pd.DataFrame(fold_rows)
        else:
            summary, fold_metrics, predictions, _ = run_oof_experiments(
                datasets,
                metadata,
                folds=args.folds,
                seed=args.seed,
            )
        nested_weights = {
            "ensemble_r2_roll60_xgb": pd.read_csv(
                REPORT_DIR / "nested_weights_r2_roll60_xgb.csv"
            ).to_dict(orient="records"),
            "ensemble_r2_physio_xgb": pd.read_csv(
                REPORT_DIR / "nested_weights_r2_physio_xgb.csv"
            ).to_dict(orient="records"),
        }
    summary.to_csv(REPORT_DIR / "candidate_comparison.csv", index=False)
    fold_metrics.to_csv(REPORT_DIR / "fold_metrics.csv", index=False)
    labels = metadata["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    confusion_rows = []
    for candidate_id, predicted in predictions.items():
        matrix = confusion_matrix(labels, predicted, labels=CLASS_IDS)
        for truth_id, truth_label in enumerate(CLASS_LABELS):
            for prediction_id, prediction_label in enumerate(CLASS_LABELS):
                confusion_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "true_activity": truth_label,
                        "predicted_activity": prediction_label,
                        "count": int(matrix[truth_id, prediction_id]),
                    }
                )
    pd.DataFrame(confusion_rows).to_csv(
        REPORT_DIR / "confusion_matrices.csv",
        index=False,
    )
    oof = metadata[["session_id", "participant_id", "window_start", "target"]].copy()
    oof["target_id"] = labels
    for candidate_id, predicted in predictions.items():
        oof[f"pred__{candidate_id}"] = predicted
    oof.to_csv(REPORT_DIR / "oof_predictions.csv", index=False)
    (REPORT_DIR / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "onnxruntime": ort.__version__,
                "archive": str(args.archive),
                "folds": args.folds,
                "seed": args.seed,
                "thread_limit": 1,
                "candidate_window_alignment": "10-second window end/current window",
                "future_features": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = summary.sort_values(
        ["macro_f1_mean", "stress_f1_mean"],
        ascending=False,
    )
    print(summary[
        [
            "candidate_id",
            "macro_f1_mean",
            "macro_f1_std",
            "stress_f1_mean",
            "stress_precision_mean",
            "stress_recall_mean",
            "pooled_oof_macro_f1",
        ]
    ].to_string(index=False), flush=True)

    print("Training final full-data ONNX component candidates", flush=True)
    with threadpool_limits(limits=1):
        full_models, full_columns = _fit_full_models(datasets)
    graphs, selection = _candidate_graphs(
        full_models,
        full_columns,
        metadata,
        nested_weights,
    )
    chosen_graph = selection["selected_graph"]
    onnx.checker.check_model(chosen_graph)
    args.final_model.parent.mkdir(parents=True, exist_ok=True)
    args.final_model.write_bytes(chosen_graph.SerializeToString())

    from round4_model import build_round2_features, build_round3_features

    print("Verifying soft-voting probabilities and profiling ADM candidates", flush=True)
    r2_physio_features = build_round2_features(
        benchmark_frame,
        "rolling_multiscale_relative_physio",
    )
    r2_roll_features = build_round2_features(benchmark_frame, "rolling_60")
    r3_features = build_round3_features(benchmark_frame)
    if not (
        r2_physio_features.index.equals(r3_features.index)
        and r2_roll_features.index.equals(r3_features.index)
    ):
        raise RuntimeError("Round 2 and Round 3 inference features use different windows")
    selected_settings = selection["modal_settings"]["ensemble_r2_physio_xgb"]
    physio_parity = _verify_ensemble_graph(
        chosen_graph,
        graphs["r2_et_physio"],
        graphs["r3_xgb"],
        r2_physio_features,
        r3_features,
        selected_settings["round2_weight"],
    )
    if physio_parity["max_probability_absolute_error"] > 1e-6:
        raise AssertionError("Fused graph does not reproduce component soft voting")
    component_graph = graphs["r2_et_physio"]
    component_session = ort.InferenceSession(
        component_graph.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    component_output = _probability_output(
        component_session,
        {
            component_session.get_inputs()[0].name:
            r2_physio_features.to_numpy(dtype=np.float32)
        },
    )
    sklearn_output = _predict_proba(
        full_models["r2_et_physio"],
        r2_physio_features.to_numpy(dtype=np.float32),
    )
    sklearn_max_error = float(np.max(np.abs(component_output - sklearn_output)))
    if not np.allclose(component_output, sklearn_output, rtol=2e-5, atol=2e-6):
        raise AssertionError(
            f"Extra Trees sklearn/ONNX probability mismatch: {sklearn_max_error}"
        )

    profile_ids = (
        "r2_et_rolling60",
        "r2_et_physio",
        "r3_xgb",
        "ensemble_r2_physio_xgb_nested_modal",
    )
    profile_rows = []
    for candidate_id in profile_ids:
        print(f"Profiling {candidate_id}", flush=True)
        profile = _profile_graph(
            graphs[candidate_id],
            benchmark_frame,
            candidate_id,
        )
        profile["candidate_id"] = candidate_id
        profile_rows.append(profile)
    profile_frame = pd.DataFrame(profile_rows)
    profile_frame.to_csv(REPORT_DIR / "runtime_profile.csv", index=False)
    profile_lookup = profile_frame.set_index("candidate_id").to_dict(orient="index")
    summary_by_name = summary.set_index("candidate_id")
    comparison = []
    comparison_specs = [
        ("r2_et_rolling60", "r2_et_rolling60"),
        ("r2_et_physio", "r2_et_physio"),
        ("r2_rf_relative", "r2_rf_relative"),
        ("r3_xgb", "r3_xgb"),
        ("r3_xgb", "r3_xgb_stable"),
        (
            "ensemble_r2_physio_xgb_nested_modal",
            "ensemble_r2_physio_xgb|nested",
        ),
        (
            "ensemble_r2_physio_xgb_nested_modal",
            "ensemble_r2_physio_xgb|r2=0.50|stable",
        ),
    ]
    for profile_id, oof_id in comparison_specs:
        metrics = summary_by_name.loc[oof_id].to_dict()
        runtime = profile_lookup.get(profile_id, {})
        run_seconds = runtime.get("adm_run_mean_ms_50_runs", np.nan) / 1000
        speed_score = (
            float(np.clip(1.0 - run_seconds / 0.3, 0.0, 1.0) * 20.0)
            if np.isfinite(run_seconds)
            else np.nan
        )
        estimated_total = (
            float(metrics["macro_f1_mean"] * 80 + speed_score)
            if np.isfinite(speed_score)
            else np.nan
        )
        comparison.append(
            {
                "candidate_id": oof_id,
                **metrics,
                "runtime_candidate_id": profile_id if runtime else "",
                **runtime,
                "official_speed_score_estimate": speed_score,
                "official_total_score_estimate": estimated_total,
            }
        )
    comparison_frame = pd.DataFrame(comparison).sort_values(
        ["macro_f1_mean", "stress_f1_mean"],
        ascending=False,
    )
    comparison_frame.to_csv(
        REPORT_DIR / "candidate_comparison.csv",
        index=False,
    )

    selected_runtime_id = "ensemble_r2_physio_xgb_nested_modal"
    smoke_count = min(len(benchmark_frame), 40_000)
    smoke_frame = benchmark_frame.iloc[:smoke_count].copy()
    with tempfile.TemporaryDirectory(prefix="round4_isolated_") as temporary:
        package_info = _package_and_smoke_test(
            args.final_model,
            args.final_zip,
            Path(temporary),
            smoke_frame,
        )
    final_report = {
        "selected_candidate": "ensemble_r2_physio_xgb_nested_modal",
        "selection_basis": (
            "Participant-isolated nested OOF. The inner folds selected the blend "
            "weight and causal stabilizer; modal full-data setting used for deployment."
        ),
        "selected_oof_candidate": "ensemble_r2_physio_xgb|nested",
        "selected_metrics": summary_by_name.loc[
            "ensemble_r2_physio_xgb|nested"
        ].to_dict(),
        "full_data_modal_settings": selection["modal_settings"],
        "onnx_probability_consistency": {
            "soft_voting_max_absolute_error": physio_parity[
                "max_probability_absolute_error"
            ],
            "sklearn_extra_trees_max_absolute_error": sklearn_max_error,
        },
        "runtime_profile": profile_lookup[selected_runtime_id],
        "package": package_info,
        "python": sys.version,
        "thread_limit": 1,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "training_windows": int(len(metadata)),
        "participants": int(metadata["participant_id"].nunique()),
        "sessions": int(metadata["session_id"].nunique()),
        "input_alignment": "10-second windows, through window close, causal",
        "additional_stabilizer_delay": (
            "State-dependent; retains the prior state until a competing probability "
            "exceeds it by 0.08. No fixed upper bound."
        ),
    }
    (REPORT_DIR / "model_selection.json").write_text(
        json.dumps(final_report, indent=2, default=str),
        encoding="utf-8",
    )
    for path, before in protected.items():
        if _digest(Path(path)) != before:
            raise RuntimeError(f"Existing submission artifact changed unexpectedly: {path}")
    print(f"Final model: {args.final_model}", flush=True)
    print(f"Submission ZIP: {args.final_zip}", flush=True)
    print(f"Round 4 reports written to {REPORT_DIR}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--final-model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--final-zip", type=Path, default=FINAL_ZIP)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reuse-oof",
        action="store_true",
        help="Reuse existing Round 4 OOF outputs; still rebuild and validate all features.",
    )
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
