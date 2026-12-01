"""Reconstruct out-of-fold predictions for the preserved 60s weighted baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from baseline_model import CLASS_LABELS, LABEL_TO_ID
from train_baseline import build_feature_datasets, build_pipeline
from validation import DEFAULT_ARCHIVE, DEFAULT_PHASE_MAP, grouped_cv_splits

DEFAULT_OUTPUT_DIR = Path(__file__).with_name("reports") / "error_analysis"
HORIZON_SECONDS = 60
CLASS_IDS = np.arange(len(CLASS_LABELS), dtype=np.int64)


def _per_class_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return precision_recall_fscore_support(
        truth,
        prediction,
        labels=CLASS_IDS,
        zero_division=0,
    )


def analyze_baseline(
    archive_path: Path,
    phase_map_path: Path,
    output_dir: Path,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, object]:
    datasets, _, _ = build_feature_datasets(archive_path, phase_map_path)
    dataset = datasets[HORIZON_SECONDS]
    columns = [
        column
        for column in dataset.columns
        if column.endswith(f"_{HORIZON_SECONDS}s")
    ]
    features = dataset[columns].to_numpy(dtype=np.float32)
    targets = dataset["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    predictions = np.full(len(dataset), -1, dtype=np.int64)
    fold_numbers = np.zeros(len(dataset), dtype=np.int64)
    fold_metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []

    splits = list(
        grouped_cv_splits(
            dataset,
            n_splits=n_splits,
            random_state=random_state,
        )
    )
    for fold_number, (train_indices, test_indices) in enumerate(splits, 1):
        estimator = build_pipeline("balanced", random_state)
        estimator.fit(features[train_indices], targets[train_indices])
        fold_prediction = estimator.predict(features[test_indices]).astype(np.int64)
        predictions[test_indices] = fold_prediction
        fold_numbers[test_indices] = fold_number

        precision, recall, f1, support = _per_class_metrics(
            targets[test_indices],
            fold_prediction,
        )
        macro_f1 = float(
            f1_score(
                targets[test_indices],
                fold_prediction,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        )
        for class_id, label in enumerate(CLASS_LABELS):
            fold_metric_rows.append(
                {
                    "fold": fold_number,
                    "activity": label,
                    "precision": float(precision[class_id]),
                    "recall": float(recall[class_id]),
                    "f1": float(f1[class_id]),
                    "support": int(support[class_id]),
                    "macro_f1": macro_f1,
                }
            )

        matrix = confusion_matrix(
            targets[test_indices],
            fold_prediction,
            labels=CLASS_IDS,
        )
        for actual_id, actual_label in enumerate(CLASS_LABELS):
            row: dict[str, object] = {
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

        transformed_names = estimator.named_steps["imputer"].get_feature_names_out(columns)
        tree_importances = estimator.named_steps["tree"].feature_importances_
        importance_rows.extend(
            {
                "fold": fold_number,
                "feature": feature,
                "importance": float(importance),
            }
            for feature, importance in zip(transformed_names, tree_importances)
        )

    if np.any(predictions < 0):
        raise RuntimeError("Some windows did not receive an out-of-fold prediction")

    output_dir.mkdir(parents=True, exist_ok=True)
    oof = dataset[
        ["session_id", "participant_id", "window_start", "target", "label_coverage"]
    ].copy()
    oof["fold"] = fold_numbers
    oof["prediction"] = [CLASS_LABELS[value] for value in predictions]
    oof["protocol"] = oof["session_id"].str.split("/", n=1).str[0]
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)

    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    confusion = pd.DataFrame(confusion_rows)
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False)

    pooled_matrix = confusion_matrix(targets, predictions, labels=CLASS_IDS)
    pooled_confusion = pd.DataFrame(
        pooled_matrix,
        index=CLASS_LABELS,
        columns=CLASS_LABELS,
    )
    pooled_confusion.index.name = "actual_activity"
    pooled_confusion.to_csv(output_dir / "pooled_confusion_matrix.csv")

    error_rows = oof.loc[oof["target"] != oof["prediction"]].copy()
    error_rows["error_type"] = np.where(
        error_rows["prediction"].eq("Stress"),
        "false_positive_Stress_from_" + error_rows["target"],
        np.where(
            error_rows["target"].eq("Stress"),
            "false_negative_Stress_as_" + error_rows["prediction"],
            "other_class_confusion",
        ),
    )
    errors_by_session = (
        error_rows.groupby(
            ["protocol", "participant_id", "session_id", "error_type"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "window_count"})
        .sort_values(["error_type", "window_count"], ascending=[True, False])
    )
    errors_by_session.to_csv(output_dir / "errors_by_session.csv", index=False)
    errors_by_protocol = (
        error_rows.groupby(["protocol", "target", "prediction"], as_index=False)
        .size()
        .rename(columns={"size": "error_window_count"})
        .sort_values(["protocol", "target", "prediction"])
    )
    errors_by_protocol.to_csv(output_dir / "errors_by_protocol.csv", index=False)

    subject_rows: list[dict[str, object]] = []
    for participant_id, group in oof.groupby("participant_id"):
        subject_truth = group["target"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        subject_prediction = group["prediction"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
        precision, recall, f1, support = _per_class_metrics(
            subject_truth,
            subject_prediction,
        )
        subject_rows.append(
            {
                "participant_id": participant_id,
                "fold": int(group["fold"].iloc[0]),
                "window_count": int(len(group)),
                "macro_f1_fixed_three_classes": float(
                    f1_score(
                        subject_truth,
                        subject_prediction,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                **{
                    f"{label}_{metric}": float(value)
                    for class_id, label in enumerate(CLASS_LABELS)
                    for metric, value in (
                        ("precision", precision[class_id]),
                        ("recall", recall[class_id]),
                        ("f1", f1[class_id]),
                    )
                },
                **{
                    f"{label}_support": int(support[class_id])
                    for class_id, label in enumerate(CLASS_LABELS)
                },
            }
        )
    subject_metrics = pd.DataFrame(subject_rows).sort_values(
        ["Stress_support", "Stress_f1", "macro_f1_fixed_three_classes"],
        ascending=[False, True, True],
    )
    subject_metrics.to_csv(output_dir / "participant_metrics.csv", index=False)

    raw_importances = pd.DataFrame(importance_rows)
    importance_summary = (
        raw_importances.groupby("feature")["importance"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_importance", "std": "std_importance", "count": "folds"})
    )
    importance_summary["importance_cv"] = (
        importance_summary["std_importance"] / importance_summary["mean_importance"].replace(0, np.nan)
    )
    importance_summary = importance_summary.sort_values(
        "mean_importance",
        ascending=False,
    )
    raw_importances.to_csv(output_dir / "fold_feature_importances.csv", index=False)
    importance_summary.to_csv(output_dir / "feature_importance_stability.csv", index=False)

    macro_scores = fold_metrics.loc[fold_metrics["activity"].eq("Stress"), "macro_f1"]
    stress_rows = fold_metrics.loc[fold_metrics["activity"].eq("Stress")]
    pooled_stress_fn = {
        label: int(pooled_matrix[0, class_id])
        for class_id, label in enumerate(CLASS_LABELS)
        if label != "Stress"
    }
    pooled_stress_fp = {
        label: int(pooled_matrix[class_id, 0])
        for class_id, label in enumerate(CLASS_LABELS)
        if label != "Stress"
    }
    summary = {
        "baseline": "60-second history, balanced decision tree",
        "n_splits": n_splits,
        "random_state": random_state,
        "participants": int(oof["participant_id"].nunique()),
        "sessions": int(oof["session_id"].nunique()),
        "windows": int(len(oof)),
        "macro_f1_mean": float(macro_scores.mean()),
        "macro_f1_std": float(macro_scores.std(ddof=1)),
        "macro_f1_min": float(macro_scores.min()),
        "macro_f1_max": float(macro_scores.max()),
        "stress_precision_mean": float(stress_rows["precision"].mean()),
        "stress_recall_mean": float(stress_rows["recall"].mean()),
        "stress_f1_mean": float(stress_rows["f1"].mean()),
        "pooled_confusion_matrix_actual_rows_predicted_columns": pooled_confusion.to_dict(
            orient="index"
        ),
        "stress_false_negatives_by_predicted_class": pooled_stress_fn,
        "stress_false_positives_by_actual_class": pooled_stress_fp,
        "participants_with_stress_support": int(subject_metrics["Stress_support"].gt(0).sum()),
        "participant_stress_f1_mean_when_present": float(
            subject_metrics.loc[
                subject_metrics["Stress_support"].gt(0),
                "Stress_f1",
            ].mean()
        ),
        "participant_stress_f1_std_when_present": float(
            subject_metrics.loc[
                subject_metrics["Stress_support"].gt(0),
                "Stress_f1",
            ].std(ddof=1)
        ),
        "top_fold_mean_importances": importance_summary.head(12).to_dict(orient="records"),
        "feature_importance_note": (
            "Importances are computed independently for each held-out-participant fold; "
            "they are descriptive and not causal effects."
        ),
    }
    (output_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct participant-grouped OOF predictions for baseline error analysis."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = analyze_baseline(
        args.archive,
        args.phase_map,
        args.output_dir,
        n_splits=args.folds,
        random_state=args.seed,
    )
    print(
        f"Reconstructed {summary['windows']:,} OOF predictions from "
        f"{summary['participants']} participants."
    )
    print(
        f"Macro-F1 {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}; "
        f"Stress FP {sum(summary['stress_false_positives_by_actual_class'].values()):,}, "
        f"FN {sum(summary['stress_false_negatives_by_predicted_class'].values()):,}."
    )
    print(f"Error analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
