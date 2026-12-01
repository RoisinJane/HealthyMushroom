import unittest

import pandas as pd

from validation import (
    CLASS_ORDER,
    grouped_cv_splits,
    load_phase_mapping,
    map_phase_values,
    prepare_window_targets,
    score_timeseries_predictions,
    score_window_predictions,
)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phase_mapping = load_phase_mapping()

    def test_phase_mapping_handles_rpm_and_unscored_phases(self):
        phases = pd.Series(
            ["Baseline", "110 RPM", "Undefined", "Opposite opinion", None]
        )
        mapped = map_phase_values(phases, self.phase_mapping)
        self.assertEqual(
            mapped.tolist(),
            ["Rest", "Activity", pd.NA, "Stress", pd.NA],
        )

    def test_window_targets_keep_majority_and_drop_ties(self):
        index = pd.date_range("2026-01-01", periods=10, freq="2s")
        frame = pd.DataFrame(
            {
                "Phase": [
                    "Stroop",
                    "Stroop",
                    "Stroop",
                    "Baseline",
                    "Undefined",
                    "Stroop",
                    "Stroop",
                    "Warm-up",
                    "Warm-up",
                    "Undefined",
                ]
            },
            index=index,
        )
        windows = prepare_window_targets(
            frame,
            self.phase_mapping,
            session_id="STRESS/S01.parquet",
            participant_id="S01",
        )
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows.loc[0, "target"], "Stress")
        self.assertEqual(windows.loc[0, "labeled_rows"], 4)
        self.assertEqual(windows.loc[0, "total_rows"], 5)
        self.assertAlmostEqual(windows.loc[0, "label_coverage"], 0.8)

    def test_scoring_uses_all_three_classes_for_macro_f1(self):
        score = score_window_predictions(
            ["Stress", "Activity", "Rest"],
            ["Stress", "Stress", "Rest"],
        )
        self.assertEqual(score["n_windows"], 3)
        self.assertEqual(tuple(score["per_class_f1"]), CLASS_ORDER)
        self.assertAlmostEqual(score["macro_f1"], (2 / 3 + 0 + 1) / 3)

    def test_timeseries_scorer_aggregates_to_windows(self):
        index = pd.date_range("2026-01-01", periods=10, freq="2s")
        frame = pd.DataFrame(
            {"Phase": ["Stroop"] * 5 + ["Baseline"] * 5},
            index=index,
        )
        predictions = pd.Series(
            ["Stress"] * 5 + ["Activity"] * 2 + ["Rest"] * 3,
            index=index,
        )
        score = score_timeseries_predictions(
            frame,
            predictions,
            self.phase_mapping,
        )
        self.assertEqual(score["n_windows"], 2)
        self.assertAlmostEqual(score["macro_f1"], 2 / 3)

    def test_grouped_cv_never_splits_participants(self):
        windows = pd.DataFrame(
            [
                {"participant_id": f"P{person:02d}", "target": label}
                for person in range(12)
                for label in CLASS_ORDER
            ]
        )
        splits = list(grouped_cv_splits(windows, n_splits=4))
        self.assertEqual(len(splits), 4)
        for train_indices, test_indices in splits:
            train_groups = set(windows.iloc[train_indices]["participant_id"])
            test_groups = set(windows.iloc[test_indices]["participant_id"])
            self.assertTrue(train_groups.isdisjoint(test_groups))


if __name__ == "__main__":
    unittest.main()
