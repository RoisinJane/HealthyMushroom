from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from round1_model import build_features_for_mode
from round2_model import build_features


def _signals(periods: int = 41) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=periods, freq="1s")
    values = np.arange(periods, dtype=np.float64)
    return pd.DataFrame(
        {
            "BVP": np.sin(values / 3.0),
            "HR": 60.0 + values,
            "IBI_dt": np.ones(periods),
            "IBI_duration": 0.8 + values * 0.001,
            "EDA": 1.0 + values * 0.1,
            "Temperature": 32.0 + values * 0.01,
        },
        index=index,
    )


class Round2FeatureTests(unittest.TestCase):
    def test_strict_start_features_match_submitted_model(self) -> None:
        frame = _signals()
        expected = build_features_for_mode(frame, "single_60")
        actual = build_features(frame, "start_60")
        assert_frame_equal(actual, expected, check_dtype=False)

    def test_window_and_rolling_features_do_not_read_later_windows(self) -> None:
        frame = _signals()
        changed = frame.copy()
        changed.loc[changed.index >= frame.index[10], ["BVP", "HR", "EDA"]] += 1000
        for mode in ("window_current", "rolling_60", "rolling_multiscale_relative"):
            with self.subTest(mode=mode):
                original_features = build_features(frame, mode)
                changed_features = build_features(changed, mode)
                assert_frame_equal(
                    original_features.iloc[:1],
                    changed_features.iloc[:1],
                    check_dtype=False,
                )
        start = build_features(frame, "start_60").iloc[0]["HR_median_60s"]
        end = build_features(frame, "rolling_60").iloc[0]["HR_median_60s"]
        self.assertGreater(end, start)

    def test_physiology_features_include_bvp_and_cross_signal_metrics(self) -> None:
        features = build_features(_signals(), "rolling_multiscale_relative_physio")
        self.assertIn("BVP_iqr_window10s", features.columns)
        self.assertIn("BVP_valid_fraction_window10s", features.columns)
        self.assertIn("HR_EDA_corr_60s", features.columns)
        self.assertIn("Temperature_change_10s_60s", features.columns)
        self.assertEqual(len(features), 5)

    def test_one_second_rolling_features_use_only_first_sample_of_each_second(self) -> None:
        frame = _signals(periods=8)
        frame.index = pd.date_range(
            "2026-01-01",
            periods=8,
            freq="500ms",
        )
        frame["HR"] = np.arange(len(frame), dtype=np.float64) + 60
        changed = frame.copy()
        changed.iloc[1::2, changed.columns.get_loc("HR")] += 1000

        original_features = build_features(frame, "rolling_1s")
        changed_features = build_features(changed, "rolling_1s")

        self.assertEqual(len(original_features), 4)
        assert_frame_equal(
            original_features.iloc[[0]],
            changed_features.iloc[[0]],
            check_dtype=False,
        )


if __name__ == "__main__":
    unittest.main()
