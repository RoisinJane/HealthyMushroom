from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from baseline_model import extract_window_features
from round1_model import build_features_for_mode


def _signals(periods: int = 121) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=periods, freq="1s")
    values = np.arange(periods, dtype=np.float64)
    return pd.DataFrame(
        {
            "HR": 60.0 + values * 0.1,
            "IBI_dt": np.ones(periods),
            "IBI_duration": np.full(periods, 0.8),
            "EDA": 1.0 + values * 0.01,
            "Temperature": 32.0 + values * 0.001,
        },
        index=index,
    )


class OptimizationFeatureTests(unittest.TestCase):
    def test_absolute_features_match_preserved_baseline(self) -> None:
        frame = _signals()
        frame.loc[frame.index[::7], "EDA"] = np.nan
        frame.loc[frame.index[::11], "HR"] = np.nan
        for horizon in (10, 30, 60):
            with self.subTest(horizon=horizon):
                expected = extract_window_features(frame, horizon)
                actual = build_features_for_mode(frame, f"single_{horizon}")
                assert_frame_equal(actual, expected, check_dtype=False)

    def test_relative_features_are_causal_and_session_local(self) -> None:
        frame = _signals()
        starts = frame.index.floor("10s").unique()
        original = build_features_for_mode(
            frame,
            "multiscale_relative",
            window_starts=starts,
        )
        changed_future = frame.copy()
        changed_future.loc[changed_future.index >= frame.index[50], "HR"] += 500
        changed_future.loc[changed_future.index >= frame.index[50], "EDA"] += 500
        changed = build_features_for_mode(
            changed_future,
            "multiscale_relative",
            window_starts=starts,
        )

        assert_frame_equal(
            original.loc[original.index < frame.index[50]],
            changed.loc[changed.index < frame.index[50]],
            check_dtype=False,
        )
        first_session_windows = build_features_for_mode(
            frame.iloc[:6],
            "multiscale_relative",
        )
        relative_columns = [
            column for column in first_session_windows if "_relative_median_" in column
        ]
        self.assertTrue(first_session_windows[relative_columns].isna().all().all())


if __name__ == "__main__":
    unittest.main()
