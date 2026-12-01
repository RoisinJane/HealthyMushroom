from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from round3_model import _postprocess_probabilities, build_fast_features


def _signals(seconds: int = 30) -> pd.DataFrame:
    index = pd.date_range(
        "2026-01-01",
        periods=seconds * 10,
        freq="100ms",
    )
    values = np.arange(len(index), dtype=np.float64)
    return pd.DataFrame(
        {
            "BVP": np.sin(values / 7.0),
            "HR": 65.0 + np.sin(values / 31.0),
            "IBI_dt": 0.9 + np.sin(values / 47.0) * 0.01,
            "IBI_duration": 0.9 + np.sin(values / 47.0) * 0.01,
            "EDA": 1.0 + values / 10000.0,
            "Temperature": 32.0 + values / 100000.0,
        },
        index=index,
    )


class Round3FeatureTests(unittest.TestCase):
    def test_feature_windows_use_subsecond_timestamps_and_match_second_means(self) -> None:
        frame = _signals()
        features = build_fast_features(frame, "fast_multiscale")
        self.assertEqual(len(features), 3)
        expected_second_means = frame["HR"].groupby(frame.index.floor("1s")).mean()
        expected = expected_second_means.loc[
            (expected_second_means.index >= features.index[-1])
            & (expected_second_means.index < features.index[-1] + pd.Timedelta(seconds=10))
        ]
        self.assertGreater(features["HR_std_10s"].iloc[-1], 0)
        self.assertAlmostEqual(
            features["HR_mean_10s"].iloc[-1],
            float(expected.mean()),
            places=5,
        )
        self.assertIn("IBI_rmssd_ms_60s", features.columns)
        self.assertIn("BVP_amplitude_range_30s", features.columns)

    def test_feature_extraction_does_not_read_after_scored_window(self) -> None:
        frame = _signals()
        changed = frame.copy()
        changed.loc[changed.index >= frame.index[100], ["HR", "EDA", "Temperature"]] += 50
        original = build_fast_features(frame, "fast_multiscale_relative_physio")
        modified = build_fast_features(changed, "fast_multiscale_relative_physio")
        assert_frame_equal(original.iloc[[0]], modified.iloc[[0]], check_dtype=False)

    def test_relative_and_physiology_modes_have_expected_ablation_columns(self) -> None:
        frame = _signals()
        base = build_fast_features(frame, "fast_multiscale")
        relative = build_fast_features(frame, "fast_multiscale_relative")
        physio = build_fast_features(frame, "fast_multiscale_relative_physio")
        self.assertFalse(any("relative_ewma" in name for name in base.columns))
        self.assertTrue(any("relative_ewma" in name for name in relative.columns))
        self.assertIn("HR_EDA_corr_60s", physio.columns)
        self.assertIn("BVP_waveform_std_10s", physio.columns)

    def test_stability_filter_is_causal_and_holds_only_until_margin_is_met(self) -> None:
        probabilities = np.asarray(
            [
                [0.05, 0.05, 0.90],
                [0.48, 0.08, 0.44],
                [0.70, 0.10, 0.20],
            ]
        )
        config = {
            "class_weights": [1.0, 1.0, 1.0],
            "stress_threshold": None,
            "smoothing": "stable",
            "margin": 0.08,
        }
        full = _postprocess_probabilities(probabilities, config)
        prefix = _postprocess_probabilities(probabilities[:2], config)
        np.testing.assert_array_equal(full[:2], prefix)
        self.assertEqual(full.tolist(), [2, 2, 0])


if __name__ == "__main__":
    unittest.main()
