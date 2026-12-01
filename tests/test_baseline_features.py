import unittest

import numpy as np
import pandas as pd

from baseline_model import extract_window_features, feature_columns


class BaselineFeatureTests(unittest.TestCase):
    def test_features_are_causal_and_filter_implausible_values(self):
        index = pd.to_datetime(
            [
                "2026-01-01 00:00:00",
                "2026-01-01 00:00:02",
                "2026-01-01 00:00:04",
                "2026-01-01 00:00:10",
                "2026-01-01 00:00:12",
                "2026-01-01 00:00:14",
                "2026-01-01 00:00:20",
            ]
        )
        frame = pd.DataFrame(
            {
                "HR": [60, 60, 60, 90, 90, 90, 230],
                "IBI_duration": [1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 0.5],
                "IBI_dt": [1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 0.5],
                "EDA": [0.2, np.nan, 0.4, 0.6, 0.8, 1.0, 1.2],
                "Temperature": [32, 32, 32, 200, 34, 34, 35],
            },
            index=index,
        )
        features = extract_window_features(
            frame,
            10,
            window_starts=[pd.Timestamp("2026-01-01 00:00:10")],
        )
        row = features.iloc[0]
        self.assertAlmostEqual(row["HR_median_10s"], 60.0)
        self.assertAlmostEqual(row["Temperature_median_10s"], 32.0)
        self.assertEqual(row["Temperature_valid_count_10s"], 3.0)
        self.assertEqual(row["EDA_valid_count_10s"], 3.0)

    def test_missing_sensor_observations_remain_missing_not_zero(self):
        index = pd.date_range("2026-01-01", periods=3, freq="10s")
        frame = pd.DataFrame(
            {
                "HR": [np.nan, 60, 62],
                "IBI_duration": [np.nan, np.nan, 1.0],
                "IBI_dt": [np.nan, np.nan, 1.0],
                "EDA": [np.nan, 0.3, 0.4],
                "Temperature": [np.nan, 33, 33.1],
            },
            index=index,
        )
        features = extract_window_features(frame, 10)
        self.assertTrue(np.isnan(features.loc[index[0], "HR_median_10s"]))
        self.assertEqual(features.loc[index[0], "HR_valid_count_10s"], 0.0)
        self.assertNotEqual(features.loc[index[1], "HR_median_10s"], 0.0)
        self.assertEqual(features.columns.tolist(), feature_columns(10))


if __name__ == "__main__":
    unittest.main()
