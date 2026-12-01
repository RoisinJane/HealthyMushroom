"""Causal feature extraction and ADM inference for the interpretable baseline."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd

from adm_base_class import ADM_Base

PREDICTION_WINDOW_SECONDS = 10
CLASS_LABELS = ("Stress", "Activity", "Rest")
ID_TO_LABEL = dict(enumerate(CLASS_LABELS))
LABEL_TO_ID = {label: class_id for class_id, label in ID_TO_LABEL.items()}
HISTORY_HORIZONS_SECONDS = (10, 30, 60)

# Implausible sensor values are treated as missing, not clipped to a boundary.
SIGNAL_LIMITS = {
    "HR": (25.0, 220.0),
    "IBI_duration": (0.25, 2.5),
    "EDA": (0.0, None),
    "Temperature": (15.0, 45.0),
}
SIGNAL_STATS = ("median", "iqr", "p10_p90", "trend", "valid_count")


def feature_columns(history_seconds: int) -> list[str]:
    if history_seconds not in HISTORY_HORIZONS_SECONDS:
        raise ValueError(f"Unsupported history horizon: {history_seconds}")
    suffix = f"{history_seconds}s"
    columns = [
        f"{signal}_{stat}_{suffix}"
        for signal in SIGNAL_LIMITS
        for stat in SIGNAL_STATS
    ]
    columns.append(f"IBI_rmssd_ms_{suffix}")
    return columns


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), np.nan, dtype=np.float64)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    lower, upper = SIGNAL_LIMITS[column]
    valid = np.isfinite(values)
    if lower is not None:
        valid &= values >= lower
    if upper is not None:
        valid &= values <= upper
    return np.where(valid, values, np.nan)


def _window_positions(
    index: pd.DatetimeIndex,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if index.hasnans:
        raise ValueError("Input index must not contain NaT")
    if not index.is_monotonic_increasing:
        raise ValueError("Input index must be sorted in chronological order")
    if len(index) == 0:
        return pd.DatetimeIndex([]), np.empty(0, dtype=np.int64)

    buckets = index.floor(f"{PREDICTION_WINDOW_SECONDS}s")
    bucket_ns = buckets.asi8
    first_positions = np.flatnonzero(
        np.r_[True, bucket_ns[1:] != bucket_ns[:-1]]
    )
    available_starts = buckets[first_positions]

    if window_starts is None:
        return available_starts, first_positions

    requested_starts = pd.DatetimeIndex(window_starts)
    if requested_starts.hasnans:
        raise ValueError("Requested window starts must not contain NaT")
    requested_ns = requested_starts.asi8
    selected = np.searchsorted(available_starts.asi8, requested_ns)
    if np.any(selected >= len(available_starts)) or np.any(
        available_starts.asi8[selected] != requested_ns
    ):
        raise ValueError("A requested prediction window is missing from this session")
    return requested_starts, first_positions[selected]


def extract_window_features(
    frame: pd.DataFrame,
    history_seconds: int,
    *,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None = None,
) -> pd.DataFrame:
    """Extract robust trailing-window features at each 10-second bin's first sample.

    Only samples at or before each endpoint are used. The caller passes a single
    session at a time, so rolling history cannot cross session boundaries.
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Feature extraction requires a DatetimeIndex")
    if history_seconds not in HISTORY_HORIZONS_SECONDS:
        raise ValueError(f"Unsupported history horizon: {history_seconds}")
    required = {"HR", "IBI_duration", "EDA", "Temperature"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing signal columns: {sorted(missing)}")

    starts, endpoint_positions = _window_positions(frame.index, window_starts)
    columns = feature_columns(history_seconds)
    if len(starts) == 0:
        return pd.DataFrame(index=starts, columns=columns, dtype=np.float32)

    timestamp_ns = frame.index.asi8
    endpoints_ns = timestamp_ns[endpoint_positions]
    history_ns = history_seconds * 1_000_000_000
    midpoint_offset_ns = history_ns // 2
    signal_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for signal in SIGNAL_LIMITS:
        values = _numeric_column(frame, signal)
        mask = np.isfinite(values)
        signal_data[signal] = (timestamp_ns[mask], values[mask])

    ibi_dt = pd.to_numeric(
        frame["IBI_dt"] if "IBI_dt" in frame.columns else pd.Series(np.nan, index=frame.index),
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    ibi_duration = _numeric_column(frame, "IBI_duration")
    ibi_dt_valid = np.isfinite(ibi_dt) & (ibi_dt > 0) & (ibi_dt <= 2.5)
    ibi_duration_valid = np.isfinite(ibi_duration)
    ibi_contiguous = (
        ibi_dt_valid
        & ibi_duration_valid
        & (np.abs(ibi_dt - ibi_duration) <= 0.25)
    )
    ibi_times_ns = timestamp_ns[ibi_contiguous]
    ibi_values = ibi_duration[ibi_contiguous]

    feature_values: dict[str, list[float]] = {column: [] for column in columns}
    for endpoint_ns in endpoints_ns:
        lower_ns = endpoint_ns - history_ns
        midpoint_ns = endpoint_ns - midpoint_offset_ns
        for signal, (sample_times_ns, sample_values) in signal_data.items():
            left = np.searchsorted(sample_times_ns, lower_ns, side="left")
            right = np.searchsorted(sample_times_ns, endpoint_ns, side="right")
            values = sample_values[left:right]
            times = sample_times_ns[left:right]
            suffix = f"{history_seconds}s"
            prefix = f"{signal}_"
            feature_values[f"{prefix}valid_count_{suffix}"].append(float(len(values)))

            if len(values):
                p10, q25, median, q75, p90 = np.quantile(
                    values,
                    (0.10, 0.25, 0.50, 0.75, 0.90),
                )
                feature_values[f"{prefix}median_{suffix}"].append(float(median))
                feature_values[f"{prefix}iqr_{suffix}"].append(float(q75 - q25))
                feature_values[f"{prefix}p10_p90_{suffix}"].append(float(p90 - p10))
                early = values[times < midpoint_ns]
                late = values[times >= midpoint_ns]
                trend = float(np.median(late) - np.median(early)) if len(early) and len(late) else np.nan
                feature_values[f"{prefix}trend_{suffix}"].append(trend)
            else:
                for stat in ("median", "iqr", "p10_p90", "trend"):
                    feature_values[f"{prefix}{stat}_{suffix}"].append(np.nan)

        ibi_left = np.searchsorted(ibi_times_ns, lower_ns, side="left")
        ibi_right = np.searchsorted(ibi_times_ns, endpoint_ns, side="right")
        ibi_window = ibi_values[ibi_left:ibi_right]
        ibi_window_times = ibi_times_ns[ibi_left:ibi_right]
        rmssd = np.nan
        if len(ibi_window) >= 3:
            adjacent_event = np.diff(ibi_window_times) <= 2_500_000_000
            successive_differences = np.diff(ibi_window)
            valid_differences = successive_differences[adjacent_event]
            if len(valid_differences) >= 2:
                rmssd = float(np.sqrt(np.mean(np.square(valid_differences))) * 1000.0)
        feature_values[f"IBI_rmssd_ms_{history_seconds}s"].append(rmssd)

    return pd.DataFrame(feature_values, index=starts, columns=columns, dtype=np.float32)


class BaselineModel(ADM_Base):
    """ADM wrapper for the ONNX decision-tree baseline."""

    def load_model(self, onnx_file: pathlib.Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        try:
            self.history_seconds = int(metadata["history_seconds"])
            self.class_labels = tuple(json.loads(metadata["class_labels"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("ONNX model is missing baseline metadata") from error
        if self.class_labels != CLASS_LABELS:
            raise ValueError(f"Unexpected class labels in ONNX model: {self.class_labels}")
        self.input_name = self.session.get_inputs()[0].name

    def run(self, input: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(input, pd.DataFrame):
            raise TypeError("Model input must be a pandas DataFrame")
        if not isinstance(input.index, pd.DatetimeIndex):
            raise TypeError("Model input must have a DatetimeIndex")
        if input.empty:
            return pd.DataFrame(
                {"Activity": pd.Series(index=input.index, dtype="string")},
                index=input.index,
            )

        features = extract_window_features(input, self.history_seconds)
        if features.empty:
            raise ValueError("No prediction windows could be extracted from the input")
        window_ids = self.session.run(
            None,
            {self.input_name: features.to_numpy(dtype=np.float32)},
        )[0]
        window_labels = np.asarray(
            [self.class_labels[int(class_id)] for class_id in window_ids],
            dtype=object,
        )

        buckets = input.index.floor(f"{PREDICTION_WINDOW_SECONDS}s")
        bucket_ns = buckets.asi8
        feature_bucket_ns = features.index.asi8
        row_window_positions = np.searchsorted(feature_bucket_ns, bucket_ns)
        if np.any(row_window_positions >= len(feature_bucket_ns)) or np.any(
            feature_bucket_ns[row_window_positions] != bucket_ns
        ):
            raise RuntimeError("Could not align predictions back to the input timestamps")
        row_labels = window_labels[row_window_positions]
        return pd.DataFrame({"Activity": row_labels}, index=input.index)


def get_model() -> BaselineModel:
    model = BaselineModel()
    model.load_model(pathlib.Path(__file__).with_suffix(".onnx"))
    return model
