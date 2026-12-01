"""Self-contained causal features and ADM wrapper for optimization Round 1."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd

from adm_base_class import ADM_Base

PREDICTION_WINDOW_SECONDS = 10
HORIZONS_SECONDS = (10, 30, 60)
CLASS_LABELS = ("Stress", "Activity", "Rest")
ID_TO_LABEL = dict(enumerate(CLASS_LABELS))
LABEL_TO_ID = {label: class_id for class_id, label in ID_TO_LABEL.items()}
SIGNAL_LIMITS = {
    "HR": (25.0, 220.0),
    "IBI_duration": (0.25, 2.5),
    "EDA": (0.0, None),
    "Temperature": (15.0, 45.0),
}
SIGNAL_STATS = ("median", "iqr", "p10_p90", "trend", "valid_count")
FEATURE_MODES = (
    "single_10",
    "single_30",
    "single_60",
    "multiscale",
    "multiscale_relative",
)
BASELINE_MIN_COUNTS = {
    "HR": 10,
    "IBI_duration": 10,
    "EDA": 20,
    "Temperature": 20,
}


def feature_columns(history_seconds: int) -> list[str]:
    if history_seconds not in HORIZONS_SECONDS:
        raise ValueError(f"Unsupported history horizon: {history_seconds}")
    suffix = f"{history_seconds}s"
    columns = [
        f"{signal}_{stat}_{suffix}"
        for signal in SIGNAL_LIMITS
        for stat in SIGNAL_STATS
    ]
    columns.append(f"IBI_rmssd_ms_{suffix}")
    return columns


def feature_set_columns(feature_mode: str) -> list[str]:
    if feature_mode.startswith("single_"):
        try:
            horizon = int(feature_mode.split("_", maxsplit=1)[1])
        except ValueError as error:
            raise ValueError(f"Unknown feature mode: {feature_mode}") from error
        return feature_columns(horizon)
    if feature_mode not in ("multiscale", "multiscale_relative"):
        raise ValueError(f"Unknown feature mode: {feature_mode}")
    columns = [
        column
        for horizon in HORIZONS_SECONDS
        for column in feature_columns(horizon)
    ]
    if feature_mode == "multiscale_relative":
        columns.extend(
            f"{signal}_relative_median_{horizon}s"
            for horizon in HORIZONS_SECONDS
            for signal in SIGNAL_LIMITS
        )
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


def _resolve_windows(
    index: pd.DatetimeIndex,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    if index.hasnans:
        raise ValueError("Input index must not contain NaT")
    if not index.is_monotonic_increasing:
        raise ValueError("Input index must be sorted in chronological order")
    if len(index) == 0:
        return pd.DatetimeIndex([]), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    buckets = index.floor(f"{PREDICTION_WINDOW_SECONDS}s")
    bucket_ns = buckets.asi8
    first_positions = np.flatnonzero(np.r_[True, bucket_ns[1:] != bucket_ns[:-1]])
    available_starts = buckets[first_positions]
    if window_starts is None:
        selected_positions = first_positions
        starts = available_starts
    else:
        starts = pd.DatetimeIndex(window_starts)
        if starts.hasnans:
            raise ValueError("Requested window starts must not contain NaT")
        requested_ns = starts.asi8
        selected = np.searchsorted(available_starts.asi8, requested_ns)
        if np.any(selected >= len(available_starts)) or np.any(
            available_starts.asi8[selected] != requested_ns
        ):
            raise ValueError("A requested prediction window is missing from this session")
        selected_positions = first_positions[selected]
    return starts, selected_positions, index.asi8[selected_positions]


def _absolute_features(
    frame: pd.DataFrame,
    history_seconds: int,
    *,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None = None,
) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Feature extraction requires a DatetimeIndex")
    if history_seconds not in HORIZONS_SECONDS:
        raise ValueError(f"Unsupported history horizon: {history_seconds}")
    required = {"HR", "IBI_duration", "EDA", "Temperature"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing signal columns: {sorted(missing)}")

    starts, _, endpoints_ns = _resolve_windows(frame.index, window_starts)
    columns = feature_columns(history_seconds)
    if not len(starts):
        return pd.DataFrame(index=starts, columns=columns, dtype=np.float32)

    timestamps_ns = frame.index.asi8
    history_ns = history_seconds * 1_000_000_000
    midpoint_offset_ns = history_ns // 2
    signal_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for signal in SIGNAL_LIMITS:
        values = _numeric_column(frame, signal)
        mask = np.isfinite(values)
        signal_data[signal] = (timestamps_ns[mask], values[mask])

    ibi_dt = pd.to_numeric(
        frame["IBI_dt"]
        if "IBI_dt" in frame.columns
        else pd.Series(np.nan, index=frame.index),
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    ibi_duration = _numeric_column(frame, "IBI_duration")
    contiguous = (
        np.isfinite(ibi_dt)
        & (ibi_dt > 0)
        & (ibi_dt <= 2.5)
        & np.isfinite(ibi_duration)
        & (np.abs(ibi_dt - ibi_duration) <= 0.25)
    )
    ibi_times_ns = timestamps_ns[contiguous]
    ibi_values = ibi_duration[contiguous]

    values_by_feature: dict[str, list[float]] = {column: [] for column in columns}
    for endpoint_ns in endpoints_ns:
        lower_ns = endpoint_ns - history_ns
        midpoint_ns = endpoint_ns - midpoint_offset_ns
        for signal, (sample_times_ns, sample_values) in signal_data.items():
            left = np.searchsorted(sample_times_ns, lower_ns, side="left")
            right = np.searchsorted(sample_times_ns, endpoint_ns, side="right")
            values = sample_values[left:right]
            times = sample_times_ns[left:right]
            prefix = f"{signal}_"
            suffix = f"{history_seconds}s"
            values_by_feature[f"{prefix}valid_count_{suffix}"].append(float(len(values)))
            if len(values):
                p10, q25, median, q75, p90 = np.quantile(
                    values,
                    (0.10, 0.25, 0.50, 0.75, 0.90),
                )
                early = values[times < midpoint_ns]
                late = values[times >= midpoint_ns]
                trend = float(np.median(late) - np.median(early)) if len(early) and len(late) else np.nan
                values_by_feature[f"{prefix}median_{suffix}"].append(float(median))
                values_by_feature[f"{prefix}iqr_{suffix}"].append(float(q75 - q25))
                values_by_feature[f"{prefix}p10_p90_{suffix}"].append(float(p90 - p10))
                values_by_feature[f"{prefix}trend_{suffix}"].append(trend)
            else:
                for stat in ("median", "iqr", "p10_p90", "trend"):
                    values_by_feature[f"{prefix}{stat}_{suffix}"].append(np.nan)

        left = np.searchsorted(ibi_times_ns, lower_ns, side="left")
        right = np.searchsorted(ibi_times_ns, endpoint_ns, side="right")
        intervals = ibi_values[left:right]
        interval_times = ibi_times_ns[left:right]
        rmssd = np.nan
        if len(intervals) >= 3:
            adjacent_events = np.diff(interval_times) <= 2_500_000_000
            differences = np.diff(intervals)[adjacent_events]
            if len(differences) >= 2:
                rmssd = float(np.sqrt(np.mean(np.square(differences))) * 1000)
        values_by_feature[f"IBI_rmssd_ms_{history_seconds}s"].append(rmssd)

    return pd.DataFrame(
        values_by_feature,
        index=starts,
        columns=columns,
        dtype=np.float32,
    )


def _causal_relative_features(
    frame: pd.DataFrame,
    absolute_features: pd.DataFrame,
    horizons: Sequence[int],
    *,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None = None,
) -> pd.DataFrame:
    starts, _, endpoints_ns = _resolve_windows(frame.index, window_starts)
    timestamps_ns = frame.index.asi8
    result: dict[str, np.ndarray] = {}
    for signal, min_count in BASELINE_MIN_COUNTS.items():
        values = _numeric_column(frame, signal)
        valid = np.isfinite(values)
        sample_times_ns = timestamps_ns[valid]
        sample_values = values[valid]
        if len(sample_values):
            expanding_median = (
                pd.Series(sample_values)
                .expanding(min_periods=min_count)
                .median()
                .to_numpy(dtype=np.float64)
            )
        else:
            expanding_median = np.empty(0, dtype=np.float64)

        previous_positions = (
            np.searchsorted(sample_times_ns, endpoints_ns, side="left") - 1
        )
        baseline = np.full(len(endpoints_ns), np.nan, dtype=np.float64)
        has_baseline = previous_positions >= min_count - 1
        if has_baseline.any():
            baseline[has_baseline] = expanding_median[previous_positions[has_baseline]]
        for horizon in horizons:
            absolute_column = f"{signal}_median_{horizon}s"
            relative_column = f"{signal}_relative_median_{horizon}s"
            current = absolute_features[absolute_column].to_numpy(dtype=np.float64)
            result[relative_column] = current - baseline
    columns = [
        f"{signal}_relative_median_{horizon}s"
        for horizon in horizons
        for signal in SIGNAL_LIMITS
    ]
    return pd.DataFrame(result, index=starts, columns=columns, dtype=np.float32)


def build_features_for_mode(
    frame: pd.DataFrame,
    feature_mode: str,
    *,
    window_starts: Sequence[pd.Timestamp] | pd.Index | None = None,
) -> pd.DataFrame:
    if feature_mode.startswith("single_"):
        try:
            horizon = int(feature_mode.split("_", maxsplit=1)[1])
        except ValueError as error:
            raise ValueError(f"Unknown feature mode: {feature_mode}") from error
        return _absolute_features(frame, horizon, window_starts=window_starts)
    if feature_mode not in ("multiscale", "multiscale_relative"):
        raise ValueError(f"Unknown feature mode: {feature_mode}")

    components = [
        _absolute_features(frame, horizon, window_starts=window_starts)
        for horizon in HORIZONS_SECONDS
    ]
    absolute = pd.concat(components, axis=1)
    if feature_mode == "multiscale":
        return absolute
    relative = _causal_relative_features(
        frame,
        absolute,
        HORIZONS_SECONDS,
        window_starts=window_starts,
    )
    return pd.concat([absolute, relative], axis=1)[feature_set_columns(feature_mode)]


class OptimizedModel(ADM_Base):
    """ADM wrapper supporting the selected single- or multi-scale model."""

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
            self.feature_mode = metadata["feature_mode"]
            self.class_labels = tuple(json.loads(metadata["class_labels"]))
            self.columns = tuple(json.loads(metadata["feature_columns"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("ONNX model is missing optimization metadata") from error
        if self.feature_mode not in FEATURE_MODES or self.class_labels != CLASS_LABELS:
            raise ValueError("ONNX model metadata contains an unsupported feature mode or labels")
        if self.columns != tuple(feature_set_columns(self.feature_mode)):
            raise ValueError("ONNX model feature order does not match the inference implementation")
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

        features = build_features_for_mode(input, self.feature_mode)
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
        return pd.DataFrame(
            {"Activity": window_labels[row_window_positions]},
            index=input.index,
        )


def get_model() -> OptimizedModel:
    model = OptimizedModel()
    model.load_model(pathlib.Path(__file__).with_suffix(".onnx"))
    return model
