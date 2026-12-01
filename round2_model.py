"""Causal and within-window features for the second optimization round."""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd

from adm_base_class import ADM_Base

WINDOW_SECONDS = 10
HORIZONS_SECONDS = (10, 30, 60)
CLASS_LABELS = ("Stress", "Activity", "Rest")
LABEL_TO_ID = {label: index for index, label in enumerate(CLASS_LABELS)}
SIGNAL_LIMITS = {
    "HR": (25.0, 220.0),
    "IBI_duration": (0.25, 2.5),
    "EDA": (0.0, None),
    "Temperature": (15.0, 45.0),
}
SIGNAL_STATS = ("median", "iqr", "p10_p90", "trend", "valid_count")
BASELINE_MIN_COUNTS = {
    "HR": 10,
    "IBI_duration": 10,
    "EDA": 20,
    "Temperature": 20,
}
FEATURE_MODES = (
    "start_60",
    "window_current",
    "rolling_60",
    "rolling_1s",
    "rolling_multiscale",
    "rolling_multiscale_relative",
    "rolling_multiscale_relative_physio",
)


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), np.nan, dtype=np.float64)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    if column in SIGNAL_LIMITS:
        lower, upper = SIGNAL_LIMITS[column]
        valid = np.isfinite(values)
        if lower is not None:
            valid &= values >= lower
        if upper is not None:
            valid &= values <= upper
        values = np.where(valid, values, np.nan)
    else:
        values = np.where(np.isfinite(values), values, np.nan)
    return values


def _layout(
    index: pd.DatetimeIndex,
    *,
    step_seconds: int = WINDOW_SECONDS,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Feature extraction requires a DatetimeIndex")
    if index.hasnans:
        raise ValueError("Input index must not contain NaT")
    if not index.is_monotonic_increasing:
        raise ValueError("Input index must be sorted in chronological order")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be positive")
    if not len(index):
        empty = np.empty(0, dtype=np.int64)
        return pd.DatetimeIndex([]), empty, empty, empty
    buckets = index.floor(f"{step_seconds}s")
    bucket_ns = buckets.asi8
    first = np.flatnonzero(np.r_[True, bucket_ns[1:] != bucket_ns[:-1]])
    last = np.r_[first[1:] - 1, len(index) - 1]
    return buckets[first], first, last, index.asi8


def _validate_signals(frame: pd.DataFrame, *, require_bvp: bool = False) -> None:
    required = {"HR", "IBI_dt", "IBI_duration", "EDA", "Temperature"}
    if require_bvp:
        required.add("BVP")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing signal columns: {sorted(missing)}")


def _history_features(
    frame: pd.DataFrame,
    history_seconds: int,
    *,
    endpoint: str,
    step_seconds: int = WINDOW_SECONDS,
) -> pd.DataFrame:
    if history_seconds not in HORIZONS_SECONDS:
        raise ValueError(f"Unsupported history horizon: {history_seconds}")
    if endpoint not in ("start", "end"):
        raise ValueError(f"Unknown endpoint: {endpoint}")
    _validate_signals(frame)
    starts, first, last, timestamps_ns = _layout(
        frame.index,
        step_seconds=step_seconds,
    )
    columns = [
        f"{signal}_{stat}_{history_seconds}s"
        for signal in SIGNAL_LIMITS
        for stat in SIGNAL_STATS
    ] + [f"IBI_rmssd_ms_{history_seconds}s"]
    if not len(starts):
        return pd.DataFrame(index=starts, columns=columns, dtype=np.float32)

    positions = first if endpoint == "start" else last
    endpoints_ns = timestamps_ns[positions]
    history_ns = history_seconds * 1_000_000_000
    midpoint_offset_ns = history_ns // 2
    signal_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for signal in SIGNAL_LIMITS:
        values = _numeric_column(frame, signal)
        valid = np.isfinite(values)
        signal_data[signal] = (timestamps_ns[valid], values[valid])

    ibi_dt = _numeric_column(frame, "IBI_dt")
    ibi_duration = _numeric_column(frame, "IBI_duration")
    valid_ibi = (
        np.isfinite(ibi_dt)
        & (ibi_dt > 0)
        & (ibi_dt <= 2.5)
        & np.isfinite(ibi_duration)
        & (np.abs(ibi_dt - ibi_duration) <= 0.25)
    )
    ibi_times_ns = timestamps_ns[valid_ibi]
    ibi_values = ibi_duration[valid_ibi]
    values_by_column: dict[str, list[float]] = {column: [] for column in columns}

    for endpoint_ns in endpoints_ns:
        lower_ns = endpoint_ns - history_ns
        midpoint_ns = endpoint_ns - midpoint_offset_ns
        suffix = f"{history_seconds}s"
        for signal, (sample_times_ns, sample_values) in signal_data.items():
            left = np.searchsorted(sample_times_ns, lower_ns, side="left")
            right = np.searchsorted(sample_times_ns, endpoint_ns, side="right")
            values = sample_values[left:right]
            times = sample_times_ns[left:right]
            prefix = f"{signal}_"
            values_by_column[f"{prefix}valid_count_{suffix}"].append(float(len(values)))
            if len(values):
                p10, q25, median, q75, p90 = np.quantile(
                    values,
                    (0.10, 0.25, 0.50, 0.75, 0.90),
                )
                early = values[times < midpoint_ns]
                late = values[times >= midpoint_ns]
                trend = (
                    float(np.median(late) - np.median(early))
                    if len(early) and len(late)
                    else np.nan
                )
                values_by_column[f"{prefix}median_{suffix}"].append(float(median))
                values_by_column[f"{prefix}iqr_{suffix}"].append(float(q75 - q25))
                values_by_column[f"{prefix}p10_p90_{suffix}"].append(float(p90 - p10))
                values_by_column[f"{prefix}trend_{suffix}"].append(trend)
            else:
                for stat in ("median", "iqr", "p10_p90", "trend"):
                    values_by_column[f"{prefix}{stat}_{suffix}"].append(np.nan)

        left = np.searchsorted(ibi_times_ns, lower_ns, side="left")
        right = np.searchsorted(ibi_times_ns, endpoint_ns, side="right")
        intervals = ibi_values[left:right]
        interval_times = ibi_times_ns[left:right]
        rmssd = np.nan
        if len(intervals) >= 3:
            adjacent = np.diff(interval_times) <= 2_500_000_000
            differences = np.diff(intervals)[adjacent]
            if len(differences) >= 2:
                rmssd = float(np.sqrt(np.mean(np.square(differences))) * 1000.0)
        values_by_column[f"IBI_rmssd_ms_{suffix}"].append(rmssd)

    return pd.DataFrame(values_by_column, index=starts, columns=columns, dtype=np.float32)


def _window_features(frame: pd.DataFrame) -> pd.DataFrame:
    _validate_signals(frame)
    starts, first, last, timestamps_ns = _layout(frame.index)
    columns = [
        f"{signal}_{stat}_window10s"
        for signal in SIGNAL_LIMITS
        for stat in SIGNAL_STATS
    ] + ["IBI_rmssd_ms_window10s"]
    if not len(starts):
        return pd.DataFrame(index=starts, columns=columns, dtype=np.float32)

    signal_arrays = {
        signal: _numeric_column(frame, signal) for signal in SIGNAL_LIMITS
    }
    ibi_dt = _numeric_column(frame, "IBI_dt")
    ibi_duration = _numeric_column(frame, "IBI_duration")
    valid_ibi = (
        np.isfinite(ibi_dt)
        & (ibi_dt > 0)
        & (ibi_dt <= 2.5)
        & np.isfinite(ibi_duration)
        & (np.abs(ibi_dt - ibi_duration) <= 0.25)
    )
    values_by_column: dict[str, list[float]] = {column: [] for column in columns}
    for begin, end in zip(first, last + 1):
        times = timestamps_ns[begin:end]
        midpoint = times[0] + (WINDOW_SECONDS * 1_000_000_000) // 2
        for signal, array in signal_arrays.items():
            values = array[begin:end]
            valid = np.isfinite(values)
            values = values[valid]
            sample_times = times[valid]
            prefix = f"{signal}_"
            suffix = "window10s"
            values_by_column[f"{prefix}valid_count_{suffix}"].append(float(len(values)))
            if len(values):
                p10, q25, median, q75, p90 = np.quantile(
                    values,
                    (0.10, 0.25, 0.50, 0.75, 0.90),
                )
                early = values[sample_times < midpoint]
                late = values[sample_times >= midpoint]
                trend = (
                    float(np.median(late) - np.median(early))
                    if len(early) and len(late)
                    else np.nan
                )
                values_by_column[f"{prefix}median_{suffix}"].append(float(median))
                values_by_column[f"{prefix}iqr_{suffix}"].append(float(q75 - q25))
                values_by_column[f"{prefix}p10_p90_{suffix}"].append(float(p90 - p10))
                values_by_column[f"{prefix}trend_{suffix}"].append(trend)
            else:
                for stat in ("median", "iqr", "p10_p90", "trend"):
                    values_by_column[f"{prefix}{stat}_{suffix}"].append(np.nan)

        window_ibi = valid_ibi[begin:end]
        intervals = ibi_duration[begin:end][window_ibi]
        interval_times = times[window_ibi]
        rmssd = np.nan
        if len(intervals) >= 3:
            adjacent = np.diff(interval_times) <= 2_500_000_000
            differences = np.diff(intervals)[adjacent]
            if len(differences) >= 2:
                rmssd = float(np.sqrt(np.mean(np.square(differences))) * 1000.0)
        values_by_column["IBI_rmssd_ms_window10s"].append(rmssd)
    return pd.DataFrame(values_by_column, index=starts, columns=columns, dtype=np.float32)


def _causal_relative(
    frame: pd.DataFrame,
    absolute: pd.DataFrame,
    horizons: Sequence[int],
    endpoints_ns: np.ndarray,
) -> pd.DataFrame:
    timestamps_ns = frame.index.asi8
    values_by_column: dict[str, np.ndarray] = {}
    for signal, min_count in BASELINE_MIN_COUNTS.items():
        values = _numeric_column(frame, signal)
        valid = np.isfinite(values)
        sample_times_ns = timestamps_ns[valid]
        sample_values = values[valid]
        running_median = (
            pd.Series(sample_values)
            .expanding(min_periods=min_count)
            .median()
            .to_numpy(dtype=np.float64)
            if len(sample_values)
            else np.empty(0, dtype=np.float64)
        )
        previous = np.searchsorted(sample_times_ns, endpoints_ns, side="left") - 1
        baseline = np.full(len(endpoints_ns), np.nan, dtype=np.float64)
        enough_history = previous >= min_count - 1
        baseline[enough_history] = running_median[previous[enough_history]]
        for horizon in horizons:
            column = f"{signal}_median_{horizon}s"
            values_by_column[f"{signal}_relative_median_{horizon}s"] = (
                absolute[column].to_numpy(dtype=np.float64) - baseline
            )
    return pd.DataFrame(values_by_column, index=absolute.index, dtype=np.float32)


def _per_second_means(
    frame: pd.DataFrame,
    signal: str,
) -> tuple[np.ndarray, np.ndarray]:
    values = _numeric_column(frame, signal)
    valid = np.isfinite(values)
    seconds = frame.index.asi8[valid] // 1_000_000_000
    sample_values = values[valid]
    if not len(seconds):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    unique_seconds, first, counts = np.unique(
        seconds,
        return_index=True,
        return_counts=True,
    )
    sums = np.add.reduceat(sample_values, first)
    return unique_seconds, sums / counts


def _physiology_features(
    frame: pd.DataFrame,
    absolute: pd.DataFrame,
    endpoints_ns: np.ndarray,
) -> pd.DataFrame:
    _validate_signals(frame, require_bvp=True)
    starts, first, last, timestamps_ns = _layout(frame.index)
    bvp = _numeric_column(frame, "BVP")
    bvp_columns = (
        "BVP_std_window10s",
        "BVP_iqr_window10s",
        "BVP_p10_p90_window10s",
        "BVP_mean_abs_diff_window10s",
        "BVP_valid_fraction_window10s",
    )
    values: dict[str, list[float]] = {column: [] for column in bvp_columns}
    for begin, end in zip(first, last + 1):
        segment = bvp[begin:end]
        valid = np.isfinite(segment)
        segment = segment[valid]
        values["BVP_valid_fraction_window10s"].append(
            float(valid.sum() / max(1, end - begin))
        )
        if len(segment):
            p10, q25, q75, p90 = np.quantile(segment, (0.10, 0.25, 0.75, 0.90))
            values["BVP_std_window10s"].append(float(np.std(segment)))
            values["BVP_iqr_window10s"].append(float(q75 - q25))
            values["BVP_p10_p90_window10s"].append(float(p90 - p10))
            values["BVP_mean_abs_diff_window10s"].append(
                float(np.mean(np.abs(np.diff(segment)))) if len(segment) > 1 else np.nan
            )
        else:
            for column in bvp_columns[:-1]:
                values[column].append(np.nan)

    result = pd.DataFrame(values, index=starts, dtype=np.float32)
    second_data = {
        signal: _per_second_means(frame, signal)
        for signal in ("HR", "EDA", "Temperature")
    }
    pairs = (("HR", "EDA"), ("HR", "Temperature"), ("EDA", "Temperature"))
    for left_name, right_name in pairs:
        left_seconds, left_values = second_data[left_name]
        right_seconds, right_values = second_data[right_name]
        corr_values = []
        for endpoint_ns in endpoints_ns:
            end_second = endpoint_ns // 1_000_000_000
            begin_second = (endpoint_ns - 60_000_000_000) // 1_000_000_000
            left = np.searchsorted(left_seconds, (begin_second, end_second + 1))
            right = np.searchsorted(right_seconds, (begin_second, end_second + 1))
            common, left_positions, right_positions = np.intersect1d(
                left_seconds[left[0] : left[1]],
                right_seconds[right[0] : right[1]],
                return_indices=True,
            )
            x = left_values[left[0] : left[1]][left_positions]
            y = right_values[right[0] : right[1]][right_positions]
            if len(common) >= 5 and np.std(x) > 0 and np.std(y) > 0:
                corr_values.append(float(np.corrcoef(x, y)[0, 1]))
            else:
                corr_values.append(np.nan)
        result[f"{left_name}_{right_name}_corr_60s"] = np.asarray(
            corr_values,
            dtype=np.float32,
        )

    for signal in SIGNAL_LIMITS:
        result[f"{signal}_change_10s_60s"] = (
            absolute[f"{signal}_median_10s"].to_numpy(dtype=np.float32)
            - absolute[f"{signal}_median_60s"].to_numpy(dtype=np.float32)
        )
    return result


def build_feature_bundle(
    frame: pd.DataFrame,
    feature_modes: Sequence[str] = FEATURE_MODES,
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Build requested variants while sharing rolling windows and conversions."""
    unknown = set(feature_modes).difference(FEATURE_MODES)
    if unknown:
        raise ValueError(f"Unknown feature modes: {sorted(unknown)}")
    _, _, last, timestamps_ns = _layout(frame.index)
    result: dict[str, pd.DataFrame] = {}
    timings: dict[str, float] = {}
    requested = set(feature_modes)

    if "start_60" in requested:
        started = time.perf_counter()
        result["start_60"] = _history_features(frame, 60, endpoint="start")
        timings["start_60"] = time.perf_counter() - started
    if "window_current" in requested:
        started = time.perf_counter()
        result["window_current"] = _window_features(frame)
        timings["window_current"] = time.perf_counter() - started

    rolling_modes = requested.intersection(
        {
            "rolling_60",
            "rolling_multiscale",
            "rolling_multiscale_relative",
            "rolling_multiscale_relative_physio",
        }
    )
    if rolling_modes:
        needed_horizons = HORIZONS_SECONDS if len(rolling_modes) > 1 or any(
            mode != "rolling_60" for mode in rolling_modes
        ) else (60,)
        rolling: dict[int, pd.DataFrame] = {}
        horizon_seconds: dict[int, float] = {}
        for horizon in needed_horizons:
            started = time.perf_counter()
            rolling[horizon] = _history_features(frame, horizon, endpoint="end")
            horizon_seconds[horizon] = time.perf_counter() - started
        if "rolling_60" in requested:
            result["rolling_60"] = rolling[60]
            timings["rolling_60"] = horizon_seconds[60]
        multi_requested = requested.intersection(
            {
                "rolling_multiscale",
                "rolling_multiscale_relative",
                "rolling_multiscale_relative_physio",
            }
        )
        if multi_requested:
            absolute = pd.concat(
                [rolling[horizon] for horizon in HORIZONS_SECONDS],
                axis=1,
            )
            multiscale_seconds = sum(horizon_seconds.values())
            if "rolling_multiscale" in requested:
                result["rolling_multiscale"] = absolute
                timings["rolling_multiscale"] = multiscale_seconds
            relative_modes = multi_requested.intersection(
                {
                    "rolling_multiscale_relative",
                    "rolling_multiscale_relative_physio",
                }
            )
            if relative_modes:
                started = time.perf_counter()
                relative = _causal_relative(
                    frame,
                    absolute,
                    HORIZONS_SECONDS,
                    timestamps_ns[last],
                )
                relative_seconds = time.perf_counter() - started
                relative_combined = pd.concat([absolute, relative], axis=1)
                if "rolling_multiscale_relative" in requested:
                    result["rolling_multiscale_relative"] = relative_combined
                    timings["rolling_multiscale_relative"] = (
                        multiscale_seconds + relative_seconds
                    )
                if "rolling_multiscale_relative_physio" in requested:
                    started = time.perf_counter()
                    physiology = _physiology_features(
                        frame,
                        absolute,
                        timestamps_ns[last],
                    )
                    physiology_seconds = time.perf_counter() - started
                    result["rolling_multiscale_relative_physio"] = pd.concat(
                        [relative_combined, physiology],
                        axis=1,
                    )
                    timings["rolling_multiscale_relative_physio"] = (
                        multiscale_seconds + relative_seconds + physiology_seconds
                    )
    return result, timings


def build_features(frame: pd.DataFrame, feature_mode: str) -> pd.DataFrame:
    if feature_mode == "rolling_1s":
        return _history_features(
            frame,
            60,
            endpoint="start",
            step_seconds=1,
        )
    return build_feature_bundle(frame, (feature_mode,))[0][feature_mode]


class Round2Model(ADM_Base):
    """ADM wrapper for a round-2 model using one declared temporal alignment."""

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
            raise ValueError("ONNX model is missing round-2 metadata") from error
        if self.feature_mode not in FEATURE_MODES or self.class_labels != CLASS_LABELS:
            raise ValueError("ONNX metadata contains an unsupported mode or labels")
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
        features = build_features(input, self.feature_mode)
        if list(features.columns) != list(self.columns):
            raise RuntimeError("Runtime features do not match ONNX feature order")
        predicted_ids = self.session.run(
            None,
            {self.input_name: features.to_numpy(dtype=np.float32)},
        )[0]
        labels = np.asarray(
            [self.class_labels[int(class_id)] for class_id in predicted_ids],
            dtype=object,
        )
        step_seconds = 1 if self.feature_mode == "rolling_1s" else WINDOW_SECONDS
        buckets_ns = input.index.floor(f"{step_seconds}s").asi8
        feature_buckets_ns = features.index.asi8
        positions = np.searchsorted(feature_buckets_ns, buckets_ns)
        if np.any(positions >= len(feature_buckets_ns)) or np.any(
            feature_buckets_ns[positions] != buckets_ns
        ):
            raise RuntimeError("Could not align predictions to input timestamps")
        return pd.DataFrame({"Activity": labels[positions]}, index=input.index)


def get_model() -> Round2Model:
    model = Round2Model()
    model.load_model(pathlib.Path(__file__).with_suffix(".onnx"))
    return model
