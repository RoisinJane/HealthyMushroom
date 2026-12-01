"""Fast causal rolling features and ADM wrapper for the final optimization round."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import onnxruntime as ort
import pandas as pd

from adm_base_class import ADM_Base

CLASS_LABELS = ("Stress", "Activity", "Rest")
HORIZONS = (10, 30, 60)
SIGNAL_LIMITS = {
    "HR": (25.0, 220.0),
    "IBI_duration": (0.25, 2.5),
    "EDA": (0.0, None),
    "Temperature": (15.0, 45.0),
}
FEATURE_MODES = (
    "fast_multiscale",
    "fast_multiscale_relative",
    "fast_multiscale_relative_physio",
)


def _signal_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(f"Missing signal column: {column}")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    if column in SIGNAL_LIMITS:
        lower, upper = SIGNAL_LIMITS[column]
        valid = np.isfinite(values)
        if lower is not None:
            valid &= values >= lower
        if upper is not None:
            valid &= values <= upper
        values = np.where(valid, values, np.nan)
    return np.where(np.isfinite(values), values, np.nan)


def _second_aggregates(
    frame: pd.DataFrame,
    timeline_seconds: np.ndarray,
    signal: str,
) -> dict[str, np.ndarray]:
    values = _signal_values(frame, signal)
    seconds = frame.index.as_unit("ns").asi8 // 1_000_000_000
    valid = np.isfinite(values)
    positions = seconds[valid] - timeline_seconds[0]
    samples = values[valid]
    size = len(timeline_seconds)
    counts = np.bincount(positions, minlength=size).astype(np.float64)
    sums = np.bincount(positions, weights=samples, minlength=size)
    sums_squared = np.bincount(positions, weights=samples * samples, minlength=size)
    minimum = np.full(size, np.inf, dtype=np.float64)
    maximum = np.full(size, -np.inf, dtype=np.float64)
    np.minimum.at(minimum, positions, samples)
    np.maximum.at(maximum, positions, samples)
    mean = np.full(size, np.nan, dtype=np.float64)
    variance = np.full(size, np.nan, dtype=np.float64)
    present = counts > 0
    mean[present] = sums[present] / counts[present]
    variance[present] = np.maximum(
        0.0,
        sums_squared[present] / counts[present] - mean[present] ** 2,
    )
    minimum[~present] = np.nan
    maximum[~present] = np.nan
    return {
        "mean": mean,
        "std": np.sqrt(variance),
        "min": minimum,
        "max": maximum,
        "range": maximum - minimum,
    }


def _sparse_extreme(values: np.ndarray, *, minimum: bool) -> list[np.ndarray]:
    operation = np.minimum if minimum else np.maximum
    table = [values]
    width = 1
    while width * 2 <= len(values):
        previous = table[-1]
        table.append(operation(previous[:-width], previous[width:]))
        width *= 2
    return table


def _query_extreme(
    table: list[np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
    *,
    minimum: bool,
) -> np.ndarray:
    result = np.full(len(left), np.nan, dtype=np.float64)
    valid = right > left
    if not valid.any():
        return result
    widths = right[valid] - left[valid]
    levels = np.floor(np.log2(widths)).astype(np.int64)
    offsets = 1 << levels
    operation = np.minimum if minimum else np.maximum
    result[valid] = operation(
        np.asarray(
            [table[level][begin] for level, begin in zip(levels, left[valid])]
        ),
        np.asarray(
            [
                table[level][end - offset]
                for level, end, offset in zip(levels, right[valid], offsets)
            ]
        ),
    )
    return result


def _intervals(
    endpoints_ns: np.ndarray,
    horizon_seconds: int,
    timeline_start: int,
    timeline_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    endpoint_seconds = endpoints_ns // 1_000_000_000
    lower_ns = endpoints_ns - horizon_seconds * 1_000_000_000
    left = -np.floor_divide(-lower_ns, 1_000_000_000) - timeline_start
    right = endpoint_seconds.astype(np.int64) - timeline_start + 1
    return np.clip(left, 0, timeline_length), np.clip(right, 0, timeline_length)


def _range_mean(
    prefix_sum: np.ndarray,
    prefix_count: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    totals = prefix_sum[right] - prefix_sum[left]
    counts = prefix_count[right] - prefix_count[left]
    result = np.full(len(left), np.nan, dtype=np.float64)
    valid = counts > 0
    result[valid] = totals[valid] / counts[valid]
    return result


def _rolling_statistics(
    values: np.ndarray,
    endpoints_ns: np.ndarray,
    timeline_start: int,
    horizons: tuple[int, ...],
    prefix_sum: np.ndarray | None = None,
    prefix_squared: np.ndarray | None = None,
    prefix_count: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    valid = np.isfinite(values)
    clean = np.where(valid, values, 0.0)
    if prefix_sum is None:
        prefix_sum = np.r_[0.0, np.cumsum(clean, dtype=np.float64)]
    if prefix_squared is None:
        prefix_squared = np.r_[0.0, np.cumsum(clean * clean, dtype=np.float64)]
    if prefix_count is None:
        prefix_count = np.r_[0, np.cumsum(valid, dtype=np.int64)]
    minimum_table = _sparse_extreme(
        np.where(valid, values, np.inf),
        minimum=True,
    )
    maximum_table = _sparse_extreme(
        np.where(valid, values, -np.inf),
        minimum=False,
    )
    result: dict[str, np.ndarray] = {}
    length = len(values)
    for horizon in horizons:
        left, right = _intervals(
            endpoints_ns,
            horizon,
            timeline_start,
            length,
        )
        total = prefix_sum[right] - prefix_sum[left]
        total_squared = prefix_squared[right] - prefix_squared[left]
        count = prefix_count[right] - prefix_count[left]
        mean = np.full(len(left), np.nan, dtype=np.float64)
        std = np.full(len(left), np.nan, dtype=np.float64)
        present = count > 0
        mean[present] = total[present] / count[present]
        std[present] = np.sqrt(
            np.maximum(
                0.0,
                total_squared[present] / count[present] - mean[present] ** 2,
            )
        )
        minimum = _query_extreme(minimum_table, left, right, minimum=True)
        maximum = _query_extreme(maximum_table, left, right, minimum=False)
        minimum[~present] = np.nan
        maximum[~present] = np.nan
        midpoint_ns = endpoints_ns - (horizon * 1_000_000_000) // 2
        midpoint = -np.floor_divide(-midpoint_ns, 1_000_000_000) - timeline_start
        midpoint = np.clip(midpoint, left, right)
        early = _range_mean(prefix_sum, prefix_count, left, midpoint)
        late = _range_mean(prefix_sum, prefix_count, midpoint, right)
        result[f"mean_{horizon}s"] = mean
        result[f"std_{horizon}s"] = std
        result[f"min_{horizon}s"] = minimum
        result[f"max_{horizon}s"] = maximum
        result[f"range_{horizon}s"] = maximum - minimum
        result[f"trend_{horizon}s"] = late - early
    return result


def _ibi_rmssd(
    frame: pd.DataFrame,
    endpoints_ns: np.ndarray,
) -> dict[str, np.ndarray]:
    durations = _signal_values(frame, "IBI_duration")
    ibi_dt = pd.to_numeric(frame.get("IBI_dt"), errors="coerce").to_numpy(
        dtype=np.float64
    )
    times = frame.index.as_unit("ns").asi8
    valid = (
        np.isfinite(durations)
        & np.isfinite(ibi_dt)
        & (ibi_dt > 0)
        & (ibi_dt <= 2.5)
        & (np.abs(ibi_dt - durations) <= 0.25)
    )
    times = times[valid]
    durations = durations[valid]
    if len(durations) < 2:
        return {
            f"IBI_rmssd_ms_{horizon}s": np.full(len(endpoints_ns), np.nan)
            for horizon in HORIZONS
        }
    differences = np.diff(durations)
    pair_times = times[1:]
    adjacent = np.diff(times) <= 2_500_000_000
    pair_times = pair_times[adjacent]
    squared = differences[adjacent] ** 2
    order = np.argsort(pair_times)
    pair_times = pair_times[order]
    squared = squared[order]
    prefix_sum = np.r_[0.0, np.cumsum(squared)]
    result = {}
    for horizon in HORIZONS:
        lower = endpoints_ns - horizon * 1_000_000_000
        left = np.searchsorted(pair_times, lower, side="left")
        right = np.searchsorted(pair_times, endpoints_ns, side="right")
        count = right - left
        values = np.full(len(endpoints_ns), np.nan, dtype=np.float64)
        valid_count = count >= 2
        values[valid_count] = np.sqrt(
            (prefix_sum[right[valid_count]] - prefix_sum[left[valid_count]])
            / count[valid_count]
        ) * 1000.0
        result[f"IBI_rmssd_ms_{horizon}s"] = values
    return result


def _ewma_before(values: np.ndarray, alpha: float = 1.0 - np.exp(-1 / 60)) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    state = np.nan
    for position, value in enumerate(values):
        result[position] = state
        if np.isfinite(value):
            state = value if not np.isfinite(state) else alpha * value + (1 - alpha) * state
    return result


def build_fast_features(
    frame: pd.DataFrame,
    feature_mode: str,
) -> pd.DataFrame:
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown round-3 feature mode: {feature_mode}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Feature extraction requires a DatetimeIndex")
    if frame.index.hasnans or not frame.index.is_monotonic_increasing:
        raise ValueError("Input index must be valid and sorted chronologically")
    required = {"BVP", "HR", "IBI_dt", "IBI_duration", "EDA", "Temperature"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing signal columns: {sorted(missing)}")
    if frame.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([]))

    starts, first, last = _window_layout(frame.index)
    timestamps_ns = frame.index.as_unit("ns").asi8
    endpoints_ns = timestamps_ns[last]
    seconds = timestamps_ns // 1_000_000_000
    timeline = np.arange(seconds[0], seconds[-1] + 1, dtype=np.int64)
    aggregates = {
        signal: _second_aggregates(frame, timeline, signal)
        for signal in (*SIGNAL_LIMITS, "BVP")
    }
    result: dict[str, np.ndarray] = {}
    for signal in SIGNAL_LIMITS:
        stats = _rolling_statistics(
            aggregates[signal]["mean"],
            endpoints_ns,
            int(timeline[0]),
            HORIZONS,
        )
        result.update(
            {f"{signal}_{name}": values for name, values in stats.items()}
        )
        if feature_mode != "fast_multiscale":
            baseline = _ewma_before(aggregates[signal]["mean"])
            endpoint_positions = (
                endpoints_ns // 1_000_000_000 - int(timeline[0])
            ).astype(np.int64)
            baseline_values = baseline[endpoint_positions]
            for horizon in (10, 60):
                result[f"{signal}_relative_ewma_{horizon}s"] = (
                    stats[f"mean_{horizon}s"] - baseline_values
                )

    result.update(_ibi_rmssd(frame, endpoints_ns))
    bvp_amplitude = aggregates["BVP"]["range"]
    bvp_stats = _rolling_statistics(
        bvp_amplitude,
        endpoints_ns,
        int(timeline[0]),
        HORIZONS,
    )
    for name, values in bvp_stats.items():
        result[f"BVP_amplitude_{name}"] = values
    result["Temperature_change_10s_60s"] = (
        result["Temperature_mean_10s"] - result["Temperature_mean_60s"]
    )
    result["EDA_short_trend"] = result["EDA_trend_10s"]

    if feature_mode == "fast_multiscale_relative_physio":
        pair_stats = (
            ("HR", "EDA"),
            ("HR", "Temperature"),
            ("EDA", "Temperature"),
        )
        for left_name, right_name in pair_stats:
            left_values = aggregates[left_name]["mean"]
            right_values = aggregates[right_name]["mean"]
            paired = np.isfinite(left_values) & np.isfinite(right_values)
            clean_left = np.where(paired, left_values, 0.0)
            clean_right = np.where(paired, right_values, 0.0)
            arrays = {
                "count": paired.astype(np.float64),
                "left": clean_left,
                "right": clean_right,
                "left2": clean_left * clean_left,
                "right2": clean_right * clean_right,
                "product": clean_left * clean_right,
            }
            prefixes = {
                name: np.r_[0.0, np.cumsum(values, dtype=np.float64)]
                for name, values in arrays.items()
            }
            left, right = _intervals(
                endpoints_ns,
                60,
                int(timeline[0]),
                len(timeline),
            )
            n = prefixes["count"][right] - prefixes["count"][left]
            sx = prefixes["left"][right] - prefixes["left"][left]
            sy = prefixes["right"][right] - prefixes["right"][left]
            sxx = prefixes["left2"][right] - prefixes["left2"][left]
            syy = prefixes["right2"][right] - prefixes["right2"][left]
            sxy = prefixes["product"][right] - prefixes["product"][left]
            covariance = sxy - sx * sy / np.maximum(n, 1)
            variance_x = sxx - sx * sx / np.maximum(n, 1)
            variance_y = syy - sy * sy / np.maximum(n, 1)
            denominator = np.sqrt(np.maximum(variance_x, 0) * np.maximum(variance_y, 0))
            correlation = np.full(len(starts), np.nan, dtype=np.float64)
            valid_corr = (n >= 5) & (denominator > 0)
            correlation[valid_corr] = covariance[valid_corr] / denominator[valid_corr]
            result[f"{left_name}_{right_name}_corr_60s"] = np.clip(
                correlation,
                -1.0,
                1.0,
            )
        result["BVP_waveform_std_10s"] = _rolling_statistics(
            aggregates["BVP"]["std"],
            endpoints_ns,
            int(timeline[0]),
            (10,),
        )["mean_10s"]

    return pd.DataFrame(result, index=starts, dtype=np.float32)


def _window_layout(index: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    buckets = index.floor("10s")
    bucket_ns = buckets.asi8
    first = np.flatnonzero(np.r_[True, bucket_ns[1:] != bucket_ns[:-1]])
    last = np.r_[first[1:] - 1, len(index) - 1]
    return buckets[first], first, last


def _postprocess_probabilities(
    probabilities: np.ndarray,
    config: dict[str, object],
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    adjusted = values * np.asarray(config["class_weights"], dtype=np.float64)
    adjusted /= np.maximum(adjusted.sum(axis=1, keepdims=True), 1e-12)
    smoothing = str(config["smoothing"])
    if smoothing == "ewma":
        alpha = float(config["alpha"])
        smoothed = np.empty_like(adjusted)
        previous = None
        for row in range(len(adjusted)):
            previous = adjusted[row] if previous is None else (
                alpha * adjusted[row] + (1 - alpha) * previous
            )
            smoothed[row] = previous
        adjusted = smoothed

    predictions = np.argmax(adjusted, axis=1)
    threshold = config.get("stress_threshold")
    if threshold is not None:
        non_stress = np.argmax(adjusted[:, 1:], axis=1) + 1
        predictions = np.where(adjusted[:, 0] >= float(threshold), 0, non_stress)

    if smoothing == "majority":
        width = int(config["window"])
        smoothed_predictions = predictions.copy()
        for row in range(len(predictions)):
            history = predictions[max(0, row - width + 1) : row + 1]
            counts = np.bincount(history, minlength=len(CLASS_LABELS))
            winners = np.flatnonzero(counts == counts.max())
            smoothed_predictions[row] = (
                predictions[row] if predictions[row] in winners else winners[0]
            )
        predictions = smoothed_predictions
    elif smoothing == "stable":
        margin = float(config["margin"])
        for row in range(1, len(predictions)):
            previous = predictions[row - 1]
            current = predictions[row]
            if current != previous and adjusted[row, current] < adjusted[row, previous] + margin:
                predictions[row] = previous
    return predictions.astype(np.int64)


class Round3Model(ADM_Base):
    """ADM wrapper using fast multiscale features and causal post-processing."""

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
            self.feature_columns = tuple(json.loads(metadata["feature_columns"]))
            self.class_labels = tuple(json.loads(metadata["class_labels"]))
            self.config = json.loads(metadata["postprocess"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("ONNX model is missing round-3 metadata") from error
        if (
            self.feature_mode not in FEATURE_MODES
            or self.class_labels != CLASS_LABELS
        ):
            raise ValueError("ONNX metadata contains unsupported features or labels")
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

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
        features = build_fast_features(input, self.feature_mode)
        if tuple(features.columns) != self.feature_columns:
            raise RuntimeError("Runtime features do not match ONNX feature order")
        raw_outputs = self.session.run(
            None,
            {self.input_name: features.to_numpy(dtype=np.float32)},
        )
        probabilities = next(
            (
                np.asarray(output)
                for output in raw_outputs
                if np.asarray(output).ndim == 2
                and np.asarray(output).shape[1] == len(CLASS_LABELS)
            ),
            None,
        )
        if probabilities is None:
            raise RuntimeError("ONNX model did not return a three-class probability matrix")
        predictions = _postprocess_probabilities(probabilities, self.config)
        labels = np.asarray(CLASS_LABELS, dtype=object)[predictions]
        feature_buckets = features.index.asi8
        input_buckets = input.index.floor("10s").asi8
        positions = np.searchsorted(feature_buckets, input_buckets)
        if np.any(positions >= len(feature_buckets)) or np.any(
            feature_buckets[positions] != input_buckets
        ):
            raise RuntimeError("Could not align predictions to input timestamps")
        return pd.DataFrame({"Activity": labels[positions]}, index=input.index)


def get_model() -> Round3Model:
    model = Round3Model()
    model.load_model(pathlib.Path(__file__).with_suffix(".onnx"))
    return model
