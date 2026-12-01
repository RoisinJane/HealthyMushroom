"""Single-file ADM wrapper for Round 4 models and two-graph soft voting."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import onnxruntime as ort
import pandas as pd

from adm_base_class import ADM_Base

CLASS_LABELS = ("Stress", "Activity", "Rest")
R2_LIMITS = {
    "HR": (25.0, 220.0),
    "IBI_duration": (0.25, 2.5),
    "EDA": (0.0, None),
    "Temperature": (15.0, 45.0),
}
R2_STATS = ("median", "iqr", "p10_p90", "trend", "valid_count")
HORIZONS = (10, 30, 60)
FAST_LIMITS = R2_LIMITS


def _numeric(frame: pd.DataFrame, column: str, limits: dict) -> np.ndarray:
    if column not in frame:
        return np.full(len(frame), np.nan, dtype=np.float64)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    if column in limits:
        lower, upper = limits[column]
        valid = np.isfinite(values)
        if lower is not None:
            valid &= values >= lower
        if upper is not None:
            valid &= values <= upper
        values = np.where(valid, values, np.nan)
    return np.where(np.isfinite(values), values, np.nan)


def _layout(frame: pd.DataFrame, step: int = 10):
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Input index must be a DatetimeIndex")
    if index.hasnans or not index.is_monotonic_increasing:
        raise ValueError("Input timestamps must be valid and sorted")
    if not len(index):
        empty = np.empty(0, dtype=np.int64)
        return pd.DatetimeIndex([]), empty, empty, empty
    buckets = index.floor(f"{step}s")
    bucket_ns = buckets.asi8
    first = np.flatnonzero(np.r_[True, bucket_ns[1:] != bucket_ns[:-1]])
    last = np.r_[first[1:] - 1, len(index) - 1]
    return buckets[first], first, last, index.as_unit("ns").asi8


def _r2_history(
    frame: pd.DataFrame,
    history: int,
    endpoint: str,
) -> pd.DataFrame:
    starts, first, last, times_ns = _layout(frame)
    columns = [
        f"{signal}_{stat}_{history}s"
        for signal in R2_LIMITS
        for stat in R2_STATS
    ] + [f"IBI_rmssd_ms_{history}s"]
    if not len(starts):
        return pd.DataFrame(index=starts, columns=columns, dtype=np.float32)
    positions = first if endpoint == "start" else last
    endpoints = times_ns[positions]
    signal_data = {}
    for signal in R2_LIMITS:
        values = _numeric(frame, signal, R2_LIMITS)
        valid = np.isfinite(values)
        signal_data[signal] = (times_ns[valid], values[valid])
    ibi_dt = _numeric(frame, "IBI_dt", R2_LIMITS)
    ibi_duration = _numeric(frame, "IBI_duration", R2_LIMITS)
    valid_ibi = (
        np.isfinite(ibi_dt)
        & (ibi_dt > 0)
        & (ibi_dt <= 2.5)
        & np.isfinite(ibi_duration)
        & (np.abs(ibi_dt - ibi_duration) <= 0.25)
    )
    ibi_times = times_ns[valid_ibi]
    ibi_values = ibi_duration[valid_ibi]
    collected = {column: [] for column in columns}
    duration_ns = history * 1_000_000_000
    for endpoint_ns in endpoints:
        lower = endpoint_ns - duration_ns
        midpoint = endpoint_ns - duration_ns // 2
        suffix = f"{history}s"
        for signal, (sample_times, sample_values) in signal_data.items():
            left = np.searchsorted(sample_times, lower, side="left")
            right = np.searchsorted(sample_times, endpoint_ns, side="right")
            values = sample_values[left:right]
            sample_time = sample_times[left:right]
            prefix = f"{signal}_"
            collected[f"{prefix}valid_count_{suffix}"].append(float(len(values)))
            if len(values):
                p10, q25, median, q75, p90 = np.quantile(
                    values,
                    (0.10, 0.25, 0.50, 0.75, 0.90),
                )
                early = values[sample_time < midpoint]
                late = values[sample_time >= midpoint]
                trend = (
                    float(np.median(late) - np.median(early))
                    if len(early) and len(late)
                    else np.nan
                )
                collected[f"{prefix}median_{suffix}"].append(float(median))
                collected[f"{prefix}iqr_{suffix}"].append(float(q75 - q25))
                collected[f"{prefix}p10_p90_{suffix}"].append(float(p90 - p10))
                collected[f"{prefix}trend_{suffix}"].append(trend)
            else:
                for stat in ("median", "iqr", "p10_p90", "trend"):
                    collected[f"{prefix}{stat}_{suffix}"].append(np.nan)
        left = np.searchsorted(ibi_times, lower, side="left")
        right = np.searchsorted(ibi_times, endpoint_ns, side="right")
        intervals = ibi_values[left:right]
        interval_times = ibi_times[left:right]
        rmssd = np.nan
        if len(intervals) >= 3:
            adjacent = np.diff(interval_times) <= 2_500_000_000
            differences = np.diff(intervals)[adjacent]
            if len(differences) >= 2:
                rmssd = float(np.sqrt(np.mean(np.square(differences))) * 1000.0)
        collected[f"IBI_rmssd_ms_{suffix}"].append(rmssd)
    return pd.DataFrame(collected, index=starts, columns=columns, dtype=np.float32)


def _r2_relative(
    frame: pd.DataFrame,
    absolute: pd.DataFrame,
    endpoints_ns: np.ndarray,
) -> pd.DataFrame:
    times_ns = frame.index.as_unit("ns").asi8
    result = {}
    min_counts = {"HR": 10, "IBI_duration": 10, "EDA": 20, "Temperature": 20}
    for signal, minimum in min_counts.items():
        values = _numeric(frame, signal, R2_LIMITS)
        valid = np.isfinite(values)
        sample_times, sample_values = times_ns[valid], values[valid]
        running = (
            pd.Series(sample_values)
            .expanding(min_periods=minimum)
            .median()
            .to_numpy(dtype=np.float64)
            if len(sample_values)
            else np.empty(0, dtype=np.float64)
        )
        previous = np.searchsorted(sample_times, endpoints_ns, side="left") - 1
        baseline = np.full(len(endpoints_ns), np.nan)
        enough = previous >= minimum - 1
        baseline[enough] = running[previous[enough]]
        for horizon in HORIZONS:
            column = f"{signal}_median_{horizon}s"
            result[f"{signal}_relative_median_{horizon}s"] = (
                absolute[column].to_numpy(dtype=np.float64) - baseline
            )
    return pd.DataFrame(result, index=absolute.index, dtype=np.float32)


def _r2_per_second(frame: pd.DataFrame, signal: str):
    values = _numeric(frame, signal, R2_LIMITS)
    valid = np.isfinite(values)
    seconds = frame.index.as_unit("ns").asi8[valid] // 1_000_000_000
    sample_values = values[valid]
    if not len(seconds):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    unique, first, counts = np.unique(seconds, return_index=True, return_counts=True)
    return unique, np.add.reduceat(sample_values, first) / counts


def _r2_pairwise_rolling_corr(
    left_seconds: np.ndarray,
    left_values: np.ndarray,
    right_seconds: np.ndarray,
    right_values: np.ndarray,
    endpoints_ns: np.ndarray,
    timeline_start: int,
    timeline_end: int,
) -> np.ndarray:
    size = timeline_end - timeline_start + 1
    left = np.full(size, np.nan, dtype=np.float64)
    right = np.full(size, np.nan, dtype=np.float64)
    if len(left_seconds):
        indices = left_seconds - timeline_start
        left[indices] = left_values
    if len(right_seconds):
        indices = right_seconds - timeline_start
        right[indices] = right_values
    valid = np.isfinite(left) & np.isfinite(right)
    x = np.where(valid, left, 0.0)
    y = np.where(valid, right, 0.0)
    prefixes = [
        np.r_[0.0, np.cumsum(valid, dtype=np.int64)],
        np.r_[0.0, np.cumsum(x, dtype=np.float64)],
        np.r_[0.0, np.cumsum(y, dtype=np.float64)],
        np.r_[0.0, np.cumsum(x * x, dtype=np.float64)],
        np.r_[0.0, np.cumsum(y * y, dtype=np.float64)],
        np.r_[0.0, np.cumsum(x * y, dtype=np.float64)],
    ]
    endpoint_seconds = endpoints_ns // 1_000_000_000
    left_positions = np.clip(
        endpoint_seconds - 60 - timeline_start,
        0,
        size,
    )
    right_positions = np.clip(
        endpoint_seconds - timeline_start + 1,
        0,
        size,
    )
    count = prefixes[0][right_positions] - prefixes[0][left_positions]
    sum_x = prefixes[1][right_positions] - prefixes[1][left_positions]
    sum_y = prefixes[2][right_positions] - prefixes[2][left_positions]
    sum_x2 = prefixes[3][right_positions] - prefixes[3][left_positions]
    sum_y2 = prefixes[4][right_positions] - prefixes[4][left_positions]
    sum_xy = prefixes[5][right_positions] - prefixes[5][left_positions]
    covariance = sum_xy - sum_x * sum_y / np.maximum(count, 1)
    variance_x = sum_x2 - sum_x * sum_x / np.maximum(count, 1)
    variance_y = sum_y2 - sum_y * sum_y / np.maximum(count, 1)
    denominator = np.sqrt(np.maximum(variance_x, 0) * np.maximum(variance_y, 0))
    result = np.full(len(endpoints_ns), np.nan, dtype=np.float64)
    selected = (count >= 5) & (denominator > 0)
    result[selected] = covariance[selected] / denominator[selected]
    return result


def _r2_physio(frame: pd.DataFrame, absolute: pd.DataFrame, endpoints_ns: np.ndarray):
    starts, first, last, times_ns = _layout(frame)
    bvp = _numeric(frame, "BVP", {})
    names = (
        "BVP_std_window10s",
        "BVP_iqr_window10s",
        "BVP_p10_p90_window10s",
        "BVP_mean_abs_diff_window10s",
        "BVP_valid_fraction_window10s",
    )
    values = {name: [] for name in names}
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
            for name in names[:-1]:
                values[name].append(np.nan)
    result = pd.DataFrame(values, index=starts, dtype=np.float32)
    per_second = {
        signal: _r2_per_second(frame, signal)
        for signal in ("HR", "EDA", "Temperature")
    }
    frame_seconds = frame.index.as_unit("ns").asi8 // 1_000_000_000
    timeline_start = int(frame_seconds[0])
    timeline_end = int(frame_seconds[-1])
    for left_name, right_name in (
        ("HR", "EDA"),
        ("HR", "Temperature"),
        ("EDA", "Temperature"),
    ):
        left_seconds, left_values = per_second[left_name]
        right_seconds, right_values = per_second[right_name]
        result[f"{left_name}_{right_name}_corr_60s"] = _r2_pairwise_rolling_corr(
            left_seconds,
            left_values,
            right_seconds,
            right_values,
            endpoints_ns,
            timeline_start,
            timeline_end,
        )
    for signal in R2_LIMITS:
        result[f"{signal}_change_10s_60s"] = (
            absolute[f"{signal}_median_10s"].to_numpy(dtype=np.float32)
            - absolute[f"{signal}_median_60s"].to_numpy(dtype=np.float32)
        )
    return result


def build_round2_features(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "rolling_60":
        return _r2_history(frame, 60, endpoint="end")
    if mode not in ("rolling_multiscale_relative", "rolling_multiscale_relative_physio"):
        raise ValueError(f"Unsupported Round 2 feature mode: {mode}")
    absolute_parts = [
        _r2_history(frame, horizon, endpoint="end") for horizon in HORIZONS
    ]
    absolute = pd.concat(absolute_parts, axis=1)
    endpoints_ns = frame.index.as_unit("ns").asi8[_layout(frame)[2]]
    relative = _r2_relative(frame, absolute, endpoints_ns)
    combined = pd.concat([absolute, relative], axis=1)
    if mode == "rolling_multiscale_relative":
        return combined
    return pd.concat([combined, _r2_physio(frame, absolute, endpoints_ns)], axis=1)


def _fast_signal(frame: pd.DataFrame, column: str) -> np.ndarray:
    return _numeric(frame, column, FAST_LIMITS) if column in FAST_LIMITS else (
        np.where(
            np.isfinite(
                pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            ),
            pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64),
            np.nan,
        )
    )


def _second_aggregate(frame: pd.DataFrame, timeline: np.ndarray, signal: str):
    values = _fast_signal(frame, signal)
    seconds = frame.index.as_unit("ns").asi8 // 1_000_000_000
    valid = np.isfinite(values)
    positions = seconds[valid] - timeline[0]
    samples = values[valid]
    size = len(timeline)
    counts = np.bincount(positions, minlength=size).astype(np.float64)
    sums = np.bincount(positions, weights=samples, minlength=size)
    squares = np.bincount(positions, weights=samples * samples, minlength=size)
    minimum = np.full(size, np.inf)
    maximum = np.full(size, -np.inf)
    np.minimum.at(minimum, positions, samples)
    np.maximum.at(maximum, positions, samples)
    present = counts > 0
    mean = np.full(size, np.nan)
    std = np.full(size, np.nan)
    mean[present] = sums[present] / counts[present]
    std[present] = np.sqrt(
        np.maximum(0.0, squares[present] / counts[present] - mean[present] ** 2)
    )
    minimum[~present], maximum[~present] = np.nan, np.nan
    return {"mean": mean, "std": std, "range": maximum - minimum}


def _fast_sparse(values: np.ndarray, minimum: bool):
    operation = np.minimum if minimum else np.maximum
    table = [values]
    width = 1
    while 2 * width <= len(values):
        prior = table[-1]
        table.append(operation(prior[:-width], prior[width:]))
        width *= 2
    return table


def _fast_extreme(table, left, right, minimum: bool):
    result = np.full(len(left), np.nan)
    valid = right > left
    if valid.any():
        widths = right[valid] - left[valid]
        levels = np.floor(np.log2(widths)).astype(np.int64)
        offsets = 1 << levels
        operation = np.minimum if minimum else np.maximum
        result[valid] = operation(
            np.asarray([table[k][i] for k, i in zip(levels, left[valid])]),
            np.asarray(
                [table[k][j - off] for k, j, off in zip(levels, right[valid], offsets)]
            ),
        )
    return result


def _fast_intervals(endpoints_ns, horizon, origin, size):
    lower = endpoints_ns - horizon * 1_000_000_000
    left = -np.floor_divide(-lower, 1_000_000_000) - origin
    right = endpoints_ns // 1_000_000_000 - origin + 1
    return np.clip(left, 0, size), np.clip(right, 0, size)


def _fast_stats(values, endpoints_ns, origin, horizons):
    valid = np.isfinite(values)
    clean = np.where(valid, values, 0.0)
    prefix = np.r_[0.0, np.cumsum(clean, dtype=np.float64)]
    prefix2 = np.r_[0.0, np.cumsum(clean * clean, dtype=np.float64)]
    count = np.r_[0, np.cumsum(valid, dtype=np.int64)]
    min_table = _fast_sparse(np.where(valid, values, np.inf), True)
    max_table = _fast_sparse(np.where(valid, values, -np.inf), False)
    result = {}
    for horizon in horizons:
        left, right = _fast_intervals(endpoints_ns, horizon, origin, len(values))
        n = count[right] - count[left]
        total, total2 = prefix[right] - prefix[left], prefix2[right] - prefix2[left]
        mean = np.full(len(left), np.nan)
        std = np.full(len(left), np.nan)
        present = n > 0
        mean[present] = total[present] / n[present]
        std[present] = np.sqrt(
            np.maximum(0, total2[present] / n[present] - mean[present] ** 2)
        )
        low = _fast_extreme(min_table, left, right, True)
        high = _fast_extreme(max_table, left, right, False)
        low[~present], high[~present] = np.nan, np.nan
        midpoint_ns = endpoints_ns - horizon * 500_000_000
        midpoint = -np.floor_divide(-midpoint_ns, 1_000_000_000) - origin
        midpoint = np.clip(midpoint, left, right)
        early_n = count[midpoint] - count[left]
        late_n = count[right] - count[midpoint]
        early_sum = prefix[midpoint] - prefix[left]
        late_sum = prefix[right] - prefix[midpoint]
        trend = np.full(len(left), np.nan)
        ok = (early_n > 0) & (late_n > 0)
        trend[ok] = late_sum[ok] / late_n[ok] - early_sum[ok] / early_n[ok]
        result.update(
            {
                f"mean_{horizon}s": mean,
                f"std_{horizon}s": std,
                f"min_{horizon}s": low,
                f"max_{horizon}s": high,
                f"range_{horizon}s": high - low,
                f"trend_{horizon}s": trend,
            }
        )
    return result


def _fast_ibi_rmssd(frame, endpoints):
    duration = _numeric(frame, "IBI_duration", FAST_LIMITS)
    dt = _fast_signal(frame, "IBI_dt")
    times = frame.index.as_unit("ns").asi8
    valid = (
        np.isfinite(duration)
        & np.isfinite(dt)
        & (dt > 0)
        & (dt <= 2.5)
        & (np.abs(dt - duration) <= 0.25)
    )
    times, duration = times[valid], duration[valid]
    output = {}
    for horizon in HORIZONS:
        values = np.full(len(endpoints), np.nan)
        if len(times) >= 3:
            differences = np.diff(duration)
            pair_times = times[1:]
            adjacent = np.diff(times) <= 2_500_000_000
            pair_times = pair_times[adjacent]
            squares = differences[adjacent] ** 2
            order = np.argsort(pair_times)
            pair_times, squares = pair_times[order], squares[order]
            prefix = np.r_[0.0, np.cumsum(squares)]
            left = np.searchsorted(pair_times, endpoints - horizon * 1_000_000_000)
            right = np.searchsorted(pair_times, endpoints, side="right")
            counts = right - left
            enough = counts >= 2
            values[enough] = np.sqrt(
                (prefix[right[enough]] - prefix[left[enough]]) / counts[enough]
            ) * 1000.0
        output[f"IBI_rmssd_ms_{horizon}s"] = values
    return output


def _fast_ewma(values, alpha=1.0 - np.exp(-1 / 60)):
    result = np.full(len(values), np.nan)
    state = np.nan
    for i, value in enumerate(values):
        result[i] = state
        if np.isfinite(value):
            state = value if not np.isfinite(state) else alpha * value + (1 - alpha) * state
    return result


def build_round3_features(frame: pd.DataFrame) -> pd.DataFrame:
    starts, first, last, times_ns = _layout(frame)
    if not len(starts):
        return pd.DataFrame(index=starts)
    endpoints = times_ns[last]
    seconds = times_ns // 1_000_000_000
    timeline = np.arange(seconds[0], seconds[-1] + 1, dtype=np.int64)
    signals = {
        signal: _second_aggregate(frame, timeline, signal)
        for signal in (*FAST_LIMITS, "BVP")
    }
    result = {}
    for signal in FAST_LIMITS:
        stats = _fast_stats(signals[signal]["mean"], endpoints, int(timeline[0]), HORIZONS)
        result.update({f"{signal}_{name}": value for name, value in stats.items()})
        baseline = _fast_ewma(signals[signal]["mean"])
        endpoint_positions = (endpoints // 1_000_000_000 - timeline[0]).astype(np.int64)
        for horizon in (10, 60):
            result[f"{signal}_relative_ewma_{horizon}s"] = (
                stats[f"mean_{horizon}s"] - baseline[endpoint_positions]
            )
    result.update(_fast_ibi_rmssd(frame, endpoints))
    for name, value in _fast_stats(
        signals["BVP"]["range"],
        endpoints,
        int(timeline[0]),
        HORIZONS,
    ).items():
        result[f"BVP_amplitude_{name}"] = value
    result["Temperature_change_10s_60s"] = (
        result["Temperature_mean_10s"] - result["Temperature_mean_60s"]
    )
    result["EDA_short_trend"] = result["EDA_trend_10s"]
    return pd.DataFrame(result, index=starts, dtype=np.float32)


def _round4_stable(probabilities: np.ndarray, margin: float) -> np.ndarray:
    predictions = np.argmax(probabilities, axis=1)
    for position in range(1, len(predictions)):
        previous, current = predictions[position - 1], predictions[position]
        if current != previous and probabilities[position, current] < (
            probabilities[position, previous] + margin
        ):
            predictions[position] = previous
    return predictions


class Round4Model(ADM_Base):
    """Runs single-model ONNX graphs or an ONNX soft-voting graph."""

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
            self.architecture = metadata["architecture"]
            self.model_key = metadata["model_key"]
            self.class_labels = tuple(json.loads(metadata["class_labels"]))
            self.postprocess = json.loads(metadata["postprocess"])
            self.inputs_config = json.loads(metadata["inputs_config"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("ONNX is missing Round 4 metadata") from error
        if self.class_labels != CLASS_LABELS:
            raise ValueError("ONNX class order is unsupported")
        self.input_names = [item.name for item in self.session.get_inputs()]

    def _features(self, frame: pd.DataFrame, mode: str) -> pd.DataFrame:
        if mode.startswith("round2:"):
            return build_round2_features(frame, mode.split(":", 1)[1])
        if mode == "round3:fast_multiscale_relative":
            return build_round3_features(frame)
        raise ValueError(f"Unknown Round 4 feature mode: {mode}")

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
        feeds = {}
        feature_buckets = None
        for spec in self.inputs_config:
            features = self._features(input, spec["mode"])
            if tuple(features.columns) != tuple(spec["columns"]):
                raise RuntimeError(f"Feature order mismatch for {spec['mode']}")
            buckets = features.index.asi8
            if feature_buckets is None:
                feature_buckets = buckets
            elif not np.array_equal(feature_buckets, buckets):
                raise RuntimeError("Component models use misaligned time windows")
            feeds[spec["input_name"]] = features.to_numpy(dtype=np.float32)
        outputs = self.session.run(None, feeds)
        if self.architecture == "ensemble":
            probabilities = np.asarray(outputs[0], dtype=np.float64)
        else:
            probabilities = next(
                (
                    np.asarray(output, dtype=np.float64)
                    for output in outputs
                    if np.asarray(output).ndim == 2
                    and np.asarray(output).shape[1] == len(CLASS_LABELS)
                ),
                None,
            )
        if probabilities is None or probabilities.shape != (
            len(feature_buckets),
            len(CLASS_LABELS),
        ):
            raise RuntimeError("ONNX output is not an aligned three-class probability matrix")
        if self.postprocess.get("smoothing") == "stable":
            predictions = _round4_stable(
                probabilities,
                float(self.postprocess["margin"]),
            )
        else:
            predictions = np.argmax(probabilities, axis=1)
        labels = np.asarray(CLASS_LABELS, dtype=object)[predictions]
        input_buckets = input.index.floor("10s").asi8
        positions = np.searchsorted(feature_buckets, input_buckets)
        if np.any(positions >= len(feature_buckets)) or np.any(
            feature_buckets[positions] != input_buckets
        ):
            raise RuntimeError("Could not align predictions to input timestamps")
        return pd.DataFrame({"Activity": labels[positions]}, index=input.index)


def get_model() -> Round4Model:
    model = Round4Model()
    model.load_model(pathlib.Path(__file__).with_suffix(".onnx"))
    return model
