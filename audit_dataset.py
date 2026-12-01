"""Audit every Parquet file and label window in the provided dataset archive."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import pandas as pd

from validation import (
    CLASS_ORDER,
    DEFAULT_ARCHIVE,
    DEFAULT_PHASE_MAP,
    DEFAULT_SUBJECT_INFO,
    list_parquet_paths,
    load_phase_mapping,
    map_phase_values,
    prepare_window_targets,
)

SENSOR_COLUMNS = ("BVP", "EDA", "HR", "IBI_dt", "IBI_duration", "Temperature")
REQUIRED_COLUMNS = (*SENSOR_COLUMNS, "Phase")
WINDOW_SECONDS = 10
DEFAULT_CONSTRAINTS = Path(__file__).with_name("data_constraints.txt")
EXPECTED_SENSOR_HZ = {
    "BVP": 64.0,
    "EDA": 4.0,
    "HR": 1.0,
    "IBI_dt": None,
    "IBI_duration": None,
    "Temperature": 4.0,
}


def _estimated_frequency_hz(index: pd.Index) -> float | None:
    if not isinstance(index, pd.DatetimeIndex):
        return None
    valid_timestamps = index.dropna()
    if len(valid_timestamps) < 2:
        return None
    intervals = np.diff(np.sort(valid_timestamps.unique().asi8)) / 1e9
    positive_intervals = intervals[intervals > 0]
    if not len(positive_intervals):
        return None
    return float(1.0 / np.median(positive_intervals))


def _one_file_audit(
    frame: pd.DataFrame,
    path: str,
    phase_mapping: dict[str, str],
    known_constraints: dict[tuple[str, str], str],
) -> tuple[dict[str, object], list[dict[str, object]], pd.DataFrame]:
    parts = PurePosixPath(path).parts
    protocol = parts[1]
    participant_from_name = PurePosixPath(path).stem
    if "user_id" in frame.columns:
        user_ids = frame["user_id"].dropna().astype(str).unique().tolist()
    else:
        user_ids = []
    participant_id = user_ids[0] if len(user_ids) == 1 else participant_from_name

    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    datetime_index = isinstance(frame.index, pd.DatetimeIndex)
    timestamps = frame.index.dropna() if datetime_index else pd.DatetimeIndex([])
    if len(timestamps):
        ordered_unique = np.sort(timestamps.unique().asi8)
        intervals = np.diff(ordered_unique) / 1e9
        positive_intervals = intervals[intervals > 0]
        median_interval = float(np.median(positive_intervals)) if len(positive_intervals) else None
        max_interval = float(np.max(positive_intervals)) if len(positive_intervals) else None
        start = str(timestamps.min())
        end = str(timestamps.max())
        duration_seconds = float((timestamps.max() - timestamps.min()).total_seconds())
        estimated_hz = 1.0 / median_interval if median_interval else None
        duplicate_timestamps = int(frame.index.duplicated(keep=False).sum())
        monotonic = bool(frame.index.is_monotonic_increasing)
        nat_timestamps = int(frame.index.isna().sum())
    else:
        median_interval = max_interval = estimated_hz = duration_seconds = None
        start = end = None
        duplicate_timestamps = nat_timestamps = 0
        monotonic = None

    file_record: dict[str, object] = {
        "protocol": protocol,
        "participant_id": participant_id,
        "filename": path,
        "rows": int(len(frame)),
        "start": start,
        "end": end,
        "duration_seconds": duration_seconds,
        "index_type": type(frame.index).__name__,
        "index_monotonic_increasing": monotonic,
        "duplicate_timestamp_rows": duplicate_timestamps,
        "nat_timestamp_rows": nat_timestamps,
        "median_unique_interval_ms": median_interval * 1000 if median_interval else None,
        "max_unique_interval_seconds": max_interval,
        "estimated_index_frequency_hz": estimated_hz,
        "user_id_values": ";".join(user_ids),
        "user_id_count": len(user_ids),
        "user_id_matches_filename": user_ids == [participant_from_name],
        "missing_required_columns": ";".join(missing_columns),
        "known_constraint_notes": known_constraints.get(
            (protocol, participant_from_name),
            "",
        ),
    }

    for column in SENSOR_COLUMNS:
        file_record[f"{column}_expected_frequency_hz"] = EXPECTED_SENSOR_HZ[column]
        if column in frame.columns:
            non_null = int(frame[column].notna().sum())
            file_record[f"{column}_non_null"] = non_null
            file_record[f"{column}_missing"] = int(len(frame) - non_null)
            file_record[f"{column}_missing_fraction"] = (
                float((len(frame) - non_null) / len(frame)) if len(frame) else None
            )
            sample_index = (
                frame.index[frame[column].notna().to_numpy()]
                if datetime_index
                else pd.Index([])
            )
            file_record[f"{column}_observed_frequency_hz"] = _estimated_frequency_hz(
                sample_index
            )
        else:
            file_record[f"{column}_non_null"] = 0
            file_record[f"{column}_missing"] = int(len(frame))
            file_record[f"{column}_missing_fraction"] = 1.0 if len(frame) else None
            file_record[f"{column}_observed_frequency_hz"] = None

    phase_records: list[dict[str, object]] = []
    if "Phase" in frame.columns:
        phases = frame["Phase"].astype("string")
        mapped = map_phase_values(phases, phase_mapping)
        phase_table = pd.DataFrame({"phase": phases, "activity": mapped})
        counts = phase_table.value_counts(dropna=False)
        for (phase, activity), count in counts.items():
            phase_records.append(
                {
                    "protocol": protocol,
                    "phase": "<NA>" if pd.isna(phase) else str(phase),
                    "activity": "Unscored" if pd.isna(activity) else str(activity),
                    "rows": int(count),
                    "participant_id": participant_id,
                }
            )
        file_record["phase_null_rows"] = int(phases.isna().sum())
        file_record["unmapped_phase_rows"] = int(mapped.isna().sum())
        file_record["distinct_phase_count"] = int(phases.nunique(dropna=True))
    else:
        phases = pd.Series(pd.NA, index=range(len(frame)), dtype="string")
        file_record["phase_null_rows"] = int(len(frame))
        file_record["unmapped_phase_rows"] = int(len(frame))
        file_record["distinct_phase_count"] = 0

    window_records = []
    if "Phase" in frame.columns and datetime_index and len(frame):
        targets = prepare_window_targets(
            frame[["Phase"]],
            phase_mapping,
            session_id=f"{protocol}/{participant_from_name}.parquet",
            participant_id=participant_id,
            window_seconds=WINDOW_SECONDS,
        )
        all_buckets = frame.index.floor(f"{WINDOW_SECONDS}s")
        all_bucket_count = int(all_buckets.nunique())
        mapped_values = map_phase_values(frame["Phase"].reset_index(drop=True), phase_mapping)
        mapped_buckets = pd.Series(all_buckets).loc[mapped_values.notna().to_numpy()]
        mapped_bucket_count = int(mapped_buckets.nunique())
        retained = int(len(targets))
        file_record["all_10s_windows"] = all_bucket_count
        file_record["windows_with_scored_labels"] = mapped_bucket_count
        file_record["unscored_only_10s_windows"] = all_bucket_count - mapped_bucket_count
        file_record["ambiguous_tie_10s_windows"] = mapped_bucket_count - retained
        file_record["retained_labelled_10s_windows"] = retained
        file_record["mean_label_coverage"] = (
            float(targets["label_coverage"].mean()) if retained else None
        )
        for label in CLASS_ORDER:
            file_record[f"{label}_10s_windows"] = int(targets["target"].eq(label).sum())
            window_records.append(
                {
                    "protocol": protocol,
                    "participant_id": participant_id,
                    "activity": label,
                    "windows": int(targets["target"].eq(label).sum()),
                }
            )
    else:
        file_record.update(
            {
                "all_10s_windows": 0,
                "windows_with_scored_labels": 0,
                "unscored_only_10s_windows": 0,
                "ambiguous_tie_10s_windows": 0,
                "retained_labelled_10s_windows": 0,
                "mean_label_coverage": None,
            }
        )
        for label in CLASS_ORDER:
            file_record[f"{label}_10s_windows"] = 0
            window_records.append(
                {"protocol": protocol, "participant_id": participant_id, "activity": label, "windows": 0}
            )
    return file_record, phase_records, pd.DataFrame(window_records)


def audit_archive(
    archive_path: Path | str,
    phase_map_path: Path | str = DEFAULT_PHASE_MAP,
    subject_info_path: Path | str = DEFAULT_SUBJECT_INFO,
    constraints_path: Path | str = DEFAULT_CONSTRAINTS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Return per-file, phase, subject/protocol, and dataset-level audit results."""
    phase_mapping = load_phase_mapping(phase_map_path)
    known_constraints: dict[tuple[str, str], str] = {}
    current_protocol = None
    for raw_line in Path(constraints_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line in {"STRESS", "AEROBIC", "ANAEROBIC"}:
            current_protocol = line
            continue
        if current_protocol and line.startswith("-"):
            note = line[1:].strip()
            participant, separator, description = note.partition(":")
            if separator and re.fullmatch(r"(?:S|f)\d{2}", participant.strip()):
                known_constraints[(current_protocol, participant.strip())] = description.strip()
    file_records: list[dict[str, object]] = []
    phase_records: list[dict[str, object]] = []
    window_records: list[pd.DataFrame] = []
    subject_protocols: dict[str, set[str]] = defaultdict(set)
    protocol_files: Counter[str] = Counter()
    protocol_rows: Counter[str] = Counter()
    archive_bytes = 0
    uncompressed_bytes = 0

    with zipfile.ZipFile(archive_path) as archive:
        parquet_paths = list_parquet_paths(archive)
        if not parquet_paths:
            raise ValueError(f"No data/<protocol>/<participant>.parquet files in {archive_path}")
        archive_bytes = Path(archive_path).stat().st_size
        uncompressed_bytes = sum(info.file_size for info in archive.infolist())
        for path in parquet_paths:
            with archive.open(path) as file_handle:
                frame = pd.read_parquet(file_handle)
            file_record, file_phases, file_windows = _one_file_audit(
                frame,
                path,
                phase_mapping,
                known_constraints,
            )
            file_records.append(file_record)
            phase_records.extend(file_phases)
            window_records.append(file_windows)
            participant_id = str(file_record["participant_id"])
            protocol = str(file_record["protocol"])
            subject_protocols[participant_id].add(protocol)
            protocol_files[protocol] += 1
            protocol_rows[protocol] += int(file_record["rows"])

    files = pd.DataFrame(file_records).sort_values(["protocol", "participant_id"])
    phases = pd.DataFrame(phase_records)
    if not phases.empty:
        phases = (
            phases.groupby(["protocol", "phase", "activity"], as_index=False)
            .agg(rows=("rows", "sum"), participant_count=("participant_id", "nunique"))
            .sort_values(["protocol", "activity", "phase"])
        )
    window_counts = pd.concat(window_records, ignore_index=True)
    window_counts = (
        window_counts.groupby(["protocol", "activity"], as_index=False)["windows"]
        .sum()
        .sort_values(["protocol", "activity"])
    )

    protocols = sorted(protocol_files)
    archive_participants = set(subject_protocols)
    subject_info = pd.read_csv(subject_info_path)
    subject_info.iloc[:, 0] = subject_info.iloc[:, 0].astype("string").str.strip()
    roster_mask = subject_info.iloc[:, 0].str.fullmatch(r"(?:S|f)\d{2}", case=False, na=False)
    roster_participants = set(subject_info.loc[roster_mask].iloc[:, 0].astype(str))
    participants = sorted(archive_participants | roster_participants)
    subject_rows = [
        {
            "participant_id": participant,
            "present_in_subject_info": participant in roster_participants,
            "present_in_archive": participant in archive_participants,
            **{protocol: protocol in subject_protocols[participant] for protocol in protocols},
            "protocol_count": len(subject_protocols.get(participant, set())),
        }
        for participant in participants
    ]
    subjects = pd.DataFrame(subject_rows).sort_values("participant_id")
    summary: dict[str, object] = {
        "archive": str(Path(archive_path)),
        "archive_size_mb": round(archive_bytes / 1_000_000, 2),
        "uncompressed_size_mb": round(uncompressed_bytes / 1_000_000, 2),
        "parquet_file_count": len(files),
        "participant_count": len(archive_participants),
        "subject_info_participant_count": len(roster_participants),
        "subjects_in_subject_info_missing_from_archive": sorted(
            roster_participants - archive_participants
        ),
        "archive_subjects_missing_from_subject_info": sorted(
            archive_participants - roster_participants
        ),
        "known_constraint_file_count": int(files["known_constraint_notes"].ne("").sum()),
        "known_constraints": [
            {
                "protocol": row.protocol,
                "participant_id": row.participant_id,
                "note": row.known_constraint_notes,
            }
            for row in files.loc[files["known_constraint_notes"].ne("")]
            .itertuples(index=False)
        ],
        "protocols": protocols,
        "protocol_file_counts": dict(sorted(protocol_files.items())),
        "protocol_row_counts": dict(sorted(protocol_rows.items())),
        "total_rows": int(files["rows"].sum()),
        "required_columns": list(REQUIRED_COLUMNS),
        "sensor_columns": list(SENSOR_COLUMNS),
        "expected_sensor_frequency_hz": EXPECTED_SENSOR_HZ,
        "median_observed_sensor_frequency_hz": {
            column: (
                float(files[f"{column}_observed_frequency_hz"].dropna().median())
                if files[f"{column}_observed_frequency_hz"].notna().any()
                else None
            )
            for column in SENSOR_COLUMNS
        },
        "row_missing_fraction_note": (
            "Parquet rows follow a high-rate shared timeline. Sparse EDA, HR, "
            "temperature, and IBI cells can reflect their lower/event-based "
            "sampling rates; compare observed sensor frequencies before treating "
            "row-level NaNs as sensor dropout."
        ),
        "class_order": list(CLASS_ORDER),
        "window_seconds": WINDOW_SECONDS,
        "labelled_window_counts": {
            f"{row.protocol}/{row.activity}": int(row.windows)
            for row in window_counts.itertuples(index=False)
        },
        "unmapped_phase_rows": int(files["unmapped_phase_rows"].sum()),
        "ambiguous_tie_10s_windows": int(files["ambiguous_tie_10s_windows"].sum()),
        "mean_file_label_coverage": float(files["mean_label_coverage"].dropna().mean()),
        "files_with_missing_required_columns": int(
            files["missing_required_columns"].ne("").sum()
        ),
        "files_with_nonmonotonic_index": int(
            files["index_monotonic_increasing"].eq(False).sum()
        ),
        "files_with_duplicate_timestamps": int(
            files["duplicate_timestamp_rows"].gt(0).sum()
        ),
        "files_with_user_id_mismatch_or_multiple_ids": int(
            (~files["user_id_matches_filename"] | files["user_id_count"].gt(1)).sum()
        ),
        "participant_protocol_matrix": subject_rows,
        "validation_labeling_note": (
            "Mapped rows vote within each 10-second bin; bins tied across mapped "
            "states are excluded. Label coverage is retained per bin for inspection."
        ),
    }
    return files, phases, window_counts, summary | {"_subjects": subjects}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit all Parquet files in the training archive.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--phase-map", type=Path, default=DEFAULT_PHASE_MAP)
    parser.add_argument("--subject-info", type=Path, default=DEFAULT_SUBJECT_INFO)
    parser.add_argument("--constraints", type=Path, default=DEFAULT_CONSTRAINTS)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/dataset_audit"))
    args = parser.parse_args(argv)

    files, phases, window_counts, summary = audit_archive(
        args.archive,
        args.phase_map,
        args.subject_info,
        args.constraints,
    )
    subjects = summary.pop("_subjects")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files.to_csv(args.output_dir / "file_summary.csv", index=False)
    phases.to_csv(args.output_dir / "phase_summary.csv", index=False)
    subjects.to_csv(args.output_dir / "subject_protocol_matrix.csv", index=False)
    window_counts.to_csv(args.output_dir / "window_class_counts.csv", index=False)
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Audited {summary['parquet_file_count']} Parquet files, "
        f"{summary['participant_count']} participants, "
        f"{summary['total_rows']:,} rows."
    )
    print(f"Audit reports written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
