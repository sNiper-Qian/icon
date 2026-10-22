#!/usr/bin/env python3
"""Legacy ordering-hypothesis audit for ``aliangdw/robofac_rbm``; NOT a verified repair.

The hypothesis that numbered videos follow official discovery order was
disproved by source-video comparison. This script is retained for forensic
inspection only. Use rebuild_robofac_verified_pairing.py to rebuild videos
directly from checksum-verified official sources.

This legacy audit does not inspect video content. Applying its proposed
permutation is disabled; passing its metadata-only checks is not verification.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from dataset_upload.dataset_loaders.robofac_loader import (
    _discover_robofac_trajectories,
    _load_test_qa_annos,
    _load_training_qa,
)


@dataclass(frozen=True)
class SourceRecord:
    source_path: str
    task: str
    quality_label: str
    data_source: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Downloaded robofac_rbm repository (contains robofac/*.parquet).",
    )
    parser.add_argument(
        "--official-source-dir",
        type=Path,
        required=True,
        help="Official MINT-SJTU/RoboFAC-dataset checkout; LFS pointers are sufficient.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Replace the Parquet atomically. Without this flag, only audit the mapping.",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="Backup path (default: <parquet>.before_pairing_repair).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="JSON report path (default: beside the Parquet).",
    )
    return parser.parse_args()


def _find_single_parquet(dataset_dir: Path) -> Path:
    candidates = sorted((dataset_dir / "robofac").glob("*.parquet"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one Parquet below {dataset_dir / 'robofac'}, found {candidates}"
        )
    return candidates[0]


def _trajectory_index(frame_reference: str) -> int:
    stem = Path(frame_reference).stem
    prefix = "trajectory_"
    if not stem.startswith(prefix) or not stem[len(prefix) :].isdigit():
        raise ValueError(f"Expected numbered RoboFAC frame path, got {frame_reference!r}")
    return int(stem[len(prefix) :])


def _group_by_task(records: Sequence[SourceRecord]) -> list[SourceRecord]:
    """Reproduce ``load_robofac_dataset`` + ``flatten_task_data`` ordering."""
    groups: OrderedDict[str, list[SourceRecord]] = OrderedDict()
    for record in records:
        groups.setdefault(record.task, []).append(record)
    return [record for group in groups.values() for record in group]


def _column_values(table: pa.Table, name: str) -> list[Any]:
    return table.column(name).combine_chunks().to_pylist()


def repair_table_pairing(
    table: pa.Table,
    discovery_order: Sequence[SourceRecord],
) -> tuple[pa.Table, dict[str, Any]]:
    """Return metadata reordered onto the videos represented by ``table``.

    This function is pure and is separately unit tested with synthetic records.
    """
    required = {"id", "task", "lang_vector", "data_source", "frames", "quality_label"}
    missing = required - set(table.column_names)
    if missing:
        raise ValueError(f"RoboFAC Parquet is missing required columns: {sorted(missing)}")
    count = len(discovery_order)
    if table.num_rows != count:
        raise ValueError(f"Source contains {count} videos but Parquet contains {table.num_rows} rows")
    source_paths = [record.source_path for record in discovery_order]
    if len(set(source_paths)) != count:
        raise ValueError("Official discovery contains duplicate source paths")

    frame_refs = _column_values(table, "frames")
    row_position_by_video_index: dict[int, int] = {}
    for row_position, frame_ref in enumerate(frame_refs):
        video_index = _trajectory_index(frame_ref)
        if video_index in row_position_by_video_index:
            raise ValueError(f"Duplicate numbered video index {video_index}")
        row_position_by_video_index[video_index] = row_position
    expected_indices = set(range(count))
    actual_indices = set(row_position_by_video_index)
    if actual_indices != expected_indices:
        raise ValueError(
            "Numbered videos are not contiguous: "
            f"missing={sorted(expected_indices - actual_indices)[:10]}, "
            f"unexpected={sorted(actual_indices - expected_indices)[:10]}"
        )

    grouped_order = _group_by_task(discovery_order)
    current_tasks = _column_values(table, "task")
    current_quality = _column_values(table, "quality_label")
    current_sources = _column_values(table, "data_source")
    metadata_row_by_source_path: dict[str, int] = {}
    mismatches: list[dict[str, Any]] = []
    for grouped_index, source_record in enumerate(grouped_order):
        row_position = row_position_by_video_index[grouped_index]
        observed = (
            current_tasks[row_position],
            current_quality[row_position],
            current_sources[row_position],
        )
        expected = (
            source_record.task,
            source_record.quality_label,
            source_record.data_source,
        )
        if observed != expected:
            mismatches.append(
                {
                    "video_index": grouped_index,
                    "source_path": source_record.source_path,
                    "observed": observed,
                    "expected": expected,
                }
            )
        metadata_row_by_source_path[source_record.source_path] = row_position
    if mismatches:
        raise ValueError(
            "Current metadata does not match the expected task-grouped order; "
            f"first mismatch: {mismatches[0]}"
        )

    # Preserve the existing Parquet row order. For each referenced numbered MP4,
    # select the metadata row belonging to the source video actually stored at
    # that number, then restore the row's original frame reference.
    selected_positions: list[int] = []
    corrected_source_paths: list[str] = []
    changed_rows = 0
    for row_position, frame_ref in enumerate(frame_refs):
        video_index = _trajectory_index(frame_ref)
        actual_source = discovery_order[video_index]
        selected_position = metadata_row_by_source_path[actual_source.source_path]
        selected_positions.append(selected_position)
        corrected_source_paths.append(actual_source.source_path)
        if selected_position != row_position:
            changed_rows += 1

    repaired = table.take(pa.array(selected_positions, type=pa.int64()))
    frames_index = repaired.schema.get_field_index("frames")
    repaired = repaired.set_column(frames_index, table.schema.field("frames"), table.column("frames"))
    source_array = pa.array(corrected_source_paths, type=pa.string())
    if "source_path" in repaired.column_names:
        source_index = repaired.schema.get_field_index("source_path")
        repaired = repaired.set_column(source_index, pa.field("source_path", pa.string()), source_array)
    else:
        repaired = repaired.append_column(pa.field("source_path", pa.string()), source_array)

    repaired_frames = _column_values(repaired, "frames")
    repaired_ids = _column_values(repaired, "id")
    if repaired_frames != frame_refs:
        raise AssertionError("Repair unexpectedly changed video paths")
    if len(set(repaired_frames)) != count or len(set(repaired_ids)) != count:
        raise AssertionError("Repair produced duplicate video paths or trajectory IDs")

    report = {
        "row_count": count,
        "changed_metadata_rows": changed_rows,
        "unchanged_metadata_rows": count - changed_rows,
        "source_path_column_added": "source_path" not in table.column_names,
        "validation": {
            "current_metadata_matches_task_grouped_order": True,
            "numbered_video_indices_contiguous": True,
            "video_paths_preserved": True,
            "trajectory_ids_unique": True,
            "source_paths_unique": True,
        },
    }
    return repaired, report


def _discover_source_records(source_dir: Path) -> list[SourceRecord]:
    video_desc, task_desc = _load_training_qa(source_dir)
    test_video_desc, test_task_desc = _load_test_qa_annos(source_dir)
    video_desc.update(test_video_desc)
    task_desc.update(test_task_desc)
    trajectories = _discover_robofac_trajectories(
        source_dir,
        video_id_to_desc=video_desc,
        task_folder_to_desc=task_desc,
    )
    return [
        SourceRecord(
            source_path=path.relative_to(source_dir).as_posix(),
            task=task,
            quality_label=quality,
            data_source=data_source,
        )
        for path, task, quality, data_source in trajectories
    ]


def main() -> None:
    args = _parse_args()
    if args.apply:
        raise RuntimeError(
            "Ordering-based repair is unsafe: numbered videos do not consistently follow discovery order. "
            "Use scripts/rebuild_robofac_verified_pairing.py instead."
        )
    dataset_dir = args.dataset_dir.expanduser().resolve()
    source_dir = args.official_source_dir.expanduser().resolve()
    parquet_path = _find_single_parquet(dataset_dir)
    backup_path = (
        args.backup.expanduser().resolve()
        if args.backup
        else parquet_path.with_suffix(parquet_path.suffix + ".before_pairing_repair")
    )
    report_path = (
        args.report.expanduser().resolve()
        if args.report
        else parquet_path.parent / "pairing_repair_report.json"
    )

    table = pq.read_table(parquet_path)
    if "source_path" in table.column_names:
        raise RuntimeError(
            f"{parquet_path} already contains source_path; refusing to guess whether it is already repaired"
        )
    discovery_order = _discover_source_records(source_dir)
    repaired, report = repair_table_pairing(table, discovery_order)
    report.update(
        {
            "dataset_parquet": str(parquet_path),
            "official_source_dir": str(source_dir),
            "mode": "apply" if args.apply else "audit",
        }
    )
    print(json.dumps(report, indent=2))
    if not args.apply:
        print("Audit passed. Re-run with --apply to replace the Parquet and retain a backup.")
        return
    if backup_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup: {backup_path}")

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(parquet_path, backup_path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{parquet_path.name}.repair-",
            suffix=".tmp",
            dir=parquet_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        pq.write_table(repaired, temporary_path, compression="snappy")
        check = pq.read_table(temporary_path)
        if check.num_rows != table.num_rows or _column_values(check, "frames") != _column_values(
            table, "frames"
        ):
            raise RuntimeError("Written repair failed round-trip validation")
        os.replace(temporary_path, parquet_path)
        temporary_path = None
        report["backup_parquet"] = str(backup_path)
        report["repaired_parquet_size"] = parquet_path.stat().st_size
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    print(f"Repaired {parquet_path}")
    print(f"Original retained at {backup_path}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
