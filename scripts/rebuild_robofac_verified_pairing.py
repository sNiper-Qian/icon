#!/usr/bin/env python3
"""Rebuild RoboFAC videos from checksum-verified official sources, never video indices.

Existing IDs are retained only after their source-path metadata agrees with the
official annotations. Numbered MP4s are never reused. Outputs and provenance are
atomic; interrupted runs may safely reuse only checksum-verified outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import cv2
import imageio_ffmpeg
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_url

from scripts.repair_robofac_pairing import _discover_source_records

REPO = "MINT-SJTU/RoboFAC-dataset"
FORMAT = "rgb24-h264-crf18-32frames-240short-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def source_identity(source_dir: Path, source_path: str) -> tuple[Path, str, int]:
    relative = PurePosixPath(source_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe source path: {source_path}")
    path = source_dir / source_path
    with path.open("rb") as stream:
        header = stream.read(256)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        fields = dict(line.split(" ", 1) for line in header.decode().splitlines())
        return path, fields["oid"].removeprefix("sha256:"), int(fields["size"])
    return path, sha256(path), path.stat().st_size


def validate_rows(rows: list[dict], records) -> None:
    official = {record.source_path: record for record in records}
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate trajectory IDs")
    if len({row["source_path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source paths")
    for row in rows:
        record = official.get(row["source_path"])
        if record is None:
            raise ValueError(f"Unknown official source: {row['source_path']}")
        for field in ("task", "quality_label", "data_source"):
            if row[field] != getattr(record, field):
                raise ValueError(f"Official {field} mismatch for {row['source_path']}")


def selected_ids(manifest: dict) -> set[str]:
    ids = set()
    for task in manifest["tasks"]:
        for row in task["trajectories"]:
            ids.add(str(row["id"]))
            ids.add(str(row["context_trajectory_id"]))
    return ids


def activate_verified_parquet(original: Path, verified: Path, expected_sha256: str) -> Path:
    """Install complete verified metadata with a recoverable backup and race check."""
    if sha256(original) != expected_sha256:
        raise RuntimeError("Input metadata changed during rebuilding; refusing activation")
    backup = original.with_suffix(original.suffix + ".before_source_verified_rebuild")
    if backup.exists():
        if sha256(backup) != expected_sha256:
            raise RuntimeError(f"Different existing backup: {backup}")
    else:
        shutil.copy2(original, backup)
    temporary = original.with_suffix(original.suffix + ".verified.tmp")
    shutil.copy2(verified, temporary)
    if sha256(original) != expected_sha256:
        raise RuntimeError("Input metadata changed before activation; refusing replacement")
    os.replace(temporary, original)
    return backup


def download_source(source_dir, source_path, cache_dir, revision):
    local, expected, size = source_identity(source_dir, source_path)
    if local.stat().st_size == size and sha256(local) == expected:
        return local, expected
    cached = cache_dir / f"{expected}.mp4"
    if cached.exists() and cached.stat().st_size == size and sha256(cached) == expected:
        return cached, expected
    # Reuse content verified by the previous audit, if available.
    audited = (
        Path("/tmp/robofac_strict_source_cache")
        / "datasets--MINT-SJTU--RoboFAC-dataset"
        / "snapshots"
        / revision
        / source_path
    )
    if audited.exists() and audited.stat().st_size == size and sha256(audited) == expected:
        return audited, expected
    url = hf_hub_url(REPO, source_path, repo_type="dataset", revision=revision)
    last_error = None
    for attempt in range(8):
        temporary = None
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                if response.status_code in (429, 500, 502, 503, 504):
                    delay = min(300, max(5 * (attempt + 1), int(response.headers.get("Retry-After", "0"))))
                    print(f"Retrying {source_path} after HTTP {response.status_code} in {delay}s", flush=True)
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as stream:
                    temporary = Path(stream.name)
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if temporary.stat().st_size != size or sha256(temporary) != expected:
                raise ValueError(f"Official source checksum/size mismatch: {source_path}")
            os.replace(temporary, cached)
            return cached, expected
        except (requests.RequestException, ValueError) as error:
            last_error = error
            time.sleep(min(30, 2**attempt))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    raise RuntimeError(f"Could not verify {source_path}: {last_error}")


def encode_source(source: Path, output: Path) -> tuple[int, list[int], float]:
    reader = imageio_ffmpeg.read_frames(str(source), pix_fmt="rgb24", output_params=["-threads", "1"])
    metadata = next(reader)
    width, height = metadata["size"]
    try:
        frames = [np.frombuffer(frame, np.uint8).reshape(height, width, 3) for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"Empty source: {source}")
    indices = np.linspace(0, len(frames) - 1, min(32, len(frames)), dtype=int).tolist()
    scale = 240 / min(width, height)
    size = tuple(int(value * scale) + int(value * scale) % 2 for value in (width, height))
    sampled = [cv2.resize(frames[i], size, interpolation=cv2.INTER_AREA) for i in indices]
    temporary = output.with_suffix(".tmp.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(temporary),
        size,
        fps=10,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-crf", "18", "-threads", "1", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in sampled:
            writer.send(frame)
    finally:
        writer.close()
    decoded = imageio_ffmpeg.read_frames(str(temporary), pix_fmt="rgb24", output_params=["-threads", "1"])
    next(decoded)
    try:
        actual = [np.frombuffer(frame, np.uint8).reshape(size[1], size[0], 3) for frame in decoded]
    finally:
        decoded.close()
    if len(actual) != len(sampled):
        raise RuntimeError(f"Output frame count mismatch for {source}")
    mae = float(
        np.mean([
            np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() for a, b in zip(sampled, actual, strict=False)
        ])
    )
    if mae > 12:
        raise RuntimeError(f"Encoded/source RGB error unexpectedly high: {mae}: {source}")
    os.replace(temporary, output)
    return len(frames), indices, mae


def rebuild_one(row, source_dir, output_dir, cache_dir, revision):
    source, digest = download_source(source_dir, row["source_path"], cache_dir, revision)
    key = hashlib.sha256(f"{FORMAT}\0{row['source_path']}\0{digest}".encode()).hexdigest()[:32]
    relative = f"robofac/verified_videos/{key}.mp4"
    video = output_dir / relative
    provenance_path = video.with_suffix(".json")
    provenance = None
    if provenance_path.exists() and video.exists():
        saved = json.loads(provenance_path.read_text())
        if (
            saved.get("source_sha256") == digest
            and saved.get("source_path") == row["source_path"]
            and saved.get("format") == FORMAT
            and saved.get("video_sha256") == sha256(video)
        ):
            provenance = saved
    if provenance is None:
        count, indices, mae = encode_source(source, video)
        provenance = {
            "source_path": row["source_path"],
            "source_sha256": digest,
            "source_revision": revision,
            "source_repository": REPO,
            "format": FORMAT,
            "source_num_frames": count,
            "sampled_frame_indices": indices,
            "video_sha256": sha256(video),
            "rgb_mae": mae,
        }
        atomic_json(provenance_path, provenance)
    rebuilt = dict(row, frames=str(video.resolve()), source_sha256=digest, source_revision=revision)
    return rebuilt, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--download-cache", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, help="Rebuild only these queries and exact contexts")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--activate-input",
        action="store_true",
        help="After the entire dataset succeeds, atomically replace input metadata and keep a backup",
    )
    args = parser.parse_args()
    if args.activate_input and args.selection_manifest:
        parser.error("Cannot activate a selected subset as the full dataset")
    revision = subprocess.check_output(["git", "-C", str(args.source_dir), "rev-parse", "HEAD"], text=True).strip()
    original_sha256 = sha256(args.input_parquet)
    table = pq.read_table(args.input_parquet)
    rows = table.to_pylist()
    full_count = len(rows)
    if args.selection_manifest:
        wanted = selected_ids(json.loads(args.selection_manifest.read_text()))
        rows = [row for row in rows if str(row["id"]) in wanted]
        if {str(row["id"]) for row in rows} != wanted:
            raise ValueError("Selected queries or contexts missing from metadata")
    validate_rows(rows, _discover_source_records(args.source_dir))
    args.download_cache.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "robofac/verified_videos").mkdir(parents=True, exist_ok=True)
    print(f"Rebuilding {len(rows)}/{full_count} trajectories from official revision {revision}", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(rebuild_one, row, args.source_dir, args.output_dir, args.download_cache, revision): row["id"]
            for row in rows
        }
        for future in as_completed(futures):
            row, provenance = future.result()
            results[row["id"]] = (row, provenance)
            if len(results) % 20 == 0 or len(results) == len(rows):
                print(f"Verified and rebuilt {len(results)}/{len(rows)}", flush=True)
    # Preserve existing order and Arrow feature types; add only provenance fields.
    ordered = [results[row["id"]][0] for row in rows]
    schema = table.schema
    for field in ("source_sha256", "source_revision"):
        if field not in schema.names:
            schema = schema.append(pa.field(field, pa.string()))
    rebuilt = pa.Table.from_pylist(ordered, schema=schema)
    parquet = args.output_dir / "robofac/train-00000-of-00001.parquet"
    temporary = parquet.with_suffix(".parquet.tmp")
    pq.write_table(rebuilt, temporary)
    os.replace(temporary, parquet)
    backup = activate_verified_parquet(args.input_parquet, parquet, original_sha256) if args.activate_input else None
    atomic_json(
        args.output_dir / "verified_pairing_manifest.json",
        {
            "complete": True,
            "full_dataset": len(rows) == full_count,
            "num_trajectories": len(rows),
            "input_parquet": str(args.input_parquet.resolve()),
            "source_revision": revision,
            "activated_input": args.activate_input,
            "original_metadata_backup": str(backup) if backup else None,
            "selection_manifest": str(args.selection_manifest) if args.selection_manifest else None,
            "verification": "Official source SHA256 and frame-by-frame re-encoding comparison; no numbered video reuse",
            "trajectories": [
                dict(
                    id=row["id"],
                    task=row["task"],
                    quality_label=row["quality_label"],
                    frames=row["frames"],
                    **results[row["id"]][1],
                )
                for row in ordered
            ],
        },
    )
    print(f"Saved verified metadata: {parquet}", flush=True)


if __name__ == "__main__":
    main()
