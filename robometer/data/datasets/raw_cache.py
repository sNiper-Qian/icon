"""Metadata caching and lazy frame access for raw RBM-format datasets."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import decord
import numpy as np
from tqdm import tqdm

from datasets import Dataset, Value, load_dataset
from robometer.utils.logger import get_logger

logger = get_logger()

RAW_CACHE_VERSION = 1

# Preserve public/processed-cache dataset keys when a downloaded raw repository
# was renamed. Values are (<repository directory>, <subset directory>).
RAW_DATASET_LOCATION_ALIASES: dict[str, tuple[str, str]] = {
    "jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm": (
        "rfm_new_mit_franka_rfm_nowrist",
        "rfm_new_mit_franka_rfm_nowrist",
    ),
}

RAW_OPTIONAL_METADATA_FEATURES = {
    "partial_success": Value("float32"),
    "preference_group_id": Value("string"),
    "preference_rank": Value("int32"),
}


@dataclass(frozen=True)
class RawDatasetLocation:
    """Resolved local parquet/video location for one configured dataset key."""

    dataset_key: str
    repository_dir: Path
    subset_dir: Path
    parquet_files: tuple[Path, ...]


def _raw_dataset_candidates(raw_root: Path) -> Iterable[tuple[Path, Path, tuple[Path, ...]]]:
    for repository_dir in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        if repository_dir.name.startswith("."):
            continue
        for subset_dir in sorted(path for path in repository_dir.iterdir() if path.is_dir()):
            parquet_files = tuple(sorted(subset_dir.glob("*.parquet")))
            if parquet_files:
                yield repository_dir, subset_dir, parquet_files


def resolve_raw_dataset_location(dataset_key: str, raw_root: str | Path) -> RawDatasetLocation:
    """Resolve a processed-cache-style key to its raw repository and subset."""
    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Raw dataset root does not exist or is not a directory: {root}")

    normalized_key = dataset_key.replace(":", "_").replace("/", "_")
    alias = RAW_DATASET_LOCATION_ALIASES.get(normalized_key)
    if alias is not None:
        repository_dir = root / alias[0]
        subset_dir = repository_dir / alias[1]
        parquet_files = tuple(sorted(subset_dir.glob("*.parquet")))
        if not parquet_files:
            raise ValueError(
                f"Raw dataset alias for {dataset_key!r} expected parquet files below {subset_dir}"
            )
        return RawDatasetLocation(dataset_key, repository_dir, subset_dir, parquet_files)

    matches: list[tuple[int, Path, Path, tuple[Path, ...]]] = []
    for repository_dir, subset_dir, parquet_files in _raw_dataset_candidates(root):
        suffix = f"{repository_dir.name}_{subset_dir.name}"
        if normalized_key == suffix or normalized_key.endswith(f"_{suffix}") or normalized_key == subset_dir.name:
            matches.append((len(suffix), repository_dir, subset_dir, parquet_files))

    if not matches:
        raise ValueError(
            f"Could not resolve raw dataset {dataset_key!r} below {root}. "
            "Expected <repository>/<subset>/*.parquet matching the configured dataset key."
        )

    matches.sort(key=lambda match: match[0], reverse=True)
    best_length = matches[0][0]
    best_matches = [match for match in matches if match[0] == best_length]
    if len(best_matches) != 1:
        locations = [str(match[2]) for match in best_matches]
        raise ValueError(f"Raw dataset key {dataset_key!r} is ambiguous; matches: {locations}")

    _, repository_dir, subset_dir, parquet_files = best_matches[0]
    return RawDatasetLocation(dataset_key, repository_dir, subset_dir, parquet_files)


def _uniform_source_indices(source_frame_count: int, frame_cap: int) -> list[int]:
    if source_frame_count <= frame_cap:
        return list(range(source_frame_count))
    return [int(index * source_frame_count / frame_cap) for index in range(frame_cap)]


class RawVideoFrames:
    """Array-like, uniformly capped view over a raw video decoded on demand."""

    def __init__(self, path: str, source_frame_count: int, frame_cap: int):
        self.path = path
        self.source_frame_count = int(source_frame_count)
        self.frame_cap = int(frame_cap)
        if self.source_frame_count < 1:
            raise ValueError(f"Raw video has no frames: {path}")
        if self.frame_cap < 1:
            raise ValueError(f"Raw video frame cap must be positive, got {frame_cap}")
        self._source_indices = _uniform_source_indices(self.source_frame_count, self.frame_cap)
        self.shape = (len(self._source_indices),)

    def __len__(self) -> int:
        return len(self._source_indices)

    def __getitem__(self, indices):
        scalar = isinstance(indices, (int, np.integer))
        if isinstance(indices, slice):
            virtual_indices = list(range(len(self)))[indices]
        elif scalar:
            virtual_indices = [int(indices)]
        elif isinstance(indices, np.ndarray):
            virtual_indices = [int(index) for index in indices.tolist()]
        else:
            virtual_indices = [int(index) for index in indices]

        normalized_indices = [index + len(self) if index < 0 else index for index in virtual_indices]
        if any(index < 0 or index >= len(self) for index in normalized_indices):
            raise IndexError(f"Raw video frame index out of range for {self.path}: {virtual_indices}")

        source_indices = [self._source_indices[index] for index in normalized_indices]
        reader = decord.VideoReader(self.path, num_threads=1)
        frames = reader.get_batch(source_indices).asnumpy()
        del reader
        return frames[0] if scalar else frames


def _cache_signature(location: RawDatasetLocation, frame_cap: int) -> dict[str, Any]:
    return {
        "cache_version": RAW_CACHE_VERSION,
        "dataset_key": location.dataset_key,
        "raw_root": str(location.repository_dir.parent.resolve()),
        "repository": location.repository_dir.name,
        "subset": location.subset_dir.name,
        "raw_video_frame_cap": int(frame_cap),
        "parquet_files": [
            {
                "path": str(path.relative_to(location.repository_dir.parent)),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in location.parquet_files
        ],
    }


def _cache_is_valid(cache_dir: Path, signature: dict[str, Any]) -> bool:
    info_path = cache_dir / "dataset_info.json"
    try:
        return (
            (cache_dir / "metadata_dataset").is_dir()
            and (cache_dir / "index_mappings.json").is_file()
            and info_path.is_file()
            and json.loads(info_path.read_text()) == signature
        )
    except (OSError, json.JSONDecodeError):
        return False


def _probe_video_frame_count(path: str) -> int:
    reader = decord.VideoReader(path, num_threads=1)
    frame_count = len(reader)
    del reader
    if frame_count < 1:
        raise ValueError("video contains no frames")
    return frame_count


def _resolve_video_path(frame_reference: str, location: RawDatasetLocation) -> str:
    """Resolve portable relative paths and relocate stale absolute download paths."""
    reference = Path(frame_reference).expanduser()
    if not reference.is_absolute():
        return str(location.repository_dir / frame_reference.removeprefix("./"))
    if reference.exists():
        return str(reference)

    parts = reference.parts
    for marker, parent in (
        (location.repository_dir.name, location.repository_dir.parent),
        (location.subset_dir.name, location.repository_dir),
    ):
        if marker in parts:
            candidate = parent.joinpath(*parts[parts.index(marker) :])
            if candidate.exists():
                return str(candidate)
    return str(reference)


def _build_index_mappings(dataset: Dataset) -> dict[str, Any]:
    mappings: dict[str, Any] = {
        "robot_trajectories": [],
        "human_trajectories": [],
        "optimal_by_task": {},
        "suboptimal_by_task": {},
        "quality_indices": {},
        "task_indices": {},
        "source_indices": {},
        "partial_success_indices": {},
    }
    partial_successes = (
        dataset["partial_success"] if "partial_success" in dataset.column_names else [None] * len(dataset)
    )
    for index, (is_robot, task, quality, source, partial_success) in enumerate(
        zip(
            dataset["is_robot"],
            dataset["task"],
            dataset["quality_label"],
            dataset["data_source"],
            partial_successes, strict=False,
        )
    ):
        mappings["robot_trajectories" if is_robot else "human_trajectories"].append(index)
        mappings["quality_indices"].setdefault(quality, []).append(index)
        mappings["task_indices"].setdefault(task, []).append(index)
        mappings["source_indices"].setdefault(source, []).append(index)
        if partial_success is not None and quality == "failure":
            mappings["partial_success_indices"].setdefault(str(partial_success), []).append(index)
        mappings["optimal_by_task"].setdefault(task, [])
        mappings["suboptimal_by_task"].setdefault(task, [])
        if quality in {"successful", "optimal"}:
            mappings["optimal_by_task"][task].append(index)
        elif quality in {"suboptimal", "failed", "failure"}:
            mappings["suboptimal_by_task"][task].append(index)
    return mappings


def _normalize_raw_metadata_schema(dataset: Dataset) -> Dataset:
    """Cast optional metadata columns to one schema across raw repositories."""
    normalized_features = dataset.features.copy()
    needs_cast = False
    for column_name, target_feature in RAW_OPTIONAL_METADATA_FEATURES.items():
        if column_name in dataset.column_names and dataset.features[column_name] != target_feature:
            normalized_features[column_name] = target_feature
            needs_cast = True
    return dataset.cast(normalized_features) if needs_cast else dataset


def _build_raw_metadata_cache(
    location: RawDatasetLocation,
    temporary_cache_dir: Path,
    signature: dict[str, Any],
    frame_cap: int,
    num_threads: int,
) -> None:
    dataset = load_dataset("parquet", data_files=[str(path) for path in location.parquet_files], split="train")
    relative_paths = dataset["frames"]
    absolute_paths = [_resolve_video_path(path, location) for path in relative_paths]

    frame_counts: list[int | None] = [None] * len(absolute_paths)
    errors: list[tuple[int, str]] = []
    worker_count = max(1, int(num_threads))
    probe_batch_size = worker_count * 64
    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as executor:
        progress = tqdm(
            total=len(absolute_paths),
            desc=f"Indexing raw videos: {location.dataset_key}",
            unit="video",
            leave=False,
        )
        for batch_start in range(0, len(absolute_paths), probe_batch_size):
            batch_end = min(batch_start + probe_batch_size, len(absolute_paths))
            futures = {
                executor.submit(_probe_video_frame_count, absolute_paths[index]): index
                for index in range(batch_start, batch_end)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    frame_counts[index] = future.result()
                except Exception as error:
                    errors.append((index, str(error)))
                progress.update()
        progress.close()

    valid_indices = [index for index, frame_count in enumerate(frame_counts) if frame_count is not None]
    if not valid_indices:
        raise RuntimeError(f"No readable videos found for raw dataset {location.dataset_key}")
    if errors:
        logger.warning(
            f"Skipping {len(errors)} unreadable videos in {location.dataset_key}; "
            f"first error: {absolute_paths[errors[0][0]]}: {errors[0][1]}"
        )

    dataset = dataset.select(valid_indices)
    valid_paths = [absolute_paths[index] for index in valid_indices]
    valid_frame_counts = [int(frame_counts[index]) for index in valid_indices]
    for column_name in ("frames", "frames_path", "frames_shape", "num_frames", "frames_processed", "raw_num_frames"):
        if column_name in dataset.column_names:
            dataset = dataset.remove_columns(column_name)
    dataset = dataset.add_column("frames", valid_paths)
    dataset = dataset.add_column("frames_path", valid_paths)
    dataset = dataset.add_column(
        "frames_shape", [[min(frame_count, frame_cap)] for frame_count in valid_frame_counts]
    )
    dataset = dataset.add_column("num_frames", [min(frame_count, frame_cap) for frame_count in valid_frame_counts])
    dataset = dataset.add_column("frames_processed", [True] * len(dataset))
    dataset = dataset.add_column("raw_num_frames", valid_frame_counts)
    dataset = _normalize_raw_metadata_schema(dataset)

    temporary_cache_dir.mkdir(parents=True)
    dataset.save_to_disk(str(temporary_cache_dir / "metadata_dataset"))
    (temporary_cache_dir / "index_mappings.json").write_text(
        json.dumps(_build_index_mappings(dataset), indent=2)
    )
    (temporary_cache_dir / "dataset_info.json").write_text(json.dumps(signature, indent=2))


def load_raw_dataset_cache(
    dataset_key: str,
    raw_root: str | Path,
    metadata_cache_root: str | Path,
    frame_cap: int,
    num_threads: int,
) -> tuple[Dataset, dict[str, Any]]:
    """Load or atomically create metadata and index caches for one raw dataset."""
    location = resolve_raw_dataset_location(dataset_key, raw_root)
    cache_root = Path(metadata_cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    safe_key = dataset_key.replace("/", "_").replace(":", "_")
    cache_dir = cache_root / safe_key
    signature = _cache_signature(location, frame_cap)

    lock_path = cache_root / f".{safe_key}.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not _cache_is_valid(cache_dir, signature):
            temporary_cache_dir = cache_root / f".{safe_key}.building-{os.getpid()}"
            if temporary_cache_dir.exists():
                shutil.rmtree(temporary_cache_dir)
            try:
                logger.info(f"Building raw metadata/index cache for {dataset_key} at {cache_dir}")
                _build_raw_metadata_cache(location, temporary_cache_dir, signature, frame_cap, num_threads)
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
                os.replace(temporary_cache_dir, cache_dir)
            finally:
                if temporary_cache_dir.exists():
                    shutil.rmtree(temporary_cache_dir)
        else:
            logger.info(f"Loading raw metadata/index cache for {dataset_key} from {cache_dir}")

    dataset = Dataset.load_from_disk(str(cache_dir / "metadata_dataset"), keep_in_memory=False)
    dataset = _normalize_raw_metadata_schema(dataset)
    mappings = json.loads((cache_dir / "index_mappings.json").read_text())
    return dataset, mappings
