#!/usr/bin/env python3
"""Materialize the deterministic query-context pairs a dataset can return.

The planner uses the same index-derived RNG streams as training, but replaces
video decoding with a metadata-only trajectory loader.  Enumerating every
dataset index therefore gives a safe superset of pairs for any epoch ordering.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
from hydra import main as hydra_main
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.dataset_types import Trajectory
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.data.datasets.helpers import get_segment_indices_with_middle
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import setup_dataset


ConfigStore.instance().store(name="base_config", node=ExperimentConfig)

_PLANNER_DATASET = None


class _MetadataDatasetView:
    """Fast scalar-row access to only the metadata used during pair planning."""

    _SCALAR_COLUMNS = (
        "id",
        "task",
        "data_source",
        "is_robot",
        "quality_label",
        "partial_success",
        "frames_path",
        "frames",
        "num_frames",
        "raw_num_frames",
    )

    def __init__(self, source, cached_ids=None, cached_is_robot=None):
        available = set(source.column_names)
        self._columns = {}
        for name in self._SCALAR_COLUMNS:
            if name not in available:
                continue
            if name == "id" and cached_ids is not None:
                values = cached_ids
            elif name == "is_robot" and cached_is_robot is not None:
                values = cached_is_robot
            else:
                values = list(source[name])
            self._columns[name] = values
        self.column_names = list(self._columns)
        self._length = len(source)

    def __len__(self):
        return self._length

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._columns[key]
        row = {name: values[key] for name, values in self._columns.items()}
        # Raw metadata stores the capped decoded length in num_frames. Creating
        # this tiny value per row avoids materializing one million nested lists.
        frame_count = row.get("num_frames")
        if frame_count is None:
            frame_count = row.get("raw_num_frames")
        if frame_count is not None:
            row["frames_shape"] = (int(frame_count),)
        return row


def _install_metadata_view(dataset) -> None:
    view = _MetadataDatasetView(
        dataset.dataset,
        cached_ids=getattr(dataset, "_cached_ids", None),
        cached_is_robot=getattr(dataset, "_cached_is_robot", None),
    )
    dataset.dataset = view
    for name in ("pref_sampler", "progress_sampler", "sampler"):
        sampler = getattr(dataset, name, None)
        if sampler is not None:
            sampler.dataset = view


def _source_length(item: dict[str, Any], config) -> int:
    shape = item.get("frames_shape")
    if shape is not None and len(shape):
        return int(shape[0])
    if getattr(config, "dataset_backend", "processed") == "raw":
        return min(int(item["raw_num_frames"]), int(config.raw_video_frame_cap))
    frames = item.get("frames")
    if not isinstance(frames, str):
        return len(frames)
    raise ValueError(f"Cannot determine frame count for trajectory {item.get('id')!r}")


def _metadata_only_trajectory(
    self,
    item,
    subsample_strategy=None,
    frame_indices=None,
    metadata=None,
    pad_frames=True,
    truncate_to_max_frames=True,
):
    """Consume the same sampling RNG as training without reading frame data."""
    if isinstance(item, Trajectory):
        return item
    num_frames = _source_length(item, self.config)
    if frame_indices is not None:
        indices = list(frame_indices)
    elif subsample_strategy is not None:
        direction = {
            "subsample_forward": "forward",
            "subsample_reverse": "reverse",
            "subsample_rewind": "rewind",
        }.get(subsample_strategy, "bidirectional")
        selected = self._get_subsample_indices(range(num_frames), direction=direction, max_frames=self.config.max_frames)
        if selected is None:
            return None
        start_idx, middle_idx, end_idx = selected
        use_middle = subsample_strategy == "subsample_rewind" and middle_idx is not None and num_frames >= 3
        indices = get_segment_indices_with_middle(
            num_frames_total=num_frames,
            start_idx=start_idx,
            end_idx=end_idx,
            middle_idx=middle_idx if use_middle else None,
            max_frames=self.config.max_frames,
        )
    else:
        indices = list(range(num_frames))

    if truncate_to_max_frames and len(indices) > self.config.max_frames:
        selected = np.rint(np.linspace(0, len(indices) - 1, self.config.max_frames)).astype(int)
        indices = [indices[int(position)] for position in selected]
    final_count = len(indices)
    if pad_frames:
        final_count = max(final_count, int(self.config.max_frames))
    zeros = [0.0] * final_count
    return Trajectory(
        id=str(item.get("id")) if item.get("id") is not None else None,
        task=item.get("task"),
        data_source=item.get("data_source"),
        quality_label=item.get("quality_label"),
        is_robot=item.get("is_robot"),
        partial_success=item.get("partial_success"),
        frames_shape=(final_count,),
        target_progress=zeros,
        success_label=zeros.copy(),
        metadata={**(metadata or {}), "planned_frame_indices": indices},
    )


def _patch_metadata_loaders(dataset) -> None:
    for name in ("pref_sampler", "progress_sampler", "sampler"):
        sampler = getattr(dataset, name, None)
        if sampler is not None:
            sampler._get_traj_from_data = MethodType(_metadata_only_trajectory, sampler)


def _sample_pairs(sample):
    context = sample.context_trajectory
    if context is None or context.id is None:
        return []
    if sample.sample_type == "preference":
        queries = (sample.chosen_trajectory, sample.rejected_trajectory)
    else:
        queries = (sample.trajectory,)
    return [
        (str(query.id), str(context.id))
        for query in queries
        if query.id is not None
        and query.quality_label == "successful"
        and not (
            isinstance(query.partial_success, (int, float))
            and abs(float(query.partial_success) - 1.0) > 1e-6
        )
        and query.task == context.task
        and query.id != context.id
    ]


def _plan_index(index: int):
    return index, _sample_pairs(_PLANNER_DATASET[index])


def _planned_samples(dataset, limit: int, workers: int):
    if workers <= 1:
        for index in range(limit):
            yield index, _sample_pairs(dataset[index])
        return

    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError("Parallel pair planning requires the multiprocessing 'fork' start method")
    global _PLANNER_DATASET
    _PLANNER_DATASET = dataset
    context = mp.get_context("fork")
    # Forking after metadata setup shares the large read-only view between
    # workers. Results stay ordered, so first_sample_index remains exact.
    with context.Pool(processes=workers) as pool:
        yield from pool.imap(_plan_index, range(limit), chunksize=64)


def _write_manifest(dataset, output: Path, max_indices: int | None, workers: int = 1) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    database_path = output.with_suffix(output.suffix + ".sqlite.tmp")
    if database_path.exists():
        database_path.unlink()
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE pairs ("
        "query_id TEXT NOT NULL, context_id TEXT NOT NULL, first_sample_index INTEGER NOT NULL, "
        "occurrences INTEGER NOT NULL, PRIMARY KEY(query_id, context_id))"
    )

    limit = len(dataset) if max_indices is None else min(len(dataset), int(max_indices))
    stats = {"dataset_indices": limit, "samples_without_context": 0, "pair_occurrences": 0}
    try:
        planned = _planned_samples(dataset, limit, workers)
        for index, pairs in tqdm(planned, total=limit, desc="planning DTW pairs", unit="sample"):
            if not pairs:
                stats["samples_without_context"] += 1
                continue
            for query_id, context_id in pairs:
                connection.execute(
                    "INSERT INTO pairs VALUES (?, ?, ?, 1) "
                    "ON CONFLICT(query_id, context_id) DO UPDATE SET occurrences=occurrences+1",
                    (query_id, context_id, index),
                )
                stats["pair_occurrences"] += 1
            if index and index % 10_000 == 0:
                connection.commit()
        connection.commit()

        temporary = output.with_suffix(output.suffix + ".tmp")
        unique_pairs = 0
        with temporary.open("w") as writer:
            rows = connection.execute(
                "SELECT query_id, context_id, first_sample_index, occurrences "
                "FROM pairs ORDER BY query_id, context_id"
            )
            for unique_pairs, (query_id, context_id, first_index, occurrences) in enumerate(rows, start=1):
                writer.write(json.dumps({
                    "trajectory_id": query_id,
                    "context_trajectory_id": context_id,
                    "first_sample_index": first_index,
                    "occurrences": occurrences,
                }, sort_keys=True) + "\n")
        temporary.replace(output)
        stats["unique_pairs"] = unique_pairs
    finally:
        connection.close()
        database_path.unlink(missing_ok=True)
    return stats


@hydra_main(version_base=None, config_path="../robometer/configs", config_name="config")
def main(cfg: DictConfig) -> None:
    output_value = os.environ.get("DTW_PAIR_MANIFEST_OUTPUT")
    if not output_value:
        raise ValueError("Set DTW_PAIR_MANIFEST_OUTPUT to the destination .jsonl path")
    max_indices_value = os.environ.get("DTW_PAIR_MANIFEST_MAX_INDICES")
    max_indices = int(max_indices_value) if max_indices_value else None
    workers = max(1, int(os.environ.get("DTW_PAIR_MANIFEST_WORKERS", "1")))

    # Pair planning must not require an already-generated DTW cache.
    cfg.data.progress_pred_type = "absolute_wrt_total_frames"
    cfg.data.train_datasets = resolve_dataset_keys(list(cfg.data.train_datasets), split="train")
    experiment = convert_hydra_to_dataclass(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), ExperimentConfig)
    dataset = setup_dataset(experiment.data)
    _install_metadata_view(dataset)
    _patch_metadata_loaders(dataset)

    output = Path(output_value).expanduser().resolve()
    stats = _write_manifest(dataset, output, max_indices, workers=workers)
    manifest = {
        **stats,
        "complete": max_indices is None or max_indices >= len(dataset),
        "dataset_length": len(dataset),
        "data_seed": int(experiment.data.seed),
        "planner_workers": workers,
        "dataset_sampling_state": dataset.get_sampling_state(),
        "pair_manifest": str(output),
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
