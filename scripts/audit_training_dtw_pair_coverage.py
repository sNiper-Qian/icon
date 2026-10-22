#!/usr/bin/env python3
"""Audit pair-keyed DTW coverage through the deterministic training sampler.

This uses the real sample/strategy/context selection code but replaces video
decoding with metadata-only trajectories. A complete run enumerates every
dataset index, which is a safe superset of all shuffled epochs.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
from collections import Counter
from pathlib import Path

from hydra import main as hydra_main
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import setup_dataset
from scripts.plan_training_dtw_pairs import _install_metadata_view, _patch_metadata_loaders

ConfigStore.instance().store(name="dtw_coverage_audit_config", node=ExperimentConfig)

_AUDIT_DATASET = None
_AUDIT_PAIR_KEYS: set[tuple[str, str]] = set()
_FAILED_QUALITY_LABELS = frozenset({"failure", "failed", "suboptimal"})


def _load_pair_keys(cache_path: Path) -> set[tuple[str, str]]:
    config = json.loads((cache_path / "cache_config.json").read_text())
    manifest = json.loads((cache_path / "manifest.json").read_text())
    if not manifest.get("complete", False):
        raise RuntimeError(f"Pair cache is incomplete: {cache_path}")
    if config.get("key_type") != "query_context":
        raise ValueError(f"Expected a query_context cache, got {config.get('key_type')!r}")
    keys: set[tuple[str, str]] = set()
    with (cache_path / "index.jsonl").open() as reader:
        for line_number, line in enumerate(reader, start=1):
            record = json.loads(line)
            key = (str(record["trajectory_id"]), str(record["context_trajectory_id"]))
            if key in keys:
                raise ValueError(f"Duplicate pair key on cache-index line {line_number}: {key!r}")
            keys.add(key)
    expected = int(manifest["num_cached_labels"])
    if len(keys) != expected:
        raise ValueError(f"Pair cache has {len(keys)} index keys, expected {expected}")
    return keys


def _scored_trajectories(sample):
    if sample.sample_type == "preference":
        return (("chosen", sample.chosen_trajectory), ("rejected", sample.rejected_trajectory))
    return (("trajectory", sample.trajectory),)


def _is_fractional_partial_success(value) -> bool:
    return isinstance(value, (int, float)) and abs(float(value) - 1.0) > 1e-6


def _audit_sample(sample, pair_keys: set[tuple[str, str]]):
    queries = _scored_trajectories(sample)
    context = sample.context_trajectory
    counts = Counter(samples=1, scored_trajectories=len(queries))
    misses = []
    if context is None or context.id is None:
        counts["samples_without_context"] += 1
        counts["acceptable_no_context"] += len(queries)
        return counts, misses

    counts["samples_with_context"] += 1
    context_id = str(context.id)
    for role, query in queries:
        if _is_fractional_partial_success(query.partial_success):
            counts["acceptable_fractional_partial_success"] += 1
            continue
        if query.task != context.task:
            # DIFFERENT_TASK rejected examples have an intentional all-zero
            # target and must not consume a DTW label.
            counts["intentional_different_task_zero_target"] += 1
            continue
        if query.id is None:
            counts["invalid_missing_query_id"] += 1
            continue
        query_id = str(query.id)
        if query_id == context_id:
            counts["invalid_query_equals_context"] += 1
            continue
        if (query_id, context_id) in pair_keys:
            counts["pair_cache_hits"] += 1
            continue
        if query.quality_label in _FAILED_QUALITY_LABELS:
            counts["acceptable_failed_query_cache_miss"] += 1
            continue
        counts["unacceptable_pair_cache_misses"] += 1
        misses.append({
            "trajectory_id": query_id,
            "context_trajectory_id": context_id,
            "role": role,
            "quality_label": query.quality_label,
            "partial_success": query.partial_success,
            "task": query.task,
            "data_source": query.data_source,
        })
    return counts, misses


def _audit_index(index: int):
    counts, misses = _audit_sample(_AUDIT_DATASET[index], _AUDIT_PAIR_KEYS)
    return index, dict(counts), misses


def _audit_results(dataset, pair_keys, limit: int, workers: int):
    if workers <= 1:
        for index in range(limit):
            counts, misses = _audit_sample(dataset[index], pair_keys)
            yield index, dict(counts), misses
        return
    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError("Parallel coverage audit requires the multiprocessing 'fork' start method")
    global _AUDIT_DATASET, _AUDIT_PAIR_KEYS
    _AUDIT_DATASET = dataset
    _AUDIT_PAIR_KEYS = pair_keys
    with mp.get_context("fork").Pool(processes=workers) as pool:
        yield from pool.imap(_audit_index, range(limit), chunksize=64)


def _run_audit(dataset, pair_keys, output: Path, limit: int, workers: int):
    output.parent.mkdir(parents=True, exist_ok=True)
    database_path = output.with_suffix(output.suffix + ".sqlite.tmp")
    database_path.unlink(missing_ok=True)
    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE misses (query_id TEXT NOT NULL, context_id TEXT NOT NULL, role TEXT NOT NULL, "
        "quality_label TEXT, partial_success REAL, task TEXT, data_source TEXT, "
        "first_sample_index INTEGER NOT NULL, occurrences INTEGER NOT NULL, "
        "PRIMARY KEY(query_id, context_id, role))"
    )
    totals = Counter()
    try:
        results = _audit_results(dataset, pair_keys, limit, workers)
        for index, counts, misses in tqdm(
            results, total=limit, desc="fake-training DTW audit", unit="sample"
        ):
            totals.update(counts)
            for miss in misses:
                connection.execute(
                    "INSERT INTO misses VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1) "
                    "ON CONFLICT(query_id, context_id, role) DO UPDATE SET occurrences=occurrences+1",
                    (
                        miss["trajectory_id"], miss["context_trajectory_id"], miss["role"],
                        miss["quality_label"], miss["partial_success"], miss["task"],
                        miss["data_source"], index,
                    ),
                )
            if index and index % 10_000 == 0:
                connection.commit()
        connection.commit()

        temporary = output.with_suffix(output.suffix + ".tmp")
        unique_role_misses = 0
        with temporary.open("w") as writer:
            rows = connection.execute(
                "SELECT query_id, context_id, role, quality_label, partial_success, task, data_source, "
                "first_sample_index, occurrences FROM misses ORDER BY query_id, context_id, role"
            )
            for row in rows:
                unique_role_misses += 1
                writer.write(json.dumps(dict(zip((
                    "trajectory_id", "context_trajectory_id", "role", "quality_label",
                    "partial_success", "task", "data_source", "first_sample_index", "occurrences",
                ), row, strict=False)), sort_keys=True) + "\n")
        temporary.replace(output)
        unique_pair_misses = connection.execute(
            "SELECT COUNT(*) FROM (SELECT query_id, context_id FROM misses GROUP BY query_id, context_id)"
        ).fetchone()[0]
        totals["unique_unacceptable_pair_cache_misses"] = unique_pair_misses
        totals["unique_unacceptable_pair_role_misses"] = unique_role_misses
    finally:
        connection.close()
        database_path.unlink(missing_ok=True)
    return dict(totals)


@hydra_main(version_base=None, config_path="../robometer/configs", config_name="config")
def main(cfg: DictConfig) -> None:
    cache_value = os.environ.get("DTW_PAIR_LABEL_CACHE")
    output_value = os.environ.get("DTW_COVERAGE_AUDIT_OUTPUT")
    if not cache_value or not output_value:
        raise ValueError("Set DTW_PAIR_LABEL_CACHE and DTW_COVERAGE_AUDIT_OUTPUT")
    workers = max(1, int(os.environ.get("DTW_COVERAGE_AUDIT_WORKERS", "32")))
    max_indices_value = os.environ.get("DTW_COVERAGE_AUDIT_MAX_INDICES")

    # Sampling decisions do not depend on label values. Keep the fake loader
    # cache-free and audit the generated IDs against the pair index explicitly.
    cfg.data.progress_pred_type = "absolute_wrt_total_frames"
    cfg.data.train_datasets = resolve_dataset_keys(list(cfg.data.train_datasets), split="train")
    experiment = convert_hydra_to_dataclass(
        OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), ExperimentConfig
    )
    dataset = setup_dataset(experiment.data)
    _install_metadata_view(dataset)
    _patch_metadata_loaders(dataset)

    limit = len(dataset) if not max_indices_value else min(len(dataset), int(max_indices_value))
    cache_path = Path(cache_value).expanduser().resolve()
    output = Path(output_value).expanduser().resolve()
    pair_keys = _load_pair_keys(cache_path)
    counts = _run_audit(dataset, pair_keys, output, limit, workers)
    report = {
        **counts,
        "complete": limit == len(dataset),
        "dataset_indices": limit,
        "dataset_length": len(dataset),
        "pair_cache": str(cache_path),
        "pair_cache_keys": len(pair_keys),
        "unacceptable_misses": str(output),
        "planner_workers": workers,
        "dataset_sampling_state": dataset.get_sampling_state(),
    }
    report_path = output.with_suffix(output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    invalid_pair_requests = (
        report.get("invalid_missing_query_id", 0)
        + report.get("invalid_query_equals_context", 0)
    )
    if report.get("unacceptable_pair_cache_misses", 0) or invalid_pair_requests:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
