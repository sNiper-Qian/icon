#!/usr/bin/env python3
"""Infer pair DTW labels from fixed and variable-length embedding caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm.auto import tqdm

from scripts.infer_rbm_dtw_labels_from_cache import (
    LABEL_CACHE_FORMAT_VERSION,
    _atomic_write_json,
    _atomic_write_jsonl,
    _dtype_from_name,
    _load_alignment_temperatures,
    infer_dtw_labels,
)


@dataclass(frozen=True)
class EmbeddingRef:
    frames: int
    row: int
    source_length: int


@dataclass
class EmbeddingTable:
    embeddings: torch.Tensor
    frame_indices: torch.Tensor
    source_lengths: torch.Tensor


def _atomic_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(path)


def _read_index(cache: Path) -> dict[str, list[dict[str, Any]]]:
    by_file: dict[str, list[dict[str, Any]]] = {}
    with (cache / "index.jsonl").open() as reader:
        for line in reader:
            if not line.strip():
                continue
            record = json.loads(line)
            by_file.setdefault(str(record["embedding_file"]), []).append(record)
    return by_file


def _load_embedding_caches(caches: list[Path]) -> tuple[dict[int, EmbeddingTable], dict[str, EmbeddingRef]]:
    file_groups: list[tuple[Path, str, list[dict[str, Any]], int, int, int, torch.dtype]] = []
    group_sizes: dict[int, int] = {}
    dimension: int | None = None
    for cache in caches:
        manifest = json.loads((cache / "manifest.json").read_text())
        if not manifest.get("complete", False):
            raise RuntimeError(f"Embedding cache is incomplete: {cache}")
        for relative_path, records in _read_index(cache).items():
            tensor_path = cache / relative_path
            with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
                shape = handle.get_slice("embeddings").get_shape()
                dtype = handle.get_tensor("embeddings").dtype
            if len(shape) != 3:
                raise ValueError(f"Expected [N,T,D] embeddings in {tensor_path}, got {shape}")
            rows, frames, current_dimension = map(int, shape)
            if dimension is None:
                dimension = current_dimension
            elif current_dimension != dimension:
                raise ValueError(f"Embedding dimension mismatch in {tensor_path}")
            if len(records) != rows or sorted(int(r["embedding_offset"]) for r in records) != list(range(rows)):
                raise ValueError(f"Index does not cover every row exactly once in {tensor_path}")
            file_groups.append((tensor_path, relative_path, records, rows, frames, current_dimension, dtype))
            group_sizes[frames] = group_sizes.get(frames, 0) + rows
    if not file_groups or dimension is None:
        raise ValueError("No indexed embedding shards found")

    tables: dict[int, EmbeddingTable] = {}
    first_dtype_by_frames = {frames: dtype for _, _, _, _, frames, _, dtype in file_groups}
    for frames, rows in group_sizes.items():
        tables[frames] = EmbeddingTable(
            embeddings=torch.empty((rows, frames, dimension), dtype=first_dtype_by_frames[frames]),
            frame_indices=torch.empty((rows, frames), dtype=torch.int64),
            source_lengths=torch.empty(rows, dtype=torch.int64),
        )
    offsets = dict.fromkeys(tables, 0)
    refs: dict[str, EmbeddingRef] = {}
    for tensor_path, _, records, rows, frames, _, _ in tqdm(
        file_groups, desc="loading mixed embedding shards", unit="shard"
    ):
        start = offsets[frames]
        stop = start + rows
        table = tables[frames]
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            table.embeddings[start:stop].copy_(handle.get_tensor("embeddings"))
            table.frame_indices[start:stop].copy_(handle.get_tensor("frame_indices").long())
            table.source_lengths[start:stop].copy_(handle.get_tensor("source_lengths").long())
        for record in records:
            trajectory_id = str(record["trajectory_id"])
            if trajectory_id in refs:
                raise ValueError(f"Duplicate trajectory ID across embedding caches: {trajectory_id}")
            row = start + int(record["embedding_offset"])
            refs[trajectory_id] = EmbeddingRef(frames, row, int(table.source_lengths[row]))
        offsets[frames] = stop
    for frames, table in tables.items():
        if int(table.source_lengths.min()) < frames:
            raise ValueError(f"A {frames}-frame embedding row has a shorter source trajectory")
        if not torch.all(table.frame_indices[:, 0] == 0):
            raise ValueError(f"A {frames}-frame embedding row does not begin at frame zero")
        if not torch.all(table.frame_indices[:, -1] == table.source_lengths - 1):
            raise ValueError(f"A {frames}-frame embedding row does not preserve the final frame")
    return tables, refs


def _load_pairs(path: Path, refs: dict[str, EmbeddingRef]):
    pairs: list[tuple[str, str, int]] = []
    missing = 0
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for raw_line in reader:
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            query_id = str(record["trajectory_id"])
            context_id = str(record["context_trajectory_id"])
            if query_id not in refs or context_id not in refs:
                missing += 1
                continue
            pairs.append((query_id, context_id, int(record.get("occurrences", 1))))
    return pairs, missing, digest.hexdigest()


def _merge_index(output: Path) -> int:
    destination = output / "index.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w") as writer:
        for metadata_path in sorted(output.glob("rank_*/shard_*.jsonl")):
            for line in metadata_path.read_text().splitlines():
                if line:
                    writer.write(line + "\n")
                    count += 1
    temporary.replace(destination)
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-cache", type=Path, required=True)
    parser.add_argument("--extra-embedding-cache", type=Path, action="append", default=[])
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--shard-size", type=int, default=65536)
    parser.add_argument("--save-dtype", choices=("bfloat16", "float16", "float32"), default="float32")
    parser.add_argument("--calibrate-endpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--softmax-temperature", type=float)
    parser.add_argument("--sdtw-temperature", type=float)
    parser.add_argument("--column-temperature", type=float)
    args = parser.parse_args()
    if args.batch_size < 1 or args.shard_size < args.batch_size or args.shard_size % args.batch_size:
        raise ValueError("--shard-size must be a positive multiple of --batch-size")

    accelerator = Accelerator()
    rank, world_size, device = accelerator.process_index, accelerator.num_processes, accelerator.device
    caches = [args.embedding_cache, *args.extra_embedding_cache]
    caches = [path.expanduser().resolve() for path in caches]
    pair_manifest = args.pair_manifest.expanduser().resolve()
    output = (args.output or caches[0] / "dtw_pair_label_cache_monotonic_with_short").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    base_config = json.loads((caches[0] / "cache_config.json").read_text())
    tables, refs = _load_embedding_caches(caches)
    pairs, missing, pair_sha = _load_pairs(pair_manifest, refs)
    if not pairs:
        raise ValueError("No manifest pairs have both query and context embeddings")
    defaults = _load_alignment_temperatures(base_config)
    temperatures = (
        defaults[0] if args.softmax_temperature is None else args.softmax_temperature,
        defaults[1] if args.sdtw_temperature is None else args.sdtw_temperature,
        defaults[2] if args.column_temperature is None else args.column_temperature,
    )
    max_frames = max(tables)
    label_config = {
        "format_version": LABEL_CACHE_FORMAT_VERSION,
        "key_type": "query_context",
        "method": "monotonic_smooth_dtw_expected_context_progress",
        "embedding_caches": [str(path) for path in caches],
        "embedding_checkpoint": base_config["checkpoint"],
        "dataset_key": base_config["dataset_key"],
        "frames": max_frames,
        "variable_label_lengths": True,
        "minimum_label_frames": min(tables),
        "strict_matching": True,
        "pair_manifest": str(pair_manifest),
        "pair_manifest_sha256": pair_sha,
        "num_manifest_pairs": len(pairs) + missing,
        "num_resolved_pairs": len(pairs),
        "num_missing_embedding_pairs": missing,
        "softmax_temperature": temperatures[0],
        "sdtw_temperature": temperatures[1],
        "column_temperature": temperatures[2],
        "calibrate_endpoints": args.calibrate_endpoints,
        "save_dtype": args.save_dtype,
        "world_size": world_size,
        "shard_size": args.shard_size,
        "positions": "source_frame_index/(source_trajectory_length-1)",
    }
    if accelerator.is_main_process:
        config_path = output / "cache_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != label_config:
            raise ValueError(f"Existing mixed pair cache is incompatible: {config_path}")
        _atomic_write_json(label_config, config_path)
        print(json.dumps(label_config, indent=2, sort_keys=True))
    accelerator.wait_for_everyone()

    device_tables: dict[int, EmbeddingTable] = {}
    for frames, table in tables.items():
        device_tables[frames] = EmbeddingTable(
            table.embeddings.to(device), table.frame_indices.to(device), table.source_lengths.to(device)
        )
    save_dtype = _dtype_from_name(args.save_dtype)
    num_shards = (len(pairs) + args.shard_size - 1) // args.shard_size
    assigned = list(range(rank, num_shards, world_size))
    progress = tqdm(
        total=sum(min(args.shard_size, len(pairs) - shard * args.shard_size) for shard in assigned),
        desc=f"rank {rank} mixed pair labels",
        disable=not accelerator.is_local_main_process,
    )
    for shard_id in assigned:
        start = shard_id * args.shard_size
        shard_pairs = pairs[start : start + args.shard_size]
        rank_dir = output / f"rank_{rank:02d}"
        tensor_path = rank_dir / f"shard_{shard_id:05d}.safetensors"
        metadata_path = tensor_path.with_suffix(".jsonl")
        if tensor_path.exists() and metadata_path.exists():
            progress.update(len(shard_pairs))
            continue
        if tensor_path.exists() != metadata_path.exists():
            raise RuntimeError(f"Incomplete output shard: {tensor_path}")

        count = len(shard_pairs)
        labels = torch.empty((count, max_frames), dtype=save_dtype)
        raw_labels = torch.empty((count, max_frames), dtype=save_dtype)
        frame_indices = torch.empty((count, max_frames), dtype=torch.int32)
        context_frame_indices = torch.empty((count, max_frames), dtype=torch.int32)
        label_lengths = torch.empty(count, dtype=torch.int32)
        context_lengths = torch.empty(count, dtype=torch.int32)
        source_lengths = torch.empty(count, dtype=torch.int32)
        context_source_lengths = torch.empty(count, dtype=torch.int32)
        metrics = {
            key: torch.empty(count, dtype=torch.float32)
            for key in ("dtw_path_costs", "endpoint_spans", "pearson", "mae")
        }
        by_shape: dict[tuple[int, int], list[int]] = {}
        for offset, (query_id, context_id, _) in enumerate(shard_pairs):
            by_shape.setdefault((refs[query_id].frames, refs[context_id].frames), []).append(offset)

        for (query_frames, context_frames), offsets in by_shape.items():
            query_table = device_tables[query_frames]
            context_table = device_tables[context_frames]
            for batch_start in range(0, len(offsets), args.batch_size):
                batch_offsets = offsets[batch_start : batch_start + args.batch_size]
                query_rows = torch.tensor([refs[shard_pairs[i][0]].row for i in batch_offsets], device=device)
                context_rows = torch.tensor([refs[shard_pairs[i][1]].row for i in batch_offsets], device=device)
                inferred = infer_dtw_labels(
                    query_table.embeddings[query_rows],
                    context_table.embeddings[context_rows],
                    query_table.frame_indices[query_rows].float()
                    / (query_table.source_lengths[query_rows].float().unsqueeze(1) - 1.0),
                    context_table.frame_indices[context_rows].float()
                    / (context_table.source_lengths[context_rows].float().unsqueeze(1) - 1.0),
                    softmax_temperature=temperatures[0],
                    sdtw_temperature=temperatures[1],
                    column_temperature=temperatures[2],
                    calibrate_endpoints=args.calibrate_endpoints,
                )
                destination = torch.tensor(batch_offsets, dtype=torch.int64)
                query_indices = query_table.frame_indices[query_rows].cpu().to(torch.int32)
                context_indices = context_table.frame_indices[context_rows].cpu().to(torch.int32)
                current_labels = inferred["dtw_labels"].cpu().to(save_dtype)
                current_raw = inferred["raw_dtw_labels"].cpu().to(save_dtype)
                labels[destination, :query_frames] = current_labels
                raw_labels[destination, :query_frames] = current_raw
                frame_indices[destination, :query_frames] = query_indices
                context_frame_indices[destination, :context_frames] = context_indices
                if query_frames < max_frames:
                    labels[destination, query_frames:] = current_labels[:, -1:]
                    raw_labels[destination, query_frames:] = current_raw[:, -1:]
                    frame_indices[destination, query_frames:] = query_indices[:, -1:]
                if context_frames < max_frames:
                    context_frame_indices[destination, context_frames:] = context_indices[:, -1:]
                label_lengths[destination] = query_frames
                context_lengths[destination] = context_frames
                source_lengths[destination] = query_table.source_lengths[query_rows].cpu().to(torch.int32)
                context_source_lengths[destination] = context_table.source_lengths[context_rows].cpu().to(torch.int32)
                for key in metrics:
                    metrics[key][destination] = inferred[key].cpu().float()
                progress.update(len(batch_offsets))

        tensors = {
            "dtw_labels": labels.contiguous(),
            "raw_dtw_labels": raw_labels.contiguous(),
            **metrics,
            "global_positions": torch.arange(start, start + count, dtype=torch.int64),
            "frame_indices": frame_indices,
            "source_lengths": source_lengths,
            "label_lengths": label_lengths,
            "context_frame_indices": context_frame_indices,
            "context_source_lengths": context_source_lengths,
            "context_label_lengths": context_lengths,
        }
        _atomic_save(tensors, tensor_path)
        relative_path = str(tensor_path.relative_to(output))
        records = [
            {
                "trajectory_id": query_id,
                "context_trajectory_id": context_id,
                "global_position": start + offset,
                "label_file": relative_path,
                "label_offset": offset,
                "occurrences": occurrences,
            }
            for offset, (query_id, context_id, occurrences) in enumerate(shard_pairs)
        ]
        _atomic_write_jsonl(records, metadata_path)
    progress.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_index(output)
        _atomic_write_json(
            {**label_config, "num_cached_labels": count, "index": "index.jsonl", "complete": count == len(pairs)},
            output / "manifest.json",
        )
        print(f"Mixed pair DTW cache: {count}/{len(pairs)} at {output}")


if __name__ == "__main__":
    main()
