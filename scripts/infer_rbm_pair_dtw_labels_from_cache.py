#!/usr/bin/env python3
"""Infer pair-keyed DTW labels for a deterministic training-pair manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from tqdm.auto import tqdm

from scripts.infer_rbm_dtw_labels_from_cache import (
    LABEL_CACHE_FORMAT_VERSION,
    _atomic_write_json,
    _atomic_write_jsonl,
    _discover_complete_shards,
    _dtype_from_name,
    _load_alignment_temperatures,
    _load_embedding_table,
    infer_dtw_labels,
)


def _atomic_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(path)


def _embedding_ids(cache: Path) -> dict[str, tuple[int, str]]:
    result: dict[str, tuple[int, str]] = {}
    with (cache / "index.jsonl").open() as reader:
        for line_number, line in enumerate(reader, start=1):
            record = json.loads(line)
            trajectory_id = str(record["trajectory_id"])
            if trajectory_id in result:
                raise ValueError(f"Duplicate trajectory ID {trajectory_id!r} in embedding index")
            result[trajectory_id] = (int(record["dataset_index"]), trajectory_id)
    return result


def _load_pairs(path: Path, embedding_ids: dict[str, tuple[int, str]]):
    pairs = []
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
            query = embedding_ids.get(query_id)
            context = embedding_ids.get(context_id)
            if query is None or context is None:
                missing += 1
                continue
            pairs.append((query[1], context[1], query[0], context[0], int(record.get("occurrences", 1))))
    return pairs, missing, digest.hexdigest()


def _merge_index(output: Path) -> int:
    destination = output / "index.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w") as writer:
        for metadata_path in sorted(output.glob("rank_*/shard_*.jsonl")):
            with metadata_path.open() as reader:
                for line in reader:
                    writer.write(line)
                    count += 1
    temporary.replace(destination)
    return count


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-cache", type=Path, required=True)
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
    cache = args.embedding_cache.expanduser().resolve()
    pair_manifest = args.pair_manifest.expanduser().resolve()
    output = (args.output or cache / "dtw_pair_label_cache_monotonic").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    cache_config = json.loads((cache / "cache_config.json").read_text())
    cache_manifest = json.loads((cache / "manifest.json").read_text())
    if not cache_manifest.get("complete", False):
        raise RuntimeError(f"Embedding cache is incomplete: {cache}")
    shards = _discover_complete_shards(cache)
    embedding_ids = _embedding_ids(cache)
    pairs, missing, pair_manifest_sha256 = _load_pairs(pair_manifest, embedding_ids)
    if not pairs:
        raise ValueError("No manifest pairs have both query and context embeddings")

    defaults = _load_alignment_temperatures(cache_config)
    temperatures = (
        defaults[0] if args.softmax_temperature is None else args.softmax_temperature,
        defaults[1] if args.sdtw_temperature is None else args.sdtw_temperature,
        defaults[2] if args.column_temperature is None else args.column_temperature,
    )
    if min(temperatures) <= 0:
        raise ValueError("All DTW temperatures must be positive")

    label_config = {
        "format_version": LABEL_CACHE_FORMAT_VERSION,
        "key_type": "query_context",
        "method": "monotonic_smooth_dtw_expected_context_progress",
        "embedding_cache": str(cache),
        "embedding_checkpoint": cache_config["checkpoint"],
        "dataset_key": cache_config["dataset_key"],
        "frames": cache_config["frames"],
        "strict_matching": cache_config["strict_matching"],
        "pair_manifest": str(pair_manifest),
        "pair_manifest_sha256": pair_manifest_sha256,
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
        "positions": "sampled_frame_index/(processed_trajectory_length-1)",
    }
    if accelerator.is_main_process:
        config_path = output / "cache_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != label_config:
            raise ValueError(f"Existing pair cache has incompatible configuration: {config_path}")
        _atomic_write_json(label_config, config_path)
        print(json.dumps(label_config, indent=2, sort_keys=True))
    accelerator.wait_for_everyone()

    embeddings, positions, lookup, _, frame_indices, source_lengths = _load_embedding_table(shards)
    embeddings = embeddings.to(device)
    positions = positions.to(device)
    lookup = lookup.to(device)
    frame_indices = frame_indices.to(device)
    source_lengths = source_lengths.to(device)
    save_dtype = _dtype_from_name(args.save_dtype)

    num_shards = (len(pairs) + args.shard_size - 1) // args.shard_size
    assigned = list(range(rank, num_shards, world_size))
    progress = tqdm(
        total=sum(min(args.shard_size, len(pairs) - shard_id * args.shard_size) for shard_id in assigned),
        desc=f"rank {rank} pair DTW labels",
        unit="pair",
        disable=not accelerator.is_local_main_process,
    )
    for shard_id in assigned:
        start = shard_id * args.shard_size
        shard_pairs = pairs[start : start + args.shard_size]
        rank_dir = output / f"rank_{rank:02d}"
        tensor_path = rank_dir / f"shard_{shard_id:05d}.safetensors"
        metadata_path = rank_dir / f"shard_{shard_id:05d}.jsonl"
        if tensor_path.exists() and metadata_path.exists():
            progress.update(len(shard_pairs))
            continue
        if tensor_path.exists() != metadata_path.exists():
            raise RuntimeError(f"Incomplete output shard: {tensor_path} / {metadata_path}")

        query_dataset_indices = torch.tensor([pair[2] for pair in shard_pairs], dtype=torch.int64, device=device)
        context_dataset_indices = torch.tensor([pair[3] for pair in shard_pairs], dtype=torch.int64, device=device)
        query_rows = lookup[query_dataset_indices]
        context_rows = lookup[context_dataset_indices]
        if bool((query_rows < 0).any()) or bool((context_rows < 0).any()):
            raise RuntimeError("Resolved pair refers to a missing embedding row")

        outputs = {key: [] for key in (
            "dtw_labels", "raw_dtw_labels", "dtw_path_costs", "endpoint_spans", "pearson", "mae"
        )}
        for batch_start in range(0, len(shard_pairs), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(shard_pairs))
            inferred = infer_dtw_labels(
                embeddings[query_rows[batch_start:batch_end]],
                embeddings[context_rows[batch_start:batch_end]],
                positions[query_rows[batch_start:batch_end]],
                positions[context_rows[batch_start:batch_end]],
                softmax_temperature=temperatures[0],
                sdtw_temperature=temperatures[1],
                column_temperature=temperatures[2],
                calibrate_endpoints=args.calibrate_endpoints,
            )
            for key, value in inferred.items():
                dtype = save_dtype if key in {"dtw_labels", "raw_dtw_labels"} else torch.float32
                outputs[key].append(value.detach().to("cpu", dtype=dtype))
            progress.update(batch_end - batch_start)

        tensors = {key: torch.cat(parts).contiguous() for key, parts in outputs.items()}
        tensors.update({
            "global_positions": torch.arange(start, start + len(shard_pairs), dtype=torch.int64),
            "dataset_indices": query_dataset_indices.cpu(),
            "context_dataset_indices": context_dataset_indices.cpu(),
            "frame_indices": frame_indices[query_rows].cpu().to(torch.int32),
            "source_lengths": source_lengths[query_rows].cpu().to(torch.int32),
            "context_frame_indices": frame_indices[context_rows].cpu().to(torch.int32),
            "context_source_lengths": source_lengths[context_rows].cpu().to(torch.int32),
        })
        _atomic_save(tensors, tensor_path)
        records = []
        relative_path = str(tensor_path.relative_to(output))
        for offset, (query_id, context_id, _, _, occurrences) in enumerate(shard_pairs):
            records.append({
                "trajectory_id": query_id,
                "context_trajectory_id": context_id,
                "global_position": start + offset,
                "label_file": relative_path,
                "label_offset": offset,
                "occurrences": occurrences,
            })
        _atomic_write_jsonl(records, metadata_path)
    progress.close()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_index(output)
        manifest = {
            **label_config,
            "num_cached_labels": count,
            "index": "index.jsonl",
            "complete": count == len(pairs),
        }
        _atomic_write_json(manifest, output / "manifest.json")
        print(f"Pair-keyed DTW cache complete: {count}/{len(pairs)} labels at {output}")


if __name__ == "__main__":
    main()
