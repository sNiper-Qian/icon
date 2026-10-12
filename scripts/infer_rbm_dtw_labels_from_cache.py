#!/usr/bin/env python3
"""Infer per-frame monotonic Smooth-DTW labels from an RBM embedding cache.

The input is produced by ``cache_rbm_alignment_embeddings.py``.  No vision
model is loaded: every trajectory is aligned to the deterministic strict
context recorded in the embedding cache.  Output shards mirror the input
layout and are safe to resume after interruption.

Example::

    accelerate launch --config_file robometer/configs/distributed/ddp.yaml \
      --num_processes 2 scripts/infer_rbm_dtw_labels_from_cache.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from accelerate import Accelerator
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm.auto import tqdm

from robometer.trainers.alignment_losses import smooth_dtw_probabilities

LABEL_CACHE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class InputShard:
    tensor_path: Path
    metadata_path: Path
    relative_tensor_path: Path
    relative_metadata_path: Path
    rows: int


def calibrate_successful_progress(raw_labels: torch.Tensor) -> torch.Tensor:
    """Map successful labels to [0, 1], enforce monotonicity, and fix endpoints."""
    if raw_labels.ndim != 2 or raw_labels.shape[1] < 2:
        raise ValueError(f"Expected [B,T] labels with T >= 2, got {tuple(raw_labels.shape)}")
    denominator = (raw_labels[:, -1] - raw_labels[:, 0]).clamp_min(1e-6)
    calibrated = (raw_labels - raw_labels[:, :1]) / denominator.unsqueeze(1)
    calibrated = calibrated.clamp(0.0, 1.0).cummax(dim=1).values
    calibrated[:, 0] = 0.0
    calibrated[:, -1] = 1.0
    return calibrated


def _pearson_per_row(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    predicted_centered = predicted.float() - predicted.float().mean(dim=1, keepdim=True)
    target_centered = target.float() - target.float().mean(dim=1, keepdim=True)
    numerator = (predicted_centered * target_centered).sum(dim=1)
    denominator = predicted_centered.square().sum(dim=1).sqrt() * target_centered.square().sum(dim=1).sqrt()
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1e-12),
        torch.zeros_like(numerator),
    )


def infer_dtw_labels(
    query_embeddings: torch.Tensor,
    context_embeddings: torch.Tensor,
    query_positions: torch.Tensor,
    context_positions: torch.Tensor,
    *,
    softmax_temperature: float,
    sdtw_temperature: float,
    column_temperature: float,
    calibrate_endpoints: bool,
) -> dict[str, torch.Tensor]:
    """Infer raw and calibrated query progress from a strict context."""
    probabilities, path_cost = smooth_dtw_probabilities(
        query_embeddings,
        context_embeddings,
        softmax_temperature=softmax_temperature,
        sdtw_temperature=sdtw_temperature,
        column_temperature=column_temperature,
    )
    raw_labels = torch.bmm(probabilities.float(), context_positions.float().unsqueeze(-1)).squeeze(-1)
    labels = calibrate_successful_progress(raw_labels) if calibrate_endpoints else raw_labels.clone()
    return {
        "dtw_labels": labels,
        "raw_dtw_labels": raw_labels,
        "dtw_path_costs": path_cost.float().reshape(-1),
        "endpoint_spans": (raw_labels[:, -1] - raw_labels[:, 0]).float(),
        "pearson": _pearson_per_row(labels, query_positions),
        "mae": (labels.float() - query_positions.float()).abs().mean(dim=1),
    }


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(path)


def _atomic_write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_write_json(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _discover_complete_shards(cache: Path) -> list[InputShard]:
    tensor_paths = sorted(cache.glob("rank_*/shard_*.safetensors"))
    if not tensor_paths:
        raise FileNotFoundError(f"No embedding shards found under {cache}")
    shards: list[InputShard] = []
    for tensor_path in tensor_paths:
        metadata_path = tensor_path.with_suffix(".jsonl")
        if not metadata_path.is_file():
            raise RuntimeError(f"Embedding shard is missing metadata: {metadata_path}")
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            rows = int(handle.get_slice("embeddings").get_shape()[0])
        shards.append(
            InputShard(
                tensor_path=tensor_path,
                metadata_path=metadata_path,
                relative_tensor_path=tensor_path.relative_to(cache),
                relative_metadata_path=metadata_path.relative_to(cache),
                rows=rows,
            )
        )
    return shards


def _load_alignment_temperatures(cache_config: dict[str, Any]) -> tuple[float, float, float]:
    checkpoint = Path(cache_config["checkpoint"])
    candidates = (checkpoint / "config.yaml", checkpoint.parent / "config.yaml")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(f"Could not find checkpoint config.yaml for {checkpoint}")
    config = yaml.safe_load(config_path.read_text())
    loss = config.get("loss", {})
    return (
        float(loss.get("alignment_softmax_temperature", 0.1)),
        float(loss.get("alignment_sdtw_temperature", 1.0)),
        float(loss.get("alignment_column_temperature", 0.1)),
    )


def _load_embedding_table(
    shards: list[InputShard],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Load embeddings once and construct a dataset-index lookup table."""
    total_rows = sum(shard.rows for shard in shards)
    with safe_open(str(shards[0].tensor_path), framework="pt", device="cpu") as handle:
        shape = handle.get_slice("embeddings").get_shape()
        first_embedding = handle.get_tensor("embeddings")
    if len(shape) != 3:
        raise ValueError(f"Expected [N,T,D] embeddings, got {shape}")
    frames, dimension = int(shape[1]), int(shape[2])
    embeddings = torch.empty((total_rows, frames, dimension), dtype=first_embedding.dtype)
    dataset_indices = torch.empty(total_rows, dtype=torch.int64)
    frame_indices = torch.empty((total_rows, frames), dtype=torch.int64)
    source_lengths = torch.empty(total_rows, dtype=torch.int64)

    offset = 0
    for shard in tqdm(shards, desc="loading embedding shards", unit="shard"):
        with safe_open(str(shard.tensor_path), framework="pt", device="cpu") as handle:
            shard_embeddings = handle.get_tensor("embeddings")
            count = int(shard_embeddings.shape[0])
            if tuple(shard_embeddings.shape[1:]) != (frames, dimension):
                raise ValueError(f"Inconsistent embedding shape in {shard.tensor_path}")
            row_slice = slice(offset, offset + count)
            embeddings[row_slice].copy_(shard_embeddings)
            dataset_indices[row_slice].copy_(handle.get_tensor("dataset_indices"))
            frame_indices[row_slice].copy_(handle.get_tensor("frame_indices").long())
            source_lengths[row_slice].copy_(handle.get_tensor("source_lengths").long())
        offset += count

    if torch.unique(dataset_indices).numel() != total_rows:
        raise ValueError("Embedding cache contains duplicate dataset_indices")
    if int(source_lengths.min()) < frames:
        raise ValueError("Embedding cache contains a trajectory shorter than its sampled frame count")
    positions = frame_indices.float() / (source_lengths.float().unsqueeze(1) - 1.0)
    if not torch.all(frame_indices[:, 0] == 0) or not torch.all(frame_indices[:, -1] == source_lengths - 1):
        raise ValueError("Embedding cache does not preserve trajectory endpoints")

    lookup = torch.full((int(dataset_indices.max()) + 1,), -1, dtype=torch.int64)
    lookup[dataset_indices] = torch.arange(total_rows, dtype=torch.int64)
    return embeddings, positions, lookup, dataset_indices, frame_indices, source_lengths


def _merge_output_index(output: Path) -> int:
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path(
            "logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/"
            "ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8192, help="DTW pairs per GPU batch")
    parser.add_argument("--save-dtype", choices=("bfloat16", "float16", "float32"), default="float32")
    parser.add_argument(
        "--calibrate-endpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Anchor successful labels to 0/1 and enforce nondecreasing progress",
    )
    parser.add_argument("--softmax-temperature", type=float)
    parser.add_argument("--sdtw-temperature", type=float)
    parser.add_argument("--column-temperature", type=float)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    cache = args.embedding_cache.resolve()
    output = (args.output or cache / "dtw_label_cache_monotonic").resolve()
    output.mkdir(parents=True, exist_ok=True)

    cache_config_path = cache / "cache_config.json"
    cache_manifest_path = cache / "manifest.json"
    if not cache_config_path.is_file():
        raise FileNotFoundError(f"Missing embedding cache config: {cache_config_path}")
    if not cache_manifest_path.is_file():
        raise RuntimeError(
            f"Embedding cache is not complete yet: {cache_manifest_path} does not exist. "
            "Wait for embedding generation to finish before inferring labels."
        )
    cache_config = json.loads(cache_config_path.read_text())
    cache_manifest = json.loads(cache_manifest_path.read_text())
    if not cache_manifest.get("complete", False):
        raise RuntimeError("Embedding cache manifest is present but complete=false")
    if cache_config.get("embedding_representation") != "alignment_projection_l2_normalized":
        raise ValueError("Expected normalized alignment-projection embeddings")

    shards = _discover_complete_shards(cache)
    cached_rows = sum(shard.rows for shard in shards)
    expected_rows = int(cache_manifest["num_cached_embeddings"])
    if cached_rows != expected_rows:
        raise RuntimeError(f"Found {cached_rows} shard rows, but manifest reports {expected_rows}")

    default_softmax, default_sdtw, default_column = _load_alignment_temperatures(cache_config)
    softmax_temperature = (
        default_softmax if args.softmax_temperature is None else args.softmax_temperature
    )
    sdtw_temperature = default_sdtw if args.sdtw_temperature is None else args.sdtw_temperature
    column_temperature = (
        default_column if args.column_temperature is None else args.column_temperature
    )
    if min(softmax_temperature, sdtw_temperature, column_temperature) <= 0:
        raise ValueError("All DTW temperatures must be positive")

    label_config = {
        "format_version": LABEL_CACHE_FORMAT_VERSION,
        "embedding_cache": str(cache),
        "embedding_cache_format_version": cache_config["format_version"],
        "embedding_checkpoint": cache_config["checkpoint"],
        "dataset_key": cache_config["dataset_key"],
        "num_trajectories": cached_rows,
        "frames": cache_config["frames"],
        "method": "monotonic_smooth_dtw_expected_context_progress",
        "strict_matching": cache_config["strict_matching"],
        "context_selection_seed": cache_config["seed"],
        "softmax_temperature": softmax_temperature,
        "sdtw_temperature": sdtw_temperature,
        "column_temperature": column_temperature,
        "calibrate_endpoints": args.calibrate_endpoints,
        "save_dtype": args.save_dtype,
        "positions": "sampled_frame_index/(processed_trajectory_length-1)",
    }
    label_config_path = output / "cache_config.json"
    if accelerator.is_main_process:
        if label_config_path.exists():
            existing = json.loads(label_config_path.read_text())
            if existing != label_config:
                raise ValueError(
                    f"Existing label-cache configuration is incompatible: {label_config_path}. "
                    "Choose a different --output directory."
                )
        else:
            _atomic_write_json(label_config, label_config_path)
        print(json.dumps(label_config, indent=2, sort_keys=True))
    accelerator.wait_for_everyone()

    embeddings, positions, lookup, _, all_frame_indices, all_source_lengths = _load_embedding_table(shards)
    embeddings = embeddings.to(device, non_blocking=False)
    positions = positions.to(device, non_blocking=False)
    lookup = lookup.to(device, non_blocking=False)
    all_frame_indices = all_frame_indices.to(device, non_blocking=False)
    all_source_lengths = all_source_lengths.to(device, non_blocking=False)
    save_dtype = _dtype_from_name(args.save_dtype)

    assigned_shards = shards[rank::world_size]
    assigned_rows = sum(shard.rows for shard in assigned_shards)
    progress = tqdm(
        total=assigned_rows,
        desc=f"rank {rank} DTW labels",
        unit="trajectory",
        disable=not accelerator.is_local_main_process,
    )
    written_rows = 0
    skipped_rows = 0

    with torch.inference_mode():
        for shard in assigned_shards:
            output_tensor_path = output / shard.relative_tensor_path
            output_metadata_path = output / shard.relative_metadata_path
            if output_tensor_path.exists() and output_metadata_path.exists():
                skipped_rows += shard.rows
                progress.update(shard.rows)
                continue
            if output_tensor_path.exists() != output_metadata_path.exists():
                raise RuntimeError(
                    f"Incomplete label shard detected: {output_tensor_path} / {output_metadata_path}. "
                    "Remove the incomplete file before resuming."
                )

            with safe_open(str(shard.tensor_path), framework="pt", device="cpu") as handle:
                query_dataset_indices = handle.get_tensor("dataset_indices").long()
                context_dataset_indices = handle.get_tensor("context_dataset_indices").long()
                query_frame_indices = handle.get_tensor("frame_indices").to(torch.int32)
                query_source_lengths = handle.get_tensor("source_lengths").to(torch.int32)
                global_positions = handle.get_tensor("global_positions").long()

            query_index_out_of_range = int(query_dataset_indices.max()) >= lookup.numel()
            context_index_out_of_range = int(context_dataset_indices.max()) >= lookup.numel()
            if query_index_out_of_range or context_index_out_of_range:
                raise RuntimeError(f"Dataset index outside lookup range in {shard.tensor_path}")
            query_rows = lookup[query_dataset_indices.to(device)]
            context_rows = lookup[context_dataset_indices.to(device)]
            if bool((query_rows < 0).any()) or bool((context_rows < 0).any()):
                raise RuntimeError(f"A query or strict context embedding is missing for {shard.tensor_path}")

            outputs: dict[str, list[torch.Tensor]] = {
                "dtw_labels": [],
                "raw_dtw_labels": [],
                "dtw_path_costs": [],
                "endpoint_spans": [],
                "pearson": [],
                "mae": [],
            }
            for start in range(0, shard.rows, args.batch_size):
                end = min(start + args.batch_size, shard.rows)
                query_batch_rows = query_rows[start:end]
                context_batch_rows = context_rows[start:end]
                inferred = infer_dtw_labels(
                    embeddings[query_batch_rows],
                    embeddings[context_batch_rows],
                    positions[query_batch_rows],
                    positions[context_batch_rows],
                    softmax_temperature=softmax_temperature,
                    sdtw_temperature=sdtw_temperature,
                    column_temperature=column_temperature,
                    calibrate_endpoints=args.calibrate_endpoints,
                )
                for key, value in inferred.items():
                    dtype = save_dtype if key in {"dtw_labels", "raw_dtw_labels"} else torch.float32
                    outputs[key].append(value.detach().to("cpu", dtype=dtype))
                progress.update(end - start)

            context_frames = all_frame_indices[context_rows].detach().to("cpu", dtype=torch.int32)
            context_lengths = all_source_lengths[context_rows].detach().to("cpu", dtype=torch.int32)

            tensors = {key: torch.cat(parts, dim=0).contiguous() for key, parts in outputs.items()}
            tensors.update(
                {
                    "dataset_indices": query_dataset_indices.contiguous(),
                    "context_dataset_indices": context_dataset_indices.contiguous(),
                    "global_positions": global_positions.contiguous(),
                    "frame_indices": query_frame_indices.contiguous(),
                    "source_lengths": query_source_lengths.contiguous(),
                    "context_frame_indices": context_frames.contiguous(),
                    "context_source_lengths": context_lengths.contiguous(),
                }
            )
            _atomic_save_safetensors(tensors, output_tensor_path)

            records = _read_jsonl(shard.metadata_path)
            if len(records) != shard.rows:
                raise ValueError(f"Metadata row count mismatch in {shard.metadata_path}")
            relative_label_path = str(output_tensor_path.relative_to(output))
            for offset, record in enumerate(records):
                record["label_file"] = relative_label_path
                record["label_offset"] = offset
                record["label_method"] = label_config["method"]
                record["calibrated_endpoints"] = args.calibrate_endpoints
            _atomic_write_jsonl(records, output_metadata_path)
            written_rows += shard.rows

    progress.close()
    rank_manifest = {
        "rank": rank,
        "world_size": world_size,
        "assigned_shards": len(assigned_shards),
        "assigned_rows": assigned_rows,
        "written_rows": written_rows,
        "skipped_rows": skipped_rows,
    }
    _atomic_write_json(rank_manifest, output / f"worker_{rank:02d}_manifest.json")
    print(f"Rank {rank}: {rank_manifest}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_output_index(output)
        final_manifest = dict(label_config)
        final_manifest.update(
            {
                "num_cached_labels": count,
                "index": "index.jsonl",
                "complete": count == cached_rows,
            }
        )
        _atomic_write_json(final_manifest, output / "manifest.json")
        print(f"DTW label cache complete: {count}/{cached_rows} labels at {output}")


if __name__ == "__main__":
    main()
