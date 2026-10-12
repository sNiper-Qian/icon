#!/usr/bin/env python3
"""Cache 16-frame alignment embeddings from the processed RBM dataset.

Launch on two GPUs with, for example::

    accelerate launch --config_file robometer/configs/distributed/ddp.yaml \
      --num_processes 2 scripts/cache_rbm_alignment_embeddings.py

Each process owns disjoint deterministic shards and loads a full inference-only
copy of the model. Existing complete shards are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from accelerate import Accelerator
from omegaconf import OmegaConf
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.dataset_types import AlignmentSample
from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import (
    camera_view_from_trajectory,
    has_same_source_and_view,
    resolve_dataset_keys,
)
from robometer.data.index_sampling import derive_index_seed
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor


CACHE_FORMAT_VERSION = 2


def _load_config(checkpoint: Path) -> ExperimentConfig:
    candidates = (checkpoint / "config.yaml", checkpoint.parent / "config.yaml")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(f"No config.yaml found for {checkpoint}")
    config = OmegaConf.create(yaml.safe_load(config_path.read_text()))
    return convert_hydra_to_dataclass(config, ExperimentConfig)


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _canonical_context_map(dataset: AlignmentDataset, seed: int) -> dict[int, int]:
    """Choose one reproducible, distinct strict context for every successful anchor."""
    result: dict[int, int] = {}
    for group_indices in dataset._eligible_by_task.values():
        ordered = sorted(group_indices)
        if len(ordered) < 2:
            continue
        for position, trajectory_idx in enumerate(ordered):
            context_seed = derive_index_seed(seed, trajectory_idx, "embedding-cache-context")
            candidate_position = context_seed % (len(ordered) - 1)
            if candidate_position >= position:
                candidate_position += 1
            result[trajectory_idx] = ordered[candidate_position]
    return result


@dataclass(frozen=True)
class CacheEntry:
    global_position: int
    dataset_index: int
    context_dataset_index: int
    shard_id: int


class TrajectoryCacheDataset(Dataset):
    """Load a deterministic, evenly spaced view of each cache entry."""

    def __init__(self, alignment_dataset: AlignmentDataset, entries: list[CacheEntry], frames: int, seed: int):
        self.alignment_dataset = alignment_dataset
        self.entries = entries
        self.frames = int(frames)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        item = self.alignment_dataset.dataset[entry.dataset_index]
        context_item = self.alignment_dataset.dataset[entry.context_dataset_index]
        if item.get("id") == context_item.get("id"):
            raise RuntimeError(f"Anchor and context must be distinct: {item.get('id')}")
        if item.get("task") != context_item.get("task"):
            raise RuntimeError("Anchor and context tasks do not match")
        if not has_same_source_and_view(item, context_item):
            raise RuntimeError("Anchor and context do not have the same data source and camera view")
        rng = random.Random(
            derive_index_seed(self.seed, entry.dataset_index, "embedding-cache-frames")
        )
        try:
            trajectory = self.alignment_dataset._load_sampled_trajectory(item, self.frames, rng)
        except (OSError, RuntimeError, ValueError) as exc:
            return {
                "error": repr(exc),
                "global_position": entry.global_position,
                "dataset_index": entry.dataset_index,
                "context_dataset_index": entry.context_dataset_index,
                "shard_id": entry.shard_id,
                "trajectory_id": str(item.get("id")),
            }
        metadata = trajectory.metadata or {}
        source_length = int(metadata["alignment_source_length"])
        frame_indices = [int(value) for value in metadata["alignment_frame_indices"]]
        if (
            len(frame_indices) != self.frames
            or len(set(frame_indices)) != self.frames
            or frame_indices != sorted(frame_indices)
            or frame_indices[0] != 0
            or frame_indices[-1] != source_length - 1
        ):
            raise RuntimeError(
                f"Invalid endpoint-preserving frame indices for {item.get('id')}: "
                f"source_length={source_length}, indices={frame_indices}"
            )
        return {
            "trajectory": trajectory,
            "global_position": entry.global_position,
            "dataset_index": entry.dataset_index,
            "context_dataset_index": entry.context_dataset_index,
            "shard_id": entry.shard_id,
            "trajectory_id": str(item.get("id")),
            "context_trajectory_id": str(context_item.get("id")),
            "task": str(item.get("task")),
            "data_source": str(item.get("data_source")),
            "camera_view": camera_view_from_trajectory(item),
            "source_length": source_length,
            "frame_indices": frame_indices,
        }


class SingleTrajectoryAlignmentCollator:
    """Reuse AlignmentBatchCollator without redundantly encoding a context."""

    def __init__(self, alignment_collator):
        self.alignment_collator = alignment_collator

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        errors = [{key: value for key, value in row.items() if key != "trajectory"} for row in rows if "error" in row]
        valid_rows = [row for row in rows if "error" not in row]
        if not valid_rows:
            return {"errors": errors, "records": [], "model_batch": None, "valid_count": 0}

        trajectories = [row["trajectory"] for row in valid_rows]
        padded_count = len(trajectories)
        if padded_count % 2:
            trajectories.append(trajectories[-1])
            padded_count += 1
        half = padded_count // 2
        samples = [
            AlignmentSample(trajectory_a=trajectories[index], trajectory_b=trajectories[half + index])
            for index in range(half)
        ]
        model_batch = self.alignment_collator(samples)
        records = [{key: value for key, value in row.items() if key != "trajectory"} for row in valid_rows]
        return {
            "errors": errors,
            "records": records,
            "model_batch": model_batch,
            "valid_count": len(valid_rows),
            "padded_count": padded_count,
        }


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(path)


def _atomic_write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_shard(
    *,
    output: Path,
    rank: int,
    shard_id: int,
    embeddings: list[torch.Tensor],
    records: list[dict[str, Any]],
    save_dtype: torch.dtype,
) -> tuple[Path, Path]:
    rank_dir = output / f"rank_{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = rank_dir / f"shard_{shard_id:05d}.safetensors"
    metadata_path = rank_dir / f"shard_{shard_id:05d}.jsonl"
    embedding_tensor = torch.cat(embeddings, dim=0).to(dtype=save_dtype).contiguous()
    if embedding_tensor.ndim != 3:
        raise ValueError(f"Expected [N,T,D] embeddings, got {tuple(embedding_tensor.shape)}")
    if not torch.isfinite(embedding_tensor.float()).all():
        raise ValueError(f"Non-finite embeddings in rank {rank}, shard {shard_id}")

    relative_tensor_path = str(tensor_path.relative_to(output))
    for offset, record in enumerate(records):
        record["embedding_file"] = relative_tensor_path
        record["embedding_offset"] = offset

    tensors = {
        "embeddings": embedding_tensor,
        "dataset_indices": torch.tensor([row["dataset_index"] for row in records], dtype=torch.int64),
        "context_dataset_indices": torch.tensor(
            [row["context_dataset_index"] for row in records], dtype=torch.int64
        ),
        "global_positions": torch.tensor([row["global_position"] for row in records], dtype=torch.int64),
        "frame_indices": torch.tensor([row["frame_indices"] for row in records], dtype=torch.int32),
        "source_lengths": torch.tensor([row["source_length"] for row in records], dtype=torch.int32),
    }
    _atomic_save_safetensors(tensors, tensor_path)
    _atomic_write_jsonl(records, metadata_path)
    return tensor_path, metadata_path


def _extract_embeddings(model, model_inputs: dict[str, Any], device: torch.device) -> torch.Tensor:
    model_inputs = {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in model_inputs.items()
    }
    output, _ = model(**model_inputs, sample_type="alignment")
    embeddings = output.alignment_embeddings
    if isinstance(embeddings, list):
        embeddings = torch.cat(embeddings, dim=0)
    return embeddings


def _merge_global_index(output: Path, world_size: int) -> int:
    destination = output / "index.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w") as writer:
        for rank in range(world_size):
            for metadata_path in sorted((output / f"rank_{rank:02d}").glob("shard_*.jsonl")):
                with metadata_path.open() as reader:
                    for line in reader:
                        writer.write(line)
                        count += 1
    temporary.replace(destination)
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/"
            "ckpt-eval_loss=-1.0172_step=3250"
        ),
    )
    parser.add_argument("--dataset-key", default="rbm-1m-id")
    parser.add_argument("--dataset-backend", choices=("raw", "processed"), default="processed")
    parser.add_argument(
        "--raw-datasets",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_DATASET_PATH", "/data/robometer_raw_datasets")),
    )
    parser.add_argument(
        "--raw-metadata-cache",
        type=Path,
        default=Path(
            os.environ.get("ROBOMETER_RAW_METADATA_CACHE_PATH", "/data/robometer_raw_metadata_cache")
        ),
    )
    parser.add_argument(
        "--processed-datasets",
        type=Path,
        default=Path(
            os.environ.get("ROBOMETER_PROCESSED_DATASETS_PATH", "/share/cqian/robometer_processed_datasets")
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--frames",
        type=int,
        default=16,
        help="Evenly spaced frames per trajectory; the first and final frames are included",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Single trajectories per GPU batch")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers per GPU")
    parser.add_argument("--shard-size", type=int, default=8192, help="Trajectories per rank-local shard")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-unsloth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the checkpoint's Unsloth setting",
    )
    parser.add_argument("--max-trajectories", type=int, help="Limit globally for a smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Build the index and report work without loading the model")
    args = parser.parse_args()

    if args.frames < 2:
        raise ValueError("--frames must be at least 2")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2")
    if args.shard_size < args.batch_size or args.shard_size % args.batch_size:
        raise ValueError("--shard-size must be a positive multiple of --batch-size")
    if args.max_trajectories is not None and args.max_trajectories < 1:
        raise ValueError("--max-trajectories must be positive")

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    checkpoint = args.checkpoint.resolve()
    output = (
        args.output
        or checkpoint / f"embedding_cache_{args.dataset_key.replace('-', '_')}_{args.frames}frames_strict"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)

    os.environ["ROBOMETER_DATASET_PATH"] = str(args.raw_datasets.resolve())
    os.environ["ROBOMETER_RAW_METADATA_CACHE_PATH"] = str(args.raw_metadata_cache.resolve())
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())

    cfg = _load_config(checkpoint)
    if args.use_unsloth is not None:
        cfg.model.use_unsloth = args.use_unsloth
    cfg.data.dataset_backend = args.dataset_backend
    cfg.data.train_datasets = resolve_dataset_keys([args.dataset_key], split="train")
    cfg.data.eval_datasets = []
    cfg.data.require_same_source_and_view = True
    cfg.data.alignment_min_frames = args.frames
    cfg.data.alignment_max_frames = args.frames
    cfg.data.alignment_frame_jitter = 0.0
    cfg.data.alignment_image_augmentation = False
    # BaseDataset drops trajectories with ``num_frames <= min_frames``.  Use
    # frames - 1 so a trajectory containing exactly 16 frames remains valid.
    # AlignmentDataset independently enforces ``num_frames >= args.frames``.
    cfg.data.min_frames_per_trajectory = args.frames - 1

    alignment_dataset = AlignmentDataset(cfg.data, is_evaluation=False)
    eligible_indices = sorted({trajectory_idx for _, trajectory_idx in alignment_dataset._anchors})
    context_by_index = _canonical_context_map(alignment_dataset, args.seed)
    eligible_indices = [index for index in eligible_indices if index in context_by_index]
    if args.max_trajectories is not None:
        eligible_indices = eligible_indices[: args.max_trajectories]

    config_record = {
        "format_version": CACHE_FORMAT_VERSION,
        "checkpoint": str(checkpoint),
        "dataset_key": args.dataset_key,
        "dataset_backend": args.dataset_backend,
        "frames": args.frames,
        "embedding_dimension": int(cfg.model.alignment_dim),
        "dtype": args.dtype,
        "strict_matching": True,
        "endpoint_preserving": True,
        "endpoint_scope": "processed_trajectory",
        "frame_jitter": 0.0,
        "minimum_source_frames": args.frames,
        "use_unsloth": bool(cfg.model.use_unsloth),
        "embedding_representation": "alignment_projection_l2_normalized",
        "seed": args.seed,
        "world_size": world_size,
        "shard_size_per_rank": args.shard_size,
        "num_eligible_trajectories": len(eligible_indices),
        "max_trajectories": args.max_trajectories,
    }
    config_path = output / "cache_config.json"
    if accelerator.is_main_process:
        print(json.dumps(config_record, indent=2, sort_keys=True))
        if not args.dry_run:
            if config_path.exists():
                existing = json.loads(config_path.read_text())
                if existing != config_record:
                    raise ValueError(
                        f"Existing cache configuration at {config_path} is incompatible. "
                        "Use a different --output directory."
                    )
            else:
                temporary = config_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(config_record, indent=2, sort_keys=True) + "\n")
                temporary.replace(config_path)
    accelerator.wait_for_everyone()
    if args.dry_run:
        return

    rank_indices = eligible_indices[rank::world_size]
    entries: list[CacheEntry] = []
    completed_shards = 0
    num_rank_shards = math.ceil(len(rank_indices) / args.shard_size)
    rank_dir = output / f"rank_{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    for shard_id in range(num_rank_shards):
        start = shard_id * args.shard_size
        shard_indices = rank_indices[start : start + args.shard_size]
        tensor_path = rank_dir / f"shard_{shard_id:05d}.safetensors"
        metadata_path = rank_dir / f"shard_{shard_id:05d}.jsonl"
        if tensor_path.exists() and metadata_path.exists():
            completed_shards += 1
            continue
        if tensor_path.exists() != metadata_path.exists():
            raise RuntimeError(
                f"Incomplete shard detected: {tensor_path} / {metadata_path}. "
                "Remove the incomplete file before resuming."
            )
        for local_offset, dataset_index in enumerate(shard_indices):
            rank_position = start + local_offset
            global_position = rank + rank_position * world_size
            entries.append(
                CacheEntry(
                    global_position=global_position,
                    dataset_index=dataset_index,
                    context_dataset_index=context_by_index[dataset_index],
                    shard_id=shard_id,
                )
            )

    if not entries:
        print(f"Rank {rank}: all {completed_shards} shards already complete")
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            count = _merge_global_index(output, world_size)
            print(f"Cache complete: {count} embeddings at {output}")
        return

    tokenizer, processor, model = setup_model_and_processor(
        cfg.model,
        hf_model_id=str(checkpoint),
        peft_config=cfg.peft,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device)
    model.eval()
    alignment_collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    cache_collator = SingleTrajectoryAlignmentCollator(alignment_collator)
    cache_dataset = TrajectoryCacheDataset(alignment_dataset, entries, args.frames, args.seed)
    dataloader = DataLoader(
        cache_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        collate_fn=cache_collator,
        drop_last=False,
    )

    save_dtype = _dtype_from_name(args.dtype)
    amp_enabled = device.type == "cuda" and bool(cfg.training.bf16 or cfg.training.fp16)
    amp_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16
    active_shard: int | None = None
    shard_embeddings: list[torch.Tensor] = []
    shard_records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    written_shards = 0
    progress = tqdm(
        total=len(entries),
        desc=f"rank {rank} embedding cache",
        unit="trajectory",
        disable=not accelerator.is_local_main_process,
    )

    def flush_active_shard() -> None:
        nonlocal shard_embeddings, shard_records, written_shards
        if active_shard is None or not shard_records:
            shard_embeddings = []
            shard_records = []
            return
        _write_shard(
            output=output,
            rank=rank,
            shard_id=active_shard,
            embeddings=shard_embeddings,
            records=shard_records,
            save_dtype=save_dtype,
        )
        written_shards += 1
        shard_embeddings = []
        shard_records = []

    with torch.inference_mode():
        for batch in dataloader:
            records = batch["records"]
            errors = batch["errors"]
            failures.extend(errors)
            batch_size_with_errors = len(records) + len(errors)
            batch_shards = {record["shard_id"] for record in records + errors}
            if len(batch_shards) != 1:
                raise RuntimeError(f"A batch crossed shard boundaries: {sorted(batch_shards)}")
            batch_shard = next(iter(batch_shards))
            if active_shard is None:
                active_shard = batch_shard
            elif batch_shard != active_shard:
                flush_active_shard()
                active_shard = batch_shard

            if records:
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    flat_embeddings = _extract_embeddings(
                        model,
                        batch["model_batch"]["model_inputs"],
                        device,
                    )
                expected = batch["padded_count"] * args.frames
                if flat_embeddings.ndim != 2 or flat_embeddings.shape[0] != expected:
                    raise ValueError(
                        f"Expected [{expected},D] frame embeddings, got {tuple(flat_embeddings.shape)}"
                    )
                trajectory_embeddings = flat_embeddings.reshape(
                    batch["padded_count"], args.frames, -1
                )[: batch["valid_count"]]
                shard_embeddings.append(trajectory_embeddings.detach().to("cpu", dtype=save_dtype))
                shard_records.extend(records)
            progress.update(batch_size_with_errors)
    flush_active_shard()
    progress.close()

    failure_path = rank_dir / "failures.jsonl"
    _atomic_write_jsonl(failures, failure_path)
    rank_manifest = {
        "rank": rank,
        "world_size": world_size,
        "assigned_trajectories": len(rank_indices),
        "requested_trajectories_this_run": len(entries),
        "completed_shards_before_run": completed_shards,
        "written_shards": written_shards,
        "failures": len(failures),
    }
    rank_manifest_path = rank_dir / "manifest.json"
    temporary_manifest = rank_manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(rank_manifest, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(rank_manifest_path)
    print(f"Rank {rank}: {rank_manifest}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_global_index(output, world_size)
        final_manifest = dict(config_record)
        final_manifest.update({
            "num_cached_embeddings": count,
            "index": "index.jsonl",
            "complete": count == len(eligible_indices),
        })
        manifest_path = output / "manifest.json"
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(final_manifest, indent=2, sort_keys=True) + "\n")
        temporary.replace(manifest_path)
        print(f"Cache complete: {count}/{len(eligible_indices)} embeddings at {output}")


if __name__ == "__main__":
    main()
