#!/usr/bin/env python3
"""Cache alignment embeddings for short raw videos using every frame."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from robometer.data.dataset_types import Trajectory
from robometer.data.datasets.raw_cache import RawVideoFrames
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor
from scripts.cache_rbm_alignment_embeddings import (
    CACHE_FORMAT_VERSION,
    SingleTrajectoryAlignmentCollator,
    _dtype_from_name,
    _extract_embeddings,
    _load_config,
)


@dataclass(frozen=True)
class ShortRecord:
    global_position: int
    trajectory_id: str
    path: str
    task: str
    data_source: str
    frame_count: int
    shard_id: int


class ShortVideoDataset(Dataset):
    def __init__(self, records: list[ShortRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        try:
            indices = list(range(record.frame_count))
            frames = RawVideoFrames(record.path, record.frame_count, record.frame_count)[indices]
            trajectory = Trajectory(
                id=record.trajectory_id,
                task=record.task,
                data_source=record.data_source,
                quality_label="successful",
                frames=np.asarray(frames),
                frames_shape=np.asarray(frames).shape,
                metadata={
                    "alignment_source_length": record.frame_count,
                    "alignment_frame_indices": indices,
                    "alignment_sample_count": record.frame_count,
                    "evaluation": True,
                },
            )
            return {
                "trajectory": trajectory,
                "global_position": record.global_position,
                "dataset_index": record.global_position,
                "trajectory_id": record.trajectory_id,
                "task": record.task,
                "data_source": record.data_source,
                "source_path": record.path,
                "source_length": record.frame_count,
                "frame_indices": indices,
                "frame_count": record.frame_count,
                "shard_id": record.shard_id,
            }
        except (OSError, RuntimeError, ValueError) as exc:
            return {
                "error": repr(exc),
                "global_position": record.global_position,
                "dataset_index": record.global_position,
                "trajectory_id": record.trajectory_id,
                "frame_count": record.frame_count,
                "shard_id": record.shard_id,
            }


def _atomic_json(record: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as writer:
        for record in records:
            writer.write(json.dumps(record, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_shard(
    output: Path,
    rank: int,
    frame_count: int,
    shard_id: int,
    embeddings: list[torch.Tensor],
    records: list[dict[str, Any]],
    dtype: torch.dtype,
) -> None:
    shard_dir = output / f"frames_{frame_count:02d}" / f"rank_{rank:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = shard_dir / f"shard_{shard_id:05d}.safetensors"
    metadata_path = tensor_path.with_suffix(".jsonl")
    tensor = torch.cat(embeddings).to(dtype=dtype).contiguous()
    if tensor.ndim != 3 or tensor.shape[1] != frame_count:
        raise ValueError(f"Expected [N,{frame_count},D], got {tuple(tensor.shape)}")
    relative_path = str(tensor_path.relative_to(output))
    for offset, record in enumerate(records):
        record["embedding_file"] = relative_path
        record["embedding_offset"] = offset
    save_tensors = {
        "embeddings": tensor,
        "dataset_indices": torch.tensor([r["dataset_index"] for r in records], dtype=torch.int64),
        "global_positions": torch.tensor([r["global_position"] for r in records], dtype=torch.int64),
        "frame_indices": torch.tensor([r["frame_indices"] for r in records], dtype=torch.int32),
        "source_lengths": torch.tensor([r["source_length"] for r in records], dtype=torch.int32),
    }
    temporary = tensor_path.with_suffix(tensor_path.suffix + ".tmp")
    save_file(save_tensors, str(temporary))
    temporary.replace(tensor_path)
    _atomic_jsonl(records, metadata_path)


def _merge_index(output: Path) -> int:
    paths = sorted(output.glob("frames_*/rank_*/shard_*.jsonl"))
    destination = output / "index.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w") as writer:
        for path in paths:
            for line in path.read_text().splitlines():
                if line:
                    writer.write(line + "\n")
                    count += 1
    temporary.replace(destination)
    return count


def _load_records(path: Path, minimum: int, maximum: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open() as reader:
        for line in reader:
            if not line.strip():
                continue
            record = json.loads(line)
            frame_count = int(record["raw_num_frames"])
            if not minimum <= frame_count <= maximum:
                continue
            trajectory_id = str(record["trajectory_id"])
            if trajectory_id in seen:
                raise ValueError(f"Duplicate trajectory ID in {path}: {trajectory_id}")
            seen.add(trajectory_id)
            records.append(record)
    return sorted(records, key=lambda row: (int(row["raw_num_frames"]), str(row["trajectory_id"])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("visualizations/short_raw_videos_under_16_frames/manifest.jsonl"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-frames", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=8192)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--use-unsloth", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.min_frames < 2 or args.max_frames < args.min_frames:
        raise ValueError("Invalid short trajectory frame range")
    if args.batch_size < 2 or args.shard_size < args.batch_size or args.shard_size % args.batch_size:
        raise ValueError("--shard-size must be a positive multiple of --batch-size >= 2")

    accelerator = Accelerator()
    rank, world_size, device = accelerator.process_index, accelerator.num_processes, accelerator.device
    checkpoint = args.checkpoint.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output = (args.output or checkpoint / "embedding_cache_rbm_1m_id_short_all_frames").expanduser().resolve()
    source_records = _load_records(manifest_path, args.min_frames, args.max_frames)
    if args.max_trajectories is not None:
        source_records = source_records[: args.max_trajectories]

    config = _load_config(checkpoint)
    if args.use_unsloth is not None:
        config.model.use_unsloth = args.use_unsloth
    config.data.alignment_image_augmentation = False
    config_record = {
        "format_version": CACHE_FORMAT_VERSION,
        "checkpoint": str(checkpoint),
        "dataset_key": "rbm-1m-id",
        "dataset_backend": "raw",
        "frames": None,
        "minimum_source_frames": args.min_frames,
        "maximum_source_frames": args.max_frames,
        "all_source_frames": True,
        "embedding_dimension": int(config.model.alignment_dim),
        "dtype": args.dtype,
        "strict_matching": True,
        "source_manifest": str(manifest_path),
        "use_unsloth": bool(config.model.use_unsloth),
        "embedding_representation": "alignment_projection_l2_normalized",
        "world_size": world_size,
        "shard_size_per_rank_per_length": args.shard_size,
        "num_eligible_trajectories": len(source_records),
        "max_trajectories": args.max_trajectories,
    }
    if accelerator.is_main_process:
        if not args.dry_run:
            output.mkdir(parents=True, exist_ok=True)
        config_path = output / "cache_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config_record:
            raise ValueError(f"Existing short embedding cache is incompatible: {config_path}")
        if not args.dry_run:
            _atomic_json(config_record, config_path)
        print(json.dumps(config_record, indent=2, sort_keys=True))
    accelerator.wait_for_everyone()
    if args.dry_run:
        return

    indexed = [(position, record) for position, record in enumerate(source_records)]
    rank_records: list[ShortRecord] = []
    for frame_count in range(args.min_frames, args.max_frames + 1):
        group = [(position, row) for position, row in indexed if int(row["raw_num_frames"]) == frame_count]
        for rank_position, (position, row) in enumerate(group[rank::world_size]):
            rank_records.append(
                ShortRecord(
                    global_position=position,
                    trajectory_id=str(row["trajectory_id"]),
                    path=str(row["source_path"]),
                    task=str(row["task"]),
                    data_source=str(row["data_source"]),
                    frame_count=frame_count,
                    shard_id=rank_position // args.shard_size,
                )
            )

    pending: list[ShortRecord] = []
    for record in rank_records:
        shard_dir = output / f"frames_{record.frame_count:02d}" / f"rank_{rank:02d}"
        tensor_path = shard_dir / f"shard_{record.shard_id:05d}.safetensors"
        metadata_path = tensor_path.with_suffix(".jsonl")
        if tensor_path.exists() != metadata_path.exists():
            raise RuntimeError(f"Incomplete short embedding shard: {tensor_path}")
        if not tensor_path.exists():
            pending.append(record)
    if not pending:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            count = _merge_index(output)
            _atomic_json(
                {
                    **config_record,
                    "num_cached_embeddings": count,
                    "index": "index.jsonl",
                    "complete": count == len(source_records),
                },
                output / "manifest.json",
            )
        return

    tokenizer, processor, model = setup_model_and_processor(
        config.model, hf_model_id=str(checkpoint), peft_config=config.peft
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    collator = SingleTrajectoryAlignmentCollator(setup_batch_collator(processor, tokenizer, config, is_eval=True))
    save_dtype = _dtype_from_name(args.dtype)
    amp_enabled = device.type == "cuda" and bool(config.training.bf16 or config.training.fp16)
    amp_dtype = torch.bfloat16 if config.training.bf16 else torch.float16
    failures: list[dict[str, Any]] = []
    progress = tqdm(
        total=len(pending), desc=f"rank {rank} short embeddings", disable=not accelerator.is_local_main_process
    )

    for frame_count in range(args.min_frames, args.max_frames + 1):
        group = [record for record in pending if record.frame_count == frame_count]
        shard_ids = sorted({record.shard_id for record in group})
        for shard_id in shard_ids:
            shard_records = [record for record in group if record.shard_id == shard_id]
            dataset = ShortVideoDataset(shard_records)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                collate_fn=collator,
            )
            embeddings: list[torch.Tensor] = []
            metadata: list[dict[str, Any]] = []
            shard_failures: list[dict[str, Any]] = []
            with torch.inference_mode():
                for batch in loader:
                    shard_failures.extend(batch["errors"])
                    if batch["records"]:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            flat = _extract_embeddings(model, batch["model_batch"]["model_inputs"], device)
                        expected = batch["padded_count"] * frame_count
                        if flat.ndim != 2 or flat.shape[0] != expected:
                            raise ValueError(f"Expected [{expected},D], got {tuple(flat.shape)}")
                        embeddings.append(
                            flat.reshape(batch["padded_count"], frame_count, -1)[: batch["valid_count"]].cpu()
                        )
                        metadata.extend(batch["records"])
                    progress.update(len(batch["records"]) + len(batch["errors"]))
            failures.extend(shard_failures)
            if shard_failures:
                continue
            if metadata:
                _write_shard(output, rank, frame_count, shard_records[0].shard_id, embeddings, metadata, save_dtype)
    progress.close()
    rank_dir = output / f"rank_{rank:02d}"
    rank_dir.mkdir(exist_ok=True)
    _atomic_jsonl(failures, rank_dir / "failures.jsonl")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_index(output)
        final = {
            **config_record,
            "num_cached_embeddings": count,
            "index": "index.jsonl",
            "complete": count == len(source_records),
        }
        _atomic_json(final, output / "manifest.json")
        print(f"Short embedding cache: {count}/{len(source_records)} at {output}")


if __name__ == "__main__":
    main()
