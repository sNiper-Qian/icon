#!/usr/bin/env python3
"""Cache processed alignment embeddings missing from a pair manifest.

This complements the fixed-16 and short-raw caches.  It selects only IDs used
by a pair manifest that do not already occur in the supplied embedding caches.
Processed trajectories shorter than ``--max-frames`` use every frame; longer
trajectories use an endpoint-preserving even sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from robometer.data.dataset_types import Trajectory
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor
from scripts.cache_rbm_alignment_embeddings import (
    CACHE_FORMAT_VERSION,
    SingleTrajectoryAlignmentCollator,
    _dtype_from_name,
    _extract_embeddings,
    _load_config,
)
from scripts.cache_rbm_short_alignment_embeddings import (
    _atomic_json,
    _atomic_jsonl,
    _merge_index,
    _write_shard,
)


@dataclass(frozen=True)
class ProcessedRecord:
    global_position: int
    trajectory_id: str
    frames_path: str
    task: str
    data_source: str
    frame_count: int


class ProcessedTrajectoryDataset(Dataset):
    def __init__(self, records: list[ProcessedRecord], max_frames: int):
        self.records = records
        self.max_frames = int(max_frames)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        sample_count = min(record.frame_count, self.max_frames)
        if sample_count == record.frame_count:
            frame_indices = list(range(record.frame_count))
        else:
            frame_indices = np.rint(
                np.linspace(0, record.frame_count - 1, sample_count)
            ).astype(int).tolist()
        try:
            with np.load(record.frames_path) as archive:
                frames = np.asarray(archive["frames"])[frame_indices]
            trajectory = Trajectory(
                id=record.trajectory_id,
                task=record.task,
                data_source=record.data_source,
                quality_label="successful",
                frames=frames,
                frames_shape=frames.shape,
                metadata={
                    "alignment_source_length": record.frame_count,
                    "alignment_frame_indices": frame_indices,
                    "alignment_sample_count": sample_count,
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
                "source_path": record.frames_path,
                "source_length": record.frame_count,
                "frame_indices": frame_indices,
                "frame_count": sample_count,
                "shard_id": 0,
            }
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            return {
                "error": repr(exc),
                "global_position": record.global_position,
                "dataset_index": record.global_position,
                "trajectory_id": record.trajectory_id,
                "frame_count": sample_count,
                "shard_id": 0,
            }


def _manifest_ids(path: Path) -> tuple[set[str], str]:
    result: set[str] = set()
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for raw_line in reader:
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            result.add(str(row["trajectory_id"]))
            result.add(str(row["context_trajectory_id"]))
    return result, digest.hexdigest()


def _cached_ids(caches: list[Path]) -> set[str]:
    result: set[str] = set()
    for cache in caches:
        manifest = json.loads((cache / "manifest.json").read_text())
        if not manifest.get("complete", False):
            raise RuntimeError(f"Embedding cache is incomplete: {cache}")
        with (cache / "index.jsonl").open() as reader:
            for line in reader:
                if line.strip():
                    result.add(str(json.loads(line)["trajectory_id"]))
    return result


def _processed_records(processed_root: Path, target_ids: set[str]) -> list[ProcessedRecord]:
    found: dict[str, dict[str, Any]] = {}
    for arrow_path in tqdm(
        sorted(processed_root.glob("*/processed_dataset/data-*.arrow")),
        desc="scanning processed metadata",
        unit="shard",
    ):
        dataset = HFDataset.from_file(str(arrow_path))
        if "id" not in dataset.column_names:
            continue
        matches = [index for index, value in enumerate(dataset["id"]) if str(value) in target_ids]
        for index in matches:
            row = dataset[index]
            trajectory_id = str(row["id"])
            if trajectory_id in found:
                raise ValueError(f"Duplicate processed trajectory ID: {trajectory_id}")
            if row.get("quality_label") != "successful":
                raise ValueError(f"Pair manifest requested non-successful trajectory {trajectory_id}")
            shape = row.get("frames_shape")
            frame_count = int(row.get("num_frames") or (shape[0] if shape else 0))
            found[trajectory_id] = {
                "trajectory_id": trajectory_id,
                "frames_path": str(row["frames"]),
                "task": str(row["task"]),
                "data_source": str(row["data_source"]),
                "frame_count": frame_count,
            }
    missing = target_ids - found.keys()
    if missing:
        raise ValueError(
            f"Could not find {len(missing)} requested IDs in processed data; first={min(missing)}"
        )
    ordered = sorted(found.values(), key=lambda row: (row["frame_count"], row["trajectory_id"]))
    records = [ProcessedRecord(global_position=position, **row) for position, row in enumerate(ordered)]
    if any(record.frame_count < 2 for record in records):
        raise ValueError("DTW embedding targets must contain at least two processed frames")
    return records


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
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--existing-embedding-cache", type=Path, action="append", required=True)
    parser.add_argument(
        "--processed-datasets",
        type=Path,
        default=Path("/share/cqian/robometer_processed_datasets"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--use-unsloth", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_frames < 2 or args.batch_size < 2:
        raise ValueError("--max-frames and --batch-size must be at least 2")

    accelerator = Accelerator()
    rank, world_size, device = accelerator.process_index, accelerator.num_processes, accelerator.device
    checkpoint = args.checkpoint.expanduser().resolve()
    pair_manifest = args.pair_manifest.expanduser().resolve()
    existing_caches = [path.expanduser().resolve() for path in args.existing_embedding_cache]
    processed_root = args.processed_datasets.expanduser().resolve()
    output = (
        args.output or checkpoint / "embedding_cache_rbm_1m_id_missing_pair_processed"
    ).expanduser().resolve()

    required_ids, pair_sha = _manifest_ids(pair_manifest)
    existing_ids = _cached_ids(existing_caches)
    target_ids = required_ids - existing_ids
    records = _processed_records(processed_root, target_ids)
    sampled_lengths = sorted({min(record.frame_count, args.max_frames) for record in records})

    config = _load_config(checkpoint)
    if args.use_unsloth is not None:
        config.model.use_unsloth = args.use_unsloth
    config.data.alignment_image_augmentation = False
    config_record = {
        "format_version": CACHE_FORMAT_VERSION,
        "checkpoint": str(checkpoint),
        "dataset_key": "rbm-1m-id",
        "dataset_backend": "processed",
        "frames": None,
        "maximum_sampled_frames": args.max_frames,
        "sampled_frame_counts": sampled_lengths,
        "all_source_frames_when_short": True,
        "endpoint_preserving": True,
        "embedding_dimension": int(config.model.alignment_dim),
        "dtype": args.dtype,
        "strict_matching": True,
        "pair_manifest": str(pair_manifest),
        "pair_manifest_sha256": pair_sha,
        "existing_embedding_caches": [str(path) for path in existing_caches],
        "num_pair_trajectory_ids": len(required_ids),
        "num_existing_trajectory_ids": len(required_ids & existing_ids),
        "num_eligible_trajectories": len(records),
        "use_unsloth": bool(config.model.use_unsloth),
        "embedding_representation": "alignment_projection_l2_normalized",
        "world_size": world_size,
    }
    if accelerator.is_main_process:
        print(json.dumps(config_record, indent=2, sort_keys=True))
        if not args.dry_run:
            output.mkdir(parents=True, exist_ok=True)
            config_path = output / "cache_config.json"
            if config_path.exists() and json.loads(config_path.read_text()) != config_record:
                raise ValueError(f"Existing cache is incompatible: {config_path}")
            if not config_path.exists():
                _atomic_json(config_record, config_path)
    accelerator.wait_for_everyone()
    if args.dry_run:
        return

    pending_groups: dict[int, list[ProcessedRecord]] = {}
    for sampled_frames in sampled_lengths:
        group = [record for record in records if min(record.frame_count, args.max_frames) == sampled_frames]
        rank_group = group[rank::world_size]
        if not rank_group:
            continue
        shard_dir = output / f"frames_{sampled_frames:02d}" / f"rank_{rank:02d}"
        tensor_path = shard_dir / "shard_00000.safetensors"
        metadata_path = tensor_path.with_suffix(".jsonl")
        if tensor_path.exists() != metadata_path.exists():
            raise RuntimeError(f"Incomplete output shard: {tensor_path}")
        if not tensor_path.exists():
            pending_groups[sampled_frames] = rank_group

    failures: list[dict[str, Any]] = []
    if pending_groups:
        tokenizer, processor, model = setup_model_and_processor(
            config.model, hf_model_id=str(checkpoint), peft_config=config.peft
        )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(device).eval()
        collator = SingleTrajectoryAlignmentCollator(
            setup_batch_collator(processor, tokenizer, config, is_eval=True)
        )
        save_dtype = _dtype_from_name(args.dtype)
        amp_enabled = device.type == "cuda" and bool(config.training.bf16 or config.training.fp16)
        amp_dtype = torch.bfloat16 if config.training.bf16 else torch.float16

        for sampled_frames, group in pending_groups.items():
            loader = DataLoader(
                ProcessedTrajectoryDataset(group, args.max_frames),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                persistent_workers=args.num_workers > 0,
                pin_memory=True,
                collate_fn=collator,
            )
            embeddings: list[torch.Tensor] = []
            metadata: list[dict[str, Any]] = []
            for batch in tqdm(
                loader,
                total=(len(group) + args.batch_size - 1) // args.batch_size,
                desc=f"rank {rank} missing {sampled_frames}-frame embeddings",
                disable=not accelerator.is_local_main_process,
            ):
                failures.extend(batch["errors"])
                if not batch["records"]:
                    continue
                with torch.inference_mode(), torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    flat = _extract_embeddings(model, batch["model_batch"]["model_inputs"], device)
                expected = batch["padded_count"] * sampled_frames
                if flat.ndim != 2 or flat.shape[0] != expected:
                    raise ValueError(f"Expected [{expected},D] embeddings, got {tuple(flat.shape)}")
                shaped = flat.reshape(batch["padded_count"], sampled_frames, -1)[: batch["valid_count"]]
                embeddings.append(shaped.detach().to("cpu", dtype=save_dtype))
                metadata.extend(batch["records"])
            if metadata:
                _write_shard(
                    output,
                    rank,
                    sampled_frames,
                    0,
                    embeddings,
                    metadata,
                    save_dtype,
                )

    _atomic_jsonl(failures, output / f"rank_{rank:02d}_failures.jsonl")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        count = _merge_index(output)
        _atomic_json(
            {
                **config_record,
                "num_cached_embeddings": count,
                "failures": sum(
                    1
                    for path in output.glob("rank_*_failures.jsonl")
                    for line in path.read_text().splitlines()
                    if line
                ),
                "index": "index.jsonl",
                "complete": count == len(records),
            },
            output / "manifest.json",
        )
        print(f"Missing-pair embedding cache: {count}/{len(records)} at {output}")


if __name__ == "__main__":
    main()
