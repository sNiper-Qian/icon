#!/usr/bin/env python3
"""Compare inferred monotonic DTW endpoints with RBM partial-success labels."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from datasets import load_from_disk
from safetensors import safe_open
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from robometer.data.datasets.alignment import endpoint_jittered_subsample_indices
from robometer.data.datasets.base import camera_view_from_trajectory
from robometer.data.index_sampling import derive_index_seed
from robometer.data.samplers.base import RBMBaseSampler
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor
from scripts.cache_rbm_alignment_embeddings import (
    SingleTrajectoryAlignmentCollator,
    _extract_embeddings,
    _load_config,
)
from scripts.infer_rbm_dtw_labels_from_cache import _load_alignment_temperatures, infer_dtw_labels

DEFAULT_CHECKPOINT = Path(
    "logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250"
)
PARTIAL_DATASETS = (
    "jesbu1_roboarena_0825_rfm_roboarena",
    "jesbu1_roboreward_rfm_roboreward_train",
)


class PartialTrajectoryDataset(Dataset):
    def __init__(self, datasets, entries, config, frames: int):
        self.datasets = datasets
        self.entries = entries
        self.frames = int(frames)
        self.loader = RBMBaseSampler.__new__(RBMBaseSampler)
        self.loader.config = config
        self.loader.dataset_success_cutoff_map = {}
        self.loader._dtw_label_cache = None

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        item = self.datasets[entry["dataset_slot"]][entry["dataset_index"]]
        try:
            source_length = int(item["frames_shape"][0])
            frame_indices = endpoint_jittered_subsample_indices(source_length, self.frames, 0.0, random.Random(0))
            trajectory = self.loader._get_traj_from_data(
                item,
                frame_indices=frame_indices,
                metadata={
                    "alignment_source_length": source_length,
                    "alignment_frame_indices": frame_indices,
                },
                pad_frames=False,
                truncate_to_max_frames=False,
            )
            return {
                **entry,
                "trajectory": trajectory,
                "source_length": source_length,
                "frame_indices": frame_indices,
            }
        except (OSError, RuntimeError, ValueError) as exc:
            return {**entry, "error": repr(exc)}


def _load_context_table(embedding_cache: Path):
    records = []
    with (embedding_cache / "index.jsonl").open() as reader:
        for line in reader:
            records.append(json.loads(line))

    shard_paths = sorted(embedding_cache.glob("rank_*/shard_*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No embedding shards below {embedding_cache}")
    file_offsets = {}
    embeddings_parts = []
    positions_parts = []
    offset = 0
    for shard_path in tqdm(shard_paths, desc="loading successful context embeddings", unit="shard"):
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            embeddings = handle.get_tensor("embeddings")
            frame_indices = handle.get_tensor("frame_indices").float()
            source_lengths = handle.get_tensor("source_lengths").float()
        file_offsets[str(shard_path.relative_to(embedding_cache))] = offset
        embeddings_parts.append(embeddings)
        positions_parts.append(frame_indices / (source_lengths.unsqueeze(1) - 1.0))
        offset += embeddings.shape[0]

    embeddings = torch.cat(embeddings_parts, dim=0)
    positions = torch.cat(positions_parts, dim=0)
    groups = defaultdict(list)
    for record in records:
        row = file_offsets[record["embedding_file"]] + int(record["embedding_offset"])
        record["embedding_row"] = row
        groups[(record["data_source"], record["task"], record.get("camera_view"))].append(record)
    return embeddings, positions, groups


def _build_entries(processed_root: Path, groups, frames: int, seed: int):
    datasets = []
    entries = []
    counts = defaultdict(int)
    for dataset_slot, dataset_name in enumerate(PARTIAL_DATASETS):
        dataset = load_from_disk(str(processed_root / dataset_name / "processed_dataset"))
        datasets.append(dataset)
        for dataset_index, item in enumerate(dataset):
            partial_success = item.get("partial_success")
            if partial_success is None or float(partial_success) >= 1.0 - 1e-6:
                continue
            counts[f"{dataset_name}/partial_lt_1"] += 1
            source_length = int(item["frames_shape"][0])
            if source_length < frames:
                counts[f"{dataset_name}/too_short"] += 1
                continue
            group_key = (item["data_source"], item["task"], camera_view_from_trajectory(item))
            candidates = groups.get(group_key, [])
            if not candidates:
                counts[f"{dataset_name}/no_strict_context"] += 1
                continue
            stable_index = dataset_slot * 100_000_000 + dataset_index
            context_index = derive_index_seed(seed, stable_index, "partial-success-dtw-context") % len(candidates)
            context = candidates[context_index]
            entries.append({
                "dataset_slot": dataset_slot,
                "dataset_name": dataset_name,
                "dataset_index": dataset_index,
                "trajectory_id": str(item["id"]),
                "task": str(item["task"]),
                "data_source": str(item["data_source"]),
                "camera_view": group_key[2],
                "partial_success": float(partial_success),
                "context_trajectory_id": context["trajectory_id"],
                "context_embedding_row": int(context["embedding_row"]),
            })
            counts[f"{dataset_name}/eligible"] += 1
    return datasets, entries, dict(counts)


def _write_jsonl(path: Path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as writer:
        for row in rows:
            writer.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _summarize(rows, output: Path, eligibility_counts):
    labels = np.asarray([row["partial_success"] for row in rows], dtype=np.float64)
    predictions = np.asarray([row["raw_final_dtw"] for row in rows], dtype=np.float64)
    errors = predictions - labels
    pearson = float(pearsonr(predictions, labels).statistic) if len(np.unique(labels)) > 1 else 0.0
    spearman = float(spearmanr(predictions, labels).statistic) if len(np.unique(labels)) > 1 else 0.0

    by_label = {}
    for value in sorted(np.unique(labels)):
        selected = predictions[np.isclose(labels, value)]
        by_label[f"{value:g}"] = {
            "count": len(selected),
            "mean_prediction": float(selected.mean()),
            "std_prediction": float(selected.std()),
            "mae": float(np.abs(selected - value).mean()),
        }
    by_dataset = {}
    for dataset_name in sorted({row["dataset_name"] for row in rows}):
        selected_rows = [row for row in rows if row["dataset_name"] == dataset_name]
        y = np.asarray([row["partial_success"] for row in selected_rows])
        p = np.asarray([row["raw_final_dtw"] for row in selected_rows])
        by_dataset[dataset_name] = {
            "count": len(selected_rows),
            "mae": float(np.abs(p - y).mean()),
            "bias": float((p - y).mean()),
            "pearson": float(pearsonr(p, y).statistic) if len(np.unique(y)) > 1 else 0.0,
            "spearman": float(spearmanr(p, y).statistic) if len(np.unique(y)) > 1 else 0.0,
        }

    summary = {
        "num_compared": len(rows),
        "eligibility_counts": eligibility_counts,
        "raw_final_endpoint": {
            "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "bias": float(errors.mean()),
            "pearson": pearson,
            "spearman": spearman,
            "prediction_mean": float(predictions.mean()),
            "prediction_std": float(predictions.std()),
        },
        "calibrated_endpoint_baseline": {
            "value": 1.0,
            "mae": float(np.abs(1.0 - labels).mean()),
        },
        "by_partial_success": by_label,
        "by_dataset": by_dataset,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rng = np.random.default_rng(42)
    axes[0].scatter(labels + rng.normal(0, 0.006, len(labels)), predictions, s=5, alpha=0.18, rasterized=True)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="ideal")
    axes[0].set(
        xlabel="Annotated partial_success", ylabel="Raw final DTW label", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03)
    )
    axes[0].legend()
    axes[0].set_title(f"Endpoint comparison (n={len(rows):,})")

    common_values = sorted(value for value in np.unique(labels) if np.sum(np.isclose(labels, value)) >= 20)
    box_data = [predictions[np.isclose(labels, value)] for value in common_values]
    axes[1].boxplot(box_data, positions=common_values, widths=0.035, showfliers=False, manage_ticks=False)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set(
        xlabel="Annotated partial_success", ylabel="Raw final DTW label", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03)
    )
    axes[1].set_title("Prediction distribution by label")
    fig.tight_layout()
    fig.savefig(output / "partial_success_vs_dtw_endpoint.png", dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=DEFAULT_CHECKPOINT / "embedding_cache_rbm_1m_id_16frames_strict",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_PROCESSED_DATASETS_PATH", "/share/cqian/robometer_processed_datasets")),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT / "partial_success_dtw_comparison")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    accelerator = Accelerator()
    rank, world_size, device = accelerator.process_index, accelerator.num_processes, accelerator.device
    checkpoint = args.checkpoint.resolve()
    embedding_cache = args.embedding_cache.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_root.resolve())

    context_embeddings, context_positions, groups = _load_context_table(embedding_cache)
    datasets, all_entries, eligibility_counts = _build_entries(
        args.processed_root.resolve(), groups, args.frames, args.seed
    )
    entries = all_entries[rank::world_size]
    context_embeddings = context_embeddings.to(device)
    context_positions = context_positions.to(device)

    cfg = _load_config(checkpoint)
    cfg.data.dataset_backend = "processed"
    cfg.data.progress_pred_type = "absolute_wrt_total_frames"
    cfg.data.load_embeddings = False
    cfg.data.alignment_min_frames = args.frames
    cfg.data.alignment_max_frames = args.frames
    cfg.data.alignment_frame_jitter = 0.0
    cfg.data.alignment_image_augmentation = False
    tokenizer, processor, model = setup_model_and_processor(
        cfg.model, hf_model_id=str(checkpoint), peft_config=cfg.peft
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    alignment_collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    collator = SingleTrajectoryAlignmentCollator(alignment_collator)
    dataset = PartialTrajectoryDataset(datasets, entries, cfg.data, args.frames)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        collate_fn=collator,
    )

    cache_config = json.loads((embedding_cache / "cache_config.json").read_text())
    softmax_temperature, sdtw_temperature, column_temperature = _load_alignment_temperatures(cache_config)
    amp_enabled = device.type == "cuda" and bool(cfg.training.bf16 or cfg.training.fp16)
    amp_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16
    results, failures = [], []
    progress = tqdm(total=len(entries), desc=f"rank {rank} partial DTW", disable=not accelerator.is_local_main_process)
    with torch.inference_mode():
        for batch in dataloader:
            failures.extend(batch["errors"])
            records = batch["records"]
            if records:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    flat = _extract_embeddings(model, batch["model_batch"]["model_inputs"], device)
                query_embeddings = flat.reshape(batch["padded_count"], args.frames, -1)[: batch["valid_count"]]
                context_rows = torch.tensor(
                    [record["context_embedding_row"] for record in records], device=device, dtype=torch.long
                )
                query_positions = torch.from_numpy(
                    np.stack([
                        np.asarray(record["frame_indices"], dtype=np.float32) / (record["source_length"] - 1)
                        for record in records
                    ])
                ).to(device)
                inferred = infer_dtw_labels(
                    query_embeddings,
                    context_embeddings[context_rows],
                    query_positions,
                    context_positions[context_rows],
                    softmax_temperature=softmax_temperature,
                    sdtw_temperature=sdtw_temperature,
                    column_temperature=column_temperature,
                    calibrate_endpoints=False,
                )
                raw = inferred["raw_dtw_labels"].cpu().numpy()
                costs = inferred["dtw_path_costs"].cpu().numpy()
                for record, labels, cost in zip(records, raw, costs, strict=True):
                    results.append({
                        **record,
                        "raw_dtw_labels": labels.astype(float).tolist(),
                        "raw_final_dtw": float(labels[-1]),
                        "final_error": float(labels[-1] - record["partial_success"]),
                        "absolute_final_error": float(abs(labels[-1] - record["partial_success"])),
                        "dtw_path_cost": float(cost),
                    })
            progress.update(len(records) + len(batch["errors"]))
    progress.close()
    _write_jsonl(output / f"results_rank_{rank:02d}.jsonl", results)
    _write_jsonl(output / f"failures_rank_{rank:02d}.jsonl", failures)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        merged = []
        for worker_rank in range(world_size):
            with (output / f"results_rank_{worker_rank:02d}.jsonl").open() as reader:
                merged.extend(json.loads(line) for line in reader)
        merged.sort(key=lambda row: (row["dataset_name"], row["dataset_index"]))
        _write_jsonl(output / "results.jsonl", merged)
        summary = _summarize(merged, output, eligibility_counts)
        print(json.dumps(summary, indent=2, sort_keys=True))
    accelerator.end_training()


if __name__ == "__main__":
    main()
