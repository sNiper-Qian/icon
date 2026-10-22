#!/usr/bin/env python3
"""Evaluate RBM-OOD policy ranking with fresh open-ended DTW inference.

The query must start at the beginning of a strict successful reference, while
its terminal frame may align to any reference phase. This avoids the forced
end-to-end match that makes ordinary DTW endpoint scores identically one.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset
from omegaconf import OmegaConf

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.dataset_category import PROCESSED_DATASET_CACHE_ALIASES
from robometer.data.dataset_types import AlignmentSample, Trajectory
from robometer.data.datasets.alignment import endpoint_jittered_subsample_indices
from robometer.data.datasets.base import camera_view_from_trajectory, resolve_dataset_keys
from robometer.data.datasets.helpers import load_frames_from_npz
from robometer.data.datasets.name_mapping import DS_SHORT_NAME_MAPPING
from robometer.evals.compile_results import _compute_policy_ranking_metrics_quality_label
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor


QUALITY_ORDER = {"failure": 1, "failed": 1, "suboptimal": 2, "successful": 3}
EXCLUDED_DATASETS = {
    "jesbu1_utd_so101_clean_policy_ranking_top_utd_so101_clean_policy_ranking_top",
}


def _load_config(checkpoint: Path) -> ExperimentConfig:
    config_path = next(
        (candidate for candidate in (checkpoint / "config.yaml", checkpoint.parent / "config.yaml") if candidate.is_file()),
        None,
    )
    if config_path is None:
        raise FileNotFoundError(f"No config.yaml found for {checkpoint}")
    return convert_hydra_to_dataclass(
        OmegaConf.create(yaml.safe_load(config_path.read_text())),
        ExperimentConfig,
    )


def _stable_rng(seed: int, name: str) -> random.Random:
    digest = hashlib.blake2b(f"{seed}:{name}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _normalized_quality(value: Any) -> str | None:
    value = str(value).lower() if value is not None else None
    return "failure" if value == "failed" else value if value in QUALITY_ORDER else None


def _strict_key(row: dict[str, Any]) -> tuple[str, str, str | None]:
    return (str(row.get("task")), str(row.get("data_source")), camera_view_from_trajectory(row))


def _select_stratified_queries(
    dataset: Dataset,
    *,
    count: int,
    frames: int,
    seed: int,
    dataset_name: str,
) -> list[dict[str, Any]]:
    """Select query/reference pairs while retaining within-task rank comparisons."""
    successful_by_group: dict[tuple[str, str, str | None], list[int]] = defaultdict(list)
    valid_rows: list[tuple[int, dict[str, Any], tuple[str, str, str | None]]] = []
    for index in range(len(dataset)):
        row = dataset[index]
        shape = row.get("frames_shape") or []
        quality = _normalized_quality(row.get("quality_label"))
        if not shape or int(shape[0]) < frames or quality is None:
            continue
        key = _strict_key(row)
        valid_rows.append((index, row, key))
        if quality == "successful":
            successful_by_group[key].append(index)

    eligible: dict[str, dict[str, list[tuple[int, list[int]]]]] = defaultdict(lambda: defaultdict(list))
    for index, row, key in valid_rows:
        query_id = str(row.get("id"))
        contexts = [candidate for candidate in successful_by_group[key] if str(dataset[candidate].get("id")) != query_id]
        if contexts:
            eligible[str(row.get("task"))][_normalized_quality(row.get("quality_label"))].append((index, contexts))

    task_groups = {task: qualities for task, qualities in eligible.items() if len(qualities) >= 2}
    rng = _stable_rng(seed, dataset_name)
    tasks = sorted(task_groups)
    rng.shuffle(tasks)
    for qualities in task_groups.values():
        for candidates in qualities.values():
            rng.shuffle(candidates)

    selected: list[tuple[int, list[int]]] = []
    selected_indices: set[int] = set()
    selected_tasks: list[str] = []
    quality_order = ("failure", "suboptimal", "successful")

    # Add complete task blocks first so every represented task has a defined Kendall score.
    for task in tasks:
        remaining = count - len(selected)
        if remaining < 2:
            break
        qualities = task_groups[task]
        block = [qualities[quality][0] for quality in quality_order if quality in qualities]
        if len(block) > remaining:
            block = block[:remaining]
        if len(block) < 2:
            continue
        selected.extend(block)
        selected_indices.update(index for index, _ in block)
        selected_tasks.append(task)
        if len(selected) == count:
            break

    # Fill the remaining slots from already represented tasks without changing task coverage.
    extras: list[tuple[int, list[int]]] = []
    for task in selected_tasks:
        for quality in quality_order:
            for candidate in task_groups[task].get(quality, []):
                if candidate[0] not in selected_indices:
                    extras.append(candidate)
    rng.shuffle(extras)
    for candidate in extras:
        if len(selected) >= count:
            break
        selected.append(candidate)
        selected_indices.add(candidate[0])

    if len(selected) != count:
        raise ValueError(
            f"{dataset_name}: requested {count} strict queries with valid within-task rankings, "
            f"but selected {len(selected)}"
        )

    pairs = []
    for query_index, context_candidates in selected:
        query = dataset[query_index]
        context_index = rng.choice(sorted(context_candidates))
        context = dataset[context_index]
        if _strict_key(query) != _strict_key(context):
            raise RuntimeError("Strict context invariant failed")
        if str(query.get("id")) == str(context.get("id")):
            raise RuntimeError("Query and context must be distinct")
        pairs.append({
            "query_index": query_index,
            "context_index": context_index,
            "query_id": str(query.get("id")),
            "context_id": str(context.get("id")),
            "task": str(query.get("task")),
            "data_source": str(query.get("data_source")),
            "camera_view": camera_view_from_trajectory(query),
            "quality_label": _normalized_quality(query.get("quality_label")),
        })
    return pairs


def _load_sampled_trajectory(row: dict[str, Any], frames: int) -> tuple[Trajectory, list[int], int]:
    array = load_frames_from_npz(str(row["frames"]))
    source_length = len(array)
    indices = endpoint_jittered_subsample_indices(source_length, frames, 0.0, random.Random(0))
    sampled = array[indices]
    return (
        Trajectory(
            frames=sampled,
            frames_shape=sampled.shape,
            id=str(row.get("id")),
            task=str(row.get("task")),
            data_source=str(row.get("data_source")),
            quality_label=_normalized_quality(row.get("quality_label")),
            metadata={
                "alignment_source_length": source_length,
                "alignment_frame_indices": indices,
                "alignment_sample_count": frames,
                "alignment_is_evaluation": True,
            },
        ),
        indices,
        source_length,
    )


def open_ended_dtw_terminal_score(
    query: torch.Tensor,
    reference: torch.Tensor,
    reference_positions: torch.Tensor,
    *,
    terminal_temperature: float,
) -> dict[str, Any]:
    """Forced-start/free-end hard-DTW with a soft distribution over terminal cells."""
    query = F.normalize(query.float(), p=2, dim=-1)
    reference = F.normalize(reference.float(), p=2, dim=-1)
    cost = (1.0 - query @ reference.transpose(0, 1)).clamp_min(0.0)
    query_length, reference_length = cost.shape
    accumulated = torch.full_like(cost, float("inf"))
    path_lengths = torch.zeros_like(cost, dtype=torch.long)

    for query_index in range(query_length):
        for reference_index in range(reference_length):
            if query_index == 0 and reference_index == 0:
                accumulated[0, 0] = cost[0, 0]
                path_lengths[0, 0] = 1
                continue
            candidates: list[tuple[torch.Tensor, torch.Tensor]] = []
            if query_index > 0:
                candidates.append((accumulated[query_index - 1, reference_index], path_lengths[query_index - 1, reference_index]))
            if reference_index > 0:
                candidates.append((accumulated[query_index, reference_index - 1], path_lengths[query_index, reference_index - 1]))
            if query_index > 0 and reference_index > 0:
                candidates.append((accumulated[query_index - 1, reference_index - 1], path_lengths[query_index - 1, reference_index - 1]))
            candidate_costs = torch.stack([candidate[0] for candidate in candidates])
            best = int(torch.argmin(candidate_costs).item())
            accumulated[query_index, reference_index] = cost[query_index, reference_index] + candidates[best][0]
            path_lengths[query_index, reference_index] = candidates[best][1] + 1

    # Every DP row scores the query prefix ending at that frame against all
    # possible reference endpoints. The selected endpoint is its progress.
    prefix_terminal_costs = accumulated / path_lengths.clamp_min(1)
    hard_progress_indices = torch.argmin(prefix_terminal_costs, dim=1)
    prefix_probabilities = torch.softmax(
        -(prefix_terminal_costs - prefix_terminal_costs.min(dim=1, keepdim=True).values)
        / terminal_temperature,
        dim=1,
    )
    hard_progress_curve = reference_positions[hard_progress_indices]
    soft_progress_curve = (prefix_probabilities * reference_positions.float()).sum(dim=1)
    best_normalized_cost_curve = prefix_terminal_costs.gather(
        1, hard_progress_indices[:, None]
    ).squeeze(1)

    terminal_costs = prefix_terminal_costs[-1]
    hard_terminal_index = int(torch.argmin(terminal_costs).item())
    probabilities = torch.softmax(
        -(terminal_costs - terminal_costs.min()) / terminal_temperature,
        dim=0,
    )
    soft_phase = float((probabilities * reference_positions.float()).sum().item())
    hard_phase = float(reference_positions[hard_terminal_index].item())
    entropy = float((-(probabilities * probabilities.clamp_min(1e-12).log()).sum()).item())
    return {
        "soft_terminal_phase": soft_phase,
        "hard_terminal_phase": hard_phase,
        "hard_terminal_index": hard_terminal_index,
        "hard_normalized_cost": float(terminal_costs[hard_terminal_index].item()),
        "terminal_entropy": entropy,
        "terminal_probabilities": probabilities.detach().cpu().tolist(),
        "terminal_normalized_costs": terminal_costs.detach().cpu().tolist(),
        "hard_progress_curve": hard_progress_curve.detach().cpu().tolist(),
        "soft_progress_curve": soft_progress_curve.detach().cpu().tolist(),
        "best_normalized_cost_curve": best_normalized_cost_curve.detach().cpu().tolist(),
    }


def _infer_pair_batch(model, collator, samples, device, amp_dtype) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batch = collator(samples)
    model_inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch["model_inputs"].items()
    }
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        output, _ = model(**model_inputs, sample_type="alignment")
    embeddings = output.alignment_embeddings
    if isinstance(embeddings, list):
        embeddings = torch.cat(embeddings, dim=0)
    lengths = [int(value) for value in batch["trajectory_lengths"].tolist()]
    sequences = list(torch.split(embeddings, lengths, dim=0))
    pair_count = int(batch["num_pairs"])
    return list(zip(sequences[pair_count:], sequences[:pair_count], strict=True))


def _write_summary(output: Path, result: dict[str, Any]) -> None:
    lines = [
        "# RBM-OOD open-ended DTW Kendall",
        "",
        f"Checkpoint: `{result['checkpoint']}`",
        "",
        f"Primary mean hard-DTW Kendall: **{result['mean_hard_kendall']:.6f}**",
        f"Temperature-smoothed diagnostic Kendall: **{result['mean_soft_kendall']:.6f}**",
        "",
        "| Dataset | Queries | Tasks | Hard Kendall | Soft diagnostic |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset_name, info in result["datasets"].items():
        lines.append(
            f"| {info['short_name']} | {len(info['pairs'])} | {info['num_scored_tasks']} | "
            f"{info['hard_kendall']:.6f} | {info['soft_kendall']:.6f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")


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
    parser.add_argument(
        "--processed-datasets",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_PROCESSED_DATASETS_PATH", "/share/cqian/robometer_processed_datasets")),
    )
    parser.add_argument("--dataset-key", default="rbm-1m-ood")
    parser.add_argument("--trajectories-per-dataset", type=int, default=10)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--terminal-temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-unsloth", action="store_true")
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.trajectories_per_dataset, args.frames, args.batch_size) < 1:
        raise ValueError("trajectory count, frames, and batch size must be positive")
    if args.frames < 2 or args.terminal_temperature <= 0:
        raise ValueError("frames must be at least 2 and terminal temperature must be positive")

    checkpoint = args.checkpoint.resolve()
    eval_root = Path(os.environ.get("ROBOMETER_EVALS_DIR", "/share/cqian/robometer_evals"))
    dataset_slug = args.dataset_key.replace("/", "_")
    output = (
        args.output
        or eval_root
        / f"openended_dtw_{checkpoint.name}_{dataset_slug}_{args.frames}frames_"
        f"{args.trajectories_per_dataset}perdataset"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    processed_root = args.processed_datasets.resolve()
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(processed_root)
    cfg = _load_config(checkpoint)
    cfg.model.use_unsloth = bool(args.use_unsloth)
    cfg.data.alignment_image_augmentation = False
    cfg.data.alignment_frame_jitter = 0.0
    cfg.data.alignment_min_frames = args.frames
    cfg.data.alignment_max_frames = args.frames

    resolved_dataset_names = resolve_dataset_keys([args.dataset_key], split="eval")
    dataset_names = [name for name in resolved_dataset_names if name not in EXCLUDED_DATASETS]
    excluded_dataset_names = [name for name in resolved_dataset_names if name in EXCLUDED_DATASETS]
    datasets: dict[str, Dataset] = {}
    selected_pairs: dict[str, list[dict[str, Any]]] = {}
    for dataset_name in dataset_names:
        cache_name = PROCESSED_DATASET_CACHE_ALIASES.get(dataset_name, dataset_name)
        dataset_path = processed_root / cache_name / "processed_dataset"
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Processed dataset is missing: {dataset_path}")
        dataset = Dataset.load_from_disk(str(dataset_path), keep_in_memory=True)
        datasets[dataset_name] = dataset
        selected_pairs[dataset_name] = _select_stratified_queries(
            dataset,
            count=args.trajectories_per_dataset,
            frames=args.frames,
            seed=args.seed,
            dataset_name=dataset_name,
        )

    selection_manifest = {
        "checkpoint": str(checkpoint),
        "dataset_key": args.dataset_key,
        "frames": args.frames,
        "trajectories_per_dataset": args.trajectories_per_dataset,
        "strict_matching": True,
        "excluded_datasets": excluded_dataset_names,
        "seed": args.seed,
        "datasets": selected_pairs,
    }
    (output / "selection.json").write_text(json.dumps(selection_manifest, indent=2, sort_keys=True) + "\n")
    if args.selection_only:
        print(json.dumps(selection_manifest, indent=2, sort_keys=True))
        return

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    tokenizer, processor, model = setup_model_and_processor(
        cfg.model,
        hf_model_id=str(checkpoint),
        peft_config=cfg.peft,
    )
    device = torch.device(args.device)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    amp_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "dataset_key": args.dataset_key,
        "excluded_datasets": excluded_dataset_names,
        "processed_datasets": str(processed_root),
        "frames": args.frames,
        "trajectories_per_dataset": args.trajectories_per_dataset,
        "terminal_temperature": args.terminal_temperature,
        "score_definition": "best strict-reference terminal phase from forced-start/free-end hard DTW",
        "embedding_source": "fresh checkpoint alignment-projection inference; no embedding cache",
        "datasets": {},
    }

    for dataset_name in dataset_names:
        dataset = datasets[dataset_name]
        pair_records = selected_pairs[dataset_name]
        scored_pairs: list[dict[str, Any]] = []
        for start in range(0, len(pair_records), args.batch_size):
            records = pair_records[start : start + args.batch_size]
            samples = []
            frame_metadata = []
            for record in records:
                query, query_indices, query_length = _load_sampled_trajectory(dataset[record["query_index"]], args.frames)
                context, context_indices, context_length = _load_sampled_trajectory(
                    dataset[record["context_index"]], args.frames
                )
                samples.append(AlignmentSample(trajectory_a=context, trajectory_b=query))
                frame_metadata.append((query_indices, query_length, context_indices, context_length))
            inferred = _infer_pair_batch(model, collator, samples, device, amp_dtype)
            for record, (query_embeddings, context_embeddings), metadata in zip(
                records, inferred, frame_metadata, strict=True
            ):
                query_indices, query_length, context_indices, context_length = metadata
                reference_positions = torch.tensor(
                    context_indices,
                    device=query_embeddings.device,
                    dtype=torch.float32,
                ) / max(context_length - 1, 1)
                score = open_ended_dtw_terminal_score(
                    query_embeddings,
                    context_embeddings,
                    reference_positions,
                    terminal_temperature=args.terminal_temperature,
                )
                scored_pairs.append({
                    **record,
                    "query_frame_indices": query_indices,
                    "query_source_length": query_length,
                    "context_frame_indices": context_indices,
                    "context_source_length": context_length,
                    **score,
                })

        labels = [record["quality_label"] for record in scored_pairs]
        tasks = [record["task"] for record in scored_pairs]
        soft_metrics, soft_details = _compute_policy_ranking_metrics_quality_label(
            np.asarray([record["soft_terminal_phase"] for record in scored_pairs]),
            labels,
            tasks,
            "kendall",
        )
        hard_metrics, hard_details = _compute_policy_ranking_metrics_quality_label(
            np.asarray([record["hard_terminal_phase"] for record in scored_pairs]),
            labels,
            tasks,
            "kendall",
        )
        if "kendall" not in soft_metrics or "kendall" not in hard_metrics:
            raise RuntimeError(f"Kendall was undefined for {dataset_name}")
        result["datasets"][dataset_name] = {
            "short_name": DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name),
            "soft_kendall": float(soft_metrics["kendall"]),
            "hard_kendall": float(hard_metrics["kendall"]),
            "num_scored_tasks": len(soft_details),
            "soft_metrics": soft_metrics,
            "hard_metrics": hard_metrics,
            "soft_task_details": soft_details,
            "hard_task_details": hard_details,
            "pairs": scored_pairs,
        }
        print(
            f"{dataset_name}: soft Kendall={soft_metrics['kendall']:.6f}, "
            f"hard Kendall={hard_metrics['kendall']:.6f}"
        )

    result["mean_soft_kendall"] = float(
        np.mean([info["soft_kendall"] for info in result["datasets"].values()])
    )
    result["mean_hard_kendall"] = float(
        np.mean([info["hard_kendall"] for info in result["datasets"].values()])
    )
    (output / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    _write_summary(output, result)
    print(f"Mean soft Kendall: {result['mean_soft_kendall']:.6f}")
    print(f"Mean hard Kendall: {result['mean_hard_kendall']:.6f}")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
