#!/usr/bin/env python3
"""Evaluate selected RoboFAC success/failure queries with strict contexts."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="aliangdw_robofac_rbm_robofac")
    parser.add_argument("--raw-dataset-root", type=Path, default=Path("/share/cqian/robometer_raw_datasets"))
    parser.add_argument(
        "--raw-metadata-cache-root",
        type=Path,
        default=Path("/share/cqian/robometer_raw_metadata_cache"),
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pin-manifest-contexts",
        action="store_true",
        help="Keep the exact query/context IDs from the selection manifest; never substitute queries",
    )
    parser.add_argument("--expected-conditioning", choices=["language", "language_context"])
    return parser.parse_args()


def json_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    os.environ["ROBOMETER_DATASET_PATH"] = str(args.raw_dataset_root.resolve())
    os.environ["ROBOMETER_RAW_METADATA_CACHE_PATH"] = str(args.raw_metadata_cache_root.resolve())

    from robometer.data.datasets.base import context_source_and_view
    from robometer.data.datasets.custom_eval import CustomEvalDataset
    from robometer.evals.baselines.rbm_model import RBMModel

    model = RBMModel(checkpoint_path=str(args.checkpoint.resolve()))
    if args.expected_conditioning and model.exp_config.data.conditioning_mode != args.expected_conditioning:
        raise ValueError(f"Unexpected checkpoint conditioning: {model.exp_config.data.conditioning_mode}")
    config = copy.deepcopy(model.exp_config.data)
    config.dataset_backend = "raw"
    config.load_embeddings = False
    config.dataset_type = "rbm"
    config.eval_datasets = [args.dataset]
    config.progress_pred_type = "absolute_wrt_total_frames"
    config.dtw_label_cache_path = None
    config.dtw_pair_cache_require_hit = False
    config.require_same_source_and_view = True

    dataset = CustomEvalDataset(
        sampler_type="policy_ranking",
        config=config,
        verbose=False,
        sampler_kwargs={
            "random_seed": args.seed,
            "require_context_trajectory": True,
            "num_examples_per_quality_pr": None,
            "num_partial_successes": 1_000_000_000,
            "max_tasks": None,
            "use_frame_steps": False,
            "pad_frames": True,
        },
    )
    sampler_index_by_id = {
        str(sample_info["id"]): index for index, sample_info in enumerate(dataset.sampler.sample_indices)
    }
    candidate_rows = json.loads(args.candidate_results.read_text())
    candidates_by_task_quality: dict[tuple[str, str], list[str]] = {}
    for row in candidate_rows:
        trajectory_id = str(row["id"])
        if trajectory_id not in sampler_index_by_id:
            continue
        key = (str(row["task"]), str(row["quality_label"]))
        candidates_by_task_quality.setdefault(key, []).append(trajectory_id)

    selection_manifest = json.loads(args.selection_manifest.read_text())
    rng = random.Random(args.seed)
    selections = []
    replacements = []
    pinned_contexts = {}
    for task_record in selection_manifest["tasks"]:
        task = str(task_record["task"])
        original_by_quality = {
            str(record["display_quality"]): str(record["id"]) for record in task_record["trajectories"]
        }
        selected_by_quality = {}
        for quality in ("successful", "failure"):
            original_id = original_by_quality[quality]
            if original_id in sampler_index_by_id:
                selected_id = original_id
            else:
                if args.pin_manifest_contexts:
                    raise RuntimeError(f"Pinned query {original_id} is unavailable; refusing to replace it")
                candidates = sorted(candidates_by_task_quality.get((task, quality), []))
                if not candidates:
                    raise RuntimeError(f"No strict-context {quality} query exists for task {task!r}")
                selected_id = candidates[rng.randrange(len(candidates))]
                replacements.append({
                    "task": task,
                    "quality": quality,
                    "original_id": original_id,
                    "replacement_id": selected_id,
                })
            selected_by_quality[quality] = selected_id
        for record in task_record["trajectories"]:
            if args.pin_manifest_contexts:
                pinned_contexts[str(record["id"])] = str(record["context_trajectory_id"])
        selections.append((task, selected_by_quality))

    rows_by_id = {
        str(trajectory_id): dataset.dataset[index]
        for index, trajectory_id in enumerate(dataset._cached_ids)
        if trajectory_id is not None
    }
    samples = []
    for task, selected_by_quality in selections:
        for quality in ("successful", "failure"):
            trajectory_id = selected_by_quality[quality]
            selected_row = rows_by_id[trajectory_id]
            if selected_row["task"] != task or selected_row["quality_label"] != quality:
                raise ValueError(f"Selected trajectory {trajectory_id} disagrees with the manifest")
            if args.pin_manifest_contexts:
                from robometer.data.datasets.base import evenly_spaced_subsample_indices, has_same_source_and_view

                sample = dataset.sampler[sampler_index_by_id[trajectory_id]]
                query_row = rows_by_id[trajectory_id]
                context_row = rows_by_id[pinned_contexts[trajectory_id]]
                if (
                    context_row["id"] == query_row["id"]
                    or context_row["quality_label"] != "successful"
                    or context_row["task"] != query_row["task"]
                    or not has_same_source_and_view(query_row, context_row)
                ):
                    raise ValueError(f"Invalid pinned context for {trajectory_id}")
                indices = evenly_spaced_subsample_indices(int(context_row["frames_shape"][0]), config.context_frames)
                context = dataset.sampler._get_traj_from_data(
                    context_row, frame_indices=indices, pad_frames=False, truncate_to_max_frames=False
                )
                sample = sample.model_copy(update={"context_trajectory": context})
            else:
                sample = dataset[sampler_index_by_id[trajectory_id]]
            if sample.context_trajectory is None:
                raise RuntimeError(f"Strict-context query {trajectory_id!r} has no context")
            samples.append(sample)

    results = []
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start : start + args.batch_size]
        predictions = model.compute_batched_progress(batch)
        for sample, prediction in zip(batch, predictions, strict=False):
            trajectory = sample.trajectory
            context = sample.context_trajectory
            query_row = rows_by_id[str(trajectory.id)]
            context_row = rows_by_id[str(context.id)]
            results.append({
                "progress_pred": json_value(np.asarray(prediction)),
                "task": trajectory.task,
                "data_source": trajectory.data_source,
                "data_gen_strategy": trajectory.data_gen_strategy,
                "metadata": json_value(trajectory.metadata or {}),
                "id": trajectory.id,
                "video_path": query_row.get("frames") or query_row.get("frames_path"),
                "partial_success": json_value(trajectory.partial_success),
                "target_progress": json_value(trajectory.target_progress),
                "quality_label": trajectory.quality_label,
                "context_trajectory_id": context.id,
                "context_video_path": context_row.get("frames") or context_row.get("frames_path"),
                "context_data_source": context.data_source,
                "context_task": context.task,
                "context_quality_label": context.quality_label,
                "context_num_frames": len(context.frames),
                "source_path": query_row.get("source_path"),
                "source_sha256": query_row.get("source_sha256"),
                "context_source_path": context_row.get("source_path"),
                "context_source_sha256": context_row.get("source_sha256"),
                    "query_camera_key": context_source_and_view(query_row),
                    "context_camera_key": context_source_and_view(context_row),
            })
        print(f"Inferred {min(start + args.batch_size, len(samples))}/{len(samples)} queries", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_value(results), indent=2) + "\n")
    run_manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "selection_manifest": str(args.selection_manifest.resolve()),
        "candidate_results": str(args.candidate_results.resolve()),
        "require_same_source_and_view": True,
        "camera_matching": "verified_source_bound_view_groups",
        "dataset": args.dataset,
        "raw_dataset_root": str(args.raw_dataset_root.resolve()),
        "raw_metadata_cache_root": str(args.raw_metadata_cache_root.resolve()),
        "num_tasks": len(selections),
        "num_queries": len(samples),
        "replacements": replacements,
        "pin_manifest_contexts": args.pin_manifest_contexts,
        "conditioning_mode": model.exp_config.data.conditioning_mode,
        "include_language_with_context": model.exp_config.data.include_language_with_context,
        "add_context_progress_tokens": model.exp_config.data.add_context_progress_tokens,
        "output": str(args.output.resolve()),
    }
    manifest_path = args.output.parent / "run_manifest.json"
    manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"Wrote results: {args.output}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
