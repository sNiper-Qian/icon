#!/usr/bin/env python3
"""Compare full-trajectory and first-half RBM inference on random OOD samples."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from robometer.data.dataset_types import ProgressSample, Trajectory
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.data.datasets.custom_eval import CustomEvalDataset
from robometer.evals.baselines.rbm_model import RBMModel


def _slice_optional(value, stop: int):
    if value is None:
        return None
    return value[:stop]


def _take_optional(value, indices: list[int]):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value[torch.tensor(indices, device=value.device)]
    if isinstance(value, np.ndarray):
        return value[indices]
    return [value[index] for index in indices]


def _first_half(sample: ProgressSample) -> ProgressSample:
    trajectory = sample.trajectory
    frame_count = int(trajectory.frames_shape[0])
    half_count = max(1, frame_count // 2)
    frames = trajectory.frames[:half_count]
    half = trajectory.model_copy(
        update={
            "frames": frames,
            "frames_shape": tuple(frames.shape),
            "target_progress": _slice_optional(trajectory.target_progress, half_count),
            "success_label": _slice_optional(trajectory.success_label, half_count),
            "predict_last_frame_mask": _slice_optional(trajectory.predict_last_frame_mask, half_count),
        }
    )
    return sample.model_copy(update={"trajectory": half})


def _first_half_sampled(sample: ProgressSample, sample_count: int = 8) -> tuple[ProgressSample, list[int]]:
    trajectory = sample.trajectory
    frame_count = int(trajectory.frames_shape[0])
    half_count = max(1, frame_count // 2)
    count = min(sample_count, half_count)
    indices = np.linspace(0, half_count - 1, count).round().astype(int).tolist()
    frames = trajectory.frames[indices]
    sampled = trajectory.model_copy(
        update={
            "frames": frames,
            "frames_shape": tuple(frames.shape),
            "target_progress": _take_optional(trajectory.target_progress, indices),
            "success_label": _take_optional(trajectory.success_label, indices),
            "predict_last_frame_mask": _take_optional(trajectory.predict_last_frame_mask, indices),
        }
    )
    return sample.model_copy(update={"trajectory": sampled}), indices


def _build_samples(model: RBMModel, seed: int, count: int) -> list[ProgressSample]:
    dataset_names = [
        name
        for name in resolve_dataset_keys(["rbm-1m-ood"], split="eval")
        if "utd_so101" not in name.lower()
    ]
    datasets: list[tuple[str, CustomEvalDataset]] = []
    total = 0
    for dataset_name in dataset_names:
        cfg = copy.deepcopy(model.exp_config.data)
        cfg.dataset_backend = "processed"
        cfg.dataset_type = "rbm"
        cfg.eval_datasets = [dataset_name]
        cfg.progress_pred_type = "absolute_wrt_total_frames"
        cfg.dtw_label_cache_path = None
        cfg.dtw_pair_cache_require_hit = False
        cfg.conditioning_mode = "language_context"
        cfg.require_same_source_and_view = True
        # Evaluation should use the complete stored trajectory rather than the
        # training-time sample cap (8 frames for these checkpoints).
        cfg.max_frames = int(getattr(cfg, "max_frames_after_preprocessing", 64) or 64)
        dataset = CustomEvalDataset(
            sampler_type="policy_ranking",
            config=cfg,
            verbose=False,
            sampler_kwargs={
                "random_seed": seed,
                "require_context_trajectory": True,
                "num_examples_per_quality_pr": None,
                "num_partial_successes": 1000000,
                "use_frame_steps": False,
                "pad_frames": False,
            },
        )
        if len(dataset):
            datasets.append((dataset_name, dataset))
            total += len(dataset)

    if total < count:
        raise RuntimeError(f"Only {total} eligible OOD samples are available; requested {count}")

    rng = random.Random(seed)
    global_indices = sorted(rng.sample(range(total), count))
    selected: list[ProgressSample] = []
    offset = 0
    for dataset_name, dataset in datasets:
        for global_index in global_indices:
            local_index = global_index - offset
            if 0 <= local_index < len(dataset):
                sample = dataset[local_index]
                if sample.context_trajectory is None:
                    raise RuntimeError(
                        f"Strict-context sample unexpectedly lacks context: {dataset_name}[{local_index}]"
                    )
                metadata = dict(sample.trajectory.metadata or {})
                metadata["resolved_eval_dataset"] = dataset_name
                trajectory = sample.trajectory.model_copy(update={"metadata": metadata})
                selected.append(sample.model_copy(update={"trajectory": trajectory}))
        offset += len(dataset)

    if len(selected) != count:
        raise RuntimeError(f"Selected {len(selected)} samples, expected {count}")
    return selected


def _infer(model: RBMModel, samples: list[ProgressSample], use_context: bool) -> list[dict]:
    records = []
    for sample in samples:
        model_sample = sample if use_context else sample.model_copy(update={"context_trajectory": None})
        half_sample = _first_half(model_sample)
        sampled_sample, sampled_indices = _first_half_sampled(model_sample)
        full = np.asarray(model.compute_batched_progress([model_sample])[0], dtype=np.float64)
        half = np.asarray(model.compute_batched_progress([half_sample])[0], dtype=np.float64)
        sampled = np.asarray(model.compute_batched_progress([sampled_sample])[0], dtype=np.float64)
        overlap = full[: len(half)]
        difference = half - overlap
        sampled_reference = full[sampled_indices]
        sampled_difference = sampled - sampled_reference
        records.append(
            {
                "full": full.tolist(),
                "half": half.tolist(),
                "full_prefix": overlap.tolist(),
                "difference": difference.tolist(),
                "max_abs_difference": float(np.max(np.abs(difference))),
                "mean_abs_difference": float(np.mean(np.abs(difference))),
                "first_half_sampled8_indices": sampled_indices,
                "first_half_sampled8": sampled.tolist(),
                "full_at_sampled8_indices": sampled_reference.tolist(),
                "sampled8_difference": sampled_difference.tolist(),
                "sampled8_max_abs_difference": float(np.max(np.abs(sampled_difference))),
                "sampled8_mean_abs_difference": float(np.mean(np.abs(sampled_difference))),
            }
        )
    return records


def _sample_metadata(sample: ProgressSample) -> dict:
    trajectory = sample.trajectory
    context = sample.context_trajectory
    return {
        "dataset": (trajectory.metadata or {}).get("resolved_eval_dataset"),
        "trajectory_id": trajectory.id,
        "context_trajectory_id": context.id if context is not None else None,
        "task": trajectory.task,
        "quality_label": trajectory.quality_label,
        "data_source": trajectory.data_source,
        "query_frames": int(trajectory.frames_shape[0]),
        "half_frames": max(1, int(trajectory.frames_shape[0]) // 2),
        "context_frames": int(context.frames_shape[0]) if context is not None else 0,
    }


def _plot(output: Path, sample_number: int, metadata: dict, results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for axis, (model_name, record) in zip(axes, results.items()):
        full = np.asarray(record["full"])
        half = np.asarray(record["half"])
        sampled_indices = np.asarray(record["first_half_sampled8_indices"])
        sampled = np.asarray(record["first_half_sampled8"])
        axis.plot(np.arange(len(full)), full, color="0.72", linewidth=2, label="full inference")
        axis.plot(
            np.arange(len(half)),
            full[: len(half)],
            color="tab:blue",
            linewidth=2.5,
            label="full-run prefix",
        )
        axis.plot(
            np.arange(len(half)),
            half,
            "o--",
            color="tab:orange",
            markersize=4,
            linewidth=1.5,
            label="first-half-only inference",
        )
        axis.plot(
            sampled_indices,
            sampled,
            "s-.",
            color="tab:green",
            markersize=5,
            linewidth=1.5,
            label="first 16 sampled to 8",
        )
        axis.axvline(len(half) - 0.5, color="black", linestyle=":", linewidth=1)
        axis.set_title(
            f"{model_name}\n"
            f"max |sampled8 - full@same frames| = {record['sampled8_max_abs_difference']:.6g}"
        )
        axis.set_xlabel("query-frame index")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("predicted progress")
    axes[0].set_ylim(-0.03, 1.03)
    fig.suptitle(
        f"Sample {sample_number}: {metadata['task']}\n"
        f"{metadata['quality_label']} · {metadata['dataset']} · {metadata['trajectory_id']}"
    )
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--context-checkpoint",
        type=Path,
        default=Path(
            "logs/rbm_1m_context_processed_alignment_dtw_label_resumed_750/"
            "ckpt-avg-5metrics=0.6369_step=5250"
        ),
    )
    parser.add_argument(
        "--language-checkpoint",
        type=Path,
        default=Path(
            "logs/rbm_1m_language_processed_full_parameter/"
            "ckpt-avg-5metrics=0.6773_step=4750"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/share/cqian/robometer_evals/ood_half_trajectory_causality_5250_4750"),
    )
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument(
        "--processed-datasets",
        type=Path,
        default=Path("/share/cqian/robometer_processed_datasets"),
    )
    args = parser.parse_args()

    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())
    args.output.mkdir(parents=True, exist_ok=True)

    context_model = RBMModel(str(args.context_checkpoint.resolve()))
    samples = _build_samples(context_model, seed=args.seed, count=args.count)
    context_results = _infer(context_model, samples, use_context=True)
    del context_model
    gc.collect()
    torch.cuda.empty_cache()

    language_model = RBMModel(str(args.language_checkpoint.resolve()))
    language_results = _infer(language_model, samples, use_context=False)
    del language_model
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "seed": args.seed,
        "excluded_datasets": ["utd_so101"],
        "context_checkpoint": str(args.context_checkpoint.resolve()),
        "language_checkpoint": str(args.language_checkpoint.resolve()),
        "samples": [],
    }
    for index, (sample, context, language) in enumerate(
        zip(samples, context_results, language_results), start=1
    ):
        metadata = _sample_metadata(sample)
        results = {"context_step5250": context, "language_step4750": language}
        plot_path = args.output / f"sample_{index:02d}_full_vs_half.png"
        _plot(plot_path, index, metadata, results)
        report["samples"].append({**metadata, "results": results, "plot": str(plot_path)})

    report_path = args.output / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "report": str(report_path),
        "samples": [
            {
                "trajectory_id": sample["trajectory_id"],
                "task": sample["task"],
                "context_max_abs_difference": sample["results"]["context_step5250"]["max_abs_difference"],
                "language_max_abs_difference": sample["results"]["language_step4750"]["max_abs_difference"],
                "plot": sample["plot"],
            }
            for sample in report["samples"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
