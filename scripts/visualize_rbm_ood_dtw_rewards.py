#!/usr/bin/env python3
"""Infer DTW phase rewards for strict-matched successful RBM dataset pairs.

The alignment model is used only on the original forward executions. Reverse
and rewind rewards shown in the figures are permutations of the inferred
forward reward; DTW is deliberately not rerun on non-monotonic sequences.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import textwrap
from pathlib import Path

import decord
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf
from safetensors.torch import save_file

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import (
    camera_view_from_trajectory,
    has_same_source_and_view,
    resolve_dataset_keys,
)
from robometer.data.datasets.name_mapping import DS_SHORT_NAME_MAPPING
from robometer.trainers.alignment_losses import smooth_dtw_probabilities
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import setup_batch_collator, setup_model_and_processor

plt.switch_backend("Agg")


def _load_config(checkpoint: Path) -> ExperimentConfig:
    candidates = (checkpoint / "config.yaml", checkpoint.parent / "config.yaml")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(f"No config.yaml found for {checkpoint}")
    config = OmegaConf.create(yaml.safe_load(config_path.read_text()))
    return convert_hydra_to_dataclass(config, ExperimentConfig)


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


def _split_embeddings(embeddings: torch.Tensor | list[torch.Tensor], lengths: list[int]) -> list[torch.Tensor]:
    if isinstance(embeddings, list):
        embeddings = torch.cat(embeddings, dim=0)
    if embeddings.ndim != 2 or embeddings.shape[0] != sum(lengths):
        raise ValueError(f"Cannot split embeddings {tuple(embeddings.shape)} with lengths {lengths}")
    return list(torch.split(embeddings, lengths, dim=0))


def _average_image_tokens(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Mean-pool final-layer Qwen image-token states for each encoded frame."""
    image_mask = input_ids.eq(image_token_id)
    token_counts = image_mask.sum(dim=1)
    if (token_counts == 0).any():
        missing = (token_counts == 0).nonzero(as_tuple=True)[0].tolist()
        raise ValueError(f"No Qwen image tokens found in encoded frames {missing}")
    weights = image_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * weights).sum(dim=1) / token_counts.unsqueeze(-1).to(hidden_states.dtype)


def _display_indices(length: int, count: int = 8) -> list[int]:
    count = min(length, count)
    return np.linspace(0, length - 1, count).round().astype(int).tolist()


def _verify_raw_endpoint_frames(trajectory, item: dict) -> int:
    """Assert that a sampled trajectory contains the true first/final MP4 frames."""
    video_path = item.get("frames_path") or item.get("frames")
    reader = decord.VideoReader(str(video_path), num_threads=1)
    raw_frame_count = len(reader)
    expected = reader.get_batch([0, raw_frame_count - 1]).asnumpy()
    del reader
    actual = np.asarray(trajectory.frames)
    if len(actual) < 2 or not np.array_equal(actual[0], expected[0]) or not np.array_equal(actual[-1], expected[-1]):
        raise RuntimeError(
            f"Raw endpoint verification failed for trajectory {trajectory.id}: "
            f"sampled={len(actual)}, raw={raw_frame_count}, path={video_path}"
        )
    return raw_frame_count


def _rewind_permutation(length: int) -> list[int]:
    """A deterministic forward-then-backward permutation for visualization."""
    if length < 3:
        return list(range(length))
    return list(range(length)) + list(range(length - 2, max(length // 2 - 1, -1), -1))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _calibrate_successful_progress(rewards: np.ndarray) -> np.ndarray:
    """Anchor successful forward progress to [0, 1] and make it nondecreasing."""
    calibrated = rewards.astype(np.float32, copy=True)
    denominator = max(float(calibrated[-1] - calibrated[0]), 1e-6)
    calibrated = np.clip((calibrated - calibrated[0]) / denominator, 0.0, 1.0)
    calibrated = np.maximum.accumulate(calibrated)
    calibrated[0] = 0.0
    calibrated[-1] = 1.0
    return calibrated


def _nonmonotonic_probabilities(
    query: torch.Tensor,
    reference: torch.Tensor,
    *,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent query-to-reference soft correspondences.

    Unlike DTW, this imposes no transition or ordering constraint, so the
    expected reference phase may increase, decrease, or revisit an earlier
    phase as the query moves through time.
    """
    if temperature <= 0:
        raise ValueError("Nonmonotonic alignment temperature must be positive")
    query = F.normalize(query.float(), p=2, dim=-1)
    reference = F.normalize(reference.float(), p=2, dim=-1)
    squared_distance = torch.cdist(query, reference, p=2).square()
    probabilities = torch.softmax(-squared_distance / temperature, dim=-1)
    expected_cost = (probabilities * squared_distance).sum(dim=-1).mean()
    return probabilities, expected_cost


def _render_pair(
    output_path: Path,
    *,
    dataset_name: str,
    pair_number: int,
    sample,
    beta: np.ndarray,
    query_positions: np.ndarray,
    reference_positions: np.ndarray,
    rewards: np.ndarray,
    alignment_mode: str,
) -> None:
    reward_name = "DTW reward" if alignment_mode == "smooth-dtw" else "nonmonotonic reward"
    reference_frames = convert_frames_to_pil_images(sample.trajectory_a.frames, sample.trajectory_a.frames_shape)
    query_frames = convert_frames_to_pil_images(sample.trajectory_b.frames, sample.trajectory_b.frames_shape)
    ref_display = _display_indices(len(reference_frames))
    query_display = _display_indices(len(query_frames))

    fig = plt.figure(figsize=(24, 12), constrained_layout=True)
    grid = fig.add_gridspec(4, 8, height_ratios=(1.0, 1.0, 1.45, 1.35))

    for column in range(8):
        ref_ax = fig.add_subplot(grid[0, column])
        query_ax = fig.add_subplot(grid[1, column])
        if column < len(ref_display):
            frame_index = ref_display[column]
            ref_ax.imshow(reference_frames[frame_index])
            ref_ax.set_title(f"ref {frame_index}\np={reference_positions[frame_index]:.2f}", fontsize=9)
        else:
            ref_ax.axis("off")
        if column < len(query_display):
            frame_index = query_display[column]
            query_ax.imshow(query_frames[frame_index])
            query_ax.set_title(
                f"query {frame_index}\n{reward_name}={rewards[frame_index]:.2f}",
                fontsize=9,
            )
        else:
            query_ax.axis("off")
        ref_ax.set_xticks([])
        ref_ax.set_yticks([])
        query_ax.set_xticks([])
        query_ax.set_yticks([])

    heatmap_ax = fig.add_subplot(grid[2, :4])
    image = heatmap_ax.imshow(
        beta,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.0, 1.0, 0.0, 1.0),
        cmap="magma",
        vmin=0.0,
        vmax=max(float(beta.max()), 1e-6),
    )
    heatmap_ax.plot(rewards, query_positions, "o-", color="lime", linewidth=2, markersize=4, label="E[reference phase]")
    heatmap_ax.plot([0, 1], [0, 1], "--", color="cyan", linewidth=1, label="identity")
    alignment_title = "Smooth-DTW" if alignment_mode == "smooth-dtw" else "Nonmonotonic framewise"
    heatmap_ax.set(
        title=f"{alignment_title} correspondence (query rows × reference columns)",
        xlabel="reference phase",
        ylabel="query source position",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    heatmap_ax.legend(loc="lower right")
    fig.colorbar(image, ax=heatmap_ax, label="path probability")

    reward_ax = fig.add_subplot(grid[2, 4:])
    reward_ax.plot(query_positions, query_positions, "--", color="gray", label="time-index target")
    reward_ax.plot(query_positions, rewards, "o-", color="tab:blue", linewidth=2, label=reward_name)
    reward_ax.set(
        title=f"Forward reward | Pearson={_pearson(query_positions, rewards):.3f} | MAE={np.mean(np.abs(rewards-query_positions)):.3f}",
        xlabel="query source position",
        ylabel="reward / phase",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    reward_ax.grid(alpha=0.25)
    reward_ax.legend()

    permutation_ax = fig.add_subplot(grid[3, :])
    reverse = rewards[::-1]
    rewind_indices = _rewind_permutation(len(rewards))
    rewind = rewards[rewind_indices]
    permutation_ax.plot(np.arange(len(rewards)), rewards, "o-", label="forward", linewidth=2)
    permutation_ax.plot(np.arange(len(reverse)), reverse, "o-", label="reverse = forward labels[::-1]", linewidth=2)
    permutation_ax.plot(
        np.arange(len(rewind)),
        rewind,
        "o-",
        label="illustrative rewind = same labels under forward/backward frame permutation",
        linewidth=2,
    )
    permutation_ax.set(
        title=(
            "Label permutation test (no DTW recomputation)"
            if alignment_mode == "smooth-dtw"
            else "Reverse/rewind rewards (framewise alignment is permutation-equivariant)"
        ),
        xlabel="presented frame step",
        ylabel=reward_name,
        ylim=(0, 1),
    )
    permutation_ax.grid(alpha=0.25)
    permutation_ax.legend(ncol=3, loc="upper center")

    short_name = DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name)
    task = "\n".join(textwrap.wrap(str(sample.trajectory_b.task), width=100))
    fig.suptitle(
        f"{short_name} · pair {pair_number} · {task}\n"
        f"query={sample.trajectory_b.id} | strict context={sample.trajectory_a.id}",
        fontsize=14,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _render_overview(output_path: Path, dataset_name: str, records: list[dict], alignment_mode: str) -> None:
    fig, axes = plt.subplots(len(records), 2, figsize=(13, 3.2 * len(records)), squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        beta = record.pop("_beta")
        query_positions = record.pop("_query_positions")
        rewards = record.pop("_rewards")
        axes[row, 0].imshow(beta, origin="lower", aspect="auto", extent=(0, 1, 0, 1), cmap="magma")
        axes[row, 0].plot(rewards, query_positions, color="lime", linewidth=1.6)
        axes[row, 0].set(
            title=f"pair {row + 1}: {'DTW path' if alignment_mode == 'smooth-dtw' else 'framewise matches'}",
            xlabel="reference",
            ylabel="query",
        )
        axes[row, 1].plot(query_positions, query_positions, "--", color="gray", label="time index")
        axes[row, 1].plot(query_positions, rewards, "o-", color="tab:blue", label="DTW reward")
        axes[row, 1].set(
            title=f"r={record['pearson']:.3f}, MAE={record['mae']:.3f}",
            xlabel="query position",
            ylabel="reward",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        axes[row, 1].grid(alpha=0.2)
        axes[row, 1].legend(fontsize=8)
    method = "DTW" if alignment_mode == "smooth-dtw" else "nonmonotonic"
    fig.suptitle(f"{DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name)}: strict-context {method} rewards")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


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
    parser.add_argument("--dataset-backend", choices=("processed", "raw"), default="processed")
    parser.add_argument(
        "--raw-datasets",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_DATASET_PATH", "/data/robometer_raw_datasets")),
    )
    parser.add_argument(
        "--raw-metadata-cache",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_RAW_METADATA_CACHE_PATH", "/data/robometer_raw_metadata_cache")),
    )
    parser.add_argument("--raw-video-frame-cap", type=int, default=32)
    parser.add_argument(
        "--skip-raw-endpoint-check",
        action="store_true",
        help="Do not compare sampled first/final frames with the raw MP4 endpoints.",
    )
    parser.add_argument(
        "--expected-manifest",
        type=Path,
        help="Reuse sample indices and require exact query/context IDs from a prior manifest.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dataset-key",
        default="rbm-1m-ood",
        help="Dataset catalog key whose evaluation split should be sampled.",
    )
    parser.add_argument(
        "--exclude-dataset",
        action="append",
        default=[],
        help=(
            "Exclude a resolved component dataset before sampling. May be repeated and accepts either "
            "the full catalog name or its short name (for example, oxe_bc_z_eval)."
        ),
    )
    parser.add_argument("--trajectories-per-dataset", type=int, default=5)
    parser.add_argument(
        "--total-trajectories",
        type=int,
        help="Sample this many eligible anchors globally instead of sampling per component dataset.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        help="Use an exact number of endpoint-preserving frames for both query and context.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--save-frame-embeddings",
        action="store_true",
        help="Save each query/context embedding pair as BF16 safetensors for cached-DTW validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--alignment-mode",
        choices=("smooth-dtw", "nonmonotonic"),
        default="smooth-dtw",
        help=(
            "Use monotonic Smooth-DTW or independent framewise soft matching. "
            "The latter can produce backward-moving progress."
        ),
    )
    parser.add_argument(
        "--nonmonotonic-temperature",
        type=float,
        help=(
            "Softmax temperature for --alignment-mode nonmonotonic. "
            "Defaults to loss.alignment_softmax_temperature."
        ),
    )
    parser.add_argument(
        "--calibrate-endpoints",
        action="store_true",
        help="Anchor successful forward rewards to 0/1 and enforce nondecreasing progress.",
    )
    parser.add_argument(
        "--use-unsloth",
        action="store_true",
        help="Use the checkpoint's Unsloth loader instead of the standard Transformers loader.",
    )
    parser.add_argument(
        "--base-qwen",
        action="store_true",
        help=(
            "Use the untouched base Qwen backbone and native mean-pooled image-token states "
            "instead of loading the alignment checkpoint weights/projection."
        ),
    )
    parser.add_argument(
        "--model-source",
        help="Optional Hugging Face model ID or local mirror to use with --base-qwen.",
    )
    parser.add_argument(
        "--frame-representation",
        choices=("alignment-projection", "alignment-token-pre-projection", "mean-image-tokens"),
        help=(
            "Frame features supplied to Smooth-DTW. Defaults to mean-image-tokens for --base-qwen "
            "and alignment-projection for a fine-tuned checkpoint."
        ),
    )
    args = parser.parse_args()
    if args.trajectories_per_dataset < 1 or args.batch_size < 1:
        raise ValueError("trajectories-per-dataset and batch-size must be positive")
    if args.total_trajectories is not None and args.total_trajectories < 1:
        raise ValueError("total-trajectories must be positive")
    if args.frames is not None and args.frames < 2:
        raise ValueError("frames must be at least 2")
    if args.raw_video_frame_cap < 2:
        raise ValueError("raw-video-frame-cap must be at least 2")
    if args.alignment_mode == "nonmonotonic" and args.calibrate_endpoints:
        raise ValueError(
            "--calibrate-endpoints enforces cumulative monotonicity and is incompatible with "
            "--alignment-mode nonmonotonic"
        )
    if args.nonmonotonic_temperature is not None and args.nonmonotonic_temperature <= 0:
        raise ValueError("--nonmonotonic-temperature must be positive")
    frame_representation = args.frame_representation or (
        "mean-image-tokens" if args.base_qwen else "alignment-projection"
    )
    if args.base_qwen and frame_representation == "alignment-projection":
        raise ValueError("--base-qwen has no trained alignment projection")

    checkpoint = args.checkpoint.resolve()
    default_output_name = f"{_slug(args.dataset_key)}_dtw_reward_test"
    if args.frames is not None:
        default_output_name += f"_{args.frames}frames"
    if args.total_trajectories is not None:
        default_output_name += f"_{args.total_trajectories}trajectories"
    output = (args.output or checkpoint / default_output_name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())
    os.environ["ROBOMETER_DATASET_PATH"] = str(args.raw_datasets.resolve())
    os.environ["ROBOMETER_RAW_METADATA_CACHE_PATH"] = str(args.raw_metadata_cache.resolve())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = _load_config(checkpoint)
    cfg.model.use_unsloth = bool(args.use_unsloth)
    cfg.data.require_same_source_and_view = True
    cfg.data.alignment_image_augmentation = False
    cfg.data.dataset_backend = args.dataset_backend
    cfg.data.raw_video_frame_cap = args.raw_video_frame_cap
    if args.frames is not None:
        cfg.data.alignment_min_frames = args.frames
        cfg.data.alignment_max_frames = args.frames
    resolved_dataset_names = resolve_dataset_keys([args.dataset_key], split="eval")
    requested_exclusions = set(args.exclude_dataset)
    excluded_dataset_names = [
        dataset_name
        for dataset_name in resolved_dataset_names
        if dataset_name in requested_exclusions
        or DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name) in requested_exclusions
    ]
    matched_exclusions = {
        exclusion
        for exclusion in requested_exclusions
        if any(
            exclusion in {dataset_name, DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name)}
            for dataset_name in excluded_dataset_names
        )
    }
    unmatched_exclusions = requested_exclusions - matched_exclusions
    if unmatched_exclusions:
        raise ValueError(
            f"Excluded datasets were not found in {args.dataset_key}: {sorted(unmatched_exclusions)}"
        )
    dataset_names = [
        dataset_name for dataset_name in resolved_dataset_names if dataset_name not in excluded_dataset_names
    ]
    if not dataset_names:
        raise ValueError(f"All component datasets were excluded from {args.dataset_key}")
    expected_pairs: dict[str, dict[int, tuple[str, str]]] = {}
    if args.expected_manifest is not None:
        expected_data = json.loads(args.expected_manifest.resolve().read_text())
        expected_pairs = {
            dataset_name: {
                int(pair["sample_index"]): (
                    str(pair["query_trajectory_id"]),
                    str(pair["context_trajectory_id"]),
                )
                for pair in dataset_info.get("pairs", [])
            }
            for dataset_name, dataset_info in expected_data["datasets"].items()
        }

    selections: dict[str, tuple[AlignmentDataset, list[int]] | None] = {}
    manifest: dict = {
        "checkpoint": str(checkpoint),
        "weights_source": args.model_source or cfg.model.base_model_id if args.base_qwen else str(checkpoint),
        "base_qwen": bool(args.base_qwen),
        "frame_representation": {
            "mean-image-tokens": (
                "L2-normalized mean of final-layer hidden states at native Qwen image-token positions"
            ),
            "alignment-token-pre-projection": (
                "L2-normalized final-layer progress-token hidden state before alignment projection"
            ),
            "alignment-projection": "checkpoint alignment projection output after model-side L2 normalization",
        }[frame_representation],
        "dataset_backend": args.dataset_backend,
        "processed_datasets": str(args.processed_datasets.resolve()),
        "raw_datasets": str(args.raw_datasets.resolve()),
        "raw_metadata_cache": str(args.raw_metadata_cache.resolve()),
        "raw_video_frame_cap": args.raw_video_frame_cap,
        "raw_endpoint_verification": args.dataset_backend == "raw" and not args.skip_raw_endpoint_check,
        "save_frame_embeddings": args.save_frame_embeddings,
        "expected_manifest": str(args.expected_manifest.resolve()) if args.expected_manifest else None,
        "seed": args.seed,
        "strict_matching": True,
        "dataset_key": args.dataset_key,
        "excluded_datasets": excluded_dataset_names,
        "fixed_frames": args.frames,
        "endpoint_calibration": args.calibrate_endpoints,
        "alignment_mode": args.alignment_mode,
        "nonmonotonic_temperature": (
            args.nonmonotonic_temperature or cfg.loss.alignment_softmax_temperature
            if args.alignment_mode == "nonmonotonic"
            else None
        ),
        "reward_definition": (
            "E[normalized strict-context frame position | independent framewise soft correspondence]"
            if args.alignment_mode == "nonmonotonic"
            else (
                "endpoint-calibrated monotonic E[normalized strict-context frame position | Smooth-DTW path probability]"
                if args.calibrate_endpoints
                else "E[normalized strict-context frame position | Smooth-DTW path probability]"
            )
        ),
        "datasets": {},
    }
    rng = random.Random(args.seed)
    for dataset_name in dataset_names:
        dataset_cfg = copy.deepcopy(cfg.data)
        dataset_cfg.train_datasets = [dataset_name]
        dataset_cfg.eval_datasets = [dataset_name]
        try:
            dataset = AlignmentDataset(dataset_cfg, is_evaluation=True)
        except ValueError as exc:
            if "requires at least one task with two distinct successful trajectories" not in str(exc):
                raise
            selections[dataset_name] = None
            manifest["datasets"][dataset_name] = {
                "status": "discarded",
                "reason": "No distinct successful same-task, same-source, same-view context exists.",
                "num_eligible_anchors": 0,
                "pairs": [],
            }
            continue
        selections[dataset_name] = (dataset, [])
        manifest["datasets"][dataset_name] = {
            "status": "pending",
            "num_eligible_anchors": len(dataset),
            "requested_pairs": args.total_trajectories or args.trajectories_per_dataset,
            "pairs": [],
        }

    if not any(selection is not None for selection in selections.values()):
        raise RuntimeError(f"No {args.dataset_key} evaluation dataset has an eligible strict-matched pair")

    if expected_pairs:
        for dataset_name, selection in selections.items():
            if selection is None:
                if expected_pairs.get(dataset_name):
                    raise RuntimeError(f"Expected pairs exist for discarded raw dataset {dataset_name}")
                continue
            dataset, _ = selection
            sample_indices = sorted(expected_pairs.get(dataset_name, {}))
            if any(index < 0 or index >= len(dataset) for index in sample_indices):
                raise IndexError(f"Expected sample index is outside raw dataset {dataset_name}")
            selections[dataset_name] = (dataset, sample_indices)
    elif args.total_trajectories is not None:
        eligible_pool = [
            (dataset_name, sample_index)
            for dataset_name, selection in selections.items()
            if selection is not None
            for sample_index in range(len(selection[0]))
        ]
        if len(eligible_pool) < args.total_trajectories:
            raise ValueError(
                f"Requested {args.total_trajectories} trajectories, but only "
                f"{len(eligible_pool)} strict-matched anchors are eligible"
            )
        sampled_pool = rng.sample(eligible_pool, args.total_trajectories)
        sampled_by_dataset: dict[str, list[int]] = {}
        for dataset_name, sample_index in sampled_pool:
            sampled_by_dataset.setdefault(dataset_name, []).append(sample_index)
        for dataset_name, selection in selections.items():
            if selection is not None:
                selections[dataset_name] = (selection[0], sorted(sampled_by_dataset.get(dataset_name, [])))
    else:
        for dataset_name, selection in selections.items():
            if selection is None:
                continue
            dataset, _ = selection
            count = min(args.trajectories_per_dataset, len(dataset))
            selections[dataset_name] = (dataset, sorted(rng.sample(range(len(dataset)), count)))

    if args.base_qwen:
        base_model_cfg = copy.deepcopy(cfg.model)
        if args.model_source:
            base_model_cfg.base_model_id = args.model_source
        base_model_cfg.use_peft = False
        base_model_cfg.use_unsloth = True
        base_model_cfg.quantization = False
        base_model_cfg.train_alignment_head = False
        tokenizer, processor, model = setup_model_and_processor(
            base_model_cfg,
            hf_model_id="",
            peft_config=None,
        )
    else:
        tokenizer, processor, model = setup_model_and_processor(
            cfg.model,
            hf_model_id=str(checkpoint),
            peft_config=cfg.peft,
        )
        if frame_representation == "alignment-projection" and model.alignment_projection is None:
            raise RuntimeError("Checkpoint has no alignment projection")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    model.to(device)
    model.eval()
    collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    image_token_id = int(processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    amp_enabled = device.type == "cuda" and bool(cfg.training.bf16 or cfg.training.fp16)
    amp_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16

    for dataset_name, selection in selections.items():
        if selection is None:
            print(f"Discarded {dataset_name}: no strict context")
            continue
        dataset, sample_indices = selection
        if not sample_indices:
            manifest["datasets"][dataset_name].update({
                "status": "not_sampled",
                "reason": "No anchor from this component dataset was selected by global sampling.",
                "rendered_pairs": 0,
            })
            continue
        dataset_output = output / _slug(DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name))
        dataset_output.mkdir(parents=True, exist_ok=True)
        plot_records: list[dict] = []
        id_to_item = {str(dataset.dataset[index]["id"]): dataset.dataset[index] for index in range(len(dataset.dataset))}

        for batch_start in range(0, len(sample_indices), args.batch_size):
            batch_indices = sample_indices[batch_start : batch_start + args.batch_size]
            samples = [dataset[index] for index in batch_indices]
            raw_frame_counts: list[tuple[int | None, int | None]] = []
            for sample in samples:
                query_item = id_to_item[str(sample.trajectory_b.id)]
                reference_item = id_to_item[str(sample.trajectory_a.id)]
                if not has_same_source_and_view(query_item, reference_item):
                    raise RuntimeError(f"Strict matching invariant failed for {dataset_name}")
                if sample.trajectory_a.task != sample.trajectory_b.task:
                    raise RuntimeError(f"Task matching invariant failed for {dataset_name}")
                expected_pair = expected_pairs.get(dataset_name, {}).get(batch_indices[len(raw_frame_counts)])
                actual_pair = (str(sample.trajectory_b.id), str(sample.trajectory_a.id))
                if expected_pair is not None and actual_pair != expected_pair:
                    raise RuntimeError(
                        f"Pair identity mismatch for {dataset_name}[{batch_indices[len(raw_frame_counts)]}]: "
                        f"expected={expected_pair}, actual={actual_pair}"
                    )
                if args.dataset_backend == "raw" and not args.skip_raw_endpoint_check:
                    raw_frame_counts.append((
                        _verify_raw_endpoint_frames(sample.trajectory_b, query_item),
                        _verify_raw_endpoint_frames(sample.trajectory_a, reference_item),
                    ))
                else:
                    raw_frame_counts.append((None, None))

            batch = collator(samples)
            model_inputs = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch["model_inputs"].items()
            }
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                if frame_representation != "alignment-projection":
                    backbone_output = model.model(
                        **model_inputs,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    if frame_representation == "mean-image-tokens":
                        frame_embeddings = _average_image_tokens(
                            backbone_output.hidden_states[-1],
                            model_inputs["input_ids"],
                            image_token_id,
                        )
                    else:
                        frame_embeddings = model.extract_progress_token_hidden_states(
                            backbone_output.hidden_states[-1],
                            model_inputs["input_ids"],
                        )
                    frame_embeddings = F.normalize(frame_embeddings.float(), p=2, dim=-1)
                else:
                    model_output, _ = model(**model_inputs, sample_type="alignment")
                    frame_embeddings = model_output.alignment_embeddings
            lengths = [int(value) for value in batch["trajectory_lengths"].tolist()]
            sequences = _split_embeddings(frame_embeddings, lengths)
            position_sequences = _split_embeddings(batch["trajectory_positions"].unsqueeze(-1), lengths)
            num_pairs = int(batch["num_pairs"])

            for local_index, sample in enumerate(samples):
                reference = sequences[local_index]
                query = sequences[num_pairs + local_index]
                reference_positions = position_sequences[local_index].squeeze(-1).float().to(device)
                query_positions = position_sequences[num_pairs + local_index].squeeze(-1).float().to(device)
                with torch.inference_mode():
                    if args.alignment_mode == "smooth-dtw":
                        beta, path_cost = smooth_dtw_probabilities(
                            query,
                            reference,
                            softmax_temperature=cfg.loss.alignment_softmax_temperature,
                            sdtw_temperature=cfg.loss.alignment_sdtw_temperature,
                            column_temperature=cfg.loss.alignment_column_temperature,
                        )
                    else:
                        beta, path_cost = _nonmonotonic_probabilities(
                            query,
                            reference,
                            temperature=(
                                args.nonmonotonic_temperature
                                or cfg.loss.alignment_softmax_temperature
                            ),
                        )
                    raw_rewards = beta.float() @ reference_positions

                beta_np = beta.float().cpu().numpy()
                raw_rewards_np = raw_rewards.cpu().numpy()
                rewards_np = (
                    _calibrate_successful_progress(raw_rewards_np)
                    if args.calibrate_endpoints
                    else raw_rewards_np.copy()
                )
                query_positions_np = query_positions.cpu().numpy()
                reference_positions_np = reference_positions.cpu().numpy()
                pair_number = len(plot_records) + 1
                image_name = f"pair_{pair_number:02d}.png"
                _render_pair(
                    dataset_output / image_name,
                    dataset_name=dataset_name,
                    pair_number=pair_number,
                    sample=sample,
                    beta=beta_np,
                    query_positions=query_positions_np,
                    reference_positions=reference_positions_np,
                    rewards=rewards_np,
                    alignment_mode=args.alignment_mode,
                )
                np.savez_compressed(
                    dataset_output / f"pair_{pair_number:02d}.npz",
                    beta_query_to_reference=beta_np,
                    dtw_rewards=rewards_np,
                    raw_dtw_rewards=raw_rewards_np,
                    query_positions=query_positions_np,
                    reference_positions=reference_positions_np,
                    reverse_rewards=rewards_np[::-1],
                    rewind_indices=np.asarray(_rewind_permutation(len(rewards_np)), dtype=np.int64),
                    rewind_rewards=rewards_np[_rewind_permutation(len(rewards_np))],
                )
                embedding_path = dataset_output / f"pair_{pair_number:02d}_embeddings.safetensors"
                if args.save_frame_embeddings:
                    save_file(
                        {
                            "query_embeddings": query.detach().to("cpu", dtype=torch.bfloat16).contiguous(),
                            "context_embeddings": reference.detach().to("cpu", dtype=torch.bfloat16).contiguous(),
                            "query_positions": query_positions.detach().to("cpu", dtype=torch.float32).contiguous(),
                            "context_positions": reference_positions.detach()
                            .to("cpu", dtype=torch.float32)
                            .contiguous(),
                        },
                        str(embedding_path),
                    )
                record = {
                    "sample_index": batch_indices[local_index],
                    "task": str(sample.trajectory_b.task),
                    "data_source": str(sample.trajectory_b.data_source),
                    "camera_view": camera_view_from_trajectory(id_to_item[str(sample.trajectory_b.id)]),
                    "query_trajectory_id": str(sample.trajectory_b.id),
                    "context_trajectory_id": str(sample.trajectory_a.id),
                    "query_frames": len(query_positions_np),
                    "context_frames": len(reference_positions_np),
                    "query_raw_frames": raw_frame_counts[local_index][0],
                    "context_raw_frames": raw_frame_counts[local_index][1],
                    "raw_endpoints_verified": args.dataset_backend == "raw" and not args.skip_raw_endpoint_check,
                    "alignment_cost": float(path_cost.float().cpu()),
                    "dtw_path_cost": (
                        float(path_cost.float().cpu()) if args.alignment_mode == "smooth-dtw" else None
                    ),
                    "pearson": _pearson(query_positions_np, rewards_np),
                    "mae": float(np.mean(np.abs(rewards_np - query_positions_np))),
                    "start_reward": float(rewards_np[0]),
                    "end_reward": float(rewards_np[-1]),
                    "raw_start_reward": float(raw_rewards_np[0]),
                    "raw_end_reward": float(raw_rewards_np[-1]),
                    "monotonicity_violations": int(np.sum(np.diff(rewards_np) < -1e-6)),
                    "plot": str((dataset_output / image_name).relative_to(output)),
                    "arrays": str((dataset_output / f"pair_{pair_number:02d}.npz").relative_to(output)),
                    "cached_embeddings": (
                        str(embedding_path.relative_to(output)) if args.save_frame_embeddings else None
                    ),
                    "_beta": beta_np,
                    "_query_positions": query_positions_np,
                    "_rewards": rewards_np,
                }
                plot_records.append(record)

        overview_path = dataset_output / "overview.png"
        _render_overview(overview_path, dataset_name, plot_records, args.alignment_mode)
        serializable_records = [
            {key: value for key, value in record.items() if not key.startswith("_")}
            for record in plot_records
        ]
        dataset_metrics = manifest["datasets"][dataset_name]
        dataset_metrics.update({
            "status": "rendered",
            "rendered_pairs": len(serializable_records),
            "mean_pearson": float(np.nanmean([record["pearson"] for record in serializable_records])),
            "mean_mae": float(np.mean([record["mae"] for record in serializable_records])),
            "overview": str(overview_path.relative_to(output)),
            "pairs": serializable_records,
        })
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        print(
            f"Rendered {len(serializable_records)} strict {args.alignment_mode} "
            f"reward pairs for {dataset_name}"
        )

    rendered_records = [
        record
        for dataset_result in manifest["datasets"].values()
        for record in dataset_result.get("pairs", [])
    ]
    manifest["summary"] = {
        "num_catalog_datasets": len(dataset_names),
        "num_rendered_datasets": sum(result["status"] == "rendered" for result in manifest["datasets"].values()),
        "num_discarded_datasets": sum(result["status"] == "discarded" for result in manifest["datasets"].values()),
        "num_rendered_pairs": len(rendered_records),
        "mean_pearson": float(np.nanmean([record["pearson"] for record in rendered_records])),
        "mean_mae": float(np.mean([record["mae"] for record in rendered_records])),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest["summary"], indent=2))
    print(f"Saved {manifest_path}")


if __name__ == "__main__":
    main()
