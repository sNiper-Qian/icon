#!/usr/bin/env python3
"""Visualize base-Qwen similarities from mean-pooled image-token states."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import (
    model_has_peft,
    setup_batch_collator,
    setup_model_and_processor,
    setup_peft_model,
)

plt.switch_backend("Agg")


def load_config(path: Path) -> ExperimentConfig:
    return convert_hydra_to_dataclass(OmegaConf.create(yaml.safe_load(path.read_text())), ExperimentConfig)


def eligible_ids(dataset: AlignmentDataset) -> set[str]:
    return {
        str(dataset.dataset[index]["id"])
        for indices in dataset._eligible_by_task.values()
        for index in indices
    }


def build_datasets(cfg) -> dict[str, AlignmentDataset]:
    train_cfg = copy.deepcopy(cfg.data)
    train_cfg.eval_datasets = copy.deepcopy(cfg.data.train_datasets)
    training = AlignmentDataset(train_cfg, is_evaluation=True)
    seen_tasks = set(training._eligible_by_task)
    return {
        "train": training,
        "unseen": AlignmentDataset(cfg.data, is_evaluation=True, excluded_tasks=seen_tasks),
    }


def build_named_eval_datasets(cfg, specifications: list[str]) -> dict[str, AlignmentDataset]:
    """Build explicitly named catalog evaluation splits.

    Each specification has the form ``OUTPUT_NAME=DATASET_KEY``. Dataset keys
    are resolved through their ``eval`` catalog entries, so e.g.
    ``rbm_1m_id_heldout=rbm-1m-id`` cannot accidentally sample the training
    sources associated with ``rbm-1m-id``.
    """
    datasets: dict[str, AlignmentDataset] = {}
    for specification in specifications:
        if "=" not in specification:
            raise ValueError(
                f"Invalid --eval-dataset {specification!r}; expected OUTPUT_NAME=DATASET_KEY"
            )
        output_name, dataset_key = (part.strip() for part in specification.split("=", 1))
        if not output_name or not dataset_key:
            raise ValueError(
                f"Invalid --eval-dataset {specification!r}; expected non-empty OUTPUT_NAME=DATASET_KEY"
            )
        if output_name in datasets:
            raise ValueError(f"Duplicate --eval-dataset output name: {output_name!r}")
        split_cfg = copy.deepcopy(cfg.data)
        split_cfg.eval_datasets = resolve_dataset_keys([dataset_key], split="eval")
        datasets[output_name] = AlignmentDataset(split_cfg, is_evaluation=True)
    return datasets


def split_rows(rows: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
    if rows.ndim != 2 or rows.shape[0] != sum(lengths):
        raise ValueError(f"Cannot split {tuple(rows.shape)} with trajectory lengths {lengths}")
    return list(torch.split(rows, lengths, dim=0))


def pad_matrices(matrices: list[np.ndarray]) -> np.ndarray:
    rows = max(matrix.shape[0] for matrix in matrices)
    columns = max(matrix.shape[1] for matrix in matrices)
    padded = np.full((len(matrices), rows, columns), np.nan, dtype=np.float32)
    for index, matrix in enumerate(matrices):
        padded[index, : matrix.shape[0], : matrix.shape[1]] = matrix
    return padded


def pad_vectors(vectors: list[np.ndarray]) -> np.ndarray:
    padded = np.full((len(vectors), max(len(vector) for vector in vectors)), np.nan, dtype=np.float32)
    for index, vector in enumerate(vectors):
        padded[index, : len(vector)] = vector
    return padded


def average_image_tokens(hidden_states: torch.Tensor, input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """Average final-layer Qwen image-token states independently for each frame conversation."""
    image_mask = input_ids.eq(image_token_id)
    token_counts = image_mask.sum(dim=1)
    if (token_counts == 0).any():
        missing = (token_counts == 0).nonzero(as_tuple=True)[0].tolist()
        raise ValueError(f"No Qwen image tokens found in conversations {missing}")
    weights = image_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * weights).sum(dim=1) / token_counts.unsqueeze(-1).to(hidden_states.dtype)


def render_overview(
    path: Path,
    split: str,
    matrices: list[np.ndarray],
    source_label: str,
    representation_label: str,
    value_label: str,
) -> None:
    columns = 10
    rows = int(np.ceil(len(matrices) / columns))
    vmin = min(float(matrix.min()) for matrix in matrices)
    vmax = max(float(matrix.max()) for matrix in matrices)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.1 * columns, 2.9 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for index, ax in enumerate(axes.flat):
        if index >= len(matrices):
            ax.axis("off")
            continue
        image = ax.imshow(
            matrices[index],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0.0, 1.0, 0.0, 1.0),
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.plot([0, 1], [0, 1], "--", color="white", linewidth=0.7, alpha=0.8)
        ax.set_title(f"pair {index:03d}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label=value_label, shrink=0.55)
    fig.suptitle(f"{split}: {source_label} {representation_label} (query B x reference A)", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("logs/libero_host_alignment/config.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Optional fine-tuned RoboMeter checkpoint to load")
    parser.add_argument("--output", type=Path, default=Path("logs/base_qwen_image_token_similarity_100"))
    parser.add_argument("--processed-datasets", type=Path, default=Path("libero_processed_datasets"))
    parser.add_argument(
        "--model-source",
        help="Optional Hugging Face model ID or local mirror containing the same base-Qwen weights",
    )
    parser.add_argument("--num-pairs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2, help="Trajectory pairs per forward batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--representation",
        choices=("mean-image-tokens", "alignment-token-pre-projection"),
        default="mean-image-tokens",
        help=(
            "Frame representation to compare. alignment-token-pre-projection selects the final-layer "
            "<|prog_token|> state before the alignment projection and model-side L2 normalization."
        ),
    )
    parser.add_argument(
        "--eval-dataset",
        action="append",
        default=[],
        metavar="OUTPUT_NAME=DATASET_KEY",
        help=(
            "Evaluate a named dataset catalog key's eval split. Repeat for multiple splits. "
            "When omitted, preserve the legacy train/unseen LIBERO split behavior."
        ),
    )
    args = parser.parse_args()
    if args.num_pairs < 1 or args.batch_size < 1:
        raise ValueError("--num-pairs and --batch-size must be positive")

    # Sampling uses its own local RNG below. Seed model initialization as well:
    # base Qwen does not contain RoboMeter's added <|prog_token|>, so its resized
    # embedding must be reproducible for the pre-projection baseline.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config_path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())

    cfg = load_config(config_path)
    if args.eval_dataset:
        datasets = build_named_eval_datasets(cfg, args.eval_dataset)
    else:
        cfg.data.train_datasets = resolve_dataset_keys(cfg.data.train_datasets, split="train")
        cfg.data.eval_datasets = resolve_dataset_keys(cfg.data.eval_datasets, split="eval")
        datasets = build_datasets(cfg)

    original_base_model_id = cfg.model.base_model_id
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint is not None:
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        tokenizer, processor, model = setup_model_and_processor(
            cfg.model,
            hf_model_id=str(checkpoint),
            peft_config=cfg.peft,
        )
        if cfg.model.use_peft and not model_has_peft(model):
            model = setup_peft_model(model, cfg.peft)
        weights_source = str(checkpoint)
    else:
        # Passing no checkpoint prevents RoboMeter checkpoint/adapters from being
        # restored. The Unsloth loader correctly unwraps Qwen3-VL's conditional-
        # generation checkpoint into its pretrained backbone.
        base_model_cfg = copy.deepcopy(cfg.model)
        if args.model_source:
            base_model_cfg.base_model_id = args.model_source
        base_model_cfg.use_peft = False
        base_model_cfg.use_unsloth = True
        base_model_cfg.quantization = False
        base_model_cfg.train_alignment_head = False
        tokenizer, processor, model = setup_model_and_processor(base_model_cfg, hf_model_id="", peft_config=None)
        weights_source = base_model_cfg.base_model_id
    device = torch.device(args.device)
    model.to(device)
    model.eval()
    collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    image_token_id = int(processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))

    representation_descriptions = {
        "mean-image-tokens": "mean of final-layer hidden states at Qwen image-token positions for each frame",
        "alignment-token-pre-projection": (
            "final-layer <|prog_token|> hidden state for each frame before alignment projection and normalization"
        ),
    }
    manifest = {
        "base_model": original_base_model_id,
        "weights_source": weights_source,
        "finetuned_checkpoint_loaded": checkpoint is not None,
        "representation": representation_descriptions[args.representation],
        "seed": args.seed,
        "model_initialization_seed": args.seed,
        "alignment_token_newly_initialized": (
            checkpoint is None and args.representation == "alignment-token-pre-projection"
        ),
        "requested_eval_datasets": args.eval_dataset,
        "splits": {},
    }
    source_label = "fine-tuned Qwen" if checkpoint is not None else "base Qwen"
    source_stem = "finetuned_qwen" if checkpoint is not None else "base_qwen"
    representation_stem = {
        "mean-image-tokens": "mean_image_token_similarity",
        "alignment-token-pre-projection": "alignment_token_pre_projection_similarity",
    }[args.representation]
    artifact_stem = f"{source_stem}_{representation_stem}"
    amp_enabled = device.type == "cuda"

    for split_offset, (split_name, dataset) in enumerate(datasets.items()):
        if len(dataset) < args.num_pairs:
            raise ValueError(f"{split_name} has only {len(dataset)} eligible anchors, fewer than {args.num_pairs}")
        rng = random.Random(args.seed + 10_007 * (split_offset + 1))
        sample_indices = sorted(rng.sample(range(len(dataset)), args.num_pairs))
        matrices: list[np.ndarray] = []
        raw_dot_matrices: list[np.ndarray] = []
        positions_a: list[np.ndarray] = []
        positions_b: list[np.ndarray] = []
        ids_a: list[str] = []
        ids_b: list[str] = []
        tasks: list[str] = []

        for start in range(0, len(sample_indices), args.batch_size):
            indices = sample_indices[start : start + args.batch_size]
            samples = [dataset[index] for index in indices]
            batch = collator(samples)
            model_inputs = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch["model_inputs"].items()
            }
            with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                outputs = model.model(**model_inputs, output_hidden_states=True, return_dict=True)
                hidden_states = outputs.hidden_states[-1]
                if args.representation == "mean-image-tokens":
                    frame_embeddings = average_image_tokens(
                        hidden_states,
                        model_inputs["input_ids"],
                        image_token_id,
                    )
                else:
                    frame_embeddings = model.extract_progress_token_hidden_states(
                        hidden_states,
                        model_inputs["input_ids"],
                    )
                    if isinstance(frame_embeddings, list):
                        if any(sequence.shape[0] != 1 for sequence in frame_embeddings):
                            raise ValueError("Expected one alignment progress-token state per encoded frame")
                        frame_embeddings = torch.cat(frame_embeddings, dim=0)
                    if frame_embeddings.ndim != 2 or frame_embeddings.shape[0] != hidden_states.shape[0]:
                        raise ValueError(
                            "Alignment-token extraction must return one [hidden_dim] state per encoded frame; "
                            f"got {tuple(frame_embeddings.shape)} for {hidden_states.shape[0]} frames"
                        )

            lengths = [int(length) for length in batch["trajectory_lengths"].tolist()]
            sequences = split_rows(frame_embeddings.float(), lengths)
            position_sequences = split_rows(batch["trajectory_positions"].unsqueeze(-1), lengths)
            num_pairs = int(batch["num_pairs"])
            for pair_index in range(num_pairs):
                raw_a = sequences[pair_index].float()
                raw_b = sequences[num_pairs + pair_index].float()
                if args.representation == "alignment-token-pre-projection":
                    raw_dot_matrices.append((raw_b @ raw_a.transpose(0, 1)).cpu().numpy())
                trajectory_a = F.normalize(raw_a, p=2, dim=-1)
                trajectory_b = F.normalize(raw_b, p=2, dim=-1)
                matrices.append((trajectory_b @ trajectory_a.transpose(0, 1)).cpu().numpy())
                positions_a.append(position_sequences[pair_index].squeeze(-1).numpy())
                positions_b.append(position_sequences[num_pairs + pair_index].squeeze(-1).numpy())
            ids_a.extend(batch["trajectory_ids"][:num_pairs])
            ids_b.extend(batch["trajectory_ids"][num_pairs:])
            tasks.extend(batch["trajectory_tasks"][:num_pairs])
            completed = min(start + args.batch_size, len(sample_indices))
            print(f"{split_name}: encoded {completed}/{len(sample_indices)} pairs")

        split_output = output / split_name
        split_output.mkdir(parents=True, exist_ok=True)
        lengths_a = np.asarray([len(values) for values in positions_a], dtype=np.int64)
        lengths_b = np.asarray([len(values) for values in positions_b], dtype=np.int64)
        npz_path = split_output / f"{artifact_stem}.npz"
        artifact_arrays = dict(
            cosine_similarity_ba=pad_matrices(matrices),
            positions_a=pad_vectors(positions_a),
            positions_b=pad_vectors(positions_b),
            lengths_a=lengths_a,
            lengths_b=lengths_b,
            sample_indices=np.asarray(sample_indices, dtype=np.int64),
            trajectory_ids_a=np.asarray(ids_a),
            trajectory_ids_b=np.asarray(ids_b),
            tasks=np.asarray(tasks),
        )
        if raw_dot_matrices:
            artifact_arrays["raw_dot_similarity_ba"] = pad_matrices(raw_dot_matrices)
        np.savez_compressed(npz_path, **artifact_arrays)
        plot_path = split_output / f"overview_{artifact_stem}.png"
        render_overview(
            plot_path,
            split_name,
            matrices,
            source_label,
            representation_label=f"{args.representation} cosine similarity",
            value_label="cosine similarity",
        )
        manifest["splits"][split_name] = {
            "num_pairs": len(matrices),
            "npz": str(npz_path.relative_to(output)),
            "plot": str(plot_path.relative_to(output)),
            "cosine_min": min(float(matrix.min()) for matrix in matrices),
            "cosine_max": max(float(matrix.max()) for matrix in matrices),
            "cosine_mean": float(np.mean([matrix.mean() for matrix in matrices])),
        }
        if raw_dot_matrices:
            raw_plot_path = split_output / f"overview_raw_dot_{artifact_stem}.png"
            render_overview(
                raw_plot_path,
                split_name,
                raw_dot_matrices,
                source_label,
                representation_label=f"{args.representation} raw dot-product similarity",
                value_label="raw dot product",
            )
            manifest["splits"][split_name].update({
                "raw_dot_plot": str(raw_plot_path.relative_to(output)),
                "raw_dot_min": min(float(matrix.min()) for matrix in raw_dot_matrices),
                "raw_dot_max": max(float(matrix.max()) for matrix in raw_dot_matrices),
                "raw_dot_mean": float(np.mean([matrix.mean() for matrix in raw_dot_matrices])),
            })
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(f"Saved {source_label} {args.representation} visualizations to {output}")


if __name__ == "__main__":
    main()
