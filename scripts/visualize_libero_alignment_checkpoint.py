#!/usr/bin/env python3
"""Render alignment matrices, including similarities from pre-projection Qwen states."""

from __future__ import annotations

import argparse
import copy
import json
import os
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from evaluate_libero_alignment_checkpoint import eligible_ids, load_experiment_config

from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.trainers.alignment_losses import (
    AlignmentLossConfig,
    host_alignment_loss,
    smooth_dtw_probabilities,
)
from robometer.utils.setup_utils import (
    model_has_peft,
    setup_batch_collator,
    setup_model_and_processor,
    setup_peft_model,
)

plt.switch_backend("Agg")


def _loss_config(cfg) -> AlignmentLossConfig:
    loss = cfg.loss
    return AlignmentLossConfig(
        softmax_temperature=loss.alignment_softmax_temperature,
        sdtw_temperature=loss.alignment_sdtw_temperature,
        column_temperature=loss.alignment_column_temperature,
        variance_weight=loss.alignment_variance_weight,
        label_smoothing=loss.alignment_label_smoothing,
        dtw_weight=loss.alignment_dtw_weight,
        variance_epsilon=loss.alignment_variance_epsilon,
    )


def _build_datasets(cfg) -> dict[str, AlignmentDataset]:
    reference_cfg = copy.deepcopy(cfg.data)
    reference_cfg.eval_datasets = copy.deepcopy(cfg.data.train_datasets)
    training_reference = AlignmentDataset(reference_cfg, is_evaluation=True)
    seen_tasks = set(training_reference._eligible_by_task)
    seen_ids = eligible_ids(training_reference)
    return {
        "train": training_reference,
        "seen_heldout": AlignmentDataset(
            cfg.data,
            is_evaluation=True,
            allowed_tasks=seen_tasks,
            excluded_trajectory_ids=seen_ids,
        ),
        "unseen": AlignmentDataset(cfg.data, is_evaluation=True, excluded_tasks=seen_tasks),
    }


def _split_embeddings(embeddings: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
    if isinstance(embeddings, list):
        embeddings = torch.cat(embeddings, dim=0)
    if embeddings.ndim != 2 or sum(lengths) != embeddings.shape[0]:
        raise ValueError(f"Cannot split embedding tensor {tuple(embeddings.shape)} with lengths {lengths}")
    return list(torch.split(embeddings, lengths, dim=0))


def _pad_vectors(vectors: list[np.ndarray]) -> np.ndarray:
    """Stack variable-length vectors without requiring pickle-backed object arrays."""
    padded = np.full((len(vectors), max(len(vector) for vector in vectors)), np.nan, dtype=np.float32)
    for index, vector in enumerate(vectors):
        padded[index, : len(vector)] = vector
    return padded


def _pad_matrices(matrices: list[np.ndarray]) -> np.ndarray:
    """Stack rectangular matrices, retaining true dimensions separately in the NPZ."""
    max_rows = max(matrix.shape[0] for matrix in matrices)
    max_columns = max(matrix.shape[1] for matrix in matrices)
    padded = np.full((len(matrices), max_rows, max_columns), np.nan, dtype=np.float32)
    for index, matrix in enumerate(matrices):
        padded[index, : matrix.shape[0], : matrix.shape[1]] = matrix
    return padded


def _plot_beta(
    ax,
    beta: np.ndarray,
    source_positions: np.ndarray,
    target_positions: np.ndarray,
    predicted_target: np.ndarray,
    title: str,
    vmax: float,
):
    image = ax.imshow(
        beta,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(target_positions[0], target_positions[-1], source_positions[0], source_positions[-1]),
        cmap="magma",
        vmin=0.0,
        vmax=vmax,
    )
    ax.plot([0, 1], [0, 1], "--", color="cyan", linewidth=1.2, label="ideal")
    ax.plot(predicted_target, source_positions, color="lime", linewidth=2.0, label="Eβ[target]")
    ax.set(title=title, xlabel="target progress", ylabel="source progress", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right", fontsize=8)
    return image


def _plot_pair(
    output_path: Path,
    task: str,
    trajectory_a_id: str,
    trajectory_b_id: str,
    beta_ab: np.ndarray,
    beta_ba: np.ndarray,
    positions_a: np.ndarray,
    positions_b: np.ndarray,
    pair_metrics: dict[str, float],
) -> None:
    predicted_b_from_a = beta_ba @ positions_a
    predicted_a_from_b = beta_ab @ positions_b
    vmax = max(float(beta_ab.max()), float(beta_ba.max()), 1e-6)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    image_ab = _plot_beta(
        axes[0, 0],
        beta_ab,
        positions_a,
        positions_b,
        predicted_a_from_b,
        "β A→B",
        vmax,
    )
    image_ba = _plot_beta(
        axes[0, 1],
        beta_ba,
        positions_b,
        positions_a,
        predicted_b_from_a,
        "β B→A (query B from reference A)",
        vmax,
    )
    fig.colorbar(image_ab, ax=axes[0, 0], label="correspondence probability")
    fig.colorbar(image_ba, ax=axes[0, 1], label="correspondence probability")

    for ax, true_progress, predicted_progress, direction, pearson_key in (
        (axes[1, 0], positions_a, predicted_a_from_b, "A from B", "alignment_progress_pearson_ab"),
        (axes[1, 1], positions_b, predicted_b_from_a, "B from A", "alignment_progress_pearson_ba"),
    ):
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="ideal")
        ax.plot(true_progress, predicted_progress, "o-", color="tab:blue", label="β expectation")
        ax.set(
            title=f"Progress: {direction} | r={pair_metrics[pearson_key]:.3f}",
            xlabel="true source-frame progress",
            ylabel="predicted progress",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    wrapped_task = "\n".join(textwrap.wrap(task, width=95))
    fig.suptitle(
        f"{wrapped_task}\nA={trajectory_a_id} | B={trajectory_b_id} | "
        f"DTW={pair_metrics['alignment_dtw']:.3f} | TCC={pair_metrics['alignment_tcc']:.3f}",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_overview(
    output_path: Path,
    split_name: str,
    beta_ba: np.ndarray,
    positions_a: np.ndarray,
    positions_b: np.ndarray,
    pearson_ba: np.ndarray,
) -> None:
    columns = 10 if len(beta_ba) >= 50 else 5
    rows = int(np.ceil(len(beta_ba) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.1 * rows), squeeze=False, constrained_layout=True)
    vmax = max(max(float(matrix.max()) for matrix in beta_ba), 1e-6)
    for index, ax in enumerate(axes.flat):
        if index >= len(beta_ba):
            ax.axis("off")
            continue
        predicted = beta_ba[index] @ positions_a[index]
        ax.imshow(
            beta_ba[index],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0, 1, 0, 1),
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
        )
        ax.plot([0, 1], [0, 1], "--", color="cyan", linewidth=0.9)
        ax.plot(predicted, positions_b[index], color="lime", linewidth=1.5)
        ax.set_title(f"pair {index:02d} | r={pearson_ba[index]:.3f}", fontsize=9)
        ax.set(xlabel="reference A", ylabel="query B", xlim=(0, 1), ylim=(0, 1))
    fig.suptitle(f"{split_name}: β B→A query correspondences", fontsize=14)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_similarity_overview(
    output_path: Path,
    split_name: str,
    cosine_similarity_ba: np.ndarray,
    pearson_ba: np.ndarray,
    representation_name: str = "projected alignment embedding",
) -> None:
    """Plot pre-DTW query-B/reference-A cosine similarities with one shared scale."""
    columns = 10 if len(cosine_similarity_ba) >= 50 else 5
    rows = int(np.ceil(len(cosine_similarity_ba) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.4 * columns, 3.1 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    vmin = min(float(matrix.min()) for matrix in cosine_similarity_ba)
    vmax = max(float(matrix.max()) for matrix in cosine_similarity_ba)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    image = None
    for index, ax in enumerate(axes.flat):
        if index >= len(cosine_similarity_ba):
            ax.axis("off")
            continue
        image = ax.imshow(
            cosine_similarity_ba[index],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0, 1, 0, 1),
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.plot([0, 1], [0, 1], "--", color="cyan", linewidth=0.9)
        ax.set_title(f"pair {index:02d} | r={pearson_ba[index]:.3f}", fontsize=9)
        ax.set(xlabel="reference A", ylabel="query B", xlim=(0, 1), ylim=(0, 1))
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="cosine similarity", shrink=0.65)
    fig.suptitle(
        f"{split_name}: cosine similarity B↔A ({representation_name}, before DTW)",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--processed-datasets", type=Path, default=Path("libero_processed_datasets"))
    parser.add_argument("--batch-size", type=int, default=8, help="Pairs encoded per model batch")
    parser.add_argument("--overview-only", action="store_true", help="Skip separate per-pair figures")
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    metrics_path = args.metrics.resolve()
    saved_evaluation = json.loads(metrics_path.read_text())
    checkpoint = Path(saved_evaluation["checkpoint"]).resolve()
    output = (args.output or metrics_path.parent / "visualizations").resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())

    cfg = load_experiment_config(checkpoint)
    cfg.data.train_datasets = resolve_dataset_keys(cfg.data.train_datasets, split="train")
    cfg.data.eval_datasets = resolve_dataset_keys(cfg.data.eval_datasets, split="eval")
    datasets = _build_datasets(cfg)

    tokenizer, processor, model = setup_model_and_processor(
        cfg.model,
        hf_model_id=str(checkpoint),
        peft_config=cfg.peft,
    )
    if cfg.model.use_peft and not model_has_peft(model):
        model = setup_peft_model(model, cfg.peft)
    if not torch.cuda.is_available():
        raise RuntimeError("Alignment visualization requires a CUDA device")
    device = torch.device("cuda")
    model.to(device)
    model.eval()
    if model.alignment_projection is None:
        raise RuntimeError("Checkpoint does not have an alignment projection to inspect")
    projection_inputs: list[torch.Tensor] = []

    def capture_projection_input(_module, args):
        hidden_states = args[0]
        if isinstance(hidden_states, list):
            projection_inputs.extend(hidden.detach() for hidden in hidden_states)
        else:
            projection_inputs.append(hidden_states.detach())

    projection_hook = model.alignment_projection.register_forward_pre_hook(capture_projection_input)
    collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    loss_config = _loss_config(cfg)
    amp_enabled = bool(cfg.training.bf16 or cfg.training.fp16)
    amp_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16
    manifest = {"checkpoint": str(checkpoint), "metrics": str(metrics_path), "splits": {}}

    for split_name, split_metrics in saved_evaluation["metrics"].items():
        dataset = datasets[split_name]
        sample_indices = split_metrics["sample_indices"]
        beta_ab_matrices = []
        beta_ba_matrices = []
        cosine_ab_matrices = []
        cosine_ba_matrices = []
        qwen_cosine_ab_matrices = []
        qwen_cosine_ba_matrices = []
        host_similarity_ab_matrices = []
        host_similarity_ba_matrices = []
        positions_a_vectors = []
        positions_b_vectors = []
        per_sample_values: dict[str, list[float]] = {}
        ids_a: list[str] = []
        ids_b: list[str] = []
        tasks: list[str] = []
        for start in range(0, len(sample_indices), args.batch_size):
            batch_indices = sample_indices[start : start + args.batch_size]
            samples = [dataset[index] for index in batch_indices]
            batch = collator(samples)
            model_inputs = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch["model_inputs"].items()
            }
            # Match Trainer/Accelerate evaluation precision so exported matrices and
            # per-pair losses reproduce the aggregate evaluation metrics.
            projection_inputs.clear()
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                model_output, _ = model(**model_inputs, sample_type="alignment")
            lengths = [int(length) for length in batch["trajectory_lengths"].tolist()]
            sequences = _split_embeddings(model_output.alignment_embeddings, lengths)
            if not projection_inputs:
                raise RuntimeError("Failed to capture Qwen hidden states before the alignment projection")
            qwen_embeddings = torch.cat(projection_inputs, dim=0)
            qwen_sequences = _split_embeddings(qwen_embeddings, lengths)
            batch_num_pairs = int(batch["num_pairs"])
            position_sequences = _split_embeddings(batch["trajectory_positions"].unsqueeze(-1), lengths)
            for pair_index in range(batch_num_pairs):
                trajectory_a = sequences[pair_index]
                trajectory_b = sequences[batch_num_pairs + pair_index]
                qwen_trajectory_a = qwen_sequences[pair_index]
                qwen_trajectory_b = qwen_sequences[batch_num_pairs + pair_index]
                positions_a = position_sequences[pair_index].squeeze(-1).to(device)
                positions_b = position_sequences[batch_num_pairs + pair_index].squeeze(-1).to(device)

                with torch.inference_mode():
                    trajectory_a_normalized = F.normalize(trajectory_a.float(), p=2, dim=-1)
                    trajectory_b_normalized = F.normalize(trajectory_b.float(), p=2, dim=-1)
                    cosine_ab = trajectory_a_normalized @ trajectory_b_normalized.transpose(0, 1)
                    cosine_ba = cosine_ab.transpose(0, 1)
                    qwen_trajectory_a_normalized = F.normalize(qwen_trajectory_a.float(), p=2, dim=-1)
                    qwen_trajectory_b_normalized = F.normalize(qwen_trajectory_b.float(), p=2, dim=-1)
                    qwen_cosine_ab = qwen_trajectory_a_normalized @ qwen_trajectory_b_normalized.transpose(0, 1)
                    qwen_cosine_ba = qwen_cosine_ab.transpose(0, 1)
                    host_similarity_ab = (
                        -torch.cdist(trajectory_a_normalized, trajectory_b_normalized, p=2).square()
                        / loss_config.softmax_temperature
                    )
                    host_similarity_ba = host_similarity_ab.transpose(0, 1)
                    beta_ab, _ = smooth_dtw_probabilities(
                        trajectory_a,
                        trajectory_b,
                        softmax_temperature=loss_config.softmax_temperature,
                        sdtw_temperature=loss_config.sdtw_temperature,
                        column_temperature=loss_config.column_temperature,
                    )
                    beta_ba, _ = smooth_dtw_probabilities(
                        trajectory_b,
                        trajectory_a,
                        softmax_temperature=loss_config.softmax_temperature,
                        sdtw_temperature=loss_config.sdtw_temperature,
                        column_temperature=loss_config.column_temperature,
                    )
                    _, _, per_sample = host_alignment_loss(
                        trajectory_a,
                        trajectory_b,
                        loss_config,
                        return_per_sample_metrics=True,
                        trajectory_a_positions=positions_a,
                        trajectory_b_positions=positions_b,
                    )

                beta_ab_matrices.append(beta_ab.float().cpu().numpy())
                beta_ba_matrices.append(beta_ba.float().cpu().numpy())
                cosine_ab_matrices.append(cosine_ab.cpu().numpy())
                cosine_ba_matrices.append(cosine_ba.cpu().numpy())
                qwen_cosine_ab_matrices.append(qwen_cosine_ab.cpu().numpy())
                qwen_cosine_ba_matrices.append(qwen_cosine_ba.cpu().numpy())
                host_similarity_ab_matrices.append(host_similarity_ab.cpu().numpy())
                host_similarity_ba_matrices.append(host_similarity_ba.cpu().numpy())
                positions_a_vectors.append(positions_a.float().cpu().numpy())
                positions_b_vectors.append(positions_b.float().cpu().numpy())
                for key, value in per_sample.items():
                    per_sample_values.setdefault(key, []).append(float(value.reshape(-1)[0].cpu()))
            ids_a.extend(batch["trajectory_ids"][:batch_num_pairs])
            ids_b.extend(batch["trajectory_ids"][batch_num_pairs:])
            tasks.extend(batch["trajectory_tasks"][:batch_num_pairs])

        num_pairs = len(sample_indices)
        lengths_a_np = np.asarray([len(positions) for positions in positions_a_vectors], dtype=np.int64)
        lengths_b_np = np.asarray([len(positions) for positions in positions_b_vectors], dtype=np.int64)
        beta_ab_np = _pad_matrices(beta_ab_matrices)
        beta_ba_np = _pad_matrices(beta_ba_matrices)
        cosine_ab_np = _pad_matrices(cosine_ab_matrices)
        cosine_ba_np = _pad_matrices(cosine_ba_matrices)
        qwen_cosine_ab_np = _pad_matrices(qwen_cosine_ab_matrices)
        qwen_cosine_ba_np = _pad_matrices(qwen_cosine_ba_matrices)
        host_similarity_ab_np = _pad_matrices(host_similarity_ab_matrices)
        host_similarity_ba_np = _pad_matrices(host_similarity_ba_matrices)
        positions_a_np = _pad_vectors(positions_a_vectors)
        positions_b_np = _pad_vectors(positions_b_vectors)
        per_sample_np = {key: np.asarray(values, dtype=np.float32) for key, values in per_sample_values.items()}
        split_output = output / split_name
        split_output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            split_output / "beta_matrices.npz",
            beta_ab=beta_ab_np,
            beta_ba=beta_ba_np,
            positions_a=positions_a_np,
            positions_b=positions_b_np,
            lengths_a=lengths_a_np,
            lengths_b=lengths_b_np,
            **per_sample_np,
        )
        np.savez_compressed(
            split_output / "similarity_matrices.npz",
            cosine_similarity_ab=cosine_ab_np,
            cosine_similarity_ba=cosine_ba_np,
            qwen_preprojection_cosine_similarity_ab=qwen_cosine_ab_np,
            qwen_preprojection_cosine_similarity_ba=qwen_cosine_ba_np,
            host_similarity_ab=host_similarity_ab_np,
            host_similarity_ba=host_similarity_ba_np,
            positions_a=positions_a_np,
            positions_b=positions_b_np,
            lengths_a=lengths_a_np,
            lengths_b=lengths_b_np,
        )

        pair_records = []
        for pair_index in range(num_pairs):
            pair_metrics = {key: float(value[pair_index]) for key, value in per_sample_np.items()}
            image_name = f"pair_{pair_index:02d}.png"
            if not args.overview_only:
                _plot_pair(
                    split_output / image_name,
                    tasks[pair_index],
                    ids_a[pair_index],
                    ids_b[pair_index],
                    beta_ab_matrices[pair_index],
                    beta_ba_matrices[pair_index],
                    positions_a_vectors[pair_index],
                    positions_b_vectors[pair_index],
                    pair_metrics,
                )
            pair_record = {
                "sample_index": sample_indices[pair_index],
                "task": tasks[pair_index],
                "trajectory_a_id": ids_a[pair_index],
                "trajectory_b_id": ids_b[pair_index],
                **pair_metrics,
            }
            if not args.overview_only:
                pair_record["image"] = str((split_output / image_name).relative_to(output))
            pair_records.append(pair_record)
        _plot_overview(
            split_output / "overview_query_beta.png",
            split_name,
            beta_ba_matrices,
            positions_a_vectors,
            positions_b_vectors,
            per_sample_np["alignment_progress_pearson_ba"],
        )
        _plot_similarity_overview(
            split_output / "overview_raw_similarity.png",
            split_name,
            cosine_ba_matrices,
            per_sample_np["alignment_progress_pearson_ba"],
        )
        _plot_similarity_overview(
            split_output / "overview_qwen_preprojection_similarity.png",
            split_name,
            qwen_cosine_ba_matrices,
            per_sample_np["alignment_progress_pearson_ba"],
            representation_name="Qwen hidden state before projection/norm",
        )
        manifest["splits"][split_name] = {
            "overview": str((split_output / "overview_query_beta.png").relative_to(output)),
            "similarity_overview": str((split_output / "overview_raw_similarity.png").relative_to(output)),
            "qwen_preprojection_similarity_overview": str(
                (split_output / "overview_qwen_preprojection_similarity.png").relative_to(output)
            ),
            "raw_matrices": str((split_output / "beta_matrices.npz").relative_to(output)),
            "similarity_matrices": str((split_output / "similarity_matrices.npz").relative_to(output)),
            "pairs": pair_records,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        print(f"Rendered {num_pairs} {split_name} pairs to {split_output}")

    projection_hook.remove()
    print(f"Saved visualization manifest to {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
