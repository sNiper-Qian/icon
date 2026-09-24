"""HOST-style Smooth-DTW and temporal cycle-consistency losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AlignmentLossConfig:
    softmax_temperature: float = 0.1
    sdtw_temperature: float = 1.0
    column_temperature: float = 0.1
    variance_weight: float = 0.001
    label_smoothing: float = 0.1
    dtw_weight: float = 0.3
    variance_epsilon: float = 1e-4


def _as_batched(sequence: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if sequence.ndim == 2:
        return sequence.unsqueeze(0), True
    if sequence.ndim != 3:
        raise ValueError(f"Expected [T,D] or [B,T,D] embeddings, got {tuple(sequence.shape)}")
    return sequence, False


def _smooth_min(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, temperature: float) -> torch.Tensor:
    neighbors = torch.stack((a, b, c), dim=-1)
    weights = torch.softmax(-neighbors / temperature, dim=-1)
    return (weights * neighbors).sum(dim=-1)


def smooth_dtw_probabilities(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    softmax_temperature: float = 0.1,
    sdtw_temperature: float = 1.0,
    column_temperature: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return monotonic source-to-target probabilities and terminal path cost.

    Dynamic programming is deliberately performed in float32 for stable bf16 training.
    The forward/backward combination subtracts the local cost once because both tables
    include it, matching the released HOST implementation's global-path probability.
    """
    if min(softmax_temperature, sdtw_temperature, column_temperature) <= 0:
        raise ValueError("All Smooth-DTW temperatures must be positive")
    source, squeeze = _as_batched(source)
    target, target_squeeze = _as_batched(target)
    if squeeze != target_squeeze and source.shape[0] != target.shape[0]:
        raise ValueError("Source and target batch dimensions must match")
    if source.shape[0] != target.shape[0]:
        raise ValueError("Source and target batch dimensions must match")

    source_f = F.normalize(source.float(), p=2, dim=-1)
    target_f = F.normalize(target.float(), p=2, dim=-1)
    similarity = -torch.cdist(source_f, target_f, p=2).square() / softmax_temperature
    # For every target timestep, normalize over possible source timesteps (HOST Eq. 2).
    cost = -F.log_softmax(similarity / column_temperature, dim=-2)

    batch_size, source_length, target_length = cost.shape
    infinity = torch.full((batch_size,), 1e9, device=cost.device, dtype=torch.float32)
    zero = torch.zeros(batch_size, device=cost.device, dtype=torch.float32)

    forward_rows: list[list[torch.Tensor]] = [[zero] + [infinity] * target_length]
    for source_idx in range(1, source_length + 1):
        previous = forward_rows[source_idx - 1]
        current = [infinity]
        for target_idx in range(1, target_length + 1):
            local_cost = cost[:, source_idx - 1, target_idx - 1]
            current.append(
                local_cost
                + _smooth_min(
                    current[target_idx - 1],
                    previous[target_idx - 1],
                    previous[target_idx],
                    sdtw_temperature,
                )
            )
        forward_rows.append(current)
    forward = torch.stack(
        [torch.stack(row[1:], dim=1) for row in forward_rows[1:]],
        dim=1,
    )

    backward_cells: dict[tuple[int, int], torch.Tensor] = {}
    for source_idx in range(source_length - 1, -1, -1):
        for target_idx in range(target_length - 1, -1, -1):
            local_cost = cost[:, source_idx, target_idx]
            if source_idx == source_length - 1 and target_idx == target_length - 1:
                value = local_cost
            else:
                value = local_cost + _smooth_min(
                    backward_cells.get((source_idx + 1, target_idx), infinity),
                    backward_cells.get((source_idx + 1, target_idx + 1), infinity),
                    backward_cells.get((source_idx, target_idx + 1), infinity),
                    sdtw_temperature,
                )
            backward_cells[(source_idx, target_idx)] = value
    backward = torch.stack(
        [
            torch.stack([backward_cells[(source_idx, target_idx)] for target_idx in range(target_length)], dim=1)
            for source_idx in range(source_length)
        ],
        dim=1,
    )

    global_cell_cost = forward + backward - cost
    probabilities = torch.softmax(-global_cell_cost / sdtw_temperature, dim=-1)
    path_cost = forward[:, -1, -1]
    if squeeze:
        return probabilities.squeeze(0), path_cost.squeeze(0)
    return probabilities, path_cost


def temporal_cycle_consistency_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    softmax_temperature: float,
    variance_weight: float,
    label_smoothing: float,
    variance_epsilon: float,
    reduction: str = "mean",
) -> torch.Tensor:
    """Variance-aware source -> target -> source temporal cycle loss."""
    source, squeeze = _as_batched(source)
    target, _ = _as_batched(target)
    if probabilities.ndim == 2:
        probabilities = probabilities.unsqueeze(0)

    source_f = F.normalize(source.float(), p=2, dim=-1)
    target_f = F.normalize(target.float(), p=2, dim=-1)
    soft_neighbors = torch.bmm(probabilities.float(), target_f)
    cycle_logits = torch.bmm(soft_neighbors, source_f.transpose(1, 2)) / softmax_temperature
    cycle_distribution = torch.softmax(cycle_logits, dim=-1)
    if label_smoothing:
        cycle_distribution = (1.0 - label_smoothing) * cycle_distribution + label_smoothing / source.shape[1]

    # Sampled trajectories retain both endpoints, so represent them as exact progress 0 and 1.
    positions = torch.linspace(
        0.0,
        1.0,
        source.shape[1],
        device=source.device,
        dtype=torch.float32,
    )
    predicted_position = (cycle_distribution * positions).sum(dim=-1)
    variance = (cycle_distribution * (positions.view(1, 1, -1) - predicted_position.unsqueeze(-1)).square()).sum(dim=-1)
    variance = variance.clamp_min(variance_epsilon)
    true_position = positions.view(1, -1)
    # Eq. 9 uses log standard deviation, hence 0.5 * log(variance).
    per_frame = (true_position - predicted_position).square() / variance + 0.5 * variance_weight * torch.log(variance)
    per_sample = per_frame.mean(dim=-1)
    if reduction == "none":
        return per_sample.squeeze(0) if squeeze else per_sample
    if reduction != "mean":
        raise ValueError(f"Unsupported TCC reduction: {reduction}")
    return per_sample.mean()


def _progress_pearson(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one Pearson coefficient per trajectory, using zero for a constant prediction."""
    predicted = predicted.float() - predicted.float().mean(dim=-1, keepdim=True)
    target = target.float() - target.float().mean(dim=-1, keepdim=True)
    numerator = (predicted * target).sum(dim=-1)
    denominator = predicted.square().sum(dim=-1).sqrt() * target.square().sum(dim=-1).sqrt()
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12), torch.zeros_like(numerator))


def _as_batched_positions(positions: torch.Tensor, expected_shape: tuple[int, int]) -> torch.Tensor:
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    if tuple(positions.shape) != expected_shape:
        raise ValueError(f"Expected trajectory positions with shape {expected_shape}, got {tuple(positions.shape)}")
    return positions.float()


def host_alignment_loss(
    trajectory_a: torch.Tensor,
    trajectory_b: torch.Tensor,
    config: AlignmentLossConfig,
    *,
    return_per_sample_metrics: bool = False,
    trajectory_a_positions: torch.Tensor | None = None,
    trajectory_b_positions: torch.Tensor | None = None,
) -> (
    tuple[torch.Tensor, dict[str, torch.Tensor]]
    | tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]
):
    """Symmetric HOST TCC + normalized Smooth-DTW path loss."""
    probabilities_ab, path_cost_ab = smooth_dtw_probabilities(
        trajectory_a,
        trajectory_b,
        softmax_temperature=config.softmax_temperature,
        sdtw_temperature=config.sdtw_temperature,
        column_temperature=config.column_temperature,
    )
    probabilities_ba, path_cost_ba = smooth_dtw_probabilities(
        trajectory_b,
        trajectory_a,
        softmax_temperature=config.softmax_temperature,
        sdtw_temperature=config.sdtw_temperature,
        column_temperature=config.column_temperature,
    )
    tcc_ab = temporal_cycle_consistency_loss(
        trajectory_a,
        trajectory_b,
        probabilities_ab,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    )
    tcc_ba = temporal_cycle_consistency_loss(
        trajectory_b,
        trajectory_a,
        probabilities_ba,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    )

    trajectory_a_batched, _ = _as_batched(trajectory_a)
    trajectory_b_batched, _ = _as_batched(trajectory_b)
    length_sum = float(trajectory_a_batched.shape[1] + trajectory_b_batched.shape[1])
    tcc_ab = tcc_ab.reshape(-1)
    tcc_ba = tcc_ba.reshape(-1)
    dtw_ab = path_cost_ab.float().reshape(-1) / length_sum
    dtw_ba = path_cost_ba.float().reshape(-1) / length_sum
    tcc = 0.5 * (tcc_ab + tcc_ba)
    dtw = 0.5 * (dtw_ab + dtw_ba)
    total_per_sample = tcc + config.dtw_weight * dtw
    total = total_per_sample.mean()
    per_sample_metrics = {
        "alignment_tcc": tcc.detach(),
        "alignment_tcc_ab": tcc_ab.detach(),
        "alignment_tcc_ba": tcc_ba.detach(),
        "alignment_dtw": dtw.detach(),
        "alignment_dtw_ab": dtw_ab.detach(),
        "alignment_dtw_ba": dtw_ba.detach(),
    }
    if (trajectory_a_positions is None) != (trajectory_b_positions is None):
        raise ValueError("Both trajectory position tensors must be provided together")
    if trajectory_a_positions is not None and trajectory_b_positions is not None:
        positions_a = _as_batched_positions(
            trajectory_a_positions,
            (trajectory_a_batched.shape[0], trajectory_a_batched.shape[1]),
        ).to(probabilities_ab.device)
        positions_b = _as_batched_positions(
            trajectory_b_positions,
            (trajectory_b_batched.shape[0], trajectory_b_batched.shape[1]),
        ).to(probabilities_ba.device)
        probabilities_ab_batched = probabilities_ab.unsqueeze(0) if probabilities_ab.ndim == 2 else probabilities_ab
        probabilities_ba_batched = probabilities_ba.unsqueeze(0) if probabilities_ba.ndim == 2 else probabilities_ba
        # AB predicts A's progress from reference B; BA predicts query B's progress from reference A.
        predicted_a = torch.bmm(probabilities_ab_batched, positions_b.unsqueeze(-1)).squeeze(-1)
        predicted_b = torch.bmm(probabilities_ba_batched, positions_a.unsqueeze(-1)).squeeze(-1)
        pearson_ab = _progress_pearson(predicted_a, positions_a)
        pearson_ba = _progress_pearson(predicted_b, positions_b)
        per_sample_metrics.update({
            "alignment_progress_pearson": (0.5 * (pearson_ab + pearson_ba)).detach(),
            "alignment_progress_pearson_ab": pearson_ab.detach(),
            "alignment_progress_pearson_ba": pearson_ba.detach(),
        })
    metrics = {
        key: value.mean() for key, value in per_sample_metrics.items()
    }
    if return_per_sample_metrics:
        return total, metrics, per_sample_metrics
    return total, metrics
