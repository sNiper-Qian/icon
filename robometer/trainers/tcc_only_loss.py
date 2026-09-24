"""Temporal cycle-consistency loss with direct, non-DTW correspondence."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from robometer.trainers.alignment_losses import (
    AlignmentLossConfig,
    _as_batched,
    _as_batched_positions,
    _progress_pearson,
    temporal_cycle_consistency_loss,
)


def direct_correspondence_probabilities(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    softmax_temperature: float,
) -> torch.Tensor:
    """Return row-normalized direct source-to-target correspondence probabilities.

    This deliberately matches the normalized squared-distance similarity used by
    the HOST loss.  Only the correspondence generator changes: instead of running
    Smooth-DTW over the similarity-derived costs, beta is the row-wise softmax of
    the similarity matrix itself.
    """
    if softmax_temperature <= 0:
        raise ValueError("Direct-correspondence temperature must be positive")

    source, squeeze = _as_batched(source)
    target, _ = _as_batched(target)
    if source.shape[0] != target.shape[0]:
        raise ValueError("Source and target batch dimensions must match")

    source_f = F.normalize(source.float(), p=2, dim=-1)
    target_f = F.normalize(target.float(), p=2, dim=-1)
    similarity = -torch.cdist(source_f, target_f, p=2).square()
    probabilities = torch.softmax(similarity / softmax_temperature, dim=-1)
    return probabilities.squeeze(0) if squeeze else probabilities


def tcc_only_alignment_loss(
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
    """Symmetric HOST TCC using direct correspondence instead of Smooth-DTW beta."""
    probabilities_ab = direct_correspondence_probabilities(
        trajectory_a,
        trajectory_b,
        softmax_temperature=config.softmax_temperature,
    )
    probabilities_ba = direct_correspondence_probabilities(
        trajectory_b,
        trajectory_a,
        softmax_temperature=config.softmax_temperature,
    )

    # Keep the TCC implementation and every one of its hyperparameters identical
    # to the existing HOST path.  Only probabilities_ab/probabilities_ba differ.
    tcc_ab = temporal_cycle_consistency_loss(
        trajectory_a,
        trajectory_b,
        probabilities_ab,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    ).reshape(-1)
    tcc_ba = temporal_cycle_consistency_loss(
        trajectory_b,
        trajectory_a,
        probabilities_ba,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    ).reshape(-1)

    tcc = 0.5 * (tcc_ab + tcc_ba)
    total = tcc.mean()
    per_sample_metrics = {
        "alignment_tcc": tcc.detach(),
        "alignment_tcc_ab": tcc_ab.detach(),
        "alignment_tcc_ba": tcc_ba.detach(),
    }

    trajectory_a_batched, _ = _as_batched(trajectory_a)
    trajectory_b_batched, _ = _as_batched(trajectory_b)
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
        predicted_a = torch.bmm(probabilities_ab_batched, positions_b.unsqueeze(-1)).squeeze(-1)
        predicted_b = torch.bmm(probabilities_ba_batched, positions_a.unsqueeze(-1)).squeeze(-1)
        pearson_ab = _progress_pearson(predicted_a, positions_a)
        pearson_ba = _progress_pearson(predicted_b, positions_b)
        per_sample_metrics.update({
            "alignment_progress_pearson": (0.5 * (pearson_ab + pearson_ba)).detach(),
            "alignment_progress_pearson_ab": pearson_ab.detach(),
            "alignment_progress_pearson_ba": pearson_ba.detach(),
        })

    metrics = {key: value.mean() for key, value in per_sample_metrics.items()}
    if return_per_sample_metrics:
        return total, metrics, per_sample_metrics
    return total, metrics


class TCCOnlyLoss(nn.Module):
    """Module wrapper for direct-correspondence temporal cycle consistency."""

    def __init__(self, config: AlignmentLossConfig):
        super().__init__()
        self.config = config

    def forward(
        self,
        trajectory_a: torch.Tensor,
        trajectory_b: torch.Tensor,
        *,
        return_per_sample_metrics: bool = False,
        trajectory_a_positions: torch.Tensor | None = None,
        trajectory_b_positions: torch.Tensor | None = None,
    ):
        return tcc_only_alignment_loss(
            trajectory_a,
            trajectory_b,
            self.config,
            return_per_sample_metrics=return_per_sample_metrics,
            trajectory_a_positions=trajectory_a_positions,
            trajectory_b_positions=trajectory_b_positions,
        )
