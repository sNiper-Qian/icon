"""Standalone trainer for HOST-style trajectory alignment."""

from __future__ import annotations

import numpy as np
import torch
from transformers import Trainer

from robometer.trainers.alignment_losses import AlignmentLossConfig, host_alignment_loss


class AlignmentTrainer(Trainer):
    """Train only from independently encoded same-task trajectory pairs."""

    def __init__(self, *args, config, logger=None, **kwargs):
        self.config = config
        self.experiment_logger = logger
        self._last_alignment_metrics: dict[str, float] = {}
        self._eval_per_sample_metrics: dict[str, torch.Tensor] | None = None
        loss = config.loss
        self.alignment_loss_config = AlignmentLossConfig(
            softmax_temperature=loss.alignment_softmax_temperature,
            sdtw_temperature=loss.alignment_sdtw_temperature,
            column_temperature=loss.alignment_column_temperature,
            variance_weight=loss.alignment_variance_weight,
            label_smoothing=loss.alignment_label_smoothing,
            dtw_weight=loss.alignment_dtw_weight,
            variance_epsilon=loss.alignment_variance_epsilon,
        )
        super().__init__(*args, **kwargs)

    @staticmethod
    def _split_sequences(embeddings: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
        if sum(lengths) != embeddings.shape[0]:
            raise ValueError(
                f"Alignment length metadata sums to {sum(lengths)}, but model returned "
                f"{embeddings.shape[0]} frame embeddings"
            )
        return list(torch.split(embeddings, lengths, dim=0))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        model_inputs = dict(inputs["model_inputs"])
        model_output, _ = model(**model_inputs, sample_type="alignment")
        embeddings = model_output.alignment_embeddings
        if isinstance(embeddings, list):
            if any(sequence.shape[0] != 1 for sequence in embeddings):
                raise ValueError("Independent-frame alignment inputs must yield one embedding per sequence")
            embeddings = torch.cat(embeddings, dim=0)
        if embeddings is None or embeddings.ndim != 2:
            raise ValueError("Alignment model output must be a [num_frames, alignment_dim] tensor")

        lengths = [int(length) for length in inputs["trajectory_lengths"].detach().cpu().tolist()]
        num_pairs = int(inputs["num_pairs"])
        if len(lengths) != 2 * num_pairs:
            raise ValueError(f"Expected {2 * num_pairs} trajectory lengths, got {len(lengths)}")
        sequences = self._split_sequences(embeddings, lengths)
        sequences_a = sequences[:num_pairs]
        sequences_b = sequences[num_pairs:]

        # Fixed-count training takes the vectorized path; variable lengths remain supported.
        if len(set(lengths[:num_pairs])) == 1 and len(set(lengths[num_pairs:])) == 1:
            trajectory_a = torch.stack(sequences_a, dim=0)
            trajectory_b = torch.stack(sequences_b, dim=0)
            result = host_alignment_loss(
                trajectory_a,
                trajectory_b,
                self.alignment_loss_config,
                return_per_sample_metrics=not model.training,
            )
            if model.training:
                loss, metrics = result
            else:
                loss, metrics, self._eval_per_sample_metrics = result
        else:
            pair_results = [
                host_alignment_loss(sequence_a, sequence_b, self.alignment_loss_config)
                for sequence_a, sequence_b in zip(sequences_a, sequences_b, strict=True)
            ]
            loss = torch.stack([result[0] for result in pair_results]).mean()
            metrics = {
                key: torch.stack([result[1][key] for result in pair_results]).mean() for key in pair_results[0][1]
            }
            if not model.training:
                self._eval_per_sample_metrics = {
                    key: torch.stack([result[1][key] for result in pair_results]) for key in pair_results[0][1]
                }

        self._last_alignment_metrics = {key: float(value.cpu()) for key, value in metrics.items()}
        if return_outputs:
            return loss, {"alignment_embeddings": embeddings.detach(), **metrics}
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Evaluate label-free alignment batches through the alignment loss path."""
        del prediction_loss_only, ignore_keys
        inputs = self._prepare_inputs(inputs)
        self._eval_per_sample_metrics = None
        with torch.no_grad(), self.compute_loss_context_manager():
            loss, _ = self.compute_loss(model, inputs, return_outputs=True)
        if not self._eval_per_sample_metrics:
            raise RuntimeError("Alignment evaluation did not produce per-sample metrics")
        metric_names = tuple(self._eval_per_sample_metrics)
        metric_values = torch.stack([self._eval_per_sample_metrics[name] for name in metric_names], dim=-1)
        return loss.detach().mean(), metric_values, None

    def evaluation_loop(
        self,
        dataloader,
        description,
        prediction_loss_only=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        """Add distributed, sample-weighted DTW/TCC means to standard evaluation metrics."""
        output = super().evaluation_loop(
            dataloader,
            description,
            prediction_loss_only=False,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        if output.predictions is None:
            raise RuntimeError("Alignment evaluation produced no component metrics")
        metric_names = (
            "alignment_tcc",
            "alignment_tcc_ab",
            "alignment_tcc_ba",
            "alignment_dtw",
            "alignment_dtw_ab",
            "alignment_dtw_ba",
        )
        predictions = np.asarray(output.predictions)
        if predictions.ndim != 2 or predictions.shape[1] != len(metric_names):
            raise RuntimeError(f"Unexpected alignment evaluation metric shape: {predictions.shape}")
        output.metrics.update({
            f"{metric_key_prefix}_{name}": float(predictions[:, index].mean())
            for index, name in enumerate(metric_names)
        })
        return output

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if "loss" in logs and self._last_alignment_metrics:
            logs = {**logs, **self._last_alignment_metrics}
        if self.experiment_logger is not None:
            self.experiment_logger.log_scalars(logs, step=self.state.global_step)
        super().log(logs, start_time=start_time)
