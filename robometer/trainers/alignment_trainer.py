"""Standalone trainer for HOST-style trajectory alignment."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Sampler, SequentialSampler
from transformers import Trainer

from robometer.data.datasets.alignment import alignment_frame_count_range
from robometer.trainers.alignment_augmentation import BatchedAlignmentPatchAugmenter
from robometer.trainers.alignment_losses import AlignmentLossConfig, host_alignment_loss
from robometer.trainers.resume_scheduler import ResumeSchedulerRecoveryMixin
from robometer.trainers.tcc_only_loss import TCCOnlyLoss


class AlignmentBatchFrameCountSampler(Sampler):
    """Attach one deterministic frame-count pair to every distributed batch.

    Accelerate normally assigns consecutive pre-sharding batches to consecutive
    ranks. Reusing each count pair for ``num_processes`` batches therefore gives
    every rank the same A/B lengths for one distributed training step.
    """

    def __init__(
        self,
        sampler: Sampler,
        *,
        batch_size: int,
        num_processes: int,
        frame_counts: tuple[int, ...],
        seed: int,
    ):
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.num_processes = max(int(num_processes), 1)
        self.frame_counts = tuple(int(count) for count in frame_counts)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size < 1:
            raise ValueError("Alignment batch size must be positive")
        if not self.frame_counts:
            raise ValueError("Alignment frame-count schedule cannot be empty")

    def __len__(self) -> int:
        return len(self.sampler)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def _frame_counts_for_distributed_batch(self, batch_index: int) -> tuple[int, int]:
        if len(self.frame_counts) == 1:
            return self.frame_counts[0], self.frame_counts[0]
        rng = random.Random(self.seed + self.epoch * 1_000_003 + batch_index * 97_409)
        return tuple(rng.sample(self.frame_counts, 2))

    def __iter__(self):
        for position, dataset_index in enumerate(self.sampler):
            pre_sharding_batch = position // self.batch_size
            distributed_batch = pre_sharding_batch // self.num_processes
            sample_count_a, sample_count_b = self._frame_counts_for_distributed_batch(distributed_batch)
            yield int(dataset_index), sample_count_a, sample_count_b


class AlignmentTrainer(ResumeSchedulerRecoveryMixin, Trainer):
    """Train only from independently encoded same-task trajectory pairs."""

    def __init__(self, *args, config, logger=None, **kwargs):
        self.config = config
        self.experiment_logger = logger
        self._last_alignment_metrics: dict[str, float] = {}
        self._eval_per_sample_metrics: dict[str, torch.Tensor] | None = None
        self._eval_metric_names: tuple[str, ...] | None = None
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
        self.alignment_loss_type = str(getattr(loss, "alignment_loss_type", "host")).lower()
        if self.alignment_loss_type == "host":
            self.tcc_only_loss = None
        elif self.alignment_loss_type == "tcc_only":
            self.tcc_only_loss = TCCOnlyLoss(self.alignment_loss_config)
        else:
            raise ValueError(
                f"Unsupported alignment loss type: {self.alignment_loss_type!r}; expected 'host' or 'tcc_only'"
            )
        super().__init__(*args, **kwargs)
        self.alignment_image_augmenter = None
        data_config = getattr(config, "data", None)
        if data_config is not None and getattr(data_config, "alignment_image_augmentation", False):
            image_processor = self.data_collator.processor.image_processor
            self.alignment_image_augmenter = BatchedAlignmentPatchAugmenter(
                patch_size=image_processor.patch_size,
                temporal_patch_size=image_processor.temporal_patch_size,
                merge_size=image_processor.merge_size,
                image_mean=image_processor.image_mean,
                image_std=image_processor.image_std,
                brightness=data_config.alignment_aug_brightness,
                contrast=data_config.alignment_aug_contrast,
                saturation=data_config.alignment_aug_saturation,
                hue=data_config.alignment_aug_hue,
                crop_scale=data_config.alignment_aug_crop_scale,
                crop_ratio=data_config.alignment_aug_crop_ratio,
                gaussian_blur_p=data_config.alignment_aug_gaussian_blur_p,
                blur_sigma=data_config.alignment_aug_blur_sigma,
                grayscale_p=data_config.alignment_aug_grayscale_p,
                noise_p=data_config.alignment_aug_noise_p,
                noise_std=data_config.alignment_aug_noise_std,
            )

    def _alignment_frame_count_sampler(self, sampler: Sampler, batch_size: int, *, evaluation: bool) -> Sampler:
        minimum, maximum = alignment_frame_count_range(self.config.data)
        return AlignmentBatchFrameCountSampler(
            sampler,
            batch_size=batch_size,
            num_processes=self.args.world_size,
            frame_counts=tuple(range(minimum, maximum + 1)),
            seed=int(self.config.data.seed) + (211 if evaluation else 101),
        )

    def _get_train_sampler(self, train_dataset=None):
        sampler = super()._get_train_sampler(train_dataset)
        if sampler is None or not hasattr(self.config, "data"):
            return sampler
        return self._alignment_frame_count_sampler(sampler, self.args.train_batch_size, evaluation=False)

    def _get_eval_sampler(self, eval_dataset):
        # Always provide a sampler so Accelerate can shard the deterministic
        # frame-count schedule the same way it shards training batches.
        sampler = super()._get_eval_sampler(eval_dataset)
        if not hasattr(self.config, "data"):
            return sampler
        if sampler is None:
            sampler = SequentialSampler(eval_dataset)
        return self._alignment_frame_count_sampler(sampler, self.args.eval_batch_size, evaluation=True)

    @staticmethod
    def _split_sequences(embeddings: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
        if sum(lengths) != embeddings.shape[0]:
            raise ValueError(
                f"Alignment length metadata sums to {sum(lengths)}, but model returned "
                f"{embeddings.shape[0]} frame embeddings"
            )
        return list(torch.split(embeddings, lengths, dim=0))

    def _compute_alignment_loss(self, trajectory_a, trajectory_b, **kwargs):
        if self.tcc_only_loss is not None:
            return self.tcc_only_loss(trajectory_a, trajectory_b, **kwargs)
        return host_alignment_loss(trajectory_a, trajectory_b, self.alignment_loss_config, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        model_inputs = dict(inputs["model_inputs"])
        if model.training and self.alignment_image_augmenter is not None:
            model_inputs["pixel_values"] = self.alignment_image_augmenter(
                model_inputs["pixel_values"], model_inputs["image_grid_thw"]
            )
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
        position_sequences = None
        if "trajectory_positions" in inputs:
            position_sequences = self._split_sequences(inputs["trajectory_positions"], lengths)
        positions_a = position_sequences[:num_pairs] if position_sequences is not None else [None] * num_pairs
        positions_b = position_sequences[num_pairs:] if position_sequences is not None else [None] * num_pairs

        # Batch-consistent lengths take the vectorized path; A and B may still differ.
        if len(set(lengths[:num_pairs])) == 1 and len(set(lengths[num_pairs:])) == 1:
            trajectory_a = torch.stack(sequences_a, dim=0)
            trajectory_b = torch.stack(sequences_b, dim=0)
            result = self._compute_alignment_loss(
                trajectory_a,
                trajectory_b,
                return_per_sample_metrics=not model.training,
                trajectory_a_positions=torch.stack(positions_a) if position_sequences is not None else None,
                trajectory_b_positions=torch.stack(positions_b) if position_sequences is not None else None,
            )
            if model.training:
                loss, metrics = result
            else:
                loss, metrics, self._eval_per_sample_metrics = result
        else:
            pair_results = [
                self._compute_alignment_loss(
                    sequence_a,
                    sequence_b,
                    trajectory_a_positions=position_a,
                    trajectory_b_positions=position_b,
                )
                for sequence_a, sequence_b, position_a, position_b in zip(
                    sequences_a, sequences_b, positions_a, positions_b, strict=True
                )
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
        self._eval_metric_names = metric_names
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
        """Add distributed, sample-weighted alignment means to standard evaluation metrics."""
        output = super().evaluation_loop(
            dataloader,
            description,
            prediction_loss_only=False,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        if output.predictions is None:
            raise RuntimeError("Alignment evaluation produced no component metrics")
        metric_names = self._eval_metric_names
        if metric_names is None:
            raise RuntimeError("Alignment evaluation produced no metric names")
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
