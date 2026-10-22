"""Same-task successful trajectory pairs for self-supervised temporal alignment."""

from __future__ import annotations

import random
from typing import Any

from robometer.data.dataset_types import AlignmentSample
from robometer.data.datasets.base import BaseDataset, _tuple_random_state, context_source_and_view
from robometer.data.samplers.base import RBMBaseSampler
from robometer.utils.logger import get_logger

logger = get_logger()


def alignment_frame_count_range(config) -> tuple[int, int]:
    """Resolve variable-count settings while preserving fixed-count legacy checkpoints."""
    minimum = getattr(config, "alignment_min_frames", None)
    maximum = getattr(config, "alignment_max_frames", None)
    if minimum is None and maximum is None:
        fixed_count = int(config.alignment_num_frames)
        return fixed_count, fixed_count
    if minimum is None or maximum is None:
        raise ValueError("alignment_min_frames and alignment_max_frames must be set together")
    minimum, maximum = int(minimum), int(maximum)
    if minimum < 2 or maximum < minimum:
        raise ValueError(f"Invalid alignment frame-count range [{minimum}, {maximum}]")
    return minimum, maximum


def endpoint_jittered_subsample_indices(
    num_frames: int,
    sample_count: int,
    jitter_fraction: float,
    rng: random.Random,
) -> list[int]:
    """Uniformly sample unique ordered indices while fixing both endpoints."""
    if sample_count < 2:
        raise ValueError(f"sample_count must be at least 2, got {sample_count}")
    if num_frames < sample_count:
        raise ValueError(f"Cannot sample {sample_count} unique frames from a {num_frames}-frame trajectory")
    if not 0.0 <= jitter_fraction < 0.5:
        raise ValueError(f"jitter_fraction must be in [0, 0.5), got {jitter_fraction}")
    if sample_count == 2:
        return [0, num_frames - 1]

    spacing = (num_frames - 1) / (sample_count - 1)
    indices = [0]
    for sample_idx in range(1, sample_count - 1):
        nominal = sample_idx * spacing
        jitter = rng.uniform(-jitter_fraction, jitter_fraction) * spacing
        proposed = round(nominal + jitter)
        lower = indices[-1] + 1
        # Reserve one unique source frame for every remaining sample, including the endpoint.
        upper = (num_frames - 1) - (sample_count - 1 - sample_idx)
        indices.append(min(max(proposed, lower), upper))
    indices.append(num_frames - 1)
    return indices


class AlignmentDataset(BaseDataset):
    """Samples distinct successful trajectories from tasks with at least two valid executions."""

    def __init__(
        self,
        config,
        is_evaluation: bool = False,
        max_samples: int | None = None,
        allowed_tasks: set[str] | None = None,
        excluded_tasks: set[str] | None = None,
        excluded_trajectory_ids: set[str] | None = None,
        **kwargs,
    ):
        # Alignment never consumes failed/suboptimal trajectories.
        super().__init__(config, is_evaluation, filter_quality_labels=["successful"])
        self.max_samples = max_samples
        self._alignment_random = random.Random(config.seed + (211 if is_evaluation else 101))
        self._trajectory_loader = RBMBaseSampler(
            config=config,
            dataset=self.dataset,
            combined_indices=self._combined_indices,
            dataset_success_cutoff_map=self.dataset_success_cutoff_map,
            verbose=False,
            random_seed=config.seed,
            pad_frames=False,
        )

        minimum_frames, maximum_frames = alignment_frame_count_range(config)
        self._alignment_frame_counts = tuple(range(minimum_frames, maximum_frames + 1))
        required_frames = maximum_frames
        self._eligible_by_task: dict[Any, list[int]] = {}
        require_same_source_and_view = bool(getattr(config, "require_same_source_and_view", False))
        excluded_tasks = excluded_tasks or set()
        excluded_trajectory_ids = excluded_trajectory_ids or set()
        for task, task_indices in self._combined_indices.get("optimal_by_task", {}).items():
            if (allowed_tasks is not None and task not in allowed_tasks) or task in excluded_tasks:
                continue
            valid_by_id: dict[str, int] = {}
            for trajectory_idx in task_indices:
                item = self.dataset[trajectory_idx]
                trajectory_id = item.get("id")
                shape = item.get("frames_shape")
                frame_count = int(shape[0]) if shape is not None and len(shape) > 0 else 0
                if (
                    trajectory_id is not None
                    and str(trajectory_id) not in excluded_trajectory_ids
                    and item.get("quality_label") == "successful"
                    and frame_count >= required_frames
                ):
                    valid_by_id.setdefault(str(trajectory_id), trajectory_idx)
            if require_same_source_and_view:
                grouped_indices: dict[tuple[str | None, str | None], list[int]] = {}
                for trajectory_idx in valid_by_id.values():
                    item = self.dataset[trajectory_idx]
                    source_view = context_source_and_view(item)
                    if source_view is None:
                        continue
                    grouped_indices.setdefault(source_view, []).append(trajectory_idx)
                for source_view, trajectory_indices in grouped_indices.items():
                    if len(trajectory_indices) >= 2:
                        self._eligible_by_task[(task, source_view)] = trajectory_indices
            elif len(valid_by_id) >= 2:
                self._eligible_by_task[task] = list(valid_by_id.values())

        self._anchors = [
            (task, trajectory_idx)
            for task, trajectory_indices in self._eligible_by_task.items()
            for trajectory_idx in trajectory_indices
        ]
        if not self._anchors:
            raise ValueError(
                "Alignment training requires at least one task with two distinct successful trajectories, "
                f"each containing at least {required_frames} frames"
            )
        logger.info(
            f"Alignment dataset: {len(self._eligible_by_task)} eligible tasks, "
            f"{len(self._anchors)} successful trajectory anchors"
        )

    def __len__(self) -> int:
        return self.max_samples if self.max_samples is not None else len(self._anchors)

    def get_random_state(self) -> dict[str, Any]:
        return {"alignment_sampler": self._alignment_random.getstate()}

    def set_random_state(self, state: dict[str, Any]) -> None:
        if state.get("alignment_sampler"):
            self._alignment_random.setstate(_tuple_random_state(state["alignment_sampler"]))

    def _load_sampled_trajectory(self, item: dict, sample_count: int, rng: random.Random):
        frame_count = int(item["frames_shape"][0])
        indices = endpoint_jittered_subsample_indices(
            frame_count,
            sample_count,
            self.config.alignment_frame_jitter,
            rng,
        )
        metadata = dict(item.get("metadata") or {})
        metadata.update({
            "alignment_source_length": frame_count,
            "alignment_frame_indices": indices,
            "alignment_sample_count": sample_count,
            "alignment_is_evaluation": self.is_evaluation,
        })
        return self._trajectory_loader._get_traj_from_data(
            item,
            frame_indices=indices,
            metadata=metadata,
            pad_frames=False,
            truncate_to_max_frames=False,
        )

    def __getitem__(self, index: int | tuple[int, int, int]) -> AlignmentSample:
        # Runtime I/O can still fail even after metadata validation. Resample a bounded number of times.
        requested_counts = None
        if isinstance(index, tuple):
            if len(index) != 3:
                raise ValueError(f"Expected (dataset_index, frames_a, frames_b), got {index}")
            index, sample_count_a, sample_count_b = (int(value) for value in index)
            requested_counts = (sample_count_a, sample_count_b)
            if any(count not in self._alignment_frame_counts for count in requested_counts):
                raise ValueError(
                    f"Requested alignment frame counts {requested_counts} outside "
                    f"{self._alignment_frame_counts[0]}-{self._alignment_frame_counts[-1]}"
                )
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        with self._index_sampling_context(index) as sample_seed:
            sample = self._generate_sample_for_index(index, requested_counts)
        return self._attach_sample_identity(sample, index, sample_seed)

    def _generate_sample_for_index(
        self,
        index: int,
        requested_counts: tuple[int, int] | None,
    ) -> AlignmentSample:
        """Generate one alignment pair from an index-local random stream."""
        last_error: Exception | None = None
        anchor_index = index % len(self._anchors)
        rng = self._alignment_random
        for attempt in range(1, 11):
            task_key, trajectory_a_idx = self._anchors[anchor_index]
            candidates = [idx for idx in self._eligible_by_task[task_key] if idx != trajectory_a_idx]
            trajectory_b_idx = rng.choice(candidates)
            if requested_counts is not None:
                sample_count_a, sample_count_b = requested_counts
            elif len(self._alignment_frame_counts) == 1:
                sample_count_a = sample_count_b = self._alignment_frame_counts[0]
            else:
                sample_count_a, sample_count_b = rng.sample(self._alignment_frame_counts, 2)
            try:
                trajectory_a = self._load_sampled_trajectory(self.dataset[trajectory_a_idx], sample_count_a, rng)
                trajectory_b = self._load_sampled_trajectory(self.dataset[trajectory_b_idx], sample_count_b, rng)
                return AlignmentSample(
                    trajectory_a=trajectory_a,
                    trajectory_b=trajectory_b,
                    resample_attempts=attempt,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                last_error = exc
                anchor_index = rng.randrange(len(self._anchors))
        raise RuntimeError("Failed to load a valid alignment pair after 10 attempts") from last_error
