#!/usr/bin/env python3
import torch
from collections import defaultdict
from typing import List, Optional

from robometer.data.datasets.base import BaseDataset, context_source_and_view
from robometer.data.samplers import *
from robometer.configs.experiment_configs import DataConfig
from robometer.utils.logger import get_logger


logger = get_logger()


class CustomEvalDataset(BaseDataset):
    """Dataset that wraps a sampler for custom evaluation purposes."""

    def __init__(
        self,
        sampler_type: str,
        config: DataConfig,
        verbose: bool = True,
        sampler_kwargs: dict = None,
    ):
        """Initialize custom eval dataset with a sampler type.

        Args:
            sampler_type: Type of sampler to create (e.g., "confusion_matrix", "reward_alignment", "policy_ranking", "success_failure")
            config: Configuration object
            verbose: Verbose flag
            sampler_kwargs: Additional keyword arguments for the sampler
        """
        filter_quality_labels: Optional[List[str]] = None

        if sampler_type == "reward_alignment":
            filter_quality_labels = ["successful"]
        elif sampler_type == "confusion_matrix":
            filter_quality_labels = ["successful", "suboptimal"]

        # Special case: roboreward datasets should not filter by quality
        if len(config.eval_datasets) == 1 and "roboreward" in config.eval_datasets[0]:
            filter_quality_labels = None

        sampler_kwargs = dict(sampler_kwargs or {})
        require_context_trajectory = bool(sampler_kwargs.pop("require_context_trajectory", False))
        trajectory_num_shards = int(sampler_kwargs.pop("trajectory_num_shards", 1))
        trajectory_shard_index = int(sampler_kwargs.pop("trajectory_shard_index", 0))

        super().__init__(config=config, is_evaluation=True, filter_quality_labels=filter_quality_labels)

        self.context_eligibility_counts = None
        if require_context_trajectory:
            self._restrict_to_context_eligible_trajectories()
        self._restrict_to_trajectory_shard(trajectory_shard_index, trajectory_num_shards)

        sampler_cls = {
            "confusion_matrix": ConfusionMatrixSampler,
            "reward_alignment": RewardAlignmentSampler,
            "policy_ranking": ProgressPolicyRankingSampler,
            "quality_preference": QualityPreferenceSampler,
        }

        if "roboarena" in self.config.eval_datasets:
            sampler_cls["quality_preference"] = RoboArenaQualityPreferenceSampler

        if sampler_type not in sampler_cls:
            raise ValueError(f"Unknown sampler type: {sampler_type}. Available: {list(sampler_cls.keys())}")

        self.sampler = sampler_cls[sampler_type](
            config=config,
            dataset=self.dataset,
            combined_indices=self._combined_indices,
            dataset_success_cutoff_map=self.dataset_success_cutoff_map,
            verbose=verbose,
            **sampler_kwargs,
        )

    def _restrict_to_context_eligible_trajectories(self) -> None:
        """Restrict scored trajectories to those with a distinct successful context."""
        require_strict = bool(getattr(self.config, "require_same_source_and_view", False))
        successful_indices = self._combined_indices.get("quality_indices", {}).get("successful", [])
        context_ids_by_group = defaultdict(set)

        def group_key(row):
            task = row.get("task")
            if require_strict:
                source_view = context_source_and_view(row)
                return (task, *source_view) if source_view is not None else None
            return (task,)

        for index in successful_indices:
            row = self.dataset[index]
            trajectory_id = row.get("id")
            key = group_key(row)
            if trajectory_id is not None and key is not None:
                context_ids_by_group[key].add(str(trajectory_id))

        original_indices = list(self._combined_indices.get("robot_trajectories", []))
        eligible_indices = []
        for index in original_indices:
            row = self.dataset[index]
            trajectory_id = row.get("id")
            if trajectory_id is None:
                continue
            key = group_key(row)
            if key is None:
                continue
            context_ids = context_ids_by_group.get(key, set())
            if any(context_id != str(trajectory_id) for context_id in context_ids):
                eligible_indices.append(index)

        # Eval samplers enumerate robot_trajectories to build their sample list.
        # Keep the other maps intact because context attachment still needs the
        # complete successful candidate pool.
        self._combined_indices = dict(self._combined_indices)
        self._combined_indices["robot_trajectories"] = eligible_indices
        self.context_eligibility_counts = {
            "total": len(original_indices),
            "eligible": len(eligible_indices),
            "excluded": len(original_indices) - len(eligible_indices),
        }
        logger.info(
            "Strict-context evaluation eligibility: "
            f"{len(eligible_indices)}/{len(original_indices)} trajectories retained "
            f"({len(original_indices) - len(eligible_indices)} excluded)"
        )

    def _restrict_to_trajectory_shard(self, shard_index: int, num_shards: int) -> None:
        """Select a deterministic strided shard after all eligibility filtering."""
        if num_shards < 1:
            raise ValueError(f"trajectory_num_shards must be positive, got {num_shards}")
        if not 0 <= shard_index < num_shards:
            raise ValueError(
                f"trajectory_shard_index must be in [0, {num_shards}), got {shard_index}"
            )
        if num_shards == 1:
            return

        original_indices = list(self._combined_indices.get("robot_trajectories", []))
        shard_indices = original_indices[shard_index::num_shards]
        self._combined_indices = dict(self._combined_indices)
        self._combined_indices["robot_trajectories"] = shard_indices
        logger.info(
            f"Evaluation trajectory shard {shard_index}/{num_shards}: "
            f"retained {len(shard_indices)}/{len(original_indices)} eligible trajectories"
        )

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx):
        return self._maybe_attach_context_trajectory(self.sampler[idx])
