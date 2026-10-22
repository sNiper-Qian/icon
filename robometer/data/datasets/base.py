#!/usr/bin/env python3
import collections
import hashlib
import json
import os
import random
import re
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any

import torch

from datasets import Dataset, concatenate_datasets
from robometer.configs.experiment_configs import DataConfig
from robometer.data.dataset_category import (
    DATASET_MAP,
    PROCESSED_DATASET_CACHE_ALIASES,
    get_paired_ds,
)
from robometer.data.datasets.helpers import (
    load_dataset_success_percent,
    load_json_with_retries,
    retry_transient_io,
)
from robometer.data.datasets.raw_cache import load_raw_dataset_cache
from robometer.data.index_sampling import INDEX_SAMPLING_VERSION, derive_index_seed, isolated_random_seed
from robometer.data.robofac_camera_views import robofac_camera_registry_fingerprint, verified_robofac_camera_view
from robometer.utils.distributed import banner
from robometer.utils.logger import get_logger

logger = get_logger()


_RACER_DATA_SOURCES = frozenset({"racer_train", "racer_val"})
_RACER_TRAJECTORY_STEM = re.compile(r"^trajectory_(\d+)$")
_RACER_PATH_COMPONENT = re.compile(r"(?:^|[/\\])racer_(?:train|val)(?:[/\\]|$)")
_ROBOFAC_SIMULATION_SOURCES = frozenset(
    {"simulation_data/simulation_data", "simulation_data/success_data"}
)


def _tuple_random_state(value):
    """Convert JSON-loaded random state lists back to tuples for random.setstate."""
    if isinstance(value, list):
        return tuple(_tuple_random_state(item) for item in value)
    return value


def evenly_spaced_subsample_indices(num_frames: int, context_frames: int) -> list[int]:
    """Return exactly context_frames deterministic indices spanning both endpoints."""
    if num_frames < 1:
        return []
    if context_frames < 1:
        raise ValueError(f"context_frames must be at least 1, got {context_frames}")
    if context_frames == 1:
        return [0]

    return [
        (frame_idx * (num_frames - 1) + (context_frames - 1) // 2) // (context_frames - 1)
        for frame_idx in range(context_frames)
    ]


def flatten_dataset_paths(dataset_paths: list[str] | list[list[str]]) -> list[str]:
    """Flatten grouped dataset paths for loaders that concatenate all datasets."""
    flattened = []
    for item in dataset_paths:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened


def camera_view_from_trajectory(item: dict[str, Any]) -> str | None:
    """Return a stable camera-stream key from a trajectory's original video path.

    Most multi-camera datasets encode the camera after ``@`` in the filename.
    Racer instead stores three camera views consecutively, so trajectory number
    modulo three identifies the camera while integer division identifies the
    synchronized three-view group.
    """
    if _is_robofac_trajectory(item):
        return verified_robofac_camera_view(item)
    path = item.get("frames_path")
    if not isinstance(path, str) or not path:
        path = item.get("frames")
    if not isinstance(path, str) or not path:
        return None

    stem = os.path.splitext(os.path.basename(path))[0]
    if "@" in stem:
        view = stem.rsplit("@", 1)[1].strip()
        return view or None

    data_source = item.get("data_source")
    is_racer = data_source in _RACER_DATA_SOURCES or _RACER_PATH_COMPONENT.search(path) is not None
    if is_racer:
        match = _RACER_TRAJECTORY_STEM.fullmatch(stem)
        if match is not None:
            return f"racer_view_{int(match.group(1)) % 3}"

    return None


def _is_robofac_trajectory(item: dict[str, Any]) -> bool:
    source = item.get("data_source")
    source_path = item.get("source_path")
    return (
        source in _ROBOFAC_SIMULATION_SOURCES
        or (isinstance(source, str) and source.startswith("realworld_data/so100_"))
        or (
            isinstance(source_path, str)
            and source_path.replace("\\", "/").startswith(("simulation_data/", "realworld_data/so100_"))
        )
    )


def _robofac_simulation_environment(item: dict[str, Any]) -> str | None:
    """Extract RoboFAC's simulator environment across its quality-split sources.

    RoboFAC stores successful simulations under ``simulation_data/success_data``
    and failed simulations under ``simulation_data/simulation_data``.  The
    original ``source_path`` retains the common environment name, while the
    canonical ``data_source`` does not. This identifies the environment ONLY;
    a separately verified camera ID is also required for strict matching.
    """
    data_source = item.get("data_source")
    if data_source not in _ROBOFAC_SIMULATION_SOURCES:
        return None
    source_path = item.get("source_path")
    if not isinstance(source_path, str) or not source_path:
        return None
    parts = source_path.replace("\\", "/").strip("/").split("/")
    if data_source == "simulation_data/success_data":
        if len(parts) < 3 or parts[:2] != ["simulation_data", "success_data"]:
            return None
        return parts[2]
    if len(parts) < 2 or parts[0] != "simulation_data" or parts[1] == "success_data":
        return None
    return parts[1]


def context_source_and_view(item: dict[str, Any]) -> tuple[str | None, str | None] | None:
    """Return a strict matching key, or None for an unverifiable RoboFAC view.

    RoboFAC simulation rows need dataset-specific normalization because quality
    groups are stored as separate data sources. Environment agreement alone
    does not establish camera agreement. Unknown views must not be grouped
    together, including in alignment training and evaluation eligibility.
    Other datasets retain the existing source/view behavior.
    """
    if _is_robofac_trajectory(item):
        robofac_environment = _robofac_simulation_environment(item)
        camera = verified_robofac_camera_view(item)
        if robofac_environment is None or camera is None:
            return None
        return (f"robofac_simulation/{robofac_environment}", camera)
    return (item.get("data_source"), camera_view_from_trajectory(item))


def has_same_source_and_view(reference: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """Return whether two trajectories belong to the same source and camera stream."""
    reference_key = context_source_and_view(reference)
    return reference_key is not None and reference_key == context_source_and_view(candidate)


def resolve_dataset_keys(
    dataset_keys: list[str] | list[list[str]], split: str
) -> list[str] | list[list[str]]:
    resolved_datasets = []
    for key in dataset_keys:
        if key in DATASET_MAP:
            if split in DATASET_MAP[key]:
                resolved_datasets.extend(DATASET_MAP[key][split])
            else:
                logger.warning(f"Key '{key}' found in DATASET_MAP but no '{split}' split defined. Skipping.")
        else:
            # Not a key, assume it's already a dataset name
            resolved_datasets.append(key)

    # Deduplicate: handle both strings and lists
    seen = set()
    seen_lists = []
    deduplicated_datasets = []
    for item in resolved_datasets:
        if isinstance(item, list):
            # For lists, convert to tuple for hashing, but store the original list
            item_tuple = tuple(item)
            if item_tuple not in seen:
                seen.add(item_tuple)
                seen_lists.append(item)
                deduplicated_datasets.append(item)
        else:
            # For strings, use normal set membership
            if item not in seen:
                seen.add(item)
                deduplicated_datasets.append(item)
    return deduplicated_datasets


def resolve_dataset_key_groups(dataset_keys: list[str], split: str) -> dict[str, list[str]]:
    """Resolve aliases independently for separately reported evaluation datasets."""
    groups = {}
    for dataset_key in dataset_keys:
        if not isinstance(dataset_key, str):
            raise ValueError(f"Separate evaluation dataset keys must be strings, got {dataset_key!r}")
        group_name = re.sub(r"[^A-Za-z0-9]+", "_", dataset_key).strip("_").lower()
        if not group_name:
            raise ValueError(f"Could not derive an evaluation metric prefix from {dataset_key!r}")
        if group_name in groups:
            raise ValueError(f"Duplicate evaluation dataset metric prefix {group_name!r}")
        groups[group_name] = flatten_dataset_paths(resolve_dataset_keys([dataset_key], split=split))
    return groups


class BaseDataset(torch.utils.data.Dataset):
    def __init__(
        self, config: DataConfig, is_evaluation: bool = False, filter_quality_labels: list[str] | None = None
    ):
        """Initialize BaseDataset.

        Args:
            config: Data configuration
            is_evaluation: Whether this is an evaluation dataset
            filter_quality_labels: List of quality labels to keep (e.g., ["successful"], ["successful", "suboptimal"]).
                                   If None, no quality label filtering is applied.
        """
        self.config = config
        self.is_evaluation = is_evaluation
        self._index_sampling_seed = int(getattr(config, "seed", 42))
        self._sampling_state_cache = None
        self._context_random = random.Random(getattr(config, "seed", 42) + 1)

        if is_evaluation and config.eval_datasets:
            self.datasets = flatten_dataset_paths(config.eval_datasets)
        else:
            self.datasets = flatten_dataset_paths(config.train_datasets)

        # Load dataset-specific success cutoff map if available
        self.dataset_success_cutoff_map = {}
        if hasattr(config, "dataset_success_cutoff_file") and config.dataset_success_cutoff_file:
            self.dataset_success_cutoff_map = load_dataset_success_percent(config.dataset_success_cutoff_file)

        # Load trajectory dataset
        self.dataset, self._combined_indices = self._load_all_datasets()

        # Apply all filters simultaneously
        # excluded_keywords = ["rings", "flick"]
        excluded_keywords = []
        min_frames = config.min_frames_per_trajectory

        # Check if we're in progress_only mode (sample_type_ratio == [0, 1, 0])
        # In progress_only mode, filter to only include successful trajectories
        if config.sample_type_ratio == [0, 1, 0] and not is_evaluation:
            filter_quality_labels = ["successful"]
            logger.info(
                "Progress-only mode detected (sample_type_ratio=[0, 1, 0]), filtering to only successful trajectories"
            )

        dataset_type = "evaluation" if is_evaluation else "training"
        logger.info(f"Filtering {dataset_type} dataset with {len(self.dataset)} total trajectories")
        if self.is_evaluation and filter_quality_labels is None:
            logger.info(f"SKIPPING FILTERING for {dataset_type} dataset BECAUSE IT'S EVALUATION")
        else:
            self.dataset, self._combined_indices = self._filter_dataset(
                excluded_keywords=excluded_keywords,
                min_frames=min_frames,
                dataset=self.dataset,
                combined_indices=self._combined_indices,
                filter_quality_labels=filter_quality_labels,
            )
        if filter_quality_labels:
            logger.info(
                f"{dataset_type.capitalize()} dataset filtered with {len(self.dataset)} total trajectories (filtered for quality_labels: {filter_quality_labels})"
            )
        else:
            logger.info(
                f"{dataset_type.capitalize()} dataset filtered with {len(self.dataset)} total trajectories (excluded keywords and min_frames only, no quality label filtering)"
            )

        # Filter out trajectories based on multiple criteria (build indices first, then filter once)
        self.dataset, self._combined_indices = self._filter_task_based_criteria(
            dataset=self.dataset,
            combined_indices=self._combined_indices,
        )

        # Set cached fields after filtering
        # Materialize hot scalar columns once. Hugging Face Column.__getitem__
        # reconstructs an Arrow view per scalar access and is prohibitively
        # expensive inside context-candidate loops.
        self._cached_ids = list(self.dataset["id"])
        self._cached_is_robot = list(self.dataset["is_robot"])
        # Samplers are initialized with the same Dataset object. Reuse these
        # materialized columns instead of paying the Arrow conversion cost and
        # memory overhead a second time.
        self.dataset._robometer_cached_ids = self._cached_ids
        self.dataset._robometer_cached_is_robot = self._cached_is_robot
        self._successful_context_indices = frozenset(
            self._combined_indices.get("quality_indices", {}).get("successful", [])
        )

        logger.info(f"Dataset loaded with {len(self.dataset)} total trajectories")
        # Log trajectory counts per quality label
        if "quality_label" in self.dataset.column_names:
            quality_counts = collections.Counter(
                str(q) if q is not None else "null" for q in self.dataset["quality_label"]
            )
            for label in sorted(quality_counts.keys()):
                logger.info(f"  quality_label {label}: {quality_counts[label]} trajectories")

        # Initialize resampling stats containers shared by subclasses
        self._resample_attempt_stats: dict[str, collections.defaultdict[str, list[int]]] = {
            "preference": collections.defaultdict(list),
            "progress": collections.defaultdict(list),
        }
        self._resample_dataset_attempt_stats: dict[str, collections.defaultdict[str, list[int]]] = {
            "preference": collections.defaultdict(list),
            "progress": collections.defaultdict(list),
        }

    def __len__(self):
        return len(self.dataset)

    @contextmanager
    def _index_sampling_context(self, index: int):
        """Make every stochastic dataset decision deterministic for one index."""
        index = int(index)
        base_seed = getattr(self, "_index_sampling_seed", None)
        if base_seed is None:
            base_seed = getattr(getattr(self, "config", None), "seed", 42)
        base_seed = int(base_seed)
        sample_seed = derive_index_seed(base_seed, index)

        local_rngs = {
            "dataset": getattr(self, "_local_random", None),
            "context": getattr(self, "_context_random", None),
            "alignment": getattr(self, "_alignment_random", None),
            "preference": getattr(getattr(self, "pref_sampler", None), "_local_random", None),
            "progress": getattr(getattr(self, "progress_sampler", None), "_local_random", None),
        }
        for stream, rng in local_rngs.items():
            if rng is not None:
                rng.seed(derive_index_seed(sample_seed, 0, stream))

        with isolated_random_seed(derive_index_seed(sample_seed, 0, "legacy-global")):
            yield sample_seed

    @staticmethod
    def _attach_sample_identity(sample, index: int, sample_seed: int):
        """Carry the deterministic identity into the collator."""
        return sample.model_copy(update={"sample_index": int(index), "sample_seed": int(sample_seed)})

    def get_sampling_state(self) -> dict[str, Any]:
        """Return the immutable manifest needed to validate an exact resume."""
        if self._sampling_state_cache is None:
            id_digest = hashlib.blake2b(digest_size=16)
            for trajectory_id in self._cached_ids:
                encoded = str(trajectory_id).encode("utf-8")
                id_digest.update(len(encoded).to_bytes(4, "little"))
                id_digest.update(encoded)

            if is_dataclass(self.config):
                config_values = asdict(self.config)
            else:
                config_values = dict(vars(self.config))
            # Evaluation and worker-count settings do not affect the indexed
            # training sample returned by this dataset.
            config_values = {
                key: value
                for key, value in config_values.items()
                if not key.startswith("eval_") and not key.startswith("dataloader_")
            }
            config_payload = json.dumps(config_values, sort_keys=True, default=str).encode("utf-8")

            self._sampling_state_cache = {
                "mode": "index",
                "version": INDEX_SAMPLING_VERSION,
                "dataset_class": type(self).__name__,
                "seed": self._index_sampling_seed,
                "length": len(self),
                "trajectory_ids_digest": id_digest.hexdigest(),
                "dataset_fingerprint": getattr(self.dataset, "_fingerprint", None),
                "data_config_digest": hashlib.blake2b(config_payload, digest_size=16).hexdigest(),
            }
            if getattr(self.config, "require_same_source_and_view", False) and any(
                _is_robofac_trajectory({"data_source": source})
                for source in self._combined_indices.get("source_indices", {})
            ):
                self._sampling_state_cache["robofac_camera_registry_digest"] = robofac_camera_registry_fingerprint()
        return dict(self._sampling_state_cache)

    def set_sampling_state(self, saved_state: dict[str, Any]) -> None:
        """Validate that this dataset recreates the checkpoint's sample stream."""
        current_state = self.get_sampling_state()
        mismatches = {
            key: (saved_state.get(key), current_state.get(key))
            for key in current_state
            if saved_state.get(key) != current_state.get(key)
        }
        if mismatches:
            details = ", ".join(
                f"{key}: checkpoint={saved!r}, current={current!r}"
                for key, (saved, current) in mismatches.items()
            )
            raise ValueError(f"Dataset sampling state is incompatible with exact resume ({details})")

    def _maybe_attach_context_trajectory(self, sample):
        """Attach context when language-context conditioning is enabled."""
        if getattr(self.config, "conditioning_mode", "language") == "language_context":
            sample = self._attach_context_trajectory(sample)
            return self._apply_pair_dtw_labels(sample)
        return sample

    def _apply_pair_dtw_labels(self, sample):
        """Apply exact query-context labels after the context ID is known."""
        if getattr(self.config, "progress_pred_type", None) != "dtw":
            return sample
        trajectory_loader = getattr(self, "pref_sampler", None) or getattr(self, "progress_sampler", None)
        if trajectory_loader is None:
            trajectory_loader = getattr(self, "sampler", None)
        cache = getattr(trajectory_loader, "_dtw_label_cache", None) if trajectory_loader is not None else None
        if cache is None or not cache.pair_keyed:
            return sample

        context_id = sample.context_trajectory.id if sample.context_trajectory is not None else None
        context_task = sample.context_trajectory.task if sample.context_trajectory is not None else None
        if sample.sample_type == "preference":
            return sample.model_copy(
                update={
                    "chosen_trajectory": trajectory_loader.apply_pair_dtw_label(
                        sample.chosen_trajectory, context_id, context_task
                    ),
                    "rejected_trajectory": trajectory_loader.apply_pair_dtw_label(
                        sample.rejected_trajectory, context_id, context_task
                    ),
                }
            )
        return sample.model_copy(
            update={
                "trajectory": trajectory_loader.apply_pair_dtw_label(
                    sample.trajectory, context_id, context_task
                )
            }
        )

    def _attach_context_trajectory(self, sample):
        """Attach a distinct successful same-task trajectory when one exists."""
        if getattr(self, "pref_sampler", None) is not None:
            trajectory_loader = self.pref_sampler
        elif getattr(self, "progress_sampler", None) is not None:
            trajectory_loader = self.progress_sampler
        elif getattr(self, "sampler", None) is not None:
            trajectory_loader = self.sampler
        else:
            return sample

        if sample.sample_type == "preference":
            task = sample.chosen_trajectory.task
            excluded_ids = {sample.chosen_trajectory.id, sample.rejected_trajectory.id}
            reference_id = sample.chosen_trajectory.id
        else:
            task = sample.trajectory.task
            excluded_ids = {sample.trajectory.id}
            reference_id = sample.trajectory.id

        if None in excluded_ids:
            logger.warning("Skipping context conditioning because a scored trajectory has no stable ID")
            return sample

        require_same_source_and_view = bool(
            getattr(self.config, "require_same_source_and_view", False)
        )
        reference_item = None
        if require_same_source_and_view:
            reference_indices = [
                candidate_idx
                for candidate_idx in self._combined_indices.get("task_indices", {}).get(task, [])
                if self._cached_ids[candidate_idx] == reference_id
            ]
            if not reference_indices:
                logger.warning(
                    f"Skipping context conditioning because reference trajectory {reference_id!r} "
                    "cannot be resolved for source/view matching"
                )
                return sample
            reference_item = self.dataset[reference_indices[0]]

        successful_indices = getattr(self, "_successful_context_indices", None)
        if successful_indices is None:
            successful_indices = frozenset(
                self._combined_indices.get("quality_indices", {}).get("successful", [])
            )
        candidate_indices = [
            candidate_idx
            for candidate_idx in self._combined_indices.get("task_indices", {}).get(task, [])
            if candidate_idx in successful_indices
            and self._cached_ids[candidate_idx] is not None
            and self._cached_ids[candidate_idx] not in excluded_ids
            and (
                not require_same_source_and_view
                or has_same_source_and_view(reference_item, self.dataset[candidate_idx])
            )
        ]
        if not candidate_indices:
            logger.trace(
                f"[{type(self).__name__}] No distinct successful context trajectory exists for task {task!r}"
            )
            return sample

        if getattr(self, "is_evaluation", False):
            # Keep one stable context for every prefix of the same scored
            # trajectory. Besides making evaluation reproducible, this avoids
            # confounding temporal metrics by changing the demonstration over
            # the course of a trajectory.
            context_key = f"{self._index_sampling_seed}\0{task}\0{reference_id}".encode("utf-8")
            context_position = int.from_bytes(
                hashlib.blake2b(context_key, digest_size=8).digest(), "little"
            ) % len(candidate_indices)
            context_idx = candidate_indices[context_position]
        else:
            context_idx = self._context_random.choice(candidate_indices)
        context_item = self.dataset[context_idx]
        if context_item.get("quality_label") != "successful":
            raise ValueError(
                f"Context index metadata is inconsistent: trajectory {context_item.get('id')!r} "
                f"has quality_label={context_item.get('quality_label')!r}"
            )

        frames_shape = context_item.get("frames_shape")
        if frames_shape is None or len(frames_shape) == 0 or int(frames_shape[0]) < 1:
            logger.warning(f"Skipping context trajectory {context_item.get('id')} because it has no frames")
            return sample

        frame_indices = evenly_spaced_subsample_indices(int(frames_shape[0]), self.config.context_frames)
        context_trajectory = trajectory_loader._get_traj_from_data(
            context_item,
            frame_indices=frame_indices,
            pad_frames=False,
            truncate_to_max_frames=False,
        )
        logger.trace(
            f"[{type(self).__name__}] Using context {context_trajectory.id!r} "
            f"from {context_trajectory.data_source!r} for task {task!r}; "
            f"excluded={excluded_ids}, frames={len(frame_indices)}"
        )
        return sample.model_copy(update={"context_trajectory": context_trajectory})

    def _load_all_datasets(self) -> tuple[Dataset, dict[str, Any]]:
        """Load trajectory data using the configured storage backend.

        Returns:
            tuple: (dataset, combined_indices)
                - dataset: The loaded and concatenated dataset
                - combined_indices: Dictionary of combined indices
        """
        if getattr(self.config, "dataset_backend", "processed") == "raw":
            return self._load_raw_datasets()

        cache_dir = os.environ.get("ROBOMETER_PROCESSED_DATASETS_PATH", "")
        if not cache_dir:
            raise ValueError(
                "ROBOMETER_PROCESSED_DATASETS_PATH not set. Set it to the directory containing your processed datasets."
            )
        cache_type = "evaluation" if self.is_evaluation else "training"

        # Check if preprocessed cache exists
        if os.path.exists(cache_dir):
            logger.debug(f"Found preprocessed cache at {cache_dir}, loading {cache_type} datasets...")

            dataset, combined_indices = self._load_preprocessed_cache(cache_dir, is_training=not self.is_evaluation)

            logger.debug(
                f"Successfully loaded preprocessed {cache_type} datasets with {len(dataset)} trajectory indices"
            )

            return dataset, combined_indices
        else:
            # If no cache exists, we need to run the preprocessor first
            logger.warning("No preprocessed cache found. Please run preprocess_datasets.py first to create the cache.")
            raise RuntimeError(
                "Dataset preprocessing required. Please run:\n"
                "uv run scripts/preprocess_datasets.py\n"
                "This will create the necessary index-based cache for efficient data loading."
            )

    def _load_raw_datasets(self) -> tuple[Dataset, dict[str, Any]]:
        """Load raw parquet metadata and cached indices while leaving frames in MP4 files."""
        raw_root = getattr(self.config, "raw_dataset_path", "") or os.environ.get("ROBOMETER_DATASET_PATH", "")
        if not raw_root:
            raise ValueError("Raw dataset backend requires data.raw_dataset_path or ROBOMETER_DATASET_PATH")
        metadata_cache_root = getattr(self.config, "raw_metadata_cache_dir", "") or os.environ.get(
            "ROBOMETER_RAW_METADATA_CACHE_PATH", ""
        )
        if not metadata_cache_root:
            metadata_cache_root = os.path.join(raw_root, ".robometer_metadata_cache")

        loaded_datasets = []
        dataset_indices_list = []
        for dataset_key in self.datasets:
            dataset, indices = load_raw_dataset_cache(
                dataset_key=dataset_key,
                raw_root=raw_root,
                metadata_cache_root=metadata_cache_root,
                frame_cap=self.config.raw_video_frame_cap,
                num_threads=self.config.raw_metadata_num_threads,
            )
            loaded_datasets.append(dataset)
            dataset_indices_list.append(indices)

        if not loaded_datasets:
            raise RuntimeError(f"No raw datasets were loaded for: {self.datasets}")
        dataset = loaded_datasets[0] if len(loaded_datasets) == 1 else concatenate_datasets(loaded_datasets)
        combined_indices = self._build_indices(loaded_datasets, dataset_indices_list, dataset["is_robot"])
        logger.info(f"Loaded {len(dataset)} raw trajectories from {len(loaded_datasets)} metadata/index caches")
        return dataset, combined_indices

    def _get_available_datasets(self, cache_dir: str) -> tuple[list[tuple[str, str]], list[str]]:
        """Check which datasets are available in the cache.

        Returns:
            tuple: (available_datasets, missing_datasets)
                - available_datasets: List of (dataset_path, individual_cache_dir) tuples
                - missing_datasets: List of dataset_path strings that are missing
        """
        available_datasets = []
        missing_datasets = []

        for dataset_path in self.datasets:
            # The preprocessing script creates individual cache directories for each dataset
            cache_key = dataset_path.replace("/", "_").replace(":", "_")
            individual_cache_dir = os.path.join(cache_dir, cache_key)
            alias_key = PROCESSED_DATASET_CACHE_ALIASES.get(cache_key)
            if not os.path.exists(individual_cache_dir) and alias_key is not None:
                individual_cache_dir = os.path.join(cache_dir, alias_key)

            if os.path.exists(individual_cache_dir):
                info_file = os.path.join(individual_cache_dir, "dataset_info.json")
                if os.path.exists(info_file):
                    try:
                        load_json_with_retries(info_file)

                        available_datasets.append((dataset_path, individual_cache_dir))
                        logger.debug(f"Found cache: {individual_cache_dir}")
                    except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError):
                        logger.warning(f"Cache info file corrupted, skipping: {individual_cache_dir}")
                        continue
                else:
                    logger.debug(f"No info file found, skipping: {individual_cache_dir}")
                    continue
            else:
                missing_datasets.append(dataset_path)
                logger.debug(f"Missing cache: {individual_cache_dir}")

        # Warn about missing datasets
        if missing_datasets:
            logger.warning("⚠️  Warning: The following configured datasets are not available in the cache:")
            for dataset_path in missing_datasets:
                logger.warning(f"    ❌ {dataset_path}")
            logger.warning("  Available datasets will be loaded, but some configured data may be missing.")

        if not available_datasets:
            raise RuntimeError(
                f"No configured datasets are available in the cache. "
                f"Please run preprocess_datasets.py to create the cache for: {self.datasets}"
            )

        logger.debug(f"Summary: {len(available_datasets)} available, {len(missing_datasets)} missing")

        return available_datasets, missing_datasets

    def _load_datasets(self, available_datasets: list[tuple[str, str]]) -> tuple[list[Dataset], list[dict[str, Any]]]:
        """Load datasets from cache and return them along with per-dataset index mappings.

        Args:
            available_datasets: List of (dataset_path, individual_cache_dir) tuples

        Returns:
            tuple: (loaded_datasets, dataset_indices_list)
                - loaded_datasets: List of loaded Dataset objects
                - dataset_indices_list: List of index dictionaries, one per dataset (with original indices, not offset)
        """
        loaded_datasets = []
        dataset_indices_list = []

        for dataset_path, individual_cache_dir in available_datasets:
            # Load the processed dataset
            dataset_cache_dir = os.path.join(individual_cache_dir, "processed_dataset")
            if not os.path.exists(dataset_cache_dir):
                logger.warning(f"Processed dataset not found at {dataset_cache_dir}, skipping...")
                continue

            dataset = retry_transient_io(
                lambda: Dataset.load_from_disk(dataset_cache_dir, keep_in_memory=True),
                f"loading processed dataset metadata {dataset_cache_dir}",
            )
            loaded_datasets.append(dataset)

            # Load index mappings
            indices = {}
            mappings_file = os.path.join(individual_cache_dir, "index_mappings.json")
            if os.path.exists(mappings_file):
                indices = load_json_with_retries(mappings_file)

            dataset_indices_list.append(indices)

            logger.debug(f"Loaded {len(dataset)} trajectories from {dataset_path}")

        if not loaded_datasets:
            raise RuntimeError("No datasets could be loaded from the cache")

        return loaded_datasets, dataset_indices_list

    def _build_indices(
        self, loaded_datasets: list[Dataset], dataset_indices_list: list[dict[str, Any]], cached_is_robot: list[bool]
    ) -> dict[str, Any]:
        """Build combined indices from loaded datasets and their index mappings.

        Args:
            loaded_datasets: List of loaded Dataset objects
            dataset_indices_list: List of index dictionaries, one per dataset (with original indices, not offset)
            cached_is_robot: List of is_robot flags for the concatenated dataset

        Returns:
            dict: Combined indices dictionary with all index mappings
        """
        combined_indices = {
            "robot_trajectories": [],
            "human_trajectories": [],
            "optimal_by_task": {},
            "suboptimal_by_task": {},
            "quality_indices": {},
            "task_indices": {},
            "source_indices": {},
            "partial_success_indices": {},
        }

        offset = 0

        for dataset, indices in zip(loaded_datasets, dataset_indices_list, strict=False):
            # Adjust indices by adding offset and combine
            for key in combined_indices:
                if key in indices:
                    if isinstance(indices[key], list):
                        # For list indices, add offset
                        combined_indices[key].extend([idx + offset for idx in indices[key]])
                    elif isinstance(indices[key], dict):
                        # For regular dict indices, add offset to values
                        for subkey, subindices in indices[key].items():
                            if subkey not in combined_indices[key]:
                                combined_indices[key][subkey] = []
                            combined_indices[key][subkey].extend([idx + offset for idx in subindices])

            offset += len(dataset)

        # Build paired human robot index (needs cached_is_robot)
        combined_indices["paired_human_robot_by_task"] = self._build_paired_human_robot_index(
            combined_indices, cached_is_robot
        )

        # Find tasks that have both optimal and suboptimal trajectories
        tasks_with_multiple_quality_labels = set(combined_indices["optimal_by_task"].keys()) & set(
            combined_indices["suboptimal_by_task"].keys()
        )
        # Add it to combined_indices so samplers can access it
        combined_indices["tasks_with_multiple_quality_labels"] = sorted(tasks_with_multiple_quality_labels)

        return combined_indices

    def _load_preprocessed_cache(self, cache_dir: str, is_training: bool = True) -> tuple[Dataset, dict[str, Any]]:
        """Load the preprocessed cache with index mappings for datasets.

        Returns:
            tuple: (dataset, combined_indices)
                - dataset: The loaded and concatenated dataset
                - combined_indices: Dictionary of combined indices
        """
        # Get available datasets
        available_datasets, missing_datasets = self._get_available_datasets(cache_dir)

        # Load datasets
        loaded_datasets, dataset_indices_list = self._load_datasets(available_datasets)

        # Concatenate datasets if multiple
        if len(loaded_datasets) == 1:
            dataset = loaded_datasets[0]
        else:
            dataset = concatenate_datasets(loaded_datasets)

        # Build combined indices
        combined_indices = self._build_indices(loaded_datasets, dataset_indices_list, dataset["is_robot"])

        dataset_type = "training" if is_training else "evaluation"
        logger.info(f"✅ Loaded {len(dataset)} total trajectories from preprocessed {dataset_type} datasets")
        logger.debug(f"Available datasets: {len(available_datasets)}/{len(missing_datasets) + len(available_datasets)}")
        logger.debug(f"Missing datasets: {len(missing_datasets)}")
        banner(f"{dataset_type.capitalize()} dataset statistics", inner_padding=1)
        logger.debug(f"[{dataset_type.upper()}] Robot trajectories: {len(combined_indices['robot_trajectories'])}")
        logger.debug(f"[{dataset_type.upper()}] Human trajectories: {len(combined_indices['human_trajectories'])}")
        logger.debug(f"[{dataset_type.upper()}] Number of different tasks: {len(combined_indices['task_indices'])}")
        logger.debug(f"[{dataset_type.upper()}] Data sources: {len(combined_indices['source_indices'])}")
        logger.debug(
            f"[{dataset_type.upper()}] Tasks available: {list(combined_indices['task_indices'].keys())[:10]} ..."
        )
        logger.debug(f"[{dataset_type.upper()}] Number of quality labels: {len(combined_indices['quality_indices'])}")
        for quality_label in combined_indices["quality_indices"]:
            logger.debug(
                f"[{dataset_type.upper()}]   {quality_label}: {len(combined_indices['quality_indices'][quality_label])}"
            )
        logger.debug(f"[{dataset_type.upper()}] Data sources available: {combined_indices['source_indices'].keys()}")
        logger.debug(
            f"[{dataset_type.upper()}] Number of paired tasks: {len(combined_indices['paired_human_robot_by_task'])}"
        )
        logger.debug(
            f"[{dataset_type.upper()}] Number of tasks with both multiple quality labels: {len(combined_indices['tasks_with_multiple_quality_labels'])}"
        )

        return dataset, combined_indices

    def _filter_dataset(
        self,
        excluded_keywords: list[str],
        min_frames: int,
        dataset: Dataset,
        combined_indices: dict[str, Any],
        filter_quality_labels: list[str] | None = None,
    ) -> tuple[Dataset, dict[str, Any]]:
        """Filter dataset based on multiple criteria simultaneously.

        Filters out trajectories that:
        - Have tasks containing excluded keywords
        - Have <= min_frames frames
        - (If filter_quality_labels is set) Have quality_label not in the specified list
        - RoboArena trajectories from tasks with only one partial_success category

        Uses batched map operations for efficient parallel processing.

        Args:
            excluded_keywords: List of keywords to exclude from task names (case-insensitive)
            min_frames: Minimum number of frames required (trajectories with frames > min_frames are kept)
            dataset: The dataset to filter
            combined_indices: Dictionary of combined indices to update after filtering
            filter_quality_labels: List of quality labels to keep. If None, no quality filtering is applied.

        Returns:
            tuple: (filtered_dataset, filtered_combined_indices)
                - filtered_dataset: The filtered dataset
                - filtered_combined_indices: The filtered combined indices
        """
        excluded_keywords_lower = [kw.lower() for kw in excluded_keywords]

        # Pre-compute tasks with only one partial_success category (for datasets with partial_success)
        all_tasks = dataset["task"]
        dataset["data_source"]
        # Handle case where partial_success column might not exist
        if "partial_success" in dataset.column_names:
            partial_successes = dataset["partial_success"]
        else:
            partial_successes = [None] * len(dataset)

        # Group trajectories with partial_success by task
        tasks_to_partial_success = collections.defaultdict(set)

        for task, partial_success in zip(all_tasks, partial_successes, strict=False):
            if task is None:
                continue
            # Check if this trajectory has partial_success
            if partial_success is not None:
                tasks_to_partial_success[task].add(partial_success)

        # # Find tasks with only one unique partial_success category
        # tasks_with_single_partial_success = {
        #     task
        #     for task, partial_success_set in tasks_to_partial_success.items()
        #     if len(partial_success_set) == 1
        # }

        def add_filter_flags(batch):
            """Add filter flags to batch for efficient filtering."""
            tasks = batch["task"]
            frames_shapes = batch["frames_shape"]
            quality_labels = batch["quality_label"]
            data_sources_batch = batch.get("data_source", [None] * len(tasks))
            # Handle case where partial_success column might not exist
            batch_partial_success = batch.get("partial_success", [None] * len(tasks))

            drop_kw = []
            drop_frames = []
            drop_quality = []

            for _idx, (task, fs, quality_label, _data_source, _partial_success) in enumerate(
                zip(tasks, frames_shapes, quality_labels, data_sources_batch, batch_partial_success, strict=False)
            ):
                dkw = False
                dfr = False
                dq = False

                # Check excluded keywords
                if task is not None:
                    t = task.lower()
                    if any(kw in t for kw in excluded_keywords_lower):
                        dkw = True

                # Check minimum frames (only if not dropped by keywords)
                if not dkw and fs is not None and not (isinstance(fs, (list, tuple)) and len(fs) == 0):
                    if isinstance(fs, (list, tuple)):
                        num_frames = fs[0]
                    else:
                        num_frames = fs
                    if num_frames <= min_frames:
                        dfr = True

                # Check quality_label filter (only if not dropped by other filters)
                if filter_quality_labels and not dkw and not dfr:
                    if quality_label not in filter_quality_labels:
                        dq = True

                # # Check tasks with single partial_success (only if not dropped by other filters)
                # if not dkw and not dfr and not dq:
                #     if task is not None and task in tasks_with_single_partial_success:
                #         # Check if this trajectory has partial_success
                #         if partial_success is not None:
                #             dr = True

                drop_kw.append(dkw)
                drop_frames.append(dfr)
                drop_quality.append(dq)
                # drop_roboarena.append(dr)

            return {
                "drop_by_keywords": drop_kw,
                "drop_by_frames": drop_frames,
                "drop_by_quality": drop_quality,
                # "drop_by_roboarena": drop_roboarena,
            }

        # 1) Compute flags in a single batched pass
        dataset_with_flags = dataset.map(
            add_filter_flags,
            batched=True,
            num_proc=8,  # Can be increased for parallel processing if needed
            desc="Computing filter flags",
        )

        # 2) Compute counts and build keep_indices from flags
        drop_kw_list = dataset_with_flags["drop_by_keywords"]
        drop_frames_list = dataset_with_flags["drop_by_frames"]
        drop_quality_list = dataset_with_flags["drop_by_quality"]
        # drop_roboarena_list = dataset_with_flags["drop_by_roboarena"]

        filtered_by_keywords = int(sum(drop_kw_list))
        filtered_by_frames = int(sum(drop_frames_list))
        filtered_by_quality = int(sum(drop_quality_list))
        # filtered_by_roboarena = int(sum(drop_roboarena_list))
        total_filtered = filtered_by_keywords + filtered_by_frames + filtered_by_quality  # + filtered_by_roboarena

        # 3) Filter using precomputed flags (efficient)
        if total_filtered > 0:
            filter_messages = []
            if filtered_by_keywords > 0:
                filter_messages.append(f"{filtered_by_keywords} with excluded task keywords: {excluded_keywords}")
            if filtered_by_frames > 0:
                filter_messages.append(f"{filtered_by_frames} with <= {min_frames} frames")
            if filtered_by_quality > 0:
                filter_messages.append(f"{filtered_by_quality} with quality_label != 'successful'")
            # if filtered_by_roboarena > 0:
            #     filter_messages.append(
            #         f"{filtered_by_roboarena} trajectories with partial_success from {len(tasks_with_single_partial_success)} tasks with only one partial_success category"
            #     )

            logger.info(f"Filtering out {total_filtered} trajectories ({', '.join(filter_messages)})")

            # Build keep_indices from flags (before filtering)
            keep_indices = [
                i
                for i, (dkw, dfr, dq) in enumerate(
                    zip(drop_kw_list, drop_frames_list, drop_quality_list, strict=False)  # , drop_roboarena_list)
                )
                if not (dkw or dfr or dq)  # or dr)
            ]

            removed_indices = set(range(len(dataset))) - set(keep_indices)

            logger.trace(f"Removed indices: {removed_indices}")

            # Filter dataset using select with keep_indices (more efficient than filter)
            filtered_dataset = dataset.select(keep_indices)

            # Update combined_indices using the shared helper
            filtered_combined_indices = self._update_indices_after_filtering(combined_indices, keep_indices)
        else:
            # No filtering needed, return original dataset and indices
            filtered_dataset = dataset
            filtered_combined_indices = combined_indices

        return filtered_dataset, filtered_combined_indices

    def _filter_task_based_criteria(
        self,
        dataset: Dataset,
        combined_indices: dict[str, Any],
    ) -> tuple[Dataset, dict[str, Any]]:
        """Filter out suboptimal/failed trajectories that don't have optimal counterparts with the same task name.
        Also filter out tasks that only have failed/suboptimal trajectories.

        This filtering is skipped for datasets with partial_success.

        Args:
            dataset: The dataset to filter
            combined_indices: Dictionary of combined indices to update after filtering

        Returns:
            tuple: (filtered_dataset, filtered_combined_indices)
                - filtered_dataset: The filtered dataset
                - filtered_combined_indices: The filtered combined indices
        """
        # Get tasks that have optimal trajectories
        tasks_with_optimal = set(combined_indices.get("optimal_by_task", {}).keys())

        # Get all tasks in the dataset
        all_tasks = dataset["task"]
        quality_labels = dataset["quality_label"]
        # Handle case where partial_success column might not exist
        if "partial_success" in dataset.column_names:
            partial_successes = dataset["partial_success"]
        else:
            partial_successes = [None] * len(dataset)

        # Identify trajectories to remove:
        # All trajectories from tasks that have no optimal trajectories
        indices_to_remove = set()
        tasks_removed = set()

        for idx, (task, _quality_label, partial_success) in enumerate(zip(all_tasks, quality_labels, partial_successes, strict=False)):
            if task is None:
                # Skip trajectories with None task
                continue

            # Skip filtering for trajectories with partial_success
            if partial_success is not None:
                continue

            if task not in tasks_with_optimal:
                # This task has no optimal trajectories
                # Remove all trajectories from this task (they're all suboptimal/failed with no optimal counterparts)
                indices_to_remove.add(idx)
                tasks_removed.add(task)

        if indices_to_remove:
            # Build keep_indices
            keep_indices = [i for i in range(len(dataset)) if i not in indices_to_remove]

            filtered_by_no_optimal = len(indices_to_remove)
            tasks_removed_count = len(tasks_removed)

            logger.info(
                f"Filtering out {filtered_by_no_optimal} trajectories from {tasks_removed_count} tasks "
                f"that have no optimal trajectories (only suboptimal/failed)"
            )

            # Filter dataset using select with keep_indices
            filtered_dataset = dataset.select(keep_indices)

            # Update combined_indices using the shared helper
            filtered_combined_indices = self._update_indices_after_filtering(combined_indices, keep_indices)
        else:
            # No filtering needed
            filtered_dataset = dataset
            filtered_combined_indices = combined_indices

        return filtered_dataset, filtered_combined_indices

    def _update_indices_after_filtering(
        self, combined_indices: dict[str, Any], keep_indices: list[int]
    ) -> dict[str, Any]:
        """Update combined_indices after filtering the dataset.

        Args:
            combined_indices: Dictionary of combined indices before filtering
            keep_indices: List of indices to keep (from the original dataset)

        Returns:
            dict: Updated combined_indices with remapped indices
        """
        # Create a mapping from old index to new index
        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}

        # Create a copy of combined_indices to avoid mutating the input
        filtered_combined_indices = {}

        # Filter all index lists and dicts
        for key in combined_indices:
            if isinstance(combined_indices[key], list):
                # Filter list indices
                filtered_combined_indices[key] = [old_to_new[idx] for idx in combined_indices[key] if idx in old_to_new]
            elif isinstance(combined_indices[key], dict):
                # Filter dict indices
                filtered_dict = {}
                for subkey, subindices in combined_indices[key].items():
                    # Handle nested dict structure (e.g., paired_human_robot_by_task has {"robot": [...], "human": [...]})
                    if isinstance(subindices, dict):
                        # This is a nested dict like {"robot": [...], "human": [...]}
                        filtered_nested_dict = {}
                        for nested_key, nested_list in subindices.items():
                            if isinstance(nested_list, list):
                                filtered_nested_list = [old_to_new[idx] for idx in nested_list if idx in old_to_new]
                                if filtered_nested_list:  # Only keep if there are remaining indices
                                    filtered_nested_dict[nested_key] = filtered_nested_list
                        # Only keep the task if it has at least one non-empty list (robot or human)
                        if filtered_nested_dict:
                            filtered_dict[subkey] = filtered_nested_dict
                    elif isinstance(subindices, list):
                        # Regular dict with list values (e.g., task_indices, source_indices)
                        filtered_indices = [old_to_new[idx] for idx in subindices if idx in old_to_new]
                        if filtered_indices:  # Only keep keys with remaining indices
                            filtered_dict[subkey] = filtered_indices
                filtered_combined_indices[key] = filtered_dict
            elif isinstance(combined_indices[key], set):
                # Filter set indices
                filtered_combined_indices[key] = {old_to_new[idx] for idx in combined_indices[key] if idx in old_to_new}
            else:
                # Keep other types as-is (e.g., strings, numbers)
                filtered_combined_indices[key] = combined_indices[key]

        return filtered_combined_indices

    # ------------------------------------------------------------------
    # Shared resample helpers for subclasses
    # ------------------------------------------------------------------
    def _record_resample_attempt(
        self, sample_type: str, strategy: str, sample_attempts: int, dataset_attempts: int
    ) -> None:
        if sample_type not in self._resample_attempt_stats:
            return

        self._resample_attempt_stats[sample_type][strategy].append(sample_attempts)
        self._resample_dataset_attempt_stats[sample_type][strategy].append(dataset_attempts)

    def _set_resample_attempts(self, sample, dataset_attempts: int):
        if sample is None:
            return None

        dataset_attempts = max(1, int(dataset_attempts))
        sample_attempts = int(getattr(sample, "resample_attempts", dataset_attempts))
        sample_attempts = max(1, sample_attempts)
        sample.resample_attempts = sample_attempts

        sample_type = getattr(sample, "sample_type", "unknown")
        strategy = str(getattr(sample, "data_gen_strategy", "unknown"))
        self._record_resample_attempt(sample_type, strategy, sample_attempts, dataset_attempts)

        return sample

    def get_resample_attempt_stats(self):
        return self._resample_attempt_stats

    def get_resample_dataset_attempt_stats(self):
        return self._resample_dataset_attempt_stats

    def _build_paired_human_robot_index(
        self, combined_indices: dict[str, Any], cached_is_robot: list[bool]
    ) -> dict[str, dict[str, list[int]]]:
        """Build paired_human_robot_by_task index from task_indices by checking is_robot field.

        This builds the index after concatenation by iterating through task_indices
        and checking the is_robot field for each trajectory. Only includes trajectories
        from PAIRED data sources.

        Args:
            combined_indices: Dictionary of combined indices
            cached_is_robot: List of is_robot flags for the concatenated dataset

        Returns:
            dict: paired_human_robot_by_task dictionary
        """
        paired_human_robot_by_task = {}

        # Filter indices for paired data sources
        paired_data_source_indices = set()
        for data_source in get_paired_ds():
            if data_source in combined_indices["source_indices"]:
                paired_data_source_indices.update(combined_indices["source_indices"][data_source])

        if not paired_data_source_indices:
            logger.debug("No paired data sources found, skipping paired index building")
            return {}

        # Build index from task_indices using cached is_robot field, but only for paired data sources
        for task, indices in combined_indices["task_indices"].items():
            # Filter to only paired data sources
            task_indices_paired = [idx for idx in indices if idx in paired_data_source_indices]

            if not task_indices_paired:
                continue

            paired_human_robot_by_task[task] = {"robot": [], "human": []}

            for idx in task_indices_paired:
                is_robot = cached_is_robot[idx] if idx < len(cached_is_robot) else True
                if is_robot:
                    paired_human_robot_by_task[task]["robot"].append(idx)
                else:
                    paired_human_robot_by_task[task]["human"].append(idx)

        # Count tasks with both robot and human trajectories
        tasks_with_pairs = [
            task for task, task_dict in paired_human_robot_by_task.items() if task_dict["robot"] and task_dict["human"]
        ]
        num_tasks_with_pairs = len(tasks_with_pairs)
        logger.debug(
            f"Built paired_human_robot_by_task index: {num_tasks_with_pairs} tasks with both robot and human trajectories (from paired data sources only)"
        )

        return paired_human_robot_by_task
