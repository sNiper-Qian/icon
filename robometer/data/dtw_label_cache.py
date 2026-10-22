"""Read and interpolate precomputed trajectory-level DTW progress labels."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np
from safetensors import safe_open


class DTWLabelCache:
    """In-memory index over a sharded DTW label cache.

    The cache stores labels at a small fixed set of endpoint-preserving frame
    indices.  Training trajectories can use arbitrary forward, reverse, or
    rewind frame sequences, so labels are interpolated at the exact selected
    source-frame indices when a sample is constructed.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        manifest_path = self.path / "manifest.json"
        config_path = self.path / "cache_config.json"
        index_path = self.path / "index.jsonl"
        for required in (manifest_path, config_path, index_path):
            if not required.is_file():
                raise FileNotFoundError(f"Incomplete DTW label cache; missing {required}")

        self.manifest = json.loads(manifest_path.read_text())
        self.config = json.loads(config_path.read_text())
        if not self.manifest.get("complete", False):
            raise RuntimeError(f"DTW label cache is not complete: {manifest_path}")
        if self.config.get("method") != "monotonic_smooth_dtw_expected_context_progress":
            raise ValueError(f"Unsupported DTW label method in {config_path}: {self.config.get('method')!r}")

        self.key_type = self.config.get("key_type", "trajectory")
        if self.key_type not in {"trajectory", "query_context"}:
            raise ValueError(f"Unsupported DTW label-cache key_type: {self.key_type!r}")
        self.pair_keyed = self.key_type == "query_context"

        self.num_labels = int(self.manifest["num_cached_labels"])
        self.num_frames = int(self.config["frames"])
        if self.num_labels < 1 or self.num_frames < 2:
            raise ValueError(f"Invalid DTW label-cache dimensions: labels={self.num_labels}, frames={self.num_frames}")

        self._label_positions: dict[str | tuple[str, str], int] = {}
        with index_path.open() as reader:
            for line_number, line in enumerate(reader, start=1):
                record = json.loads(line)
                trajectory_id = str(record["trajectory_id"])
                if self.pair_keyed:
                    context_trajectory_id = record.get("context_trajectory_id")
                    if context_trajectory_id is None:
                        raise ValueError(f"Pair-keyed DTW index is missing context_trajectory_id on line {line_number}")
                    key: str | tuple[str, str] = (trajectory_id, str(context_trajectory_id))
                else:
                    key = trajectory_id
                global_position = int(record["global_position"])
                if key in self._label_positions:
                    raise ValueError(f"Duplicate DTW label key {key!r} in {index_path}")
                if global_position < 0 or global_position >= self.num_labels:
                    raise ValueError(
                        f"Out-of-range global_position={global_position} on line {line_number} of {index_path}"
                    )
                self._label_positions[key] = global_position
        if len(self._label_positions) != self.num_labels:
            raise ValueError(f"DTW index contains {len(self._label_positions)} rows, expected {self.num_labels}")

        self._labels = np.empty((self.num_labels, self.num_frames), dtype=np.float32)
        self._frame_indices = np.empty((self.num_labels, self.num_frames), dtype=np.int32)
        self._source_lengths = np.empty(self.num_labels, dtype=np.int32)
        self._label_lengths = np.full(self.num_labels, self.num_frames, dtype=np.int32)
        populated = np.zeros(self.num_labels, dtype=np.bool_)

        shards = sorted(self.path.glob("rank_*/shard_*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No DTW label shards found below {self.path}")
        for shard_path in shards:
            with safe_open(str(shard_path), framework="np") as handle:
                keys = set(handle.keys())
                positions = handle.get_tensor("global_positions").astype(np.int64, copy=False)
                labels = handle.get_tensor("dtw_labels").astype(np.float32, copy=False)
                frame_indices = handle.get_tensor("frame_indices").astype(np.int32, copy=False)
                source_lengths = handle.get_tensor("source_lengths").astype(np.int32, copy=False)
                label_lengths = (
                    handle.get_tensor("label_lengths").astype(np.int32, copy=False)
                    if "label_lengths" in keys
                    else np.full(len(positions), self.num_frames, dtype=np.int32)
                )
            if labels.shape != (len(positions), self.num_frames):
                raise ValueError(f"Invalid dtw_labels shape {labels.shape} in {shard_path}")
            if (
                frame_indices.shape != labels.shape
                or source_lengths.shape != (len(positions),)
                or label_lengths.shape != (len(positions),)
            ):
                raise ValueError(f"Inconsistent DTW metadata shapes in {shard_path}")
            if np.any(label_lengths < 2) or np.any(label_lengths > self.num_frames):
                raise ValueError(f"Invalid label_lengths in {shard_path}")
            if populated[positions].any():
                raise ValueError(f"Duplicate global positions in DTW shard {shard_path}")
            self._labels[positions] = labels
            self._frame_indices[positions] = frame_indices
            self._source_lengths[positions] = source_lengths
            self._label_lengths[positions] = label_lengths
            populated[positions] = True

        if not populated.all():
            missing = np.flatnonzero(~populated)
            raise ValueError(f"DTW label cache is missing {len(missing)} rows; first missing position={missing[0]}")
        if not np.isfinite(self._labels).all():
            raise ValueError(f"DTW label cache contains non-finite values: {self.path}")

    def __len__(self) -> int:
        return self.num_labels

    def contains(self, trajectory_id: str | None, context_trajectory_id: str | None = None) -> bool:
        if trajectory_id is None:
            return False
        if self.pair_keyed:
            return (
                context_trajectory_id is not None
                and (str(trajectory_id), str(context_trajectory_id)) in self._label_positions
            )
        return str(trajectory_id) in self._label_positions

    def interpolate(
        self,
        trajectory_id: str,
        source_length: int,
        frame_indices: Sequence[int],
        context_trajectory_id: str | None = None,
    ) -> list[float] | None:
        """Return DTW progress at arbitrary source-frame indices.

        ``frame_indices`` need not be sorted, which intentionally supports
        reversed and rewound samples.  ``None`` denotes a trajectory not
        covered by the strict-matching cache.
        """
        if self.pair_keyed:
            if context_trajectory_id is None:
                return None
            key: str | tuple[str, str] = (str(trajectory_id), str(context_trajectory_id))
        else:
            key = str(trajectory_id)
        position = self._label_positions.get(key)
        if position is None:
            return None
        cached_source_length = int(self._source_lengths[position])
        source_length = int(source_length)
        if cached_source_length < 2 or source_length < 2:
            raise ValueError(
                f"DTW interpolation requires at least two source frames for trajectory {trajectory_id!r}; "
                f"cache={cached_source_length}, dataset={source_length}"
            )

        requested = np.asarray(frame_indices, dtype=np.int64)
        if requested.ndim != 1:
            raise ValueError(f"frame_indices must be one-dimensional, got shape {requested.shape}")
        if requested.size and (requested.min() < 0 or requested.max() >= source_length):
            raise IndexError(f"Frame index outside [0, {source_length - 1}] for trajectory {trajectory_id!r}")
        # Normalize positions so a cache produced from 64 processed frames can
        # also supervise the equivalent raw-backend trajectory capped at 32.
        requested_positions = requested.astype(np.float64) / (source_length - 1)
        label_length = int(self._label_lengths[position])
        cached_positions = self._frame_indices[position, :label_length].astype(np.float64) / (cached_source_length - 1)
        values = np.interp(
            requested_positions,
            cached_positions,
            self._labels[position, :label_length].astype(np.float64),
        )
        return values.astype(np.float32).tolist()


@cache
def _load_resolved_dtw_label_cache(resolved_path: str) -> DTWLabelCache:
    return DTWLabelCache(resolved_path)


def load_dtw_label_cache(path: str) -> DTWLabelCache:
    """Load one shared cache instance per process and resolved path."""
    resolved = str(Path(path).expanduser().resolve())
    return _load_resolved_dtw_label_cache(resolved)
