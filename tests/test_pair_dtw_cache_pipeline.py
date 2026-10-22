import json

import numpy as np
import torch
from safetensors.torch import save_file

from robometer.data.dataset_types import PreferenceSample, Trajectory
from scripts.audit_training_dtw_pair_coverage import _audit_sample
from scripts.infer_rbm_pair_dtw_labels_from_cache import _embedding_ids, _load_pairs
from scripts.infer_rbm_pair_dtw_labels_from_mixed_cache import (
    _load_embedding_caches,
    _load_pairs as _load_mixed_pairs,
)
from scripts.plan_training_dtw_pairs import _write_manifest


def _trajectory(trajectory_id, task="task", quality_label="successful"):
    return Trajectory(
        id=trajectory_id,
        task=task,
        data_source="source",
        quality_label=quality_label,
        frames=np.zeros((2, 1), dtype=np.float32),
        frames_shape=(2, 1),
    )


def test_pair_planner_deduplicates_deterministic_sample_pairs(tmp_path):
    context = _trajectory("context")
    dataset = [
        PreferenceSample(
            chosen_trajectory=_trajectory("query-a"),
            rejected_trajectory=_trajectory("query-a"),
            context_trajectory=context,
        ),
        PreferenceSample(
            chosen_trajectory=_trajectory("query-a"),
            rejected_trajectory=_trajectory("query-b"),
            context_trajectory=context,
        ),
        PreferenceSample(
            chosen_trajectory=_trajectory("failed-a", quality_label="failure"),
            rejected_trajectory=_trajectory("failed-b", quality_label="failed"),
            context_trajectory=context,
        ),
    ]
    output = tmp_path / "pairs.jsonl"

    stats = _write_manifest(dataset, output, max_indices=None)
    records = [json.loads(line) for line in output.read_text().splitlines()]

    assert stats["pair_occurrences"] == 4
    assert stats["unique_pairs"] == 2
    assert records == [
        {
            "context_trajectory_id": "context",
            "first_sample_index": 0,
            "occurrences": 3,
            "trajectory_id": "query-a",
        },
        {
            "context_trajectory_id": "context",
            "first_sample_index": 1,
            "occurrences": 1,
            "trajectory_id": "query-b",
        },
    ]


def test_pair_inference_filters_pairs_missing_strict_embeddings(tmp_path):
    cache = tmp_path / "embeddings"
    cache.mkdir()
    (cache / "index.jsonl").write_text(
        "".join([
            json.dumps({"trajectory_id": "query-a", "dataset_index": 4}) + "\n",
            json.dumps({"trajectory_id": "context", "dataset_index": 9}) + "\n",
        ])
    )
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(
        "".join([
            json.dumps({
                "trajectory_id": "query-a",
                "context_trajectory_id": "context",
                "occurrences": 2,
            })
            + "\n",
            json.dumps({
                "trajectory_id": "missing-query",
                "context_trajectory_id": "context",
            })
            + "\n",
        ])
    )

    pairs, missing, digest = _load_pairs(manifest, _embedding_ids(cache))

    assert pairs == [("query-a", "context", 4, 9, 2)]
    assert missing == 1
    assert len(digest) == 64


def test_mixed_pair_inference_loads_fixed_and_short_all_frame_embeddings(tmp_path):
    caches = []
    for name, trajectory_id, frames in (("fixed", "context", 16), ("short", "query", 5)):
        cache = tmp_path / name
        shard = cache / f"frames_{frames:02d}" / "rank_00" / "shard_00000.safetensors"
        shard.parent.mkdir(parents=True)
        relative = str(shard.relative_to(cache))
        (cache / "manifest.json").write_text(json.dumps({"complete": True}))
        (cache / "index.jsonl").write_text(
            json.dumps({
                "trajectory_id": trajectory_id,
                "embedding_file": relative,
                "embedding_offset": 0,
            })
            + "\n"
        )
        save_file(
            {
                "embeddings": torch.randn(1, frames, 4),
                "frame_indices": torch.arange(frames, dtype=torch.int32).unsqueeze(0),
                "source_lengths": torch.tensor([frames], dtype=torch.int32),
            },
            str(shard),
        )
        caches.append(cache)

    tables, refs = _load_embedding_caches(caches)
    pair_manifest = tmp_path / "mixed-pairs.jsonl"
    pair_manifest.write_text(
        json.dumps({
            "trajectory_id": "query",
            "context_trajectory_id": "context",
            "occurrences": 3,
        })
        + "\n"
    )
    pairs, missing, _ = _load_mixed_pairs(pair_manifest, refs)

    assert set(tables) == {5, 16}
    assert refs["query"].frames == 5
    assert refs["context"].frames == 16
    assert pairs == [("query", "context", 3)]
    assert missing == 0


def test_fake_training_audit_classifies_allowed_fallbacks_and_pair_misses():
    context = _trajectory("context")
    partial = _trajectory("partial").model_copy(update={"partial_success": 0.5})
    sample = PreferenceSample(
        chosen_trajectory=_trajectory("cached"),
        rejected_trajectory=partial,
        context_trajectory=context,
    )

    counts, misses = _audit_sample(sample, {("cached", "context")})

    assert counts["pair_cache_hits"] == 1
    assert counts["acceptable_fractional_partial_success"] == 1
    assert counts["unacceptable_pair_cache_misses"] == 0
    assert misses == []

    missing_sample = sample.model_copy(update={"chosen_trajectory": _trajectory("missing")})
    counts, misses = _audit_sample(missing_sample, set())

    assert counts["unacceptable_pair_cache_misses"] == 1
    assert misses[0]["trajectory_id"] == "missing"

    failed_sample = sample.model_copy(update={"chosen_trajectory": _trajectory("failed", quality_label="failure")})
    counts, misses = _audit_sample(failed_sample, set())

    assert counts["acceptable_failed_query_cache_miss"] == 1
    assert counts["unacceptable_pair_cache_misses"] == 0
    assert misses == []
