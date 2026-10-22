import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from robometer.data.collators.rbm_heads import should_compute_progress
from robometer.data.dtw_label_cache import DTWLabelCache, load_dtw_label_cache
from robometer.data.samplers.base import RBMBaseSampler
from robometer.trainers.rbm_heads_trainer import _make_custom_eval_data_config


def _make_label_cache(tmp_path, *, pair_keyed=False, variable_lengths=False):
    root = tmp_path / "dtw_labels"
    shard_dir = root / "rank_00"
    shard_dir.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"complete": True, "num_cached_labels": 2}))
    cache_config = {
        "frames": 4,
        "method": "monotonic_smooth_dtw_expected_context_progress",
    }
    if pair_keyed:
        cache_config["key_type"] = "query_context"
    (root / "cache_config.json").write_text(json.dumps(cache_config))
    records = [
        {"trajectory_id": "trajectory-a", "global_position": 0},
        {"trajectory_id": "trajectory-b", "global_position": 1},
    ]
    if pair_keyed:
        records[0]["context_trajectory_id"] = "context-a"
        records[1]["context_trajectory_id"] = "context-b"
    (root / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    tensors = {
        "global_positions": torch.tensor([0, 1], dtype=torch.int64),
        "dtw_labels": torch.tensor([[0.0, 0.1, 0.7, 1.0], [0.0, 0.3, 0.8, 1.0]], dtype=torch.float32),
        "frame_indices": torch.tensor([[0, 2, 4, 6], [0, 2, 4, 6]], dtype=torch.int32),
        "source_lengths": torch.tensor([7, 7], dtype=torch.int32),
    }
    if variable_lengths:
        tensors["dtw_labels"][0, 3] = 99.0
        tensors["frame_indices"][0, 3] = 6
        tensors["label_lengths"] = torch.tensor([3, 4], dtype=torch.int32)
    save_file(tensors, str(shard_dir / "shard_00000.safetensors"))
    return root


def test_custom_eval_does_not_use_training_pair_dtw_cache():
    train_config = SimpleNamespace(
        progress_pred_type="dtw",
        dtw_label_cache_path="/training/id-pair-cache",
        dtw_pair_cache_require_hit=True,
    )

    eval_config = _make_custom_eval_data_config(train_config)

    assert eval_config.progress_pred_type == "absolute_wrt_total_frames"
    assert eval_config.dtw_label_cache_path is None
    assert eval_config.dtw_pair_cache_require_hit is False
    # The training config must remain strict and unchanged.
    assert train_config.progress_pred_type == "dtw"
    assert train_config.dtw_label_cache_path == "/training/id-pair-cache"
    assert train_config.dtw_pair_cache_require_hit is True


def test_dtw_cache_interpolates_arbitrary_frame_order(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path))

    assert cache.interpolate("trajectory-a", 7, [0, 1, 3, 6]) == pytest.approx([0.0, 0.05, 0.4, 1.0])
    assert cache.interpolate("trajectory-a", 7, [6, 4, 2, 0]) == pytest.approx([1.0, 0.7, 0.1, 0.0])
    assert cache.interpolate("trajectory-a", 7, [0, 4, 2, 6]) == pytest.approx([0.0, 0.7, 0.1, 1.0])
    assert cache.interpolate("not-cached", 7, [0, 6]) is None
    # Normalized temporal interpolation also supports a different backend cap.
    assert cache.interpolate("trajectory-a", 13, [0, 2, 6, 12]) == pytest.approx([0.0, 0.05, 0.4, 1.0])


def test_dtw_cache_ignores_variable_length_padding(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path, variable_lengths=True))

    assert cache.interpolate("trajectory-a", 7, [0, 2, 4, 6]) == pytest.approx([0.0, 0.1, 0.7, 0.7])


def test_dtw_cache_loader_shares_equivalent_resolved_paths(tmp_path, monkeypatch):
    root = _make_label_cache(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert load_dtw_label_cache("dtw_labels") is load_dtw_label_cache(str(root.resolve()))


def test_pair_keyed_cache_requires_the_matching_context(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path, pair_keyed=True))

    assert cache.pair_keyed is True
    assert cache.contains("trajectory-a", "context-a")
    assert not cache.contains("trajectory-a", "context-b")
    assert cache.interpolate("trajectory-a", 7, [0, 3, 6]) is None
    assert cache.interpolate("trajectory-a", 7, [0, 3, 6], context_trajectory_id="context-b") is None
    assert cache.interpolate("trajectory-a", 7, [0, 3, 6], context_trajectory_id="context-a") == pytest.approx([
        0.0,
        0.4,
        1.0,
    ])


def _sampler_with_cache(cache, *, cache_miss_policy="absolute", require_pair_hit=False):
    sampler = RBMBaseSampler.__new__(RBMBaseSampler)
    sampler.config = SimpleNamespace(
        load_embeddings=False,
        dataset_backend="processed",
        max_frames=4,
        max_success=1.0,
        progress_pred_type="dtw",
        dtw_cache_miss_policy=cache_miss_policy,
        dtw_pair_cache_require_hit=require_pair_hit,
        predict_last_frame_partial_progress=False,
        progress_loss_type="l2",
    )
    sampler.dataset_success_cutoff_map = {}
    sampler._dtw_label_cache = cache
    return sampler


def _trajectory(trajectory_id, *, partial_success=None, quality_label="successful"):
    return {
        "id": trajectory_id,
        "task": "test task",
        "lang_vector": [0.0],
        "data_source": "test_source",
        "quality_label": quality_label,
        "is_robot": True,
        "partial_success": partial_success,
        "frames": np.zeros((7, 2, 2, 3), dtype=np.uint8),
    }


def test_sampler_uses_dtw_targets_and_absolute_fallback_for_successful_cache_misses(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path))
    sampler = _sampler_with_cache(cache)

    cached = sampler._get_traj_from_data(_trajectory("trajectory-a"), frame_indices=[0, 1, 3, 6], pad_frames=False)
    assert cached.target_progress == pytest.approx([0.0, 0.05, 0.4, 1.0])
    assert cached.progress_label_valid is True
    assert cached.metadata["dtw_cache_hit"] is True

    missing = sampler._get_traj_from_data(_trajectory("not-cached"), frame_indices=[0, 2, 4, 6], pad_frames=False)
    assert missing.target_progress == pytest.approx([1 / 7, 3 / 7, 5 / 7, 1.0])
    assert missing.progress_label_valid is True
    assert missing.metadata["dtw_cache_hit"] is False
    assert should_compute_progress("successful", "subsample_task", "test_source", progress_label_valid=True) == 1.0


def test_full_success_annotation_uses_absolute_cache_miss_fallback(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path))
    sampler = _sampler_with_cache(cache)

    trajectory = sampler._get_traj_from_data(
        _trajectory("not-cached", partial_success=1.0),
        frame_indices=[0, 2, 4, 6],
        pad_frames=False,
    )

    assert trajectory.target_progress == pytest.approx([1 / 7, 3 / 7, 5 / 7, 1.0])
    assert trajectory.progress_label_valid is True
    assert trajectory.metadata["dtw_cache_hit"] is False
    assert (
        should_compute_progress(
            "successful",
            "subsample_task",
            "test_source",
            partial_success=1.0,
            progress_label_valid=trajectory.progress_label_valid,
        )
        == 1.0
    )


def test_mask_policy_and_negative_trajectories_disable_cache_miss_progress(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path))

    masked_sampler = _sampler_with_cache(cache, cache_miss_policy="mask")
    masked = masked_sampler._get_traj_from_data(_trajectory("not-cached"), frame_indices=[0, 2, 4, 6], pad_frames=False)
    assert masked.progress_label_valid is False

    fallback_sampler = _sampler_with_cache(cache)
    failed = fallback_sampler._get_traj_from_data(
        _trajectory("not-cached", quality_label="failure"),
        frame_indices=[0, 2, 4, 6],
        pad_frames=False,
    )
    assert failed.progress_label_valid is False


def test_fractional_partial_success_keeps_explicit_endpoint_label(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path))
    sampler = _sampler_with_cache(cache)

    trajectory = sampler._get_traj_from_data(
        _trajectory("trajectory-a", partial_success=0.5),
        frame_indices=[0, 2, 4, 6],
        pad_frames=False,
    )

    assert trajectory.target_progress == [0.0, 0.0, 0.0, 0.5]
    assert trajectory.progress_label_valid is True
    assert trajectory.metadata["dtw_cache_hit"] is False


def test_pair_keyed_sampler_defers_labels_until_context_is_known(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path, pair_keyed=True))
    sampler = _sampler_with_cache(cache, cache_miss_policy="mask")

    pending = sampler._get_traj_from_data(_trajectory("trajectory-a"), frame_indices=[0, 1, 3, 6], pad_frames=False)
    assert pending.metadata["dtw_pair_pending"] is True

    matched = sampler.apply_pair_dtw_label(pending, "context-a")
    assert matched.target_progress == pytest.approx([0.0, 0.05, 0.4, 1.0])
    assert matched.progress_label_valid is True
    assert matched.metadata["dtw_cache_hit"] is True

    missing = sampler.apply_pair_dtw_label(pending, "context-b")
    assert missing.progress_label_valid is False
    assert missing.metadata["dtw_cache_hit"] is False


def test_pair_keyed_sampler_strict_mode_allows_only_non_pair_fallbacks(tmp_path):
    cache = DTWLabelCache(_make_label_cache(tmp_path, pair_keyed=True))
    sampler = _sampler_with_cache(cache, require_pair_hit=True)
    pending = sampler._get_traj_from_data(_trajectory("trajectory-a"), frame_indices=[0, 1, 3, 6], pad_frames=False)

    with pytest.raises(RuntimeError, match="query='trajectory-a', context='missing-context'"):
        sampler.apply_pair_dtw_label(pending, "missing-context", "test task")

    no_context = sampler.apply_pair_dtw_label(pending, None, None)
    assert no_context.metadata["dtw_cache_hit"] is None
    assert no_context.metadata["dtw_fallback_reason"] == "no_context"

    failed_pending = sampler._get_traj_from_data(
        _trajectory("trajectory-a", quality_label="failure"),
        frame_indices=[0, 1, 3, 6],
        pad_frames=False,
    )
    assert sampler.apply_pair_dtw_label(failed_pending, None, None).progress_label_valid is False
    failed_with_context = sampler.apply_pair_dtw_label(failed_pending, "missing-context", "test task")
    assert failed_with_context.progress_label_valid is False
    assert failed_with_context.metadata["dtw_cache_hit"] is False
    assert failed_with_context.metadata["dtw_fallback_reason"] == "failed_query_cache_miss"

    different_task = sampler.apply_pair_dtw_label(pending, "missing-context", "different task")
    assert different_task.metadata["dtw_cache_hit"] is None
    assert different_task.metadata["dtw_fallback_reason"] == "different_task_zero_target"
