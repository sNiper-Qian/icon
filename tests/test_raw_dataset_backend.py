from pathlib import Path
from types import SimpleNamespace

import numpy as np
from datasets import Dataset, Value, concatenate_datasets

from robometer.data.datasets.base import BaseDataset
from robometer.data.datasets import raw_cache
from robometer.data.datasets.raw_cache import RawVideoFrames, load_raw_dataset_cache, resolve_raw_dataset_location
from robometer.data.samplers.base import RBMBaseSampler


def _make_raw_subset(tmp_path: Path):
    repository = tmp_path / "libero_rfm"
    subset = repository / "libero256_10"
    subset.mkdir(parents=True)
    video = subset / "batch_0000" / "trajectory_0000.mp4"
    video.parent.mkdir()
    video.write_bytes(b"test-video-placeholder")
    Dataset.from_dict(
        {
            "id": ["trajectory-0"],
            "task": ["pick up the cup"],
            "lang_vector": [[0.0, 1.0]],
            "data_source": ["libero256_10"],
            "frames": ["libero256_10/batch_0000/trajectory_0000.mp4"],
            "is_robot": [True],
            "quality_label": ["successful"],
            "preference_group_id": [None],
            "preference_rank": [None],
        }
    ).to_parquet(str(subset / "train-00000-of-00001.parquet"))
    return video


def test_resolve_raw_dataset_location_accepts_processed_cache_key(tmp_path):
    _make_raw_subset(tmp_path)

    location = resolve_raw_dataset_location("abraranwar_libero_rfm_libero256_10", tmp_path)

    assert location.repository_dir.name == "libero_rfm"
    assert location.subset_dir.name == "libero256_10"
    assert len(location.parquet_files) == 1


def test_raw_optional_metadata_schema_is_normalized_for_concatenation():
    integer_metadata = Dataset.from_dict(
        {
            "partial_success": [1],
            "preference_group_id": [None],
            "preference_rank": [None],
        }
    )
    float_metadata = Dataset.from_dict(
        {
            "partial_success": [0.5],
            "preference_group_id": ["group-1"],
            "preference_rank": [2],
        }
    )

    normalized = [
        raw_cache._normalize_raw_metadata_schema(dataset)
        for dataset in (integer_metadata, float_metadata)
    ]
    combined = concatenate_datasets(normalized)

    assert combined.features["partial_success"] == Value("float32")
    assert combined.features["preference_group_id"] == Value("string")
    assert combined.features["preference_rank"] == Value("int32")
    assert combined["partial_success"] == [1.0, 0.5]


def test_resolve_raw_dataset_location_supports_renamed_repository_alias(tmp_path):
    repository = tmp_path / "rfm_new_mit_franka_rfm_nowrist"
    subset = repository / "rfm_new_mit_franka_rfm_nowrist"
    subset.mkdir(parents=True)
    Dataset.from_dict({"id": ["trajectory-0"]}).to_parquet(subset / "train.parquet")

    location = resolve_raw_dataset_location(
        "jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm",
        tmp_path,
    )

    assert location.repository_dir == repository
    assert location.subset_dir == subset
    assert location.parquet_files == (subset / "train.parquet",)


def test_processed_cache_supports_renamed_repository_alias(tmp_path):
    cache_dir = (
        tmp_path
        / "jesbu1_rfm_new_mit_franka_rfm_nowrist_rfm_new_mit_franka_rfm_nowrist"
    )
    cache_dir.mkdir()
    (cache_dir / "dataset_info.json").write_text("{}")

    dataset = BaseDataset.__new__(BaseDataset)
    dataset.datasets = ["jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm"]

    available, missing = dataset._get_available_datasets(str(tmp_path))

    assert available == [
        (
            "jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm",
            str(cache_dir),
        )
    ]
    assert missing == []


def test_processed_cache_prefers_canonical_directory_over_alias(tmp_path):
    canonical_name = "jesbu1_rfm_new_mit_franka_rfm_rfm_new_mit_franka_rfm"
    canonical_dir = tmp_path / canonical_name
    canonical_dir.mkdir()
    (canonical_dir / "dataset_info.json").write_text("{}")

    alias_dir = (
        tmp_path
        / "jesbu1_rfm_new_mit_franka_rfm_nowrist_rfm_new_mit_franka_rfm_nowrist"
    )
    alias_dir.mkdir()
    (alias_dir / "dataset_info.json").write_text("{}")

    dataset = BaseDataset.__new__(BaseDataset)
    dataset.datasets = [canonical_name]

    available, missing = dataset._get_available_datasets(str(tmp_path))

    assert available == [(canonical_name, str(canonical_dir))]
    assert missing == []


def test_raw_metadata_and_indices_are_cached(monkeypatch, tmp_path):
    video = _make_raw_subset(tmp_path / "raw")
    cache_root = tmp_path / "cache"
    probe_calls = []

    def fake_probe(path):
        probe_calls.append(path)
        return 64

    monkeypatch.setattr(raw_cache, "_probe_video_frame_count", fake_probe)
    dataset, indices = load_raw_dataset_cache(
        "abraranwar_libero_rfm_libero256_10", tmp_path / "raw", cache_root, frame_cap=32, num_threads=2
    )

    assert probe_calls == [str(video)]
    assert dataset[0]["frames"] == str(video)
    assert dataset[0]["frames_shape"] == [32]
    assert dataset[0]["raw_num_frames"] == 64
    assert indices["optimal_by_task"]["pick up the cup"] == [0]

    monkeypatch.setattr(
        raw_cache,
        "_probe_video_frame_count",
        lambda _path: (_ for _ in ()).throw(AssertionError("valid metadata cache should be reused")),
    )
    cached_dataset, cached_indices = load_raw_dataset_cache(
        "abraranwar_libero_rfm_libero256_10", tmp_path / "raw", cache_root, frame_cap=32, num_threads=2
    )
    assert cached_dataset[0]["raw_num_frames"] == 64
    assert cached_indices == indices


def test_raw_video_frames_decode_only_selected_uniform_positions(monkeypatch):
    calls = []

    class FakeBatch:
        def __init__(self, indices):
            self.indices = indices

        def asnumpy(self):
            return np.asarray(self.indices, dtype=np.uint8).reshape(-1, 1, 1, 1)

    class FakeReader:
        def __init__(self, path, num_threads):
            assert path == "/raw/video.mp4"
            assert num_threads == 1

        def get_batch(self, indices):
            calls.append(indices)
            return FakeBatch(indices)

    monkeypatch.setattr(raw_cache.decord, "VideoReader", FakeReader)
    frames = RawVideoFrames("/raw/video.mp4", source_frame_count=64, frame_cap=32)

    decoded = frames[[0, 16, 31]]

    assert calls == [[0, 32, 62]]
    assert decoded[:, 0, 0, 0].tolist() == [0, 32, 62]


def test_sampler_accepts_raw_video_rows(monkeypatch):
    class FakeBatch:
        def __init__(self, indices):
            self.indices = indices

        def asnumpy(self):
            return np.stack([np.full((2, 2, 3), index, dtype=np.uint8) for index in self.indices])

    class FakeReader:
        def __init__(self, _path, num_threads):
            assert num_threads == 1

        def get_batch(self, indices):
            return FakeBatch(indices)

    monkeypatch.setattr(raw_cache.decord, "VideoReader", FakeReader)
    sampler = RBMBaseSampler.__new__(RBMBaseSampler)
    sampler.config = SimpleNamespace(
        dataset_backend="raw",
        raw_video_frame_cap=32,
        load_embeddings=False,
        max_frames=4,
        max_success=1.0,
        progress_pred_type="absolute_wrt_total_frames",
        predict_last_frame_partial_progress=False,
        progress_loss_type="l2",
        progress_discrete_bins=32,
    )
    sampler.dataset_success_cutoff_map = {}
    row = {
        "id": "trajectory-0",
        "task": "pick up the cup",
        "data_source": "libero256_10",
        "quality_label": "successful",
        "is_robot": True,
        "frames": "/raw/video.mp4",
        "raw_num_frames": 64,
    }

    trajectory = sampler._get_traj_from_data(row, frame_indices=[0, 8, 16, 31], pad_frames=False)

    assert trajectory.frames_shape == (4, 2, 2, 3)
    assert trajectory.frames[:, 0, 0, 0].tolist() == [0, 16, 32, 62]
    assert trajectory.target_progress == [0.03125, 0.28125, 0.53125, 1.0]

    long_prefix = sampler._get_traj_from_data(
        row, frame_indices=list(range(32)), pad_frames=False
    )

    assert long_prefix.frames_shape == (4, 2, 2, 3)
    assert long_prefix.frames[:, 0, 0, 0].tolist() == [0, 20, 42, 62]
    assert long_prefix.target_progress == [0.03125, 0.34375, 0.6875, 1.0]
