import errno
import builtins
import json

import numpy as np
import pytest

from robometer.data.datasets import helpers


def test_load_frames_from_path_preserves_npz_loading(tmp_path):
    frames = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    archive = tmp_path / "frames.npz"
    np.savez_compressed(archive, frames=frames, shape=frames.shape)

    loaded = helpers.load_frames_from_path(str(archive), video_frame_cap=2)

    np.testing.assert_array_equal(loaded, frames)


def test_load_frames_from_path_uniformly_caps_raw_video(monkeypatch, tmp_path):
    video = tmp_path / "trajectory.mp4"
    video.write_bytes(b"video-placeholder")
    calls = []

    class FakeBatch:
        def __init__(self, indices):
            self.indices = indices

        def asnumpy(self):
            return np.asarray(self.indices, dtype=np.uint8).reshape(-1, 1, 1, 1)

    class FakeReader:
        def __init__(self, path, num_threads):
            assert path == str(video)
            assert num_threads == 1

        def __len__(self):
            return 64

        def get_batch(self, indices):
            calls.append(indices)
            return FakeBatch(indices)

    monkeypatch.setattr(helpers.decord, "VideoReader", FakeReader)

    loaded = helpers.load_frames_from_path(str(video), video_frame_cap=32)

    assert calls == [list(range(0, 64, 2))]
    assert loaded[:, 0, 0, 0].tolist() == list(range(0, 64, 2))


def test_load_frames_from_npz_retries_transient_io_errors(monkeypatch, tmp_path):
    frames = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    archive = tmp_path / "frames.npz"
    np.savez_compressed(archive, frames=frames, shape=frames.shape)
    real_load = np.load
    attempts = []
    delays = []

    def flaky_load(*args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError(errno.EIO, "transient shared-filesystem error")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(helpers.np, "load", flaky_load)
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    loaded = helpers.load_frames_from_npz(str(archive))

    np.testing.assert_array_equal(loaded, frames)
    assert len(attempts) == 3
    assert delays == [0.25, 0.5]


def test_load_frames_from_npz_ignores_transient_exists_false_negative(monkeypatch, tmp_path):
    frames = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    archive = tmp_path / "frames.npz"
    np.savez_compressed(archive, frames=frames, shape=frames.shape)
    real_exists = helpers.os.path.exists

    def false_negative_exists(path):
        if str(path) == str(archive):
            return False
        return real_exists(path)

    monkeypatch.setattr(helpers.os.path, "exists", false_negative_exists)

    loaded = helpers.load_frames_from_npz(str(archive))

    np.testing.assert_array_equal(loaded, frames)


def test_load_frames_from_npz_retries_transient_enoent(monkeypatch, tmp_path):
    frames = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    archive = tmp_path / "frames.npz"
    np.savez_compressed(archive, frames=frames, shape=frames.shape)
    real_load = np.load
    attempts = []
    delays = []

    def flaky_load(*args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise FileNotFoundError(errno.ENOENT, "transient metadata miss", str(archive))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(helpers.np, "load", flaky_load)
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    loaded = helpers.load_frames_from_npz(str(archive))

    np.testing.assert_array_equal(loaded, frames)
    assert len(attempts) == 3
    assert delays == [0.25, 0.5]


def test_load_frames_from_npz_fails_after_transient_retries(monkeypatch, tmp_path):
    archive = tmp_path / "frames.npz"
    archive.write_bytes(b"placeholder")
    attempts = []
    delays = []

    def always_fails(*args, **kwargs):
        attempts.append(1)
        raise OSError(errno.EIO, "persistent shared-filesystem error")

    monkeypatch.setattr(helpers.np, "load", always_fails)
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match="persistent shared-filesystem error") as exc_info:
        helpers.load_frames_from_npz(str(archive))

    assert isinstance(exc_info.value.__cause__, OSError)
    assert len(attempts) == helpers._NPZ_LOAD_MAX_ATTEMPTS
    assert delays == [0.25, 0.5, 1.0]


def test_load_frames_from_npz_does_not_retry_corrupt_archive(monkeypatch, tmp_path):
    archive = tmp_path / "frames.npz"
    archive.write_bytes(b"not-an-npz")
    delays = []
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    with pytest.raises(RuntimeError):
        helpers.load_frames_from_npz(str(archive))

    assert delays == []


def test_load_json_metadata_retries_transient_io_errors(monkeypatch, tmp_path):
    metadata = tmp_path / "dataset_info.json"
    metadata.write_text(json.dumps({"total_trajectories": 12}))
    real_open = builtins.open
    attempts = []
    delays = []

    def flaky_open(path, *args, **kwargs):
        if str(path) == str(metadata):
            attempts.append(1)
            if len(attempts) < 3:
                raise OSError(errno.EIO, "transient metadata error")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    loaded = helpers.load_json_with_retries(str(metadata))

    assert loaded == {"total_trajectories": 12}
    assert len(attempts) == 3
    assert delays == [0.25, 0.5]


def test_listdir_metadata_retries_transient_io_errors(monkeypatch, tmp_path):
    real_listdir = helpers.os.listdir
    attempts = []
    delays = []

    def flaky_listdir(path):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError(errno.ESTALE, "stale shared-filesystem handle")
        return real_listdir(path)

    monkeypatch.setattr(helpers.os, "listdir", flaky_listdir)
    monkeypatch.setattr(helpers.time, "sleep", delays.append)

    assert helpers.listdir_with_retries(str(tmp_path)) == []
    assert len(attempts) == 2
    assert delays == [0.25]
