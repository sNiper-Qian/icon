import numpy as np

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
