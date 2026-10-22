from dataset_upload.generate_hf_dataset import get_trajectory_video_paths


def test_source_keyed_video_path_does_not_depend_on_enumeration():
    trajectory = {"output_video_key": "abc12345deadbeef"}

    first = get_trajectory_video_paths(1, trajectory, "/tmp/output", "robofac")
    regrouped = get_trajectory_video_paths(9999, trajectory, "/tmp/output", "robofac")

    assert first == regrouped
    assert first[1] == "robofac/videos/trajectory_abc12345deadbeef.mp4"


def test_legacy_video_path_remains_enumeration_based():
    full, relative = get_trajectory_video_paths(1234, {}, "/tmp/output", "legacy")

    assert relative == "legacy/batch_0001/trajectory_1234.mp4"
    assert full == "/tmp/output/legacy/batch_0001/trajectory_1234.mp4"
