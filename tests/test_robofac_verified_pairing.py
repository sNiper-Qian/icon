import hashlib

import numpy as np
import pytest

from scripts.rebuild_robofac_verified_pairing import (
    activate_verified_parquet,
    encode_source,
    selected_ids,
    source_identity,
    validate_rows,
)
from scripts.repair_robofac_pairing import SourceRecord


def test_rejects_metadata_disagreeing_with_official_annotation():
    records = [SourceRecord("simulation_data/task/id.mp4", "pull block", "failure", "sim")]
    row = {
        "id": "one",
        "source_path": records[0].source_path,
        "task": "pull tool",
        "quality_label": "failure",
        "data_source": "sim",
    }
    with pytest.raises(ValueError, match="task mismatch"):
        validate_rows([row], records)
    row["task"] = "pull block"
    validate_rows([row], records)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_rows([row, row], records)


def test_source_identity_checks_lfs_and_real_content(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"example video bytes")
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    assert source_identity(tmp_path, "video.mp4")[1:] == (digest, 19)
    video.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize 19\n")
    assert source_identity(tmp_path, "video.mp4")[1:] == (digest, 19)
    with pytest.raises(ValueError, match="Unsafe"):
        source_identity(tmp_path, "../escape")


def test_selection_contains_queries_and_exact_contexts():
    assert selected_ids({"tasks": [{"trajectories": [{"id": "q", "context_trajectory_id": "c"}]}]}) == {"q", "c"}


def test_activation_backs_up_and_rejects_changed_input(tmp_path):
    original = tmp_path / "original.parquet"
    verified = tmp_path / "verified.parquet"
    original.write_bytes(b"old")
    verified.write_bytes(b"verified")
    expected = hashlib.sha256(b"old").hexdigest()
    backup = activate_verified_parquet(original, verified, expected)
    assert backup.read_bytes() == b"old"
    assert original.read_bytes() == b"verified"
    with pytest.raises(RuntimeError, match="changed"):
        activate_verified_parquet(original, verified, expected)


def test_legacy_ordering_repair_cannot_be_applied(monkeypatch):
    from types import SimpleNamespace

    from scripts import repair_robofac_pairing

    monkeypatch.setattr(repair_robofac_pairing, "_parse_args", lambda: SimpleNamespace(apply=True))
    with pytest.raises(RuntimeError, match="Ordering-based repair is unsafe"):
        repair_robofac_pairing.main()


def test_source_encoder_retains_endpoints_and_rgb(tmp_path):
    import imageio_ffmpeg

    source = tmp_path / "source.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(source), (64, 64), fps=10, codec="libx264", output_params=["-threads", "1", "-crf", "10"]
    )
    writer.send(None)
    for i in range(40):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :, 0] = 80 + i * 4
        writer.send(frame)
    writer.close()
    output = tmp_path / "encoded.mp4"
    count, indices, mae = encode_source(source, output)
    assert count == 40 and len(indices) == 32
    assert indices[0] == 0 and indices[-1] == 39
    assert mae < 5
    reader = imageio_ffmpeg.read_frames(str(output), pix_fmt="rgb24")
    next(reader)
    first = np.frombuffer(next(reader), np.uint8).reshape(240, 240, 3)
    reader.close()
    assert first[:, :, 0].mean() > 70
    assert first[:, :, 2].mean() < 5
