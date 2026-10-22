import pytest

from robometer.data.robofac_camera_views import VERIFIED_CAMERA_VIEWS
from scripts.render_robofac_checkpoint_comparison import filter_verified_camera_pairs, select_examples


def _row(monkeypatch, trajectory_id, quality, camera, context_camera=None):
    source = "simulation_data/success_data" if quality == "successful" else "simulation_data/simulation_data"
    path = f"simulation_data/{'success_data/' if quality == 'successful' else ''}Task/{trajectory_id}.mp4"
    context_path = f"simulation_data/success_data/Task/context_{trajectory_id}.mp4"
    for target, view in [(path, camera), (context_path, context_camera or camera)]:
        monkeypatch.setitem(VERIFIED_CAMERA_VIEWS, target, {"source_sha256": "a" * 64, "camera_group": view})
    return {
        "id": trajectory_id, "task": "task", "quality_label": quality, "data_source": source,
        "source_path": path, "source_sha256": "a" * 64, "video_path": f"/tmp/{trajectory_id}.mp4",
        "context_data_source": "simulation_data/success_data", "context_source_path": context_path,
        "context_source_sha256": "a" * 64,
    }


def test_renderer_drops_view_mismatch_and_unknown(monkeypatch):
    accepted = _row(monkeypatch, "match", "failure", "view_a")
    mismatch = _row(monkeypatch, "mismatch", "failure", "view_a", "view_b")
    unknown = dict(accepted, id="unknown", source_path="simulation_data/Task/unreviewed.mp4")
    rows = {row["id"]: row for row in [accepted, mismatch, unknown]}
    language, context, excluded = filter_verified_camera_pairs(rows, rows)
    assert set(language) == set(context) == {"match"}
    assert {row["id"] for row in excluded} == {"mismatch", "unknown"}


def test_comparison_queries_also_need_same_camera(monkeypatch):
    success = _row(monkeypatch, "success", "successful", "view_a")
    failure = _row(monkeypatch, "failure", "failure", "view_b")
    rows = {row["id"]: row for row in [success, failure]}
    # Each query/context pair matches, but a cross-quality comparison is invalid.
    language, context, excluded = filter_verified_camera_pairs(rows, rows)
    assert not excluded
    with pytest.raises(RuntimeError, match="Only 0 tasks"):
        select_examples(language, context, num_tasks=1, seed=42, require_same_camera=True)
    good_failure = _row(monkeypatch, "same_view_failure", "failure", "view_a")
    rows[good_failure["id"]] = good_failure
    assert select_examples(rows, rows, num_tasks=1, seed=42, require_same_camera=True) == [
        ("task", {"successful": "success", "failure": "same_view_failure"})
    ]


def test_renderer_rejects_legacy_unverified_inference(monkeypatch):
    row = _row(monkeypatch, "legacy", "failure", "view_a")
    row.pop("source_sha256")
    with pytest.raises(ValueError, match="requires verified source provenance"):
        filter_verified_camera_pairs({row["id"]: row}, {row["id"]: row})
