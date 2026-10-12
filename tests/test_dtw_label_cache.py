import torch

from scripts.infer_rbm_dtw_labels_from_cache import (
    calibrate_successful_progress,
    infer_dtw_labels,
)


def test_calibrate_successful_progress_fixes_endpoints_and_monotonicity():
    raw = torch.tensor([[0.2, 0.5, 0.4, 0.8]])

    calibrated = calibrate_successful_progress(raw)

    torch.testing.assert_close(calibrated, torch.tensor([[0.0, 0.5, 0.5, 1.0]]))


def test_infer_dtw_labels_returns_finite_monotonic_progress():
    embeddings = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
    positions = torch.linspace(0.0, 1.0, 4).repeat(2, 1)

    result = infer_dtw_labels(
        embeddings,
        embeddings,
        positions,
        positions,
        softmax_temperature=0.1,
        sdtw_temperature=1.0,
        column_temperature=0.1,
        calibrate_endpoints=True,
    )

    assert result["dtw_labels"].shape == (2, 4)
    assert result["raw_dtw_labels"].shape == (2, 4)
    assert result["dtw_path_costs"].shape == (2,)
    assert torch.isfinite(result["dtw_labels"]).all()
    assert torch.all(result["dtw_labels"][:, 0] == 0.0)
    assert torch.all(result["dtw_labels"][:, -1] == 1.0)
    assert torch.all(torch.diff(result["dtw_labels"], dim=1) >= 0.0)
