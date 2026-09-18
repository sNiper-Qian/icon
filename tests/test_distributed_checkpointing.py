from types import SimpleNamespace

from transformers import TrainerControl, TrainerState

from robometer.utils import save


def test_non_main_rank_participates_in_broadcast_checkpoint_plan(monkeypatch, tmp_path):
    callback = save.SaveBestCallback()
    callback._trainer = object()
    calls = []

    monkeypatch.setattr(callback, "_is_main_process", lambda trainer: False)
    monkeypatch.setattr(callback, "_cleanup_memory", lambda: None)
    monkeypatch.setattr(
        callback,
        "_save_checkpoint_files",
        lambda args, path, metrics, step: calls.append((path, metrics, step)),
    )
    monkeypatch.setattr(save.dist, "is_initialized", lambda: True)

    def broadcast_plan(container, src):
        assert src == 0
        container[0] = {"kind": "best", "path": str(tmp_path / "checkpoint")}

    monkeypatch.setattr(save.dist, "broadcast_object_list", broadcast_plan)

    control = TrainerControl()
    result = callback.on_evaluate(
        SimpleNamespace(output_dir=str(tmp_path)),
        TrainerState(global_step=250),
        control,
        metrics={},
    )

    assert result is control
    assert calls == [(str(tmp_path / "checkpoint"), None, 250)]
