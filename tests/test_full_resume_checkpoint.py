from types import SimpleNamespace

import pytest

from robometer.utils import save


@pytest.mark.parametrize("optimizer_name", ["optimizer.pt", "optimizer.bin"])
def test_validate_full_resume_checkpoint_accepts_complete_state(tmp_path, optimizer_name):
    (tmp_path / "trainer_state.json").write_text("{}")
    (tmp_path / "scheduler.pt").write_bytes(b"scheduler")
    (tmp_path / optimizer_name).write_bytes(b"optimizer")

    assert save.validate_full_resume_checkpoint(str(tmp_path)) is True


def test_validate_full_resume_checkpoint_accepts_sharded_optimizer_directory(tmp_path):
    (tmp_path / "trainer_state.json").write_text("{}")
    (tmp_path / "scheduler.pt").write_bytes(b"scheduler")
    (tmp_path / "optimizer_0").mkdir()

    assert save.validate_full_resume_checkpoint(str(tmp_path)) is True


def test_validate_full_resume_checkpoint_marks_model_only_checkpoint_incomplete(tmp_path):
    (tmp_path / "trainer_state.json").write_text("{}")

    assert save.validate_full_resume_checkpoint(str(tmp_path)) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ckpt-avg-5metrics=0.4771_step=2500", 2500),
        ("ckpt-eval_loss=-0.9906_step=3750", 3750),
        ("checkpoint-1750", 1750),
    ],
)
def test_infer_checkpoint_step(name, expected):
    assert save.infer_checkpoint_step(name) == expected


def test_custom_checkpoint_saves_training_state(monkeypatch, tmp_path):
    output_dir = tmp_path / "output"
    checkpoint_dir = tmp_path / "checkpoint"
    output_dir.mkdir()
    calls = []

    class FakeTrainer:
        model = SimpleNamespace(model=None)
        train_dataset = object()

        def is_world_process_zero(self):
            return True

        def save_model(self, path):
            calls.append(("model", path))

        def _save_optimizer_and_scheduler(self, path):
            calls.append(("optimizer_scheduler", path))

        def _save_scaler(self, path):
            calls.append(("scaler", path))

        def _save_rng_state(self, path):
            calls.append(("rng", path))

        def save_state(self):
            (output_dir / "trainer_state.json").write_text("{}")

    monkeypatch.setattr(save, "is_rank_0", lambda: True)
    monkeypatch.setattr(save.dist, "is_initialized", lambda: False)

    args = SimpleNamespace(
        output_dir=str(output_dir),
        should_save=True,
        save_only_model=False,
    )
    save._save_trainer_checkpoint_files(FakeTrainer(), args, str(checkpoint_dir))

    assert calls == [
        ("model", str(checkpoint_dir)),
        ("optimizer_scheduler", str(checkpoint_dir)),
        ("scaler", str(checkpoint_dir)),
        ("rng", str(checkpoint_dir)),
    ]
    assert (checkpoint_dir / "trainer_state.json").is_file()
