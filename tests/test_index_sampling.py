import json
import random
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.dataset_types import ProgressSample, Trajectory
from robometer.data.datasets.rbm_data import RBMDataset
from robometer.data.index_sampling import derive_index_seed
from robometer.utils import setup_utils
from robometer.utils.save import _save_exact_resume_state, restore_exact_resume_state


def _progress_sample(value: float) -> ProgressSample:
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)
    return ProgressSample(
        trajectory=Trajectory(
            id=str(value),
            task="test",
            frames=frames,
            frames_shape=frames.shape,
            target_progress=[value],
        )
    )


def _bare_index_dataset() -> RBMDataset:
    dataset = RBMDataset.__new__(RBMDataset)
    dataset.data_len = 8
    dataset.max_samples = None
    dataset._index_sampling_seed = 17
    dataset._local_random = random.Random()
    dataset._context_random = random.Random()
    dataset._alignment_random = None
    dataset.pref_sampler = SimpleNamespace(_local_random=random.Random())
    dataset.progress_sampler = SimpleNamespace(_local_random=random.Random())

    def generate(self, _index):
        value = (
            random.random()
            + float(np.random.random())
            + self._local_random.random()
            + self._context_random.random()
            + self.pref_sampler._local_random.random()
        )
        return _progress_sample(value)

    dataset._generate_sample_for_index = MethodType(generate, dataset)
    return dataset


def test_dataset_sample_is_a_pure_function_of_index_and_preserves_global_rng():
    dataset = _bare_index_dataset()
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    first = dataset[3]
    random.random()
    np.random.random()
    second = dataset[3]
    different = dataset[4]

    assert first.trajectory.id == second.trajectory.id
    assert first.trajectory.target_progress == second.trajectory.target_progress
    assert first.sample_index == 3
    assert first.sample_seed == derive_index_seed(17, 3)
    assert different.trajectory.id != first.trajectory.id

    # Compare the next values to RNGs restored from the snapshots taken before
    # the first indexed sample (accounting for the explicit draws above).
    expected_python = random.Random()
    expected_python.setstate(python_state)
    expected_python.random()
    expected_numpy = np.random.RandomState()
    expected_numpy.set_state(numpy_state)
    expected_numpy.random_sample()
    assert random.random() == expected_python.random()
    assert np.random.random() == expected_numpy.random_sample()


def test_collator_random_choices_are_stable_per_sample_index():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language_context"
    collator.language_condition_dropout_prob = 0.5
    collator.context_condition_dropout_prob = 0.5
    collator.inference = False
    sample = _progress_sample(0.5).model_copy(update={"sample_index": 9, "sample_seed": 12345})

    first_rng = collator._sample_rng(sample, "condition-dropout")
    second_rng = collator._sample_rng(sample, "condition-dropout")
    assert collator._select_conditions(True, first_rng) == collator._select_conditions(True, second_rng)
    np.testing.assert_array_equal(
        collator._sample_rng(sample, "progress-frame-shuffle").permutation(20),
        collator._sample_rng(sample, "progress-frame-shuffle").permutation(20),
    )


class _SamplingDataset:
    def __init__(self, state):
        self.state = state

    def set_sampling_state(self, state):
        if state != self.state:
            raise ValueError("dataset mismatch")

    def get_sampling_state(self):
        return self.state


def _fake_trainer(dataset_state, batch_size=4, effective_batch_size=None):
    args = SimpleNamespace(
        world_size=2,
        per_device_train_batch_size=batch_size,
        train_batch_size=effective_batch_size or batch_size,
        gradient_accumulation_steps=2,
        dataloader_drop_last=False,
        group_by_length=False,
        ignore_data_skip=False,
        seed=42,
        data_seed=42,
        max_steps=100,
        num_train_epochs=1.0,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        warmup_ratio=0.1,
    )
    return SimpleNamespace(
        args=args,
        state=SimpleNamespace(global_step=0),
        train_dataset=_SamplingDataset(dataset_state),
    )


def test_exact_resume_manifest_validates_data_stream_geometry(tmp_path):
    dataset_state = {"mode": "index", "version": 1, "length": 100}
    runtime = {
        "global_step": 25,
        "world_size": 2,
        "per_device_train_batch_size": 4,
        "train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "dataloader_drop_last": False,
        "group_by_length": False,
        "ignore_data_skip": False,
        "seed": 42,
        "data_seed": 42,
        "max_steps": 100,
        "num_train_epochs": 1.0,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0,
        "warmup_ratio": 0.1,
    }
    (tmp_path / "exact_resume_state.json").write_text(
        json.dumps({"format_version": 1, "dataset": dataset_state, "runtime": runtime})
    )
    (tmp_path / "trainer_state.json").write_text(json.dumps({"global_step": 25}))
    (tmp_path / "rng_state_0.pth").touch()

    assert restore_exact_resume_state(_fake_trainer(dataset_state), str(tmp_path)) is True
    with pytest.raises(ValueError, match="per_device_train_batch_size"):
        restore_exact_resume_state(_fake_trainer(dataset_state, batch_size=8), str(tmp_path))
    with pytest.raises(ValueError, match="train_batch_size"):
        restore_exact_resume_state(
            _fake_trainer(dataset_state, effective_batch_size=8),
            str(tmp_path),
        )


def test_checkpoint_writes_exact_resume_manifest(tmp_path):
    trainer = _fake_trainer({"mode": "index", "version": 1, "length": 100})
    trainer.state.global_step = 25

    _save_exact_resume_state(trainer, str(tmp_path))

    state = json.loads((tmp_path / "exact_resume_state.json").read_text())
    assert state["dataset"]["mode"] == "index"
    assert state["runtime"]["global_step"] == 25


def test_setup_dataset_does_not_wrap_training_dataset(monkeypatch):
    created = object()

    def fake_dataset(**_kwargs):
        return created

    monkeypatch.setattr(setup_utils, "StrategyFirstDataset", fake_dataset)
    config = SimpleNamespace(dataset_type="strategy_first", seed=42)

    assert setup_utils.setup_dataset(config, is_eval=False) is created
