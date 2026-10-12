import json
import random
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from robometer.configs.experiment_configs import DataConfig
from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.dataset_types import PreferenceSample, ProgressSample, Trajectory
from robometer.data.datasets.base import camera_view_from_trajectory, has_same_source_and_view
from robometer.data.datasets.custom_eval import CustomEvalDataset
from robometer.data.datasets.rbm_data import RBMDataset, _tuple_random_state, random_offset_subsample_indices
from robometer.data.datasets.strategy_first_dataset import StrategyFirstDataset
from robometer.models.rbm import RBM


class _FixedOffsetRandom:
    def __init__(self, offset_fraction):
        self.offset_fraction = offset_fraction

    def random(self):
        return self.offset_fraction


@pytest.mark.parametrize("data_source", ["racer_train", "racer_val"])
def test_racer_camera_view_is_inferred_from_raw_trajectory_number(data_source):
    def item(number):
        return {
            "data_source": data_source,
            "frames_path": f"/datasets/racer_rfm/{data_source}/batch_0000/trajectory_{number:04d}.mp4",
            # The processed artifact does not encode Racer's camera and must not be used.
            "frames": f"/cache/frames/trajectory_uuid-{number}.npz",
        }

    assert camera_view_from_trajectory(item(906)) == "racer_view_0"
    assert camera_view_from_trajectory(item(907)) == "racer_view_1"
    assert camera_view_from_trajectory(item(908)) == "racer_view_2"
    assert has_same_source_and_view(item(906), item(909))
    assert not has_same_source_and_view(item(906), item(907))


def test_racer_camera_view_can_be_identified_from_path_when_source_is_missing():
    item = {"frames_path": "/datasets/racer_rfm/racer_val/batch_0000/trajectory_0907.mp4"}

    assert camera_view_from_trajectory(item) == "racer_view_1"


def test_generic_trajectory_filename_is_not_assumed_to_use_racer_layout():
    item = {
        "data_source": "another_dataset",
        "frames_path": "/datasets/another_dataset/trajectory_0907.mp4",
    }

    assert camera_view_from_trajectory(item) is None


def test_explicit_camera_suffix_still_takes_precedence():
    item = {
        "data_source": "racer_val",
        "frames_path": "/datasets/racer_val/clip@exterior.mp4",
    }

    assert camera_view_from_trajectory(item) == "exterior"


class _Dataset:
    def __init__(self, items):
        self.items = items

    def __getitem__(self, index):
        if isinstance(index, str):
            return [item[index] for item in self.items]
        return self.items[index]


class _TrajectoryLoader:
    def __init__(self):
        self.calls = []

    def _get_traj_from_data(self, item, frame_indices, pad_frames, truncate_to_max_frames):
        self.calls.append((item["id"], frame_indices, pad_frames, truncate_to_max_frames))
        frames = np.asarray(item["frames"])[frame_indices]
        return Trajectory(
            id=item["id"],
            task=item["task"],
            data_source=item["data_source"],
            quality_label=item["quality_label"],
            frames=frames,
            frames_shape=frames.shape,
        )


class _EvalSampler(_TrajectoryLoader):
    def __init__(self, sample):
        super().__init__()
        self.sample = sample

    def __getitem__(self, _index):
        return self.sample


def _trajectory(trajectory_id, task="pick cup"):
    frames = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    return Trajectory(
        id=trajectory_id,
        task=task,
        data_source="source-a",
        quality_label="successful",
        frames=frames,
        frames_shape=frames.shape,
    )


def _bare_context_dataset(items, task_indices, context_frames=4, dataset_class=RBMDataset):
    dataset = dataset_class.__new__(dataset_class)
    dataset.dataset = _Dataset(items)
    dataset._combined_indices = {
        "task_indices": task_indices,
        "quality_indices": {
            "successful": [idx for idx, item in enumerate(items) if item["quality_label"] == "successful"]
        },
    }
    dataset._cached_ids = [item["id"] for item in items]
    dataset.config = SimpleNamespace(context_frames=context_frames)
    dataset._context_random = random.Random(7)
    dataset.pref_sampler = _TrajectoryLoader()
    dataset.progress_sampler = None
    return dataset


def test_random_offset_subsampling_returns_fixed_count_with_random_phase():
    indices = random_offset_subsample_indices(11, 4, _FixedOffsetRandom(0.5))
    assert indices == [1, 4, 6, 9]
    assert len(indices) == 4


def test_context_sampling_repeats_frames_when_trajectory_is_short():
    indices = random_offset_subsample_indices(2, 4, _FixedOffsetRandom(0.0))
    assert indices == [0, 0, 1, 1]


def test_context_random_state_survives_json_round_trip():
    rng = random.Random(7)
    expected_state = rng.getstate()
    restored_state = _tuple_random_state(json.loads(json.dumps(expected_state)))
    restored_rng = random.Random()
    restored_rng.setstate(restored_state)
    assert restored_rng.random() == rng.random()


def test_strategy_first_context_random_state_survives_checkpoint_round_trip():
    dataset = StrategyFirstDataset.__new__(StrategyFirstDataset)
    dataset._local_random = random.Random(1)
    dataset._context_random = random.Random(2)
    dataset.pref_sampler = SimpleNamespace(_local_random=random.Random(3))
    dataset.progress_sampler = None

    state = json.loads(json.dumps(dataset.get_random_state()))
    expected = (
        dataset._local_random.random(),
        dataset._context_random.random(),
        dataset.pref_sampler._local_random.random(),
    )

    dataset.set_random_state(state)

    assert (
        dataset._local_random.random(),
        dataset._context_random.random(),
        dataset.pref_sampler._local_random.random(),
    ) == expected


@pytest.mark.parametrize("dataset_class", [RBMDataset, StrategyFirstDataset, CustomEvalDataset])
def test_language_conditioning_does_not_attach_or_replace_sample(dataset_class):
    dataset = dataset_class.__new__(dataset_class)
    dataset.config = SimpleNamespace(conditioning_mode="language")
    sample = object()

    def fail_if_called(self, _sample):
        raise AssertionError("language conditioning must not attempt to attach context")

    dataset._attach_context_trajectory = MethodType(fail_if_called, dataset)

    assert dataset._maybe_attach_context_trajectory(sample) is sample


def test_custom_eval_dataset_attaches_context_for_context_conditioning():
    items = [
        {"id": "target", "task": "pick cup", "data_source": "source-a", "quality_label": "successful"},
        {
            "id": "context",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "successful",
            "frames": np.zeros((8, 2, 2, 3), dtype=np.uint8),
            "frames_shape": (8, 2, 2, 3),
        },
    ]
    dataset = CustomEvalDataset.__new__(CustomEvalDataset)
    dataset.dataset = _Dataset(items)
    dataset._combined_indices = {
        "task_indices": {"pick cup": [0, 1]},
        "quality_indices": {"successful": [0, 1]},
    }
    dataset._cached_ids = ["target", "context"]
    dataset._context_random = random.Random(7)
    dataset.config = SimpleNamespace(conditioning_mode="language_context", context_frames=4)
    dataset.sampler = _EvalSampler(ProgressSample(trajectory=_trajectory("target")))

    result = dataset[0]

    assert result.context_trajectory.id == "context"
    assert result.context_trajectory.frames_shape[0] == 4


@pytest.mark.parametrize("dataset_class", [RBMDataset, StrategyFirstDataset])
def test_context_excludes_both_preference_trajectories_and_can_cross_sources(dataset_class):
    items = [
        {"id": "chosen", "task": "pick cup", "data_source": "source-a", "quality_label": "successful"},
        {"id": "rejected", "task": "pick cup", "data_source": "source-a", "quality_label": "failure"},
        {
            "id": "failed-context",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "failure",
            "frames": np.zeros((10, 2, 2, 3), dtype=np.uint8),
            "frames_shape": (10, 2, 2, 3),
        },
        {
            "id": "context",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "successful",
            "frames": np.zeros((10, 2, 2, 3), dtype=np.uint8),
            "frames_shape": (10, 2, 2, 3),
        },
    ]
    dataset = _bare_context_dataset(items, {"pick cup": [0, 1, 2, 3]}, dataset_class=dataset_class)
    sample = PreferenceSample(chosen_trajectory=_trajectory("chosen"), rejected_trajectory=_trajectory("rejected"))

    result = dataset._attach_context_trajectory(sample)

    assert result.context_trajectory.id == "context"
    assert result.context_trajectory.data_source == "source-b"
    context_id, indices, pad_frames, truncate = dataset.pref_sampler.calls[0]
    assert context_id == "context"
    assert len(indices) == 4
    assert pad_frames is False
    assert truncate is False


def test_context_can_require_same_data_source_and_camera_view():
    frames = np.zeros((10, 2, 2, 3), dtype=np.uint8)
    items = [
        {
            "id": "target",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "successful",
            "frames_path": "/dataset/episode_1/clip@exterior.mp4",
        },
        {
            "id": "wrong-view",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "successful",
            "frames_path": "/dataset/episode_2/clip@wrist.mp4",
            "frames": frames,
            "frames_shape": frames.shape,
        },
        {
            "id": "wrong-source",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "successful",
            "frames_path": "/dataset/episode_3/clip@exterior.mp4",
            "frames": frames,
            "frames_shape": frames.shape,
        },
        {
            "id": "context",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "successful",
            "frames_path": "/dataset/episode_4/clip@exterior.mp4",
            "frames": frames,
            "frames_shape": frames.shape,
        },
    ]
    dataset = _bare_context_dataset(items, {"pick cup": [0, 1, 2, 3]})
    dataset.config.require_same_source_and_view = True
    sample = ProgressSample(trajectory=_trajectory("target"))

    result = dataset._attach_context_trajectory(sample)

    assert result.context_trajectory.id == "context"
    assert result.context_trajectory.data_source == "source-a"


def test_missing_distinct_successful_context_falls_back_to_language_only():
    items = [
        {"id": "chosen", "task": "pick cup", "data_source": "source-a", "quality_label": "successful"},
        {"id": "rejected", "task": "pick cup", "data_source": "source-a", "quality_label": "failure"},
        {
            "id": "failed-context",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "failure",
            "frames": np.zeros((10, 2, 2, 3), dtype=np.uint8),
            "frames_shape": (10, 2, 2, 3),
        },
    ]
    dataset = _bare_context_dataset(items, {"pick cup": [0, 1, 2]})
    sample = PreferenceSample(chosen_trajectory=_trajectory("chosen"), rejected_trajectory=_trajectory("rejected"))

    result = dataset._attach_context_trajectory(sample)

    assert result.context_trajectory is None
    assert dataset.pref_sampler.calls == []

    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language_context"
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 0.0
    collator.inference = False
    assert collator._select_conditions(has_context=False) == (True, False)


def test_condition_dropout_never_drops_both(monkeypatch):
    draws = iter([0.0, 0.0, 0.25])
    monkeypatch.setattr(np.random, "random", lambda: next(draws))
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language_context"
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 1.0
    collator.inference = False

    use_language, use_context = collator._select_conditions(has_context=True)

    assert (use_language, use_context) == (True, False)


def test_context_only_conditioning_is_preserved_during_inference():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language_context"
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 0.0
    collator.inference = True

    assert collator._select_conditions(has_context=True) == (False, True)
    assert collator._select_conditions(has_context=False) == (True, False)


def test_language_mode_ignores_context_and_preserves_original_prompts():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language"
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 0.0
    collator.inference = False

    assert collator._select_conditions(has_context=True) == (True, False)
    assert collator._build_progress_prompt("pick cup", True, False) == (
        "The task for the robot is 'pick cup'. Given the trajectory video, predict the task progress at each frame, "
        "how far along the robot is towards completing the task, a float between 0 and 1, where 0 is the starting "
        "state and 1 is when the task is completed. If the robot is not performing the same task, predict 0 progress."
    )
    assert collator._build_preference_prompt("pick cup", True, False) == (
        "Given these two trajectories for the task 'pick cup', evaluate which one makes more progress towards the "
        "task. Return A for the first trajectory and B for the second trajectory."
    )
    collator.inference = True
    assert collator._select_conditions(has_context=True) == (True, False)


def test_context_images_do_not_create_progress_targets():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    content = []

    collator._add_vision_content_to_list(content, ["frame-1", "frame-2"], {}, add_progress_tokens=False)

    assert [entry["type"] for entry in content] == ["image", "image"]


def test_context_frames_are_excluded_from_multi_image_predictions():
    model = object.__new__(RBM)
    torch.nn.Module.__init__(model)
    model.progress_head = torch.nn.Identity()
    model.success_head = torch.nn.Identity()
    model.use_discrete_progress = False
    frame_embeddings = torch.tensor([[100.0], [101.0], [1.0], [2.0], [3.0], [4.0]])
    model._extract_hidden_states_from_token_pairs = MethodType(
        lambda self, hidden, input_ids: frame_embeddings, model
    )

    progress, _ = model._process_multi_image_frames(
        hidden_state=torch.zeros(1, 7, 1),
        input_ids=torch.tensor([[7, 7, 7, 7, 99, 7, 7]]),
        sample_type="preference",
        vision_start_token_id=7,
        vision_end_token_id=None,
        split_token_id=99,
        timing_raw={},
        context_frame_counts=torch.tensor([2]),
    )

    assert torch.equal(progress["A"], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(progress["B"], torch.tensor([[3.0, 4.0]]))


def test_zero_context_count_preserves_multi_image_predictions():
    model = object.__new__(RBM)
    torch.nn.Module.__init__(model)
    model.progress_head = torch.nn.Identity()
    model.success_head = torch.nn.Identity()
    model.use_discrete_progress = False
    frame_embeddings = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    model._extract_hidden_states_from_token_pairs = MethodType(
        lambda self, hidden, input_ids: frame_embeddings, model
    )
    args = {
        "hidden_state": torch.zeros(1, 5, 1),
        "input_ids": torch.tensor([[7, 7, 99, 7, 7]]),
        "sample_type": "preference",
        "vision_start_token_id": 7,
        "vision_end_token_id": None,
        "split_token_id": 99,
        "timing_raw": {},
    }

    without_context, _ = model._process_multi_image_frames(**args)
    with_zero_count, _ = model._process_multi_image_frames(**args, context_frame_counts=torch.tensor([0]))

    assert torch.equal(without_context["A"], with_zero_count["A"])
    assert torch.equal(without_context["B"], with_zero_count["B"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("language_condition_dropout_prob", -0.1),
        ("context_condition_dropout_prob", 1.1),
        ("context_frames", 0),
    ],
)
def test_context_configuration_validation(field, value):
    kwargs = {field: value}
    with pytest.raises(ValueError):
        DataConfig(**kwargs)
