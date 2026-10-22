import json
import random
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from robometer.configs.experiment_configs import DataConfig
from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.dataset_types import PreferenceSample, ProgressSample, Trajectory
from robometer.data.datasets.base import (
    camera_view_from_trajectory,
    context_source_and_view,
    has_same_source_and_view,
)
from robometer.data.datasets.custom_eval import CustomEvalDataset
from robometer.data.datasets.rbm_data import RBMDataset, _tuple_random_state, evenly_spaced_subsample_indices
from robometer.data.datasets.strategy_first_dataset import StrategyFirstDataset
from robometer.models.rbm import RBM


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


def test_robofac_unknown_cameras_do_not_match_even_in_same_environment():
    successful = {
        "data_source": "simulation_data/success_data",
        "source_path": "simulation_data/success_data/PlugCharger-v1/stack_error/success.mp4",
        "frames_path": "/cache/trajectory_success.mp4",
    }
    failure = {
        "data_source": "simulation_data/simulation_data",
        "source_path": "simulation_data/PlugCharger-v1/align_view0_position_offset/failure.mp4",
        "frames_path": "/cache/trajectory_failure.mp4",
    }
    other_environment = {
        "data_source": "simulation_data/simulation_data",
        "source_path": "simulation_data/PickCube-v1/view0/failure.mp4",
        "frames_path": "/cache/trajectory_other.mp4",
    }

    assert context_source_and_view(successful) is None
    assert context_source_and_view(failure) is None
    assert not has_same_source_and_view(successful, successful.copy())
    assert not has_same_source_and_view(successful, failure)
    assert not has_same_source_and_view(successful, other_environment)
    missing_source = {key: value for key, value in successful.items() if key != "data_source"}
    assert context_source_and_view(missing_source) is None
    assert not has_same_source_and_view(missing_source, missing_source.copy())


def test_robofac_matching_requires_reviewed_source_hash_and_camera(monkeypatch):
    from robometer.data.robofac_camera_views import VERIFIED_CAMERA_VIEWS

    def row(name, source, view):
        path = f"simulation_data/{'success_data/' if source.endswith('success_data') else ''}Task/{name}.mp4"
        monkeypatch.setitem(VERIFIED_CAMERA_VIEWS, path, {"source_sha256": "a" * 64, "camera_group": view})
        return {"data_source": source, "source_path": path, "source_sha256": "a" * 64}

    success = row("s", "simulation_data/success_data", "camera_a")
    same = row("f1", "simulation_data/simulation_data", "camera_a")
    other = row("f2", "simulation_data/simulation_data", "camera_b")
    assert has_same_source_and_view(success, same)
    assert camera_view_from_trajectory(success) == "camera_a"
    assert not has_same_source_and_view(success, other)
    assert not has_same_source_and_view(success, dict(same, source_sha256="b" * 64))
    assert not has_same_source_and_view(success, dict(same, source_sha256=None))


def test_robofac_real_world_failure_does_not_match_simulation_success():
    successful = {
        "data_source": "simulation_data/success_data",
        "source_path": "simulation_data/success_data/PullCube-block/stack_error/success.mp4",
    }
    real_failure = {
        "data_source": "realworld_data/so100_pull_cube_error",
        "source_path": "realworld_data/so100_pull_cube_error/videos/chunk-000/camera/episode.mp4",
    }

    assert not has_same_source_and_view(successful, real_failure)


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


def test_even_subsampling_deterministically_spans_trajectory_endpoints():
    indices = evenly_spaced_subsample_indices(11, 4)
    assert indices == [0, 3, 7, 10]
    assert len(indices) == 4


def test_context_sampling_repeats_frames_when_trajectory_is_short():
    indices = evenly_spaced_subsample_indices(2, 4)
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


def test_custom_eval_strict_context_filter_excludes_unmatchable_trajectories():
    items = [
        {
            "id": "eligible-query",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "failure",
            "frames_path": "/data/query/clip@exterior.mp4",
        },
        {
            "id": "successful-context",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "successful",
            "frames_path": "/data/context/clip@exterior.mp4",
        },
        {
            "id": "wrong-view-query",
            "task": "pick cup",
            "data_source": "source-a",
            "quality_label": "failure",
            "frames_path": "/data/query/clip@wrist.mp4",
        },
        {
            "id": "wrong-source-query",
            "task": "pick cup",
            "data_source": "source-b",
            "quality_label": "failure",
            "frames_path": "/data/query/clip@exterior.mp4",
        },
    ]
    dataset = CustomEvalDataset.__new__(CustomEvalDataset)
    dataset.dataset = _Dataset(items)
    dataset.config = SimpleNamespace(require_same_source_and_view=True)
    dataset._combined_indices = {
        "robot_trajectories": [0, 1, 2, 3],
        "quality_indices": {"successful": [1]},
    }

    dataset._restrict_to_context_eligible_trajectories()

    assert dataset._combined_indices["robot_trajectories"] == [0]
    assert dataset.context_eligibility_counts == {"total": 4, "eligible": 1, "excluded": 3}


def test_custom_eval_trajectory_sharding_is_deterministic_and_strided():
    dataset = CustomEvalDataset.__new__(CustomEvalDataset)
    dataset._combined_indices = {
        "robot_trajectories": [10, 11, 12, 13, 14, 15, 16],
        "quality_indices": {"successful": [10, 12, 14, 16]},
    }

    dataset._restrict_to_trajectory_shard(shard_index=1, num_shards=3)

    assert dataset._combined_indices["robot_trajectories"] == [11, 14]
    assert dataset._combined_indices["quality_indices"] == {"successful": [10, 12, 14, 16]}


def test_robofac_eval_never_groups_two_unknown_views():
    items = [
        {"id": str(i), "task": "pick cup", "data_source": "simulation_data/success_data",
         "source_path": f"simulation_data/success_data/Task/stack_error/{i}.mp4", "quality_label": "successful"}
        for i in range(2)
    ]
    dataset = CustomEvalDataset.__new__(CustomEvalDataset)
    dataset.dataset = _Dataset(items)
    dataset.config = SimpleNamespace(require_same_source_and_view=True)
    dataset._combined_indices = {"robot_trajectories": [0, 1], "quality_indices": {"successful": [0, 1]}}
    dataset._restrict_to_context_eligible_trajectories()
    assert dataset._combined_indices["robot_trajectories"] == []
    assert dataset.context_eligibility_counts["excluded"] == 2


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


@pytest.mark.parametrize("inference", [False, True])
def test_language_can_be_forced_when_context_is_used(inference):
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.conditioning_mode = "language_context"
    collator.include_language_with_context = True
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 0.0
    collator.inference = inference

    assert collator._select_conditions(has_context=True) == (True, True)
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


def test_context_images_can_receive_unsupervised_progress_tokens():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    content = []

    collator._add_vision_content_to_list(content, ["frame-1", "frame-2"], {}, add_progress_tokens=True)

    assert [entry["type"] for entry in content] == ["image", "text", "image", "text"]
    assert [entry["text"] for entry in content if entry["type"] == "text"] == [
        "<|prog_token|>",
        "<|prog_token|>",
    ]


def test_progress_collator_records_context_progress_tokens_separately():
    collator = RBMBatchCollator.__new__(RBMBatchCollator)
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    collator.add_context_progress_tokens = True
    collator.conditioning_mode = "language_context"
    collator.language_condition_dropout_prob = 1.0
    collator.context_condition_dropout_prob = 0.0
    collator.shuffle_progress_frames = False
    collator.inference = True
    captured = {}

    collator._prepare_frames_for_conversation = MethodType(
        lambda self, frames, prefix: (frames, {}),
        collator,
    )

    def record_conversation(self, conversations, add_generation_prompt=False):
        captured["conversations"] = conversations
        return {}

    collator._process_conversation = MethodType(record_conversation, collator)
    sample = ProgressSample(
        trajectory=_trajectory("query"),
        context_trajectory=_trajectory("context"),
    )

    batch = collator._process_progress_batch([sample])

    assert torch.equal(batch["context_frame_counts"], torch.tensor([2], dtype=torch.int32))
    assert torch.equal(batch["context_progress_token_counts"], torch.tensor([2], dtype=torch.int32))
    content = captured["conversations"][0][0]["content"]
    assert sum(entry.get("text") == "<|prog_token|>" for entry in content) == 4


@pytest.mark.parametrize("sample_type", ["progress", "preference"])
def test_context_progress_token_states_are_excluded_from_prediction_heads(sample_type):
    model = object.__new__(RBM)
    torch.nn.Module.__init__(model)
    model.progress_head = torch.nn.Identity()
    model.success_head = torch.nn.Identity()
    model.preference_head = torch.nn.Identity()
    model.use_discrete_progress = False
    model.base_model_id = "Qwen/Qwen3-VL-4B-Instruct"

    class Tokenizer:
        @staticmethod
        def convert_tokens_to_ids(token):
            return {"<|prog_token|>": 99, "<|split_token|>": 88, "<|pref_token|>": 77}[token]

    model.processor = SimpleNamespace(tokenizer=Tokenizer())

    if sample_type == "progress":
        # Context progress tokens at positions 1 and 3; query tokens at 5 and 7.
        input_ids = torch.tensor([[0, 99, 0, 99, 0, 99, 0, 99, 0]])
    else:
        # Context at 1/3, trajectory A at 5/7, the structural split at 8,
        # and a deliberately longer trajectory B at 10/12/14.
        input_ids = torch.tensor([[0, 99, 0, 99, 0, 99, 0, 99, 88, 0, 99, 0, 99, 0, 99, 77]])
    hidden_state = torch.arange(input_ids.shape[1], dtype=torch.float32).reshape(1, -1, 1)

    progress, success, _ = model._process_token_extraction(
        hidden_state=hidden_state,
        input_ids=input_ids,
        sample_type=sample_type,
        context_progress_token_counts=torch.tensor([2]),
    )

    assert torch.equal(progress["A"], torch.tensor([[5.0, 7.0]]))
    assert torch.equal(success["A"], torch.tensor([[5.0, 7.0]]))
    if sample_type == "preference":
        assert torch.equal(progress["B"], torch.tensor([[10.0, 12.0, 14.0]]))
        assert torch.equal(success["B"], torch.tensor([[10.0, 12.0, 14.0]]))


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
        ("add_context_progress_tokens", True),
        ("dtw_cache_miss_policy", "invalid"),
    ],
)
def test_context_configuration_validation(field, value):
    kwargs = {field: value}
    with pytest.raises(ValueError):
        DataConfig(**kwargs)
