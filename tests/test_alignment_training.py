import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import SequentialSampler
from transformers import Qwen2_5_VLConfig, TrainingArguments

from robometer.configs.experiment_configs import ExperimentConfig, ModelConfig
from robometer.data.collators.alignment import AlignmentBatchCollator, AlignmentImageAugmenter
from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.dataset_types import AlignmentSample, Trajectory
from robometer.data.datasets import alignment as alignment_dataset_module
from robometer.data.datasets.alignment import (
    AlignmentDataset,
    alignment_frame_count_range,
    endpoint_jittered_subsample_indices,
)
from robometer.models.rbm import RBM
from robometer.models.utils import ModelOutput
from robometer.trainers.alignment_augmentation import BatchedAlignmentPatchAugmenter
from robometer.trainers.alignment_losses import (
    AlignmentLossConfig,
    host_alignment_loss,
    smooth_dtw_probabilities,
    temporal_cycle_consistency_loss,
)
from robometer.trainers.alignment_trainer import AlignmentBatchFrameCountSampler
from robometer.trainers.tcc_only_loss import (
    TCCOnlyLoss,
    direct_correspondence_probabilities,
    tcc_only_alignment_loss,
)
from robometer.utils.setup_utils import setup_batch_collator


def _tiny_rbm_with_alignment_enabled(enabled: bool) -> RBM:
    base_model = nn.Linear(1, 1)
    base_model.dtype = torch.float32
    backbone_config = Qwen2_5_VLConfig(
        text_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
        }
    )
    model_config = ModelConfig(
        base_model_id="Qwen/Qwen2.5-VL-test",
        train_alignment_head=enabled,
        alignment_dim=4,
    )
    return RBM(
        config=backbone_config,
        processor=None,
        tokenizer=None,
        base_model=base_model,
        base_model_id=model_config.base_model_id,
        model_config=model_config,
    )


def test_original_rbm_path_does_not_construct_or_checkpoint_alignment_projection():
    model = _tiny_rbm_with_alignment_enabled(False)

    assert model.alignment_projection is None
    assert not any("alignment_projection" in key for key in model.state_dict())


def test_alignment_rbm_path_constructs_checkpointed_bias_free_projection():
    model = _tiny_rbm_with_alignment_enabled(True)

    assert model.alignment_projection.in_features == 8
    assert model.alignment_projection.out_features == 4
    assert model.alignment_projection.bias is None
    assert "alignment_projection.weight" in model.state_dict()


def test_original_trainer_still_selects_original_batch_collator():
    config = ExperimentConfig()
    config.trainer_cls = "rbm_heads"
    config.model.base_model_id = "Qwen/Qwen2.5-VL-test"
    # Alignment-only settings must be ignored even when globally enabled in config.yaml.
    config.data.alignment_image_augmentation = True

    collator = setup_batch_collator(SimpleNamespace(), None, config)

    assert type(collator) is RBMBatchCollator
    assert not hasattr(collator, "image_augmenter")


def test_alignment_language_option_is_forwarded_to_alignment_collator():
    config = ExperimentConfig()
    config.trainer_cls = "alignment"
    config.model.base_model_id = "Qwen/Qwen2.5-VL-test"
    config.model.model_type = "default"
    config.data.alignment_include_language = True

    collator = setup_batch_collator(SimpleNamespace(), None, config)

    assert type(collator) is AlignmentBatchCollator
    assert collator.alignment_include_language is True


def test_endpoint_jittered_sampling_is_fixed_ordered_and_endpoint_preserving():
    indices = endpoint_jittered_subsample_indices(101, 24, 0.15, random.Random(7))
    assert len(indices) == 24
    assert indices[0] == 0
    assert indices[-1] == 100
    assert indices == sorted(set(indices))


def test_endpoint_jittered_sampling_rejects_short_trajectories():
    with pytest.raises(ValueError, match="Cannot sample"):
        endpoint_jittered_subsample_indices(7, 8, 0.15, random.Random(0))


def test_alignment_frame_count_range_preserves_legacy_fixed_count():
    assert alignment_frame_count_range(SimpleNamespace(alignment_num_frames=24)) == (24, 24)


def test_alignment_frame_count_range_supports_variable_counts():
    config = SimpleNamespace(alignment_num_frames=24, alignment_min_frames=18, alignment_max_frames=32)
    assert alignment_frame_count_range(config) == (18, 32)


def test_alignment_batch_sampler_keeps_lengths_constant_across_ddp_ranks():
    sampler = AlignmentBatchFrameCountSampler(
        SequentialSampler(range(16)),
        batch_size=2,
        num_processes=2,
        frame_counts=tuple(range(18, 33)),
        seed=7,
    )

    sampled = list(sampler)
    # Two consecutive pre-sharding batches become one rank-0/rank-1 DDP step.
    for start in range(0, len(sampled), 4):
        counts = {entry[1:] for entry in sampled[start : start + 4]}
        assert len(counts) == 1
    assert all(18 <= count_a <= 32 and 18 <= count_b <= 32 for _, count_a, count_b in sampled)
    assert all(count_a != count_b for _, count_a, count_b in sampled)


class _Dataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        if isinstance(index, str):
            return [item[index] for item in self.items]
        return self.items[index]


def test_alignment_dataset_skips_singleton_tasks_and_returns_distinct_successes(monkeypatch):
    def item(trajectory_id, task, length):
        frames = np.arange(length, dtype=np.uint8).reshape(length, 1, 1, 1).repeat(3, axis=-1)
        return {
            "id": trajectory_id,
            "task": task,
            "frames": frames,
            "frames_shape": frames.shape,
            "data_source": "test",
            "quality_label": "successful",
            "is_robot": True,
            "partial_success": None,
            "metadata": {},
        }

    items = [item("a", "eligible", 8), item("b", "eligible", 11), item("c", "singleton", 9)]
    combined_indices = {
        "robot_trajectories": [0, 1, 2],
        "human_trajectories": [],
        "optimal_by_task": {"eligible": [0, 1], "singleton": [2]},
        "suboptimal_by_task": {},
        "quality_indices": {"successful": [0, 1, 2]},
        "task_indices": {"eligible": [0, 1], "singleton": [2]},
        "source_indices": {"test": [0, 1, 2]},
        "partial_success_indices": {},
        "paired_human_robot_by_task": {},
        "tasks_with_multiple_quality_labels": [],
    }

    def fake_base_init(self, config, is_evaluation=False, filter_quality_labels=None):
        assert filter_quality_labels == ["successful"]
        self.config = config
        self.is_evaluation = is_evaluation
        self.dataset = _Dataset(items)
        self._combined_indices = combined_indices
        self.dataset_success_cutoff_map = {}

    monkeypatch.setattr(alignment_dataset_module.BaseDataset, "__init__", fake_base_init)
    config = SimpleNamespace(
        seed=3,
        alignment_num_frames=5,
        alignment_min_frames=5,
        alignment_max_frames=7,
        alignment_frame_jitter=0.15,
        load_embeddings=False,
        max_success=1.0,
        max_frames=5,
        progress_pred_type="absolute_wrt_total_frames",
        predict_last_frame_partial_progress=False,
        progress_loss_type="l2",
        progress_discrete_bins=10,
    )

    dataset = AlignmentDataset(config)
    sample = dataset[0]

    assert set(dataset._eligible_by_task) == {"eligible"}
    assert sample.trajectory_a.id != sample.trajectory_b.id
    assert sample.trajectory_a.task == sample.trajectory_b.task == "eligible"
    assert sample.trajectory_a.quality_label == sample.trajectory_b.quality_label == "successful"
    sampled_lengths = (sample.trajectory_a.frames_shape[0], sample.trajectory_b.frames_shape[0])
    assert all(5 <= length <= 7 for length in sampled_lengths)
    assert sampled_lengths[0] != sampled_lengths[1]

    batch_scheduled_sample = dataset[(0, 5, 7)]
    assert batch_scheduled_sample.trajectory_a.frames_shape[0] == 5
    assert batch_scheduled_sample.trajectory_b.frames_shape[0] == 7
    for trajectory in (sample.trajectory_a, sample.trajectory_b):
        indices = trajectory.metadata["alignment_frame_indices"]
        assert indices[0] == 0
        assert indices[-1] == trajectory.metadata["alignment_source_length"] - 1

    evaluation_dataset = AlignmentDataset(config, is_evaluation=True)
    first_eval_sample = evaluation_dataset[0]
    repeated_eval_sample = evaluation_dataset[0]
    assert first_eval_sample.trajectory_b.id == repeated_eval_sample.trajectory_b.id
    assert first_eval_sample.trajectory_a.frames_shape == repeated_eval_sample.trajectory_a.frames_shape
    assert first_eval_sample.trajectory_b.frames_shape == repeated_eval_sample.trajectory_b.frames_shape
    assert first_eval_sample.trajectory_a.frames_shape[0] != first_eval_sample.trajectory_b.frames_shape[0]
    assert first_eval_sample.trajectory_a.metadata["alignment_is_evaluation"] is True
    assert first_eval_sample.trajectory_b.metadata["alignment_is_evaluation"] is True
    assert (
        first_eval_sample.trajectory_a.metadata["alignment_frame_indices"]
        == repeated_eval_sample.trajectory_a.metadata["alignment_frame_indices"]
    )
    assert (
        first_eval_sample.trajectory_b.metadata["alignment_frame_indices"]
        == repeated_eval_sample.trajectory_b.metadata["alignment_frame_indices"]
    )


def test_alignment_pair_can_require_same_source_and_camera_view(monkeypatch):
    def item(trajectory_id, source, view):
        frames = np.zeros((8, 1, 1, 3), dtype=np.uint8)
        return {
            "id": trajectory_id,
            "task": "pick cup",
            "frames": frames,
            "frames_path": f"/dataset/{trajectory_id}/clip@{view}.mp4",
            "frames_shape": frames.shape,
            "data_source": source,
            "quality_label": "successful",
            "is_robot": True,
            "partial_success": None,
            "metadata": {},
        }

    items = [
        item("a", "source-a", "exterior"),
        item("b", "source-a", "exterior"),
        item("wrong-view", "source-a", "wrist"),
        item("wrong-source", "source-b", "exterior"),
        item("unverified-robofac-a", "simulation_data/success_data", "unknown"),
        item("unverified-robofac-b", "simulation_data/success_data", "unknown"),
    ]
    indices = list(range(len(items)))
    combined_indices = {
        "robot_trajectories": indices,
        "human_trajectories": [],
        "optimal_by_task": {"pick cup": indices},
        "suboptimal_by_task": {},
        "quality_indices": {"successful": indices},
        "task_indices": {"pick cup": indices},
        "source_indices": {"source-a": [0, 1, 2], "source-b": [3]},
        "partial_success_indices": {},
        "paired_human_robot_by_task": {},
        "tasks_with_multiple_quality_labels": [],
    }

    def fake_base_init(self, config, is_evaluation=False, filter_quality_labels=None):
        self.config = config
        self.is_evaluation = is_evaluation
        self.dataset = _Dataset(items)
        self._combined_indices = combined_indices
        self.dataset_success_cutoff_map = {}

    monkeypatch.setattr(alignment_dataset_module.BaseDataset, "__init__", fake_base_init)
    config = SimpleNamespace(
        seed=3,
        alignment_num_frames=5,
        alignment_min_frames=5,
        alignment_max_frames=5,
        alignment_frame_jitter=0.0,
        require_same_source_and_view=True,
        load_embeddings=False,
        max_success=1.0,
        max_frames=5,
        progress_pred_type="absolute_wrt_total_frames",
        predict_last_frame_partial_progress=False,
        progress_loss_type="l2",
        progress_discrete_bins=10,
    )

    dataset = AlignmentDataset(config)
    assert len(dataset) == 2
    for index in range(len(dataset)):
        sample = dataset[index]
        assert {sample.trajectory_a.id, sample.trajectory_b.id} == {"a", "b"}
        assert sample.trajectory_a.data_source == sample.trajectory_b.data_source == "source-a"


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == "<|prog_token|>"
        return 99


def _alignment_trajectory(trajectory_id, task, metadata=None):
    frames = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    return Trajectory(
        id=trajectory_id,
        task=task,
        quality_label="successful",
        data_source="test",
        frames=frames,
        frames_shape=frames.shape,
        metadata=metadata,
    )


def test_alignment_image_augmenter_adds_clamped_float_range_noise():
    augmenter = AlignmentImageAugmenter(
        brightness=0.0,
        contrast=0.0,
        saturation=0.0,
        hue=0.0,
        crop_scale=(1.0, 1.0),
        crop_ratio=(1.0, 1.0),
        gaussian_blur_p=0.0,
        blur_sigma=(0.1, 1.0),
        grayscale_p=0.0,
        noise_p=1.0,
        noise_std=0.1,
    )
    image = convert_frames_to_pil_images(np.full((1, 16, 16, 3), 128, dtype=np.uint8))[0]
    torch.manual_seed(7)

    augmented = np.asarray(augmenter(image))

    assert augmented.shape == (16, 16, 3)
    assert augmented.dtype == np.uint8
    assert augmented.min() >= 0 and augmented.max() <= 255
    assert not np.array_equal(augmented, np.asarray(image))


def _batched_alignment_augmenter(**overrides):
    kwargs = {
        "patch_size": 4,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "brightness": 0.0,
        "contrast": 0.0,
        "saturation": 0.0,
        "hue": 0.0,
        "crop_scale": (1.0, 1.0),
        "crop_ratio": (1.0, 1.0),
        "gaussian_blur_p": 0.0,
        "blur_sigma": (0.1, 1.0),
        "grayscale_p": 0.0,
        "noise_p": 0.0,
        "noise_std": 0.0,
    }
    kwargs.update(overrides)
    return BatchedAlignmentPatchAugmenter(**kwargs)


def test_batched_alignment_augmentation_preserves_qwen_patch_layout_exactly():
    augmenter = _batched_alignment_augmenter()
    images = torch.rand(3, 3, 16, 16)

    packed = augmenter._pack_images(images, grid_h=4, grid_w=4)
    restored = augmenter._unpack_images(packed, grid_h=4, grid_w=4)

    torch.testing.assert_close(restored, images, rtol=0, atol=0)
    torch.testing.assert_close(augmenter._pack_images(restored, 4, 4), packed, rtol=0, atol=0)


def test_batched_alignment_augmentation_changes_training_pixels_independently():
    augmenter = _batched_alignment_augmenter(noise_p=1.0, noise_std=0.1)
    images = torch.full((3, 3, 16, 16), 0.5)
    packed = augmenter._pack_images((images - 0.5) / 0.5, grid_h=4, grid_w=4).reshape(-1, 96)
    grids = torch.tensor([[1, 4, 4]] * 3)
    torch.manual_seed(7)

    augmented = augmenter(packed, grids)

    assert augmented.shape == packed.shape
    assert torch.isfinite(augmented).all()
    assert not torch.equal(augmented, packed)
    chunks = augmented.reshape(3, 16, 96)
    assert not torch.equal(chunks[0], chunks[1])


def test_alignment_collator_builds_one_task_free_sequence_per_frame():
    collator = AlignmentBatchCollator.__new__(AlignmentBatchCollator)
    collator.processor = SimpleNamespace(tokenizer=_Tokenizer())
    collator.base_model_id = "Qwen/Qwen3-VL-4B-Instruct"
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    collator._prepare_frames_for_conversation = lambda frames, prefix: (frames, {})
    captured = []

    def fake_process(conversations):
        captured.extend(conversations)
        return {"input_ids": torch.tensor([[1, 99, 2]] * len(conversations))}

    collator._process_conversation = fake_process
    sample = AlignmentSample(
        trajectory_a=_alignment_trajectory("a", "SECRET TASK TEXT"),
        trajectory_b=_alignment_trajectory("b", "SECRET TASK TEXT"),
    )

    batch = collator([sample])

    assert batch["trajectory_lengths"].tolist() == [3, 3]
    torch.testing.assert_close(
        batch["trajectory_positions"],
        torch.tensor([0.0, 0.5, 1.0, 0.0, 0.5, 1.0]),
    )
    assert batch["trajectory_ids"] == ["a", "b"]
    assert len(captured) == 6
    assert "SECRET TASK TEXT" not in repr(captured)
    for conversation in captured:
        content = conversation[0]["content"]
        assert [entry["type"] for entry in content] == ["image", "text"]
        assert content[1]["text"] == "<|prog_token|>"


def test_alignment_collator_prepends_task_language_before_each_frame():
    collator = AlignmentBatchCollator.__new__(AlignmentBatchCollator)
    collator.processor = SimpleNamespace(tokenizer=_Tokenizer())
    collator.base_model_id = "Qwen/Qwen3-VL-4B-Instruct"
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    collator.alignment_include_language = True
    collator._prepare_frames_for_conversation = lambda frames, prefix: (frames, {})
    captured = []

    def fake_process(conversations):
        captured.extend(conversations)
        return {"input_ids": torch.tensor([[1, 99, 2]] * len(conversations))}

    collator._process_conversation = fake_process
    sample = AlignmentSample(
        trajectory_a=_alignment_trajectory("a", "put the cup on the plate"),
        trajectory_b=_alignment_trajectory("b", "put the cup on the plate"),
    )

    collator([sample])

    assert len(captured) == 6
    for conversation in captured:
        content = conversation[0]["content"]
        assert [entry["type"] for entry in content] == ["text", "image", "text"]
        assert content[0]["text"] == "The task for the robot is 'put the cup on the plate'."
        assert content[2]["text"] == "<|prog_token|>"


def test_alignment_collator_augments_training_frames_but_not_evaluation_frames():
    collator = AlignmentBatchCollator.__new__(AlignmentBatchCollator)
    collator.processor = SimpleNamespace(tokenizer=_Tokenizer())
    collator.base_model_id = "Qwen/Qwen3-VL-4B-Instruct"
    collator.use_multi_image = True
    collator.use_per_frame_progress_token = True
    collator.inference = False
    collator._prepare_frames_for_conversation = lambda frames, prefix: (frames, {})
    collator._process_conversation = lambda conversations: {
        "input_ids": torch.tensor([[1, 99, 2]] * len(conversations))
    }
    augmented_frames = []

    def record_augmentation(image):
        augmented_frames.append(image)
        return image

    collator.image_augmenter = record_augmentation
    training_sample = AlignmentSample(
        trajectory_a=_alignment_trajectory("train-a", "task", {"alignment_is_evaluation": False}),
        trajectory_b=_alignment_trajectory("train-b", "task", {"alignment_is_evaluation": False}),
    )
    collator([training_sample])
    assert len(augmented_frames) == 6

    augmented_frames.clear()
    evaluation_sample = AlignmentSample(
        trajectory_a=_alignment_trajectory("eval-a", "task", {"alignment_is_evaluation": True}),
        trajectory_b=_alignment_trajectory("eval-b", "task", {"alignment_is_evaluation": True}),
    )
    collator([evaluation_sample])
    assert not augmented_frames

    collator.inference = True
    collator([training_sample])
    assert not augmented_frames


def test_alignment_projection_uses_progress_token_hidden_state_without_progress_head():
    model = RBM.__new__(RBM)
    nn.Module.__init__(model)
    model.base_model_id = "Qwen/Qwen3-VL-4B-Instruct"
    model.processor = SimpleNamespace(tokenizer=_Tokenizer())
    model.alignment_projection = nn.Linear(6, 4, bias=False)
    with torch.no_grad():
        model.alignment_projection.weight.zero_()
        model.alignment_projection.weight[:, :4] = torch.eye(4)

    class _ForbiddenProgressHead(nn.Module):
        def forward(self, _inputs):
            raise AssertionError("The progress head must not run during alignment")

    model.progress_head = _ForbiddenProgressHead()
    hidden = torch.arange(2 * 5 * 6, dtype=torch.float32).reshape(2, 5, 6)
    input_ids = torch.tensor([[1, 99, 2, 0, 0], [1, 3, 99, 2, 0]])

    output = model._alignment_output(hidden, input_ids)

    assert output.alignment_embeddings.shape == (2, 4)
    selected_progress_states = torch.stack([hidden[0, 1], hidden[1, 2]])
    expected = F.normalize(model.alignment_projection(selected_progress_states), p=2, dim=-1)
    torch.testing.assert_close(output.alignment_embeddings, expected)


def test_smooth_dtw_supports_unequal_lengths_and_normalizes_rows():
    trajectory_a = torch.randn(5, 8)
    trajectory_b = torch.randn(7, 8)
    probabilities, path_cost = smooth_dtw_probabilities(trajectory_a, trajectory_b)
    assert probabilities.shape == (5, 7)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(5))
    assert torch.isfinite(path_cost)


def test_host_alignment_loss_is_symmetric_and_has_finite_gradients():
    trajectory_a = torch.randn(2, 5, 8, requires_grad=True)
    trajectory_b = torch.randn(2, 7, 8, requires_grad=True)
    config = AlignmentLossConfig()

    loss_ab, _ = host_alignment_loss(trajectory_a, trajectory_b, config)
    loss_ba, _ = host_alignment_loss(trajectory_b, trajectory_a, config)

    torch.testing.assert_close(loss_ab, loss_ba)
    loss_ab.backward()
    assert torch.isfinite(trajectory_a.grad).all()
    assert torch.isfinite(trajectory_b.grad).all()


def test_direct_correspondence_is_normalized_similarity_softmax():
    generator = torch.Generator().manual_seed(13)
    trajectory_a = torch.randn(2, 5, 8, generator=generator)
    trajectory_b = torch.randn(2, 7, 8, generator=generator)
    temperature = 0.17

    probabilities = direct_correspondence_probabilities(
        trajectory_a,
        trajectory_b,
        softmax_temperature=temperature,
    )
    normalized_a = F.normalize(trajectory_a.float(), p=2, dim=-1)
    normalized_b = F.normalize(trajectory_b.float(), p=2, dim=-1)
    similarity = -torch.cdist(normalized_a, normalized_b, p=2).square()
    expected = torch.softmax(similarity / temperature, dim=-1)

    torch.testing.assert_close(probabilities, expected)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2, 5))


def test_tcc_only_changes_only_correspondence_generation(monkeypatch):
    import robometer.trainers.alignment_losses as alignment_losses

    def _forbidden_dtw(*_args, **_kwargs):
        raise AssertionError("TCC-only loss must not call Smooth-DTW")

    monkeypatch.setattr(alignment_losses, "smooth_dtw_probabilities", _forbidden_dtw)
    generator = torch.Generator().manual_seed(17)
    trajectory_a = torch.randn(2, 5, 8, generator=generator, requires_grad=True)
    trajectory_b = torch.randn(2, 7, 8, generator=generator, requires_grad=True)
    config = AlignmentLossConfig(
        softmax_temperature=0.23,
        variance_weight=0.007,
        label_smoothing=0.13,
        variance_epsilon=3e-4,
    )

    probabilities_ab = direct_correspondence_probabilities(
        trajectory_a,
        trajectory_b,
        softmax_temperature=config.softmax_temperature,
    )
    probabilities_ba = direct_correspondence_probabilities(
        trajectory_b,
        trajectory_a,
        softmax_temperature=config.softmax_temperature,
    )
    expected_ab = temporal_cycle_consistency_loss(
        trajectory_a,
        trajectory_b,
        probabilities_ab,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    )
    expected_ba = temporal_cycle_consistency_loss(
        trajectory_b,
        trajectory_a,
        probabilities_ba,
        softmax_temperature=config.softmax_temperature,
        variance_weight=config.variance_weight,
        label_smoothing=config.label_smoothing,
        variance_epsilon=config.variance_epsilon,
        reduction="none",
    )

    loss, metrics = TCCOnlyLoss(config)(trajectory_a, trajectory_b)
    expected = (0.5 * (expected_ab + expected_ba)).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["alignment_tcc"], expected)
    assert not any("dtw" in name for name in metrics)

    reverse_loss, _ = tcc_only_alignment_loss(trajectory_b, trajectory_a, config)
    torch.testing.assert_close(loss, reverse_loss)
    loss.backward()
    assert torch.isfinite(trajectory_a.grad).all()
    assert torch.isfinite(trajectory_b.grad).all()


class _AlignmentEvalDataset(torch.utils.data.Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(11)
        self.samples = [
            {
                "trajectory_a": torch.randn(length_a, 8, generator=generator),
                "trajectory_b": torch.randn(length_b, 8, generator=generator),
            }
            for length_a, length_b in ((5, 7), (6, 9), (8, 5))
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class _AlignmentEvalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, features, sample_type):
        assert sample_type == "alignment"
        embeddings = F.normalize(features * self.scale, p=2, dim=-1)
        return ModelOutput(alignment_embeddings=embeddings), {}


def _alignment_eval_collator(samples):
    trajectories_a = [sample["trajectory_a"] for sample in samples]
    trajectories_b = [sample["trajectory_b"] for sample in samples]
    lengths = [trajectory.shape[0] for trajectory in trajectories_a + trajectories_b]
    return {
        "model_inputs": {"features": torch.cat(trajectories_a + trajectories_b)},
        "trajectory_lengths": torch.tensor(lengths),
        "trajectory_positions": torch.cat([torch.linspace(0.0, 1.0, length) for length in lengths]),
        "num_pairs": len(samples),
    }


def test_alignment_trainer_evaluation_reports_dataset_dtw_and_tcc(tmp_path):
    from robometer.trainers.alignment_trainer import AlignmentTrainer

    loss_config = AlignmentLossConfig()
    config = SimpleNamespace(
        loss=SimpleNamespace(
            alignment_softmax_temperature=loss_config.softmax_temperature,
            alignment_sdtw_temperature=loss_config.sdtw_temperature,
            alignment_column_temperature=loss_config.column_temperature,
            alignment_variance_weight=loss_config.variance_weight,
            alignment_label_smoothing=loss_config.label_smoothing,
            alignment_dtw_weight=loss_config.dtw_weight,
            alignment_variance_epsilon=loss_config.variance_epsilon,
        )
    )
    dataset = _AlignmentEvalDataset()
    trainer = AlignmentTrainer(
        model=_AlignmentEvalModel(),
        args=TrainingArguments(
            output_dir=str(tmp_path),
            per_device_eval_batch_size=2,
            report_to=[],
            remove_unused_columns=False,
            use_cpu=True,
        ),
        eval_dataset=dataset,
        data_collator=_alignment_eval_collator,
        config=config,
    )

    metrics = trainer.evaluate()
    expected = [
        host_alignment_loss(
            F.normalize(sample["trajectory_a"], p=2, dim=-1),
            F.normalize(sample["trajectory_b"], p=2, dim=-1),
            loss_config,
            trajectory_a_positions=torch.linspace(0.0, 1.0, sample["trajectory_a"].shape[0]),
            trajectory_b_positions=torch.linspace(0.0, 1.0, sample["trajectory_b"].shape[0]),
        )[1]
        for sample in dataset.samples
    ]

    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))
    for name in ("alignment_dtw", "alignment_tcc", "alignment_progress_pearson"):
        expected_mean = torch.stack([sample_metrics[name] for sample_metrics in expected]).mean()
        assert metrics[f"eval_{name}"] == pytest.approx(float(expected_mean), rel=1e-5)


def test_alignment_trainer_reports_separate_named_evaluation_datasets(tmp_path):
    from robometer.trainers.alignment_trainer import AlignmentTrainer

    loss_config = AlignmentLossConfig()
    config = SimpleNamespace(
        loss=SimpleNamespace(
            alignment_softmax_temperature=loss_config.softmax_temperature,
            alignment_sdtw_temperature=loss_config.sdtw_temperature,
            alignment_column_temperature=loss_config.column_temperature,
            alignment_variance_weight=loss_config.variance_weight,
            alignment_label_smoothing=loss_config.label_smoothing,
            alignment_dtw_weight=loss_config.dtw_weight,
            alignment_variance_epsilon=loss_config.variance_epsilon,
        )
    )
    datasets = {
        "rbm_1m_id": _AlignmentEvalDataset(),
        "rbm_1m_ood": _AlignmentEvalDataset(),
    }
    trainer = AlignmentTrainer(
        model=_AlignmentEvalModel(),
        args=TrainingArguments(
            output_dir=str(tmp_path),
            per_device_eval_batch_size=2,
            report_to=[],
            remove_unused_columns=False,
            use_cpu=True,
        ),
        eval_dataset=datasets,
        data_collator=_alignment_eval_collator,
        config=config,
    )

    metrics = trainer.evaluate()

    for split in datasets:
        for name in ("loss", "alignment_dtw", "alignment_tcc", "alignment_progress_pearson"):
            assert torch.isfinite(torch.tensor(metrics[f"eval_{split}_{name}"]))


def test_alignment_trainer_selects_tcc_only_and_omits_dtw_metrics(tmp_path):
    from robometer.trainers.alignment_trainer import AlignmentTrainer

    loss_config = AlignmentLossConfig()
    config = SimpleNamespace(
        loss=SimpleNamespace(
            alignment_loss_type="tcc_only",
            alignment_softmax_temperature=loss_config.softmax_temperature,
            alignment_sdtw_temperature=loss_config.sdtw_temperature,
            alignment_column_temperature=loss_config.column_temperature,
            alignment_variance_weight=loss_config.variance_weight,
            alignment_label_smoothing=loss_config.label_smoothing,
            alignment_dtw_weight=loss_config.dtw_weight,
            alignment_variance_epsilon=loss_config.variance_epsilon,
        )
    )
    dataset = _AlignmentEvalDataset()
    trainer = AlignmentTrainer(
        model=_AlignmentEvalModel(),
        args=TrainingArguments(
            output_dir=str(tmp_path),
            per_device_eval_batch_size=2,
            report_to=[],
            remove_unused_columns=False,
            use_cpu=True,
        ),
        eval_dataset=dataset,
        data_collator=_alignment_eval_collator,
        config=config,
    )

    metrics = trainer.evaluate()
    expected = [
        tcc_only_alignment_loss(
            F.normalize(sample["trajectory_a"], p=2, dim=-1),
            F.normalize(sample["trajectory_b"], p=2, dim=-1),
            loss_config,
            trajectory_a_positions=torch.linspace(0.0, 1.0, sample["trajectory_a"].shape[0]),
            trajectory_b_positions=torch.linspace(0.0, 1.0, sample["trajectory_b"].shape[0]),
        )[1]
        for sample in dataset.samples
    ]

    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))
    for name in ("alignment_tcc", "alignment_progress_pearson"):
        expected_mean = torch.stack([sample_metrics[name] for sample_metrics in expected]).mean()
        assert metrics[f"eval_{name}"] == pytest.approx(float(expected_mean), rel=1e-5)
    assert not any("dtw" in name for name in metrics)
