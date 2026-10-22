from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from robometer.data.text_embedding_cache import TextEmbeddingCache, save_text_embedding_cache
from robometer.data.collators.qwen_vision_t5 import QwenVisionT5BatchCollator
from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.models.qwen_vision_t5_causal import (
    QwenVisionT5CausalBlock,
    QwenVisionT5CausalConfig,
    QwenVisionT5CausalRBM,
)


class _FakeTokenizer:
    token_ids = {
        "<|vision_start|>": 10,
        "<|vision_end|>": 11,
        "<|split_token|>": 12,
        "<|pref_token|>": 13,
    }

    def convert_tokens_to_ids(self, token):
        return self.token_ids[token]


class _FakeVisionEncoder(nn.Module):
    spatial_merge_size = 1

    def __init__(self, hidden_size):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
        self.hidden_size = hidden_size

    def forward(self, pixel_values, grid_thw):
        return pixel_values, []


class _FakeDinoImageProcessor:
    def __init__(self):
        self.images = None

    def __call__(self, images, return_tensors):
        self.images = images
        assert return_tensors == "pt"
        return {"pixel_values": torch.arange(len(images), dtype=torch.float32)[:, None]}


def _tiny_config(**kwargs):
    values = {
        "vision_output_dim": 8,
        "text_hidden_size": 6,
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "dropout": 0.0,
        "progress_loss_type": "discrete",
        "progress_discrete_bins": 5,
    }
    values.update(kwargs)
    return QwenVisionT5CausalConfig(**values)


def test_text_embedding_cache_round_trip(tmp_path):
    path = tmp_path / "text.safetensors"
    embeddings = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    save_text_embedding_cache(
        path,
        ["task a", "task b"],
        embeddings,
        mask,
        model_id="test-t5",
        model_revision=None,
        max_length=4,
    )
    cache = TextEmbeddingCache(
        path,
        expected_model_id="test-t5",
        expected_max_length=4,
        expected_hidden_size=6,
    )
    selected_embeddings, selected_mask = cache.lookup(["task b", "task a"])
    torch.testing.assert_close(selected_embeddings[0], embeddings[1])
    torch.testing.assert_close(selected_mask[1], mask[0])


def test_fusion_block_is_causal_over_visual_tokens():
    torch.manual_seed(0)
    block = QwenVisionT5CausalBlock(_tiny_config()).eval()
    visual = torch.randn(1, 5, 8)
    changed = visual.clone()
    changed[:, -1] += 100
    language = torch.randn(1, 3, 8)
    visual_mask = torch.ones(1, 5, dtype=torch.bool)
    language_mask = torch.ones(1, 3, dtype=torch.bool)
    temporal_positions = torch.tensor([[0, 0, 1, 1, 2]])

    original_output = block(visual, language, visual_mask, language_mask, temporal_positions)
    changed_output = block(changed, language, visual_mask, language_mask, temporal_positions)
    torch.testing.assert_close(original_output[:, :-1], changed_output[:, :-1], atol=1e-5, rtol=1e-5)


def test_model_keeps_all_vision_tokens_and_predicts_once_per_frame():
    torch.manual_seed(0)
    config = _tiny_config()
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    ).eval()

    # Two images, each with two unresampled Qwen vision tokens.
    input_ids = torch.tensor([[10, 20, 20, 11, 10, 20, 20, 11, 0]])
    image_grid_thw = torch.tensor([[1, 1, 2], [1, 1, 2]])
    pixel_values = torch.randn(4, 8)
    text_embeddings = torch.randn(1, 4, 6)
    text_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)

    output, _ = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        text_embeddings=text_embeddings,
        text_attention_mask=text_mask,
        sample_type="progress",
        context_frame_counts=torch.tensor([0]),
    )
    assert output.hidden_states.shape[1] == 6  # 4 patch tokens + 2 progress tokens
    assert output.progress_logits["A"].shape == (1, 2, 5)
    assert output.success_logits["A"].shape == (1, 2)
    assert output.progress_logits["B"] is None


def test_dinov3_mode_keeps_patch_tokens_and_drops_cls_and_registers():
    torch.manual_seed(4)
    vision_config = DINOv3ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_register_tokens=2,
    )
    vision_encoder = DINOv3ViTModel(vision_config)
    config = _tiny_config(vision_encoder_type="dinov3")
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=vision_encoder,
        model_config=model_config,
    ).eval()

    output, _ = model(
        input_ids=torch.tensor([[10, 20, 11, 10, 20, 11]]),
        pixel_values=torch.randn(2, 3, 32, 32),
        image_grid_thw=None,
        text_embeddings=torch.randn(1, 4, 6),
        text_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        sample_type="progress",
        context_frame_counts=torch.tensor([0]),
    )
    # Each 32x32 image has four 16x16 patch tokens. CLS/register tokens are excluded.
    assert output.hidden_states.shape == (1, 10, 8)
    assert output.progress_logits["A"].shape == (1, 2, 5)


def test_dinov3_collator_replaces_qwen_pixels_without_reordering_images(monkeypatch):
    qwen_pixels = torch.ones(2, 7)
    monkeypatch.setattr(
        RBMBatchCollator,
        "_process_conversation",
        lambda self, conversations, add_generation_prompt=False: {"pixel_values": qwen_pixels},
    )
    image_processor = _FakeDinoImageProcessor()
    collator = QwenVisionT5BatchCollator.__new__(QwenVisionT5BatchCollator)
    collator.vision_encoder_type = "dinov3"
    collator.vision_image_processor = image_processor
    images = [object(), object(), object()]
    conversations = [
        [{"content": [{"type": "text", "text": "task"}, {"type": "image", "image": images[0]}]}],
        [{"content": [{"type": "image", "image": images[1]}, {"type": "image", "image": images[2]}]}],
    ]
    result = collator._process_conversation(conversations)
    assert image_processor.images == images
    torch.testing.assert_close(result["pixel_values"], torch.tensor([[0.0], [1.0], [2.0]]))


def test_future_frame_does_not_change_earlier_progress():
    torch.manual_seed(1)
    config = _tiny_config()
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    ).eval()
    kwargs = {
        "input_ids": torch.tensor([[10, 20, 20, 11, 10, 20, 20, 11]]),
        "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 2]]),
        "text_embeddings": torch.randn(1, 4, 6),
        "text_attention_mask": torch.ones(1, 4, dtype=torch.bool),
        "sample_type": "progress",
        "context_frame_counts": torch.tensor([0]),
    }
    pixels = torch.randn(4, 8)
    changed_pixels = pixels.clone()
    changed_pixels[2:] += 50
    original, _ = model(pixel_values=pixels, **kwargs)
    changed, _ = model(pixel_values=changed_pixels, **kwargs)
    torch.testing.assert_close(
        original.progress_logits["A"][:, 0],
        changed.progress_logits["A"][:, 0],
        atol=1e-5,
        rtol=1e-5,
    )


def test_preference_splits_trajectories_and_context_has_no_progress_token():
    torch.manual_seed(3)
    config = _tiny_config()
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    ).eval()
    # Context frame, trajectory A frame, split, trajectory B frame, preference token.
    input_ids = torch.tensor([[10, 20, 11, 10, 20, 11, 12, 10, 20, 11, 13]])
    output, _ = model(
        input_ids=input_ids,
        pixel_values=torch.randn(3, 8),
        image_grid_thw=torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
        text_embeddings=torch.randn(1, 3, 6),
        text_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        sample_type="preference",
        context_frame_counts=torch.tensor([1]),
    )
    assert output.progress_logits["A"].shape == (1, 1, 5)
    assert output.progress_logits["B"].shape == (1, 1, 5)
    assert output.pref_logits.shape == (1, 1)
    # 3 vision tokens + A/B progress + split + preference. Context gets no progress token.
    assert output.hidden_states.shape[1] == 7


def test_context_progress_token_is_added_but_not_supervised():
    torch.manual_seed(3)
    config = _tiny_config()
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    ).eval()
    input_ids = torch.tensor([[10, 20, 11, 10, 20, 11, 12, 10, 20, 11, 13]])
    output, _ = model(
        input_ids=input_ids,
        pixel_values=torch.randn(3, 8),
        image_grid_thw=torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
        text_embeddings=torch.randn(1, 3, 6),
        text_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        sample_type="preference",
        context_frame_counts=torch.tensor([1]),
        context_progress_token_counts=torch.tensor([1]),
    )

    assert output.progress_logits["A"].shape == (1, 1, 5)
    assert output.progress_logits["B"].shape == (1, 1, 5)
    # One extra hidden state is present for context, but supervised output lengths are unchanged.
    assert output.hidden_states.shape[1] == 8


def test_checkpoint_round_trip(tmp_path, monkeypatch):
    torch.manual_seed(2)
    config = _tiny_config()
    processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    model_config = SimpleNamespace(progress_loss_type="discrete", progress_discrete_bins=5)
    model = QwenVisionT5CausalRBM(
        config,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    )
    # Avoid importing the optional DeepSpeed runtime in the CPU-only test environment.
    monkeypatch.setattr("transformers.modeling_utils.unwrap_model", lambda value: value)
    model.save_pretrained(tmp_path)
    restored = QwenVisionT5CausalRBM.from_pretrained(
        tmp_path,
        processor=processor,
        tokenizer=processor.tokenizer,
        vision_encoder=_FakeVisionEncoder(8),
        model_config=model_config,
    )
    torch.testing.assert_close(restored.progress_token, model.progress_token)
    torch.testing.assert_close(
        restored.blocks[0].cross_attention.q_proj.weight,
        model.blocks[0].cross_attention.q_proj.weight,
    )
