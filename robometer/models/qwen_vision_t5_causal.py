"""Qwen vision encoder + cached T5 language + causal fusion transformer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel

try:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
except ImportError:  # pragma: no cover - handled with a useful error at model setup time
    Qwen3VLVisionModel = None

from robometer.models.heads import PredictionHeadsMixin
from robometer.models.utils import ModelOutput
from robometer.utils.timer import _timer


class QwenVisionT5CausalConfig(PretrainedConfig):
    model_type = "qwen_vision_t5_causal"

    def __init__(
        self,
        vision_model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        vision_encoder_type: str = "qwen",
        text_encoder_id: str = "google-t5/t5-base",
        text_encoder_revision: str | None = None,
        text_embedding_cache: str | None = None,
        text_max_length: int = 128,
        text_hidden_size: int = 768,
        vision_output_dim: int = 2560,
        hidden_size: int = 1024,
        num_hidden_layers: int = 6,
        num_attention_heads: int = 16,
        intermediate_size: int = 4096,
        dropout: float = 0.1,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if vision_encoder_type not in {"qwen", "dinov3"}:
            raise ValueError("vision_encoder_type must be either 'qwen' or 'dinov3'")
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if (hidden_size // num_attention_heads) % 2:
            raise ValueError("The attention head dimension must be even for temporal RoPE")

        self.vision_model_id = vision_model_id
        self.vision_encoder_type = vision_encoder_type
        self.text_encoder_id = text_encoder_id
        self.text_encoder_revision = text_encoder_revision
        self.text_embedding_cache = text_embedding_cache
        self.text_max_length = text_max_length
        self.text_hidden_size = text_hidden_size
        self.vision_output_dim = vision_output_dim
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.dropout = dropout
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class TemporalRotaryEmbedding(nn.Module):
    """RoPE driven only by the frame index, shared by all patches in a frame."""

    def __init__(self, head_dim: int, theta: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, temporal_position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = temporal_position_ids.to(device=x.device, dtype=torch.float32)
        freqs = torch.einsum("bl,d->bld", positions, self.inv_freq.to(x.device))
        angles = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
        return angles.cos().to(dtype=x.dtype), angles.sin().to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: QwenVisionT5CausalConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rope = TemporalRotaryEmbedding(self.head_dim, config.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        visual_attention_mask: torch.Tensor,
        temporal_position_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        qkv = self.qkv(hidden_states).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        cos, sin = self.rope(query, temporal_position_ids)
        query = query * cos + _rotate_half(query) * sin
        key = key * cos + _rotate_half(key) * sin

        causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device).tril()
        key_mask = visual_attention_mask[:, None, None, :].bool()
        attention_mask = causal[None, None, :, :] & key_mask
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, hidden_size)
        attended = attended * visual_attention_mask.unsqueeze(-1).to(attended.dtype)
        return self.out_proj(attended)


class LanguageCrossAttention(nn.Module):
    def __init__(self, config: QwenVisionT5CausalConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        visual_states: torch.Tensor,
        language_states: torch.Tensor,
        visual_attention_mask: torch.Tensor,
        language_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, visual_len, hidden_size = visual_states.shape
        language_len = language_states.shape[1]

        query = self.q_proj(visual_states).view(batch_size, visual_len, self.num_heads, self.head_dim)
        key = self.k_proj(language_states).view(batch_size, language_len, self.num_heads, self.head_dim)
        value = self.v_proj(language_states).view(batch_size, language_len, self.num_heads, self.head_dim)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        attention_mask = language_attention_mask[:, None, None, :].bool()
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, visual_len, hidden_size)
        attended = attended * visual_attention_mask.unsqueeze(-1).to(attended.dtype)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: QwenVisionT5CausalConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class QwenVisionT5CausalBlock(nn.Module):
    """Self attention, then normalized language cross attention, then FFN; all residual."""

    def __init__(self, config: QwenVisionT5CausalConfig):
        super().__init__()
        self.self_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attention = CausalSelfAttention(config)
        self.cross_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.language_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cross_attention = LanguageCrossAttention(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = SwiGLU(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        visual_states: torch.Tensor,
        language_states: torch.Tensor,
        visual_attention_mask: torch.Tensor,
        language_attention_mask: torch.Tensor,
        temporal_position_ids: torch.Tensor,
    ) -> torch.Tensor:
        visual_states = visual_states + self.dropout(
            self.self_attention(self.self_norm(visual_states), visual_attention_mask, temporal_position_ids)
        )
        visual_states = visual_states + self.dropout(
            self.cross_attention(
                self.cross_norm(visual_states),
                self.language_norm(language_states),
                visual_attention_mask,
                language_attention_mask,
            )
        )
        visual_states = visual_states + self.dropout(self.ffn(self.ffn_norm(visual_states)))
        return visual_states * visual_attention_mask.unsqueeze(-1).to(visual_states.dtype)


class QwenVisionT5CausalRBM(PredictionHeadsMixin, PreTrainedModel):
    """Reward model using Qwen vision features and cached T5 language tokens."""

    config_class = QwenVisionT5CausalConfig
    supports_gradient_checkpointing = True
    _supports_sdpa = True

    def __init__(
        self,
        config: QwenVisionT5CausalConfig,
        processor=None,
        tokenizer=None,
        vision_encoder: nn.Module | None = None,
        model_config=None,
    ):
        super().__init__(
            config,
            hidden_dim=config.hidden_size,
            model_config=model_config,
            dropout=config.dropout,
        )
        if vision_encoder is None:
            raise ValueError("vision_encoder is required; the full Qwen backbone is intentionally not constructed")

        self.vision_encoder = vision_encoder
        self.processor = processor
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.base_model_id = config.vision_model_id

        self.vision_projection = nn.Linear(config.vision_output_dim, config.hidden_size)
        self.language_projection = nn.Linear(config.text_hidden_size, config.hidden_size)
        self.null_language = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.token_type_embeddings = nn.Embedding(5, config.hidden_size)
        self.progress_token = nn.Parameter(torch.empty(1, config.hidden_size))
        self.split_token = nn.Parameter(torch.empty(1, config.hidden_size))
        self.preference_token = nn.Parameter(torch.empty(1, config.hidden_size))
        self.blocks = nn.ModuleList([QwenVisionT5CausalBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False

        tokenizer_for_ids = getattr(processor, "tokenizer", tokenizer)
        if tokenizer_for_ids is None:
            raise ValueError("A Qwen tokenizer is required to recover image and trajectory boundaries")
        self.vision_start_token_id = tokenizer_for_ids.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_token_id = tokenizer_for_ids.convert_tokens_to_ids("<|vision_end|>")
        self.split_token_id = tokenizer_for_ids.convert_tokens_to_ids("<|split_token|>")
        self.preference_token_id = tokenizer_for_ids.convert_tokens_to_ids("<|pref_token|>")

        self.post_init()
        nn.init.normal_(self.progress_token, std=0.02)
        nn.init.normal_(self.split_token, std=0.02)
        nn.init.normal_(self.preference_token, std=0.02)
        nn.init.normal_(self.null_language, std=0.02)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    @property
    def _vision_dtype(self) -> torch.dtype:
        parameter = next(self.vision_encoder.parameters(), None)
        return parameter.dtype if parameter is not None else torch.float32

    def _encode_images(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor | None
    ) -> list[torch.Tensor]:
        if self.config.vision_encoder_type == "dinov3":
            vision_output = self.vision_encoder(pixel_values.to(dtype=self._vision_dtype))
            flat_features = vision_output.last_hidden_state
            num_register_tokens = int(getattr(self.vision_encoder.config, "num_register_tokens", 0))
            # DINOv3 sequence order is [CLS, register tokens, patch tokens]. The causal
            # transformer consumes every spatial patch token, without resampling.
            patch_features = flat_features[:, 1 + num_register_tokens :]
            if patch_features.shape[1] == 0:
                raise ValueError("DINOv3 returned no patch tokens")
            return list(patch_features.unbind(dim=0))

        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required with the Qwen vision encoder")
        vision_output = self.vision_encoder(
            pixel_values.to(dtype=self._vision_dtype),
            grid_thw=image_grid_thw,
        )
        flat_features = vision_output[0] if isinstance(vision_output, (tuple, list)) else vision_output
        merge_size = int(getattr(self.vision_encoder, "spatial_merge_size", 1))
        split_sizes = (image_grid_thw.prod(-1) // (merge_size**2)).tolist()
        if flat_features.shape[0] != sum(split_sizes):
            raise ValueError(
                f"Qwen vision output has {flat_features.shape[0]} tokens, "
                f"expected {sum(split_sizes)} from image_grid_thw"
            )
        return list(torch.split(flat_features, split_sizes))

    def _append_special(
        self,
        sequence: list[torch.Tensor],
        positions: list[torch.Tensor],
        token: torch.Tensor,
        token_type: int,
        temporal_position: int,
    ) -> int:
        state = token + self.token_type_embeddings.weight[token_type : token_type + 1]
        sequence.append(state)
        positions.append(torch.tensor([temporal_position], device=state.device, dtype=torch.long))
        return sum(part.shape[0] for part in sequence) - 1

    def _build_visual_sequences(
        self,
        input_ids: torch.Tensor,
        image_features: list[torch.Tensor],
        context_frame_counts: torch.Tensor | None,
        context_progress_token_counts: torch.Tensor | None,
        sample_type: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[int]], list[list[int]], list[int]]:
        sequences: list[torch.Tensor] = []
        temporal_positions: list[torch.Tensor] = []
        progress_positions_a: list[list[int]] = []
        progress_positions_b: list[list[int]] = []
        preference_positions: list[int] = []
        image_index = 0

        for batch_index, ids_tensor in enumerate(input_ids):
            ids = ids_tensor.tolist()
            context_count = int(context_frame_counts[batch_index]) if context_frame_counts is not None else 0
            add_context_progress_tokens = (
                context_progress_token_counts is not None
                and int(context_progress_token_counts[batch_index]) > 0
            )
            local_image_index = 0
            in_trajectory_b = False
            frame_index = {0: 0, 1: 0, 2: 0}  # context, A, B
            sequence: list[torch.Tensor] = []
            positions: list[torch.Tensor] = []
            prog_a: list[int] = []
            prog_b: list[int] = []
            pref_position = -1

            cursor = 0
            while cursor < len(ids):
                token_id = ids[cursor]
                if token_id == self.vision_start_token_id:
                    if image_index >= len(image_features):
                        raise ValueError("More image placeholders were found than Qwen vision feature groups")
                    try:
                        vision_end = ids.index(self.vision_end_token_id, cursor + 1)
                    except ValueError as exc:
                        raise ValueError("A <|vision_start|> token has no matching <|vision_end|>") from exc

                    if local_image_index < context_count:
                        trajectory_type = 0
                    else:
                        trajectory_type = 2 if in_trajectory_b else 1
                    temporal_index = frame_index[trajectory_type]
                    projected = self.vision_projection(
                        image_features[image_index].to(dtype=self.vision_projection.weight.dtype)
                    )
                    projected = projected + self.token_type_embeddings.weight[trajectory_type]
                    sequence.append(projected)
                    positions.append(
                        torch.full(
                            (projected.shape[0],),
                            temporal_index,
                            device=projected.device,
                            dtype=torch.long,
                        )
                    )
                    image_index += 1
                    local_image_index += 1
                    frame_index[trajectory_type] += 1

                    if trajectory_type in (1, 2) or add_context_progress_tokens:
                        progress_position = self._append_special(
                            sequence,
                            positions,
                            self.progress_token,
                            trajectory_type,
                            temporal_index,
                        )
                        if trajectory_type in (1, 2):
                            (prog_b if trajectory_type == 2 else prog_a).append(progress_position)
                    cursor = vision_end + 1
                    continue

                if token_id == self.split_token_id and sample_type == "preference":
                    self._append_special(sequence, positions, self.split_token, 3, 0)
                    in_trajectory_b = True
                elif token_id == self.preference_token_id and sample_type == "preference":
                    final_time = max(frame_index[1], frame_index[2])
                    pref_position = self._append_special(
                        sequence, positions, self.preference_token, 4, final_time
                    )
                cursor += 1

            if sample_type == "preference" and pref_position < 0:
                final_time = max(frame_index[1], frame_index[2])
                pref_position = self._append_special(
                    sequence, positions, self.preference_token, 4, final_time
                )
            if not sequence:
                raise ValueError("No image features were found while building the visual sequence")

            sequences.append(torch.cat(sequence, dim=0))
            temporal_positions.append(torch.cat(positions, dim=0))
            progress_positions_a.append(prog_a)
            progress_positions_b.append(prog_b)
            preference_positions.append(pref_position)

        if image_index != len(image_features):
            raise ValueError(
                f"Consumed {image_index} image groups but the vision encoder returned {len(image_features)}"
            )

        visual_states = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        temporal_ids = nn.utils.rnn.pad_sequence(temporal_positions, batch_first=True)
        lengths = torch.tensor([seq.shape[0] for seq in sequences], device=visual_states.device)
        visual_mask = torch.arange(visual_states.shape[1], device=visual_states.device)[None, :] < lengths[:, None]
        return (
            visual_states,
            visual_mask,
            temporal_ids,
            progress_positions_a,
            progress_positions_b,
            preference_positions,
        )

    def _prepare_language(
        self,
        text_embeddings: torch.Tensor,
        text_attention_mask: torch.Tensor,
        language_condition_used: torch.Tensor | list[bool] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        language = self.language_projection(text_embeddings.to(dtype=self.language_projection.weight.dtype))
        mask = text_attention_mask.bool().clone()
        if language_condition_used is not None:
            used = torch.as_tensor(language_condition_used, device=language.device, dtype=torch.bool)
            dropped = ~used
            if dropped.any():
                language = language.clone()
                language[dropped] = 0
                language[dropped, 0:1] = self.null_language.to(language.dtype)
                mask[dropped] = False
                mask[dropped, 0] = True
        if (~mask.any(dim=-1)).any():
            raise ValueError("Every sample needs at least one valid T5 token (or the learned null-language token)")
        return language, mask

    @staticmethod
    def _gather_sequence_states(hidden_states: torch.Tensor, positions: list[list[int]]) -> torch.Tensor | None:
        if not positions or max((len(value) for value in positions), default=0) == 0:
            return None
        gathered = [hidden_states[index, position_list] for index, position_list in enumerate(positions)]
        return nn.utils.rnn.pad_sequence(gathered, batch_first=True)

    def _apply_frame_heads(self, frame_states: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if frame_states is None:
            return None, None
        progress = self.progress_head(frame_states)
        if not self.use_discrete_progress:
            progress = progress.squeeze(-1)
        success = self.success_head(frame_states).squeeze(-1)
        return progress, success

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        text_embeddings: torch.Tensor | None = None,
        text_attention_mask: torch.Tensor | None = None,
        language_condition_used: torch.Tensor | list[bool] | None = None,
        sample_type: str = "progress",
        timing_raw: dict[str, float] | None = None,
        context_frame_counts: torch.Tensor | None = None,
        context_progress_token_counts: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[ModelOutput, dict[str, float]]:
        del attention_mask, video_grid_thw, kwargs
        if timing_raw is None:
            timing_raw = {}
        if pixel_values_videos is not None:
            raise ValueError("qwen_vision_t5_causal currently requires data.use_multi_image=true")
        if pixel_values is None:
            raise ValueError("pixel_values are required")
        if self.config.vision_encoder_type == "qwen" and image_grid_thw is None:
            raise ValueError("image_grid_thw is required with the Qwen vision encoder")
        if text_embeddings is None or text_attention_mask is None:
            raise ValueError("Precomputed T5 text_embeddings and text_attention_mask are required")

        with _timer("time/rbm_forward", timing_raw=timing_raw):
            image_features = self._encode_images(pixel_values, image_grid_thw)
            (
                visual_states,
                visual_mask,
                temporal_ids,
                positions_a,
                positions_b,
                preference_positions,
            ) = self._build_visual_sequences(
                input_ids,
                image_features,
                context_frame_counts,
                context_progress_token_counts,
                sample_type,
            )
            language_states, language_mask = self._prepare_language(
                text_embeddings, text_attention_mask, language_condition_used
            )

            language_states = language_states.to(device=visual_states.device, dtype=visual_states.dtype)
            language_mask = language_mask.to(device=visual_states.device)
            for block in self.blocks:
                if self.gradient_checkpointing and self.training:
                    visual_states = checkpoint(
                        block,
                        visual_states,
                        language_states,
                        visual_mask,
                        language_mask,
                        temporal_ids,
                        use_reentrant=False,
                    )
                else:
                    visual_states = block(
                        visual_states,
                        language_states,
                        visual_mask,
                        language_mask,
                        temporal_ids,
                    )
            visual_states = self.final_norm(visual_states)

        frame_states_a = self._gather_sequence_states(visual_states, positions_a)
        frame_states_b = self._gather_sequence_states(visual_states, positions_b)
        progress_a, success_a = self._apply_frame_heads(frame_states_a)
        progress_b, success_b = self._apply_frame_heads(frame_states_b)

        output = ModelOutput(
            progress_logits={"A": progress_a, "B": progress_b},
            success_logits={"A": success_a, "B": success_b},
            hidden_states=visual_states,
        )
        if sample_type == "preference":
            pref_states = torch.stack(
                [visual_states[index, position] for index, position in enumerate(preference_positions)], dim=0
            )
            output.pref_logits = self.preference_head(pref_states)
        return output, timing_raw


def load_qwen3_vision_encoder(
    model_path: str | Path,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, Any]:
    """Load only ``model.visual.*`` tensors from a local Qwen3-VL checkpoint."""
    if Qwen3VLVisionModel is None:
        raise ImportError("The installed transformers version does not provide Qwen3VLVisionModel")

    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(model_path)
    if getattr(config, "model_type", None) != "qwen3_vl":
        raise ValueError(f"qwen_vision_t5_causal requires Qwen3-VL, got {getattr(config, 'model_type', None)!r}")
    config.vision_config._attn_implementation = attn_implementation
    vision_encoder = Qwen3VLVisionModel(config.vision_config).to(dtype=torch_dtype)

    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as handle:
            weight_map = json.load(handle)["weight_map"]
        files = sorted({filename for key, filename in weight_map.items() if key.startswith("model.visual.")})
    else:
        files = ["model.safetensors"]

    state_dict: dict[str, torch.Tensor] = {}
    prefix = "model.visual."
    for filename in files:
        tensor_path = model_path / filename
        with safe_open(tensor_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith(prefix):
                    state_dict[key[len(prefix) :]] = handle.get_tensor(key)
    if not state_dict:
        raise ValueError(f"No {prefix} tensors found under {model_path}")
    incompatible = vision_encoder.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(
            "Could not load Qwen vision encoder exactly: "
            f"missing={incompatible.missing_keys[:10]}, unexpected={incompatible.unexpected_keys[:10]}"
        )
    return vision_encoder, config.vision_config


def load_dinov3_vision_encoder(
    model_id_or_path: str | Path,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, Any]:
    """Load a Transformers DINOv3 ViT backbone for dense patch features."""
    vision_encoder = AutoModel.from_pretrained(
        str(model_id_or_path),
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
    )
    config = vision_encoder.config
    if getattr(config, "model_type", None) != "dinov3_vit":
        raise ValueError(
            "vision_encoder_type=dinov3 requires a DINOv3 ViT checkpoint, "
            f"got {getattr(config, 'model_type', None)!r}"
        )
    return vision_encoder, config
