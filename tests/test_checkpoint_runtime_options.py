from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.utils.save import update_cfg_with_pretrained_ckpt
from robometer.utils.setup_utils import reset_token_embedding_row


def test_checkpoint_does_not_override_runtime_model_loader_options(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    with (checkpoint_dir / "config.yaml").open("w") as config_file:
        yaml.safe_dump(
            {
                "model": {
                    "base_model_id": "Qwen/Qwen3-VL-4B-Instruct",
                    "use_peft": True,
                    "use_unsloth": True,
                }
            },
            config_file,
        )

    config = ExperimentConfig()
    config.model.use_peft = False
    config.model.use_unsloth = False

    update_cfg_with_pretrained_ckpt(config, str(checkpoint_dir))

    assert config.model.base_model_id == "Qwen/Qwen3-VL-4B-Instruct"
    assert config.model.use_peft is False
    assert config.model.use_unsloth is False


class _TinyEmbeddingBackbone(nn.Module):
    def __init__(self, *, trainable: bool):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(initializer_range=0.031))
        self.embeddings = nn.Embedding(6, 4)
        self.embeddings.weight.requires_grad_(trainable)

    def get_input_embeddings(self):
        return self.embeddings


class _TinyEmbeddingRBM(nn.Module):
    def __init__(self, *, trainable: bool):
        super().__init__()
        self.model = _TinyEmbeddingBackbone(trainable=trainable)


class _TinyTokenizer:
    def get_vocab(self):
        return {"token_0": 0, "<|prog_token|>": 3, "token_5": 5}


@pytest.mark.parametrize("trainable", [False, True])
def test_reset_progress_token_changes_only_its_row_and_preserves_trainability(trainable):
    model = _TinyEmbeddingRBM(trainable=trainable)
    original = model.model.embeddings.weight.detach().clone()

    token_id = reset_token_embedding_row(
        model,
        _TinyTokenizer(),
        "<|prog_token|>",
        seed=19,
    )

    current = model.model.embeddings.weight.detach()
    assert token_id == 3
    assert not torch.equal(current[token_id], original[token_id])
    retained_rows = [row for row in range(original.shape[0]) if row != token_id]
    torch.testing.assert_close(current[retained_rows], original[retained_rows])
    assert model.model.embeddings.weight.requires_grad is trainable


def test_reset_progress_token_defaults_to_disabled():
    assert ExperimentConfig().training.reset_progress_token is False
