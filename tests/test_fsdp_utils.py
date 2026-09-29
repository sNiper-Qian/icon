import pytest
import torch
from torch import nn

from robometer.utils.fsdp_utils import normalize_fsdp_parameter_dtypes


class _MixedDtypeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Sequential(
            nn.Linear(4, 4, dtype=torch.bfloat16),
            nn.LayerNorm(4, dtype=torch.float32),
        )
        self.visual = nn.Sequential(
            nn.Linear(4, 4, dtype=torch.bfloat16),
            nn.LayerNorm(4, dtype=torch.float32),
        )


def test_normalize_fsdp_parameter_dtypes_preserves_ignored_subtree():
    model = _MixedDtypeModel()

    converted, converted_numel = normalize_fsdp_parameter_dtypes(
        model,
        torch.bfloat16,
        ignored_modules_pattern=r"^visual$",
    )

    assert converted == ["text.1.weight", "text.1.bias"]
    assert converted_numel == 8
    assert {parameter.dtype for parameter in model.text.parameters()} == {torch.bfloat16}
    assert {parameter.dtype for parameter in model.visual.parameters()} == {torch.bfloat16, torch.float32}


def test_normalize_fsdp_parameter_dtypes_rejects_non_floating_target():
    with pytest.raises(ValueError, match="must be floating point"):
        normalize_fsdp_parameter_dtypes(_MixedDtypeModel(), torch.int64)
