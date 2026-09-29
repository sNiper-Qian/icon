"""Helpers for preparing models for Fully Sharded Data Parallelism."""

from __future__ import annotations

import re

import torch
from torch import nn


def normalize_fsdp_parameter_dtypes(
    model: nn.Module,
    target_dtype: torch.dtype,
    ignored_modules_pattern: str | None = None,
) -> tuple[list[str], int]:
    """Cast FSDP-managed floating parameters to one dtype before flattening.

    FSDP1 requires every parameter in a flat parameter handle to have the same
    dtype. Some optimized model loaders intentionally retain normalization
    weights in FP32 even when the rest of a transformer block is BF16. Match
    Accelerate's ``fsdp_ignored_modules`` regex behavior so ignored subtrees
    keep their original dtype.

    Returns the converted parameter names and their total element count.
    """
    if not torch.empty((), dtype=target_dtype).is_floating_point():
        raise ValueError(f"FSDP target dtype must be floating point, got {target_dtype}")

    ignored_parameter_ids: set[int] = set()
    if ignored_modules_pattern:
        pattern = re.compile(ignored_modules_pattern)
        for module_name, module in model.named_modules():
            if pattern.fullmatch(module_name):
                ignored_parameter_ids.update(id(parameter) for parameter in module.parameters())

    converted_names: list[str] = []
    converted_numel = 0
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            if id(parameter) in ignored_parameter_ids:
                continue
            if parameter.is_floating_point() and parameter.dtype != target_dtype:
                parameter.data = parameter.data.to(dtype=target_dtype)
                converted_names.append(parameter_name)
                converted_numel += parameter.numel()

    return converted_names, converted_numel
