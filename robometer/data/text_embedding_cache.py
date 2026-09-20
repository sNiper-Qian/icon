"""Portable cache for frozen, token-level T5 encoder outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import load_file, save_file


def cache_metadata_path(cache_path: str | Path) -> Path:
    return Path(cache_path).with_suffix(".json")


def save_text_embedding_cache(
    cache_path: str | Path,
    texts: Sequence[str],
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    model_id: str,
    model_revision: str | None,
    max_length: int,
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".safetensors":
        raise ValueError("The text embedding cache path must end in .safetensors")
    if len(texts) != embeddings.shape[0] or embeddings.shape[:2] != attention_mask.shape:
        raise ValueError("texts, embeddings, and attention_mask have incompatible shapes")
    if len(set(texts)) != len(texts):
        raise ValueError("Cache texts must be unique")

    save_file(
        {
            "embeddings": embeddings.detach().contiguous().cpu(),
            "attention_mask": attention_mask.detach().to(dtype=torch.bool).contiguous().cpu(),
        },
        str(path),
    )
    metadata = {
        "format_version": 1,
        "texts": list(texts),
        "model_id": model_id,
        "model_revision": model_revision,
        "max_length": int(max_length),
        "hidden_size": int(embeddings.shape[-1]),
        "dtype": str(embeddings.dtype).removeprefix("torch."),
    }
    with open(cache_metadata_path(path), "w") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


class TextEmbeddingCache:
    def __init__(
        self,
        cache_path: str | Path,
        *,
        expected_model_id: str | None = None,
        expected_model_revision: str | None = None,
        expected_max_length: int | None = None,
        expected_hidden_size: int | None = None,
    ):
        self.path = Path(cache_path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"T5 text embedding cache not found: {self.path}. "
                "Run scripts/precompute_t5_text_embeddings.py before training."
            )
        metadata_path = cache_metadata_path(self.path)
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Text embedding cache metadata not found: {metadata_path}")
        with open(metadata_path) as handle:
            self.metadata = json.load(handle)
        if self.metadata.get("format_version") != 1:
            raise ValueError(f"Unsupported text cache format: {self.metadata.get('format_version')}")

        checks = {
            "model_id": expected_model_id,
            "model_revision": expected_model_revision,
            "max_length": expected_max_length,
            "hidden_size": expected_hidden_size,
        }
        for name, expected in checks.items():
            actual = self.metadata.get(name)
            if expected is not None and actual != expected:
                raise ValueError(f"Text cache {name} mismatch: expected {expected!r}, found {actual!r}")

        tensors = load_file(str(self.path), device="cpu")
        self.embeddings = tensors["embeddings"]
        self.attention_mask = tensors["attention_mask"].bool()
        texts = self.metadata["texts"]
        if len(texts) != self.embeddings.shape[0]:
            raise ValueError("Text cache metadata and tensor row count do not match")
        self.text_to_index = {text: index for index, text in enumerate(texts)}

    def lookup(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = sorted({text for text in texts if text not in self.text_to_index})
        if missing:
            preview = ", ".join(repr(text) for text in missing[:3])
            raise KeyError(
                f"{len(missing)} instruction(s) are missing from {self.path}: {preview}. "
                "Regenerate the T5 cache with all training and evaluation datasets."
            )
        indices = torch.tensor([self.text_to_index[text] for text in texts], dtype=torch.long)
        return self.embeddings.index_select(0, indices), self.attention_mask.index_select(0, indices)

