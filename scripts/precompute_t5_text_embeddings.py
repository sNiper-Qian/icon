#!/usr/bin/env python3
"""Precompute token-level T5 encoder outputs for Robometer task instructions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, T5EncoderModel

from robometer.data.text_embedding_cache import save_text_embedding_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", action="append", default=[], help="Root containing processed_dataset folders")
    parser.add_argument("--texts-file", action="append", default=[], help="JSON list or one instruction per line")
    parser.add_argument("--output", required=True, help="Output .safetensors path")
    parser.add_argument("--model", default="google-t5/t5-base")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    return parser.parse_args()


def load_text_file(path: Path) -> list[str]:
    raw = path.read_text().strip()
    if not raw:
        return []
    if path.suffix == ".json":
        value = json.loads(raw)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{path} must contain a JSON list of strings")
        return value
    return [line.strip() for line in raw.splitlines() if line.strip()]


def collect_texts(dataset_roots: list[str], text_files: list[str]) -> list[str]:
    texts: set[str] = set()
    for root_string in dataset_roots:
        root = Path(root_string)
        candidates = [root] if (root / "dataset_info.json").is_file() else sorted(root.rglob("processed_dataset"))
        for dataset_path in candidates:
            dataset = load_from_disk(str(dataset_path))
            if "task" not in dataset.column_names:
                continue
            texts.update(str(task).strip() for task in dataset["task"] if str(task).strip())
    for filename in text_files:
        texts.update(load_text_file(Path(filename)))
    if not texts:
        raise ValueError("No task instructions found. Pass --dataset-root and/or --texts-file.")
    return sorted(texts)


def main() -> None:
    args = parse_args()
    texts = collect_texts(args.dataset_root, args.texts_file)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = T5EncoderModel.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    model.to(args.device)
    model.eval()

    embedding_batches = []
    mask_batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            batch_texts = texts[start : start + args.batch_size]
            tokens = tokenizer(
                batch_texts,
                padding="max_length",
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            tokens = {name: value.to(args.device) for name, value in tokens.items()}
            output = model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
            embedding_batches.append(output.last_hidden_state.to(dtype=dtype).cpu())
            mask_batches.append(tokens["attention_mask"].bool().cpu())

    embeddings = torch.cat(embedding_batches, dim=0)
    attention_mask = torch.cat(mask_batches, dim=0)
    save_text_embedding_cache(
        args.output,
        texts,
        embeddings,
        attention_mask,
        model_id=args.model,
        model_revision=args.revision,
        max_length=args.max_length,
    )
    print(
        f"Saved {len(texts)} instructions to {args.output} "
        f"with shape {tuple(embeddings.shape)} and dtype {embeddings.dtype}"
    )


if __name__ == "__main__":
    main()
