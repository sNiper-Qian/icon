#!/usr/bin/env python3
"""Compare DTW from cached BF16 embeddings with an existing raw-input run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file

from robometer.trainers.alignment_losses import smooth_dtw_probabilities


def _pairs(manifest: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (dataset_name, pair)
        for dataset_name, dataset in manifest["datasets"].items()
        for pair in dataset.get("pairs", [])
    ]


def _calibrate(raw: np.ndarray) -> np.ndarray:
    denominator = max(float(raw[-1] - raw[0]), 1e-6)
    labels = np.clip((raw - raw[0]) / denominator, 0.0, 1.0)
    labels = np.maximum.accumulate(labels)
    labels[0] = 0.0
    labels[-1] = 1.0
    return labels


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _error_summary(differences: list[np.ndarray]) -> dict[str, float]:
    values = np.concatenate([np.abs(value).reshape(-1) for value in differences])
    return {
        "mean_absolute_difference": float(values.mean()),
        "max_absolute_difference": float(values.max()),
        "rmse": float(np.sqrt(np.mean(values**2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-run", type=Path, required=True)
    parser.add_argument("--cached-embedding-run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--softmax-temperature", type=float, default=0.1)
    parser.add_argument("--sdtw-temperature", type=float, default=1.0)
    parser.add_argument("--column-temperature", type=float, default=0.1)
    args = parser.parse_args()

    raw_run = args.raw_run.resolve()
    cached_run = args.cached_embedding_run.resolve()
    output = (args.output or cached_run / "cached_vs_raw_comparison").resolve()
    output.mkdir(parents=True, exist_ok=True)

    raw_manifest = json.loads((raw_run / "manifest.json").read_text())
    cached_manifest = json.loads((cached_run / "manifest.json").read_text())
    raw_pairs = _pairs(raw_manifest)
    cached_pairs = {
        (pair["query_trajectory_id"], pair["context_trajectory_id"]): (dataset_name, pair)
        for dataset_name, pair in _pairs(cached_manifest)
    }
    if len(raw_pairs) != len(cached_pairs):
        raise ValueError(f"Pair-count mismatch: raw={len(raw_pairs)}, cached={len(cached_pairs)}")

    label_differences: list[np.ndarray] = []
    raw_label_differences: list[np.ndarray] = []
    probability_differences: list[np.ndarray] = []
    raw_rerun_differences: list[np.ndarray] = []
    path_cost_differences: list[float] = []
    records: list[dict[str, Any]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for dataset_name, raw_pair in raw_pairs:
        key = (raw_pair["query_trajectory_id"], raw_pair["context_trajectory_id"])
        if key not in cached_pairs:
            raise KeyError(f"Cached run is missing pair {key}")
        cached_dataset_name, cached_pair = cached_pairs[key]
        if cached_dataset_name != dataset_name:
            raise ValueError(f"Dataset mismatch for {key}: {dataset_name} != {cached_dataset_name}")

        raw_arrays = np.load(raw_run / raw_pair["arrays"])
        rerun_arrays = np.load(cached_run / cached_pair["arrays"])
        embedding_path = cached_pair.get("cached_embeddings")
        if not embedding_path:
            raise ValueError(f"Cached embeddings were not saved for {key}")
        tensors = load_file(str(cached_run / embedding_path), device="cpu")
        query = tensors["query_embeddings"]
        context = tensors["context_embeddings"]
        query_positions = tensors["query_positions"].float()
        context_positions = tensors["context_positions"].float()

        probabilities, path_cost = smooth_dtw_probabilities(
            query,
            context,
            softmax_temperature=args.softmax_temperature,
            sdtw_temperature=args.sdtw_temperature,
            column_temperature=args.column_temperature,
        )
        raw_cached = (probabilities.float() @ context_positions).cpu().numpy()
        calibrated_cached = _calibrate(raw_cached)
        probabilities_np = probabilities.float().cpu().numpy()
        query_positions_np = query_positions.cpu().numpy()

        label_difference = calibrated_cached - raw_arrays["dtw_rewards"]
        raw_label_difference = raw_cached - raw_arrays["raw_dtw_rewards"]
        probability_difference = probabilities_np - raw_arrays["beta_query_to_reference"]
        raw_rerun_difference = rerun_arrays["dtw_rewards"] - raw_arrays["dtw_rewards"]
        path_cost_difference = float(path_cost) - float(raw_pair["dtw_path_cost"])
        label_differences.append(label_difference)
        raw_label_differences.append(raw_label_difference)
        probability_differences.append(probability_difference)
        raw_rerun_differences.append(raw_rerun_difference)
        path_cost_differences.append(path_cost_difference)

        pair_output = output / Path(raw_pair["arrays"]).parent / Path(raw_pair["arrays"]).name
        pair_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pair_output,
            cached_dtw_rewards=calibrated_cached,
            cached_raw_dtw_rewards=raw_cached,
            raw_input_dtw_rewards=raw_arrays["dtw_rewards"],
            raw_input_raw_dtw_rewards=raw_arrays["raw_dtw_rewards"],
            cached_probabilities=probabilities_np,
            raw_input_probabilities=raw_arrays["beta_query_to_reference"],
            query_positions=query_positions_np,
            context_positions=context_positions.cpu().numpy(),
        )
        record = {
            "dataset": dataset_name,
            "query_trajectory_id": key[0],
            "context_trajectory_id": key[1],
            "cached_embedding_file": embedding_path,
            "comparison_arrays": str(pair_output.relative_to(output)),
            "label_mean_absolute_difference": float(np.mean(np.abs(label_difference))),
            "label_max_absolute_difference": float(np.max(np.abs(label_difference))),
            "raw_label_max_absolute_difference": float(np.max(np.abs(raw_label_difference))),
            "probability_max_absolute_difference": float(np.max(np.abs(probability_difference))),
            "path_cost_absolute_difference": abs(path_cost_difference),
            "raw_rerun_label_max_absolute_difference": float(np.max(np.abs(raw_rerun_difference))),
            "cached_pearson": _pearson(query_positions_np, calibrated_cached),
            "cached_mae": float(np.mean(np.abs(query_positions_np - calibrated_cached))),
            "raw_pearson": float(raw_pair["pearson"]),
            "raw_mae": float(raw_pair["mae"]),
        }
        records.append(record)
        by_dataset[dataset_name].append(record)

    summary = {
        "num_pairs": len(records),
        "temperatures": {
            "softmax": args.softmax_temperature,
            "sdtw": args.sdtw_temperature,
            "column": args.column_temperature,
        },
        "calibrated_labels": _error_summary(label_differences),
        "raw_labels": _error_summary(raw_label_differences),
        "dtw_probabilities": _error_summary(probability_differences),
        "raw_input_rerun_labels": _error_summary(raw_rerun_differences),
        "path_cost": {
            "mean_absolute_difference": float(np.mean(np.abs(path_cost_differences))),
            "max_absolute_difference": float(np.max(np.abs(path_cost_differences))),
        },
        "cached_metrics": {
            "mean_pearson": float(np.mean([record["cached_pearson"] for record in records])),
            "mean_mae": float(np.mean([record["cached_mae"] for record in records])),
        },
        "raw_metrics": raw_manifest["summary"],
        "datasets": {
            dataset_name: {
                "num_pairs": len(dataset_records),
                "label_mean_absolute_difference": float(
                    np.mean([record["label_mean_absolute_difference"] for record in dataset_records])
                ),
                "label_max_absolute_difference": float(
                    np.max([record["label_max_absolute_difference"] for record in dataset_records])
                ),
            }
            for dataset_name, dataset_records in by_dataset.items()
        },
        "pairs": records,
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    markdown = [
        "# Cached embedding vs raw-input DTW",
        "",
        f"Pairs: {summary['num_pairs']}",
        "",
        "| Quantity | Mean absolute difference | Maximum absolute difference |",
        "|---|---:|---:|",
        (
            f"| Calibrated labels | {summary['calibrated_labels']['mean_absolute_difference']:.9g} "
            f"| {summary['calibrated_labels']['max_absolute_difference']:.9g} |"
        ),
        (
            f"| Raw labels | {summary['raw_labels']['mean_absolute_difference']:.9g} "
            f"| {summary['raw_labels']['max_absolute_difference']:.9g} |"
        ),
        (
            f"| DTW probabilities | {summary['dtw_probabilities']['mean_absolute_difference']:.9g} "
            f"| {summary['dtw_probabilities']['max_absolute_difference']:.9g} |"
        ),
        (
            f"| Path cost | {summary['path_cost']['mean_absolute_difference']:.9g} "
            f"| {summary['path_cost']['max_absolute_difference']:.9g} |"
        ),
        (
            f"| Raw-input rerun labels | {summary['raw_input_rerun_labels']['mean_absolute_difference']:.9g} "
            f"| {summary['raw_input_rerun_labels']['max_absolute_difference']:.9g} |"
        ),
        "",
        f"Cached mean Pearson: {summary['cached_metrics']['mean_pearson']:.9f}",
        f"Cached mean MAE: {summary['cached_metrics']['mean_mae']:.9f}",
        f"Raw mean Pearson: {summary['raw_metrics']['mean_pearson']:.9f}",
        f"Raw mean MAE: {summary['raw_metrics']['mean_mae']:.9f}",
    ]
    (output / "summary.md").write_text("\n".join(markdown) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "pairs"}, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
