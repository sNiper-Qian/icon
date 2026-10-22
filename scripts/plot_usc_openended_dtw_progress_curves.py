#!/usr/bin/env python3
"""Plot per-trajectory open-ended DTW progress from saved USC evaluations."""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


QUALITY_COLORS = {
    "failure": "#d55e00",
    "suboptimal": "#e6ab02",
    "successful": "#0072b2",
}
QUALITY_ORDER = tuple(QUALITY_COLORS)


def plot_dataset(dataset: dict, output: Path, score_type: str) -> None:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for pair in dataset["pairs"]:
        by_task[pair["task"]].append(pair)
    tasks = sorted(by_task)
    columns = 2 if len(tasks) <= 4 else 3
    rows = math.ceil(len(tasks) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.1 * columns, 4.25 * rows), squeeze=False)

    for task, ax in zip(tasks, axes.flat):
        pair_number = defaultdict(int)
        for quality in QUALITY_ORDER:
            for pair in sorted(
                (p for p in by_task[task] if p["quality_label"] == quality),
                key=lambda p: p["query_id"],
            ):
                phase = pair[f"{score_type}_progress_curve"]
                indices = pair["query_frame_indices"]
                if len(phase) != len(indices):
                    raise ValueError(f"Curve/frame length mismatch for {pair['query_id']}")
                time = [i / max(pair["query_source_length"] - 1, 1) for i in indices]
                ax.plot(
                    time,
                    phase,
                    color=QUALITY_COLORS[quality],
                    linestyle="-" if pair_number[quality] % 2 == 0 else "--",
                    linewidth=2,
                    alpha=0.83,
                )
                pair_number[quality] += 1
        ax.plot([0, 1], [0, 1], color="0.65", linestyle=":", linewidth=1.2, zorder=0)
        ax.set_title("\n".join(textwrap.wrap(task, width=35)), fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(alpha=0.2)
        ax.set_xlabel("Query elapsed time")
        ax.set_ylabel("Matched successful reference phase")

    for ax in list(axes.flat)[len(tasks) :]:
        ax.remove()
    handles = [
        Line2D([0], [0], color=color, linewidth=2, label=quality.title())
        for quality, color in QUALITY_COLORS.items()
    ]
    handles.append(Line2D([0], [0], color="0.65", linestyle=":", label="Equal pace"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.005))
    display_name = {"usc_xarm": "USC xArm", "usc_franka": "USC Franka"}.get(
        dataset["short_name"], dataset["short_name"]
    )
    score_title = (
        "Best endpoint phase (hard DTW)"
        if score_type == "hard"
        else "Temperature-smoothed endpoint phase"
    )
    fig.suptitle(
        f"{display_name}: {score_title}",
        fontsize=15,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96), h_pad=2.0, w_pad=1.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="Evaluation results.json with progress curves")
    parser.add_argument("--output", type=Path, help="Output directory (default: beside results.json)")
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    output = args.output or args.results.parent
    for dataset in result["datasets"].values():
        for score_type in ("hard", "soft"):
            path = output / f"{score_type}_progress_curves.png"
            plot_dataset(dataset, path, score_type)
            print(path)


if __name__ == "__main__":
    main()
