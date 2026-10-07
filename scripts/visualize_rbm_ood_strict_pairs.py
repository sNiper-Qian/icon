#!/usr/bin/env python3
"""Render randomly sampled strict-matched RBM-1M OOD alignment pairs."""

from __future__ import annotations

import argparse
import json
import os
import random
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robometer.configs.experiment_configs import DataConfig
from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import (
    camera_view_from_trajectory,
    has_same_source_and_view,
    resolve_dataset_keys,
)
from robometer.data.datasets.name_mapping import DS_SHORT_NAME_MAPPING


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    panel = Image.new("RGB", (width, height), (18, 18, 18))
    panel.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return panel


def _display_frames(trajectory, count: int) -> list[Image.Image]:
    frames = convert_frames_to_pil_images(trajectory.frames, trajectory.frames_shape)
    indices = np.linspace(0, len(frames) - 1, count).round().astype(int)
    return [frames[int(index)] for index in indices]


def _render_dataset_sheet(output: Path, dataset_name: str, records: list[dict], frame_count: int) -> None:
    frame_width, frame_height = 210, 158
    label_width = 245
    dataset_header = 64
    pair_header = 84
    row_gap = 5
    pair_gap = 15
    pair_height = pair_header + 2 * frame_height + row_gap + pair_gap
    width = label_width + frame_count * frame_width
    height = dataset_header + len(records) * pair_height
    canvas = Image.new("RGB", (width, height), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(25)
    task_font = _font(17)
    label_font = _font(15)
    small_font = _font(13)

    short_name = DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name)
    draw.rectangle((0, 0, width, dataset_header), fill=(40, 55, 75))
    draw.text(
        (18, 14),
        f"{short_name}: {len(records)} strict-matched trajectory pairs",
        fill="white",
        font=title_font,
    )

    for pair_number, record in enumerate(records, start=1):
        top = dataset_header + (pair_number - 1) * pair_height
        task_lines = textwrap.wrap(record["task"], width=105)[:2]
        draw.rectangle((0, top, width, top + pair_header), fill=(42, 42, 42))
        draw.text((12, top + 7), f"Pair {pair_number} · " + "\n".join(task_lines), fill="white", font=task_font)

        for row_number, key in enumerate(("a", "b")):
            row_top = top + pair_header + row_number * (frame_height + row_gap)
            color = (95, 185, 255) if key == "a" else (255, 170, 85)
            label = (
                f"{key.upper()}  id …{record[f'trajectory_{key}_id'][-8:]}\n"
                f"source: {record['data_source']}\n"
                f"view: {record['camera_view'] or 'source-level'}\n"
                f"sampled frames: {record[f'trajectory_{key}_sampled_frames']}"
            )
            draw.rectangle((0, row_top, label_width, row_top + frame_height), fill=(35, 35, 35))
            draw.text((12, row_top + 12), label, fill=color, font=label_font, spacing=7)
            for frame_index, frame in enumerate(record[f"trajectory_{key}_frames"]):
                x = label_width + frame_index * frame_width
                canvas.paste(_fit(frame, frame_width, frame_height), (x, row_top))
                draw.text(
                    (x + 6, row_top + frame_height - 20),
                    f"t{frame_index + 1}",
                    fill="white",
                    font=small_font,
                    stroke_width=2,
                    stroke_fill="black",
                )
        draw.line((0, top + pair_height - 1, width, top + pair_height - 1), fill=(90, 90, 90), width=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)


def _render_no_pairs_sheet(output: Path, dataset_name: str) -> None:
    short_name = DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name)
    canvas = Image.new("RGB", (1200, 320), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1200, 72), fill=(95, 48, 48))
    draw.text((20, 18), short_name, fill="white", font=_font(28))
    message = (
        "No eligible strict alignment pairs.\n\n"
        "Each task has only one successful trajectory, so a distinct same-task, "
        "same-source, same-camera-view partner does not exist."
    )
    draw.multiline_text((30, 105), textwrap.fill(message, width=95), fill="white", font=_font(22), spacing=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-datasets",
        type=Path,
        default=Path(os.environ.get("ROBOMETER_PROCESSED_DATASETS_PATH", "/share/cqian/robometer_processed_datasets")),
    )
    parser.add_argument("--output", type=Path, default=Path("visualizations/rbm_1m_ood_strict_pairs"))
    parser.add_argument("--pairs-per-dataset", type=int, default=5)
    parser.add_argument("--display-frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pairs_per_dataset < 1 or args.display_frames < 2:
        raise ValueError("pairs-per-dataset must be positive and display-frames must be at least 2")

    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_names = resolve_dataset_keys(["rbm-1m-ood"], split="eval")
    rng = random.Random(args.seed)
    manifest = {"seed": args.seed, "strict_matching": True, "datasets": {}}

    for dataset_name in dataset_names:
        config = DataConfig(
            dataset_backend="processed",
            dataset_type="alignment",
            train_datasets=[dataset_name],
            eval_datasets=[dataset_name],
            min_frames_per_trajectory=1,
            alignment_min_frames=8,
            alignment_max_frames=16,
            alignment_frame_jitter=0.15,
            require_same_source_and_view=True,
            seed=args.seed,
        )
        short_name = DS_SHORT_NAME_MAPPING.get(dataset_name, dataset_name).replace("/", "_")
        sheet_path = output / f"{short_name}_strict_pairs.png"
        try:
            dataset = AlignmentDataset(config, is_evaluation=True)
        except ValueError as exc:
            if "requires at least one task with two distinct successful trajectories" not in str(exc):
                raise
            _render_no_pairs_sheet(sheet_path, dataset_name)
            manifest["datasets"][dataset_name] = {
                "sheet": sheet_path.name,
                "eligible_pairs": 0,
                "pairs": [],
                "note": "No distinct successful strict-matched trajectory pair exists.",
            }
            print(f"No eligible strict pairs for {dataset_name}: {sheet_path}")
            continue

        selected_count = min(len(dataset), args.pairs_per_dataset)
        selected_indices = rng.sample(range(len(dataset)), selected_count)
        id_to_item = {dataset.dataset[index]["id"]: dataset.dataset[index] for index in range(len(dataset.dataset))}
        render_records = []
        manifest_records = []
        for sample_index in selected_indices:
            sample = dataset[sample_index]
            item_a = id_to_item[sample.trajectory_a.id]
            item_b = id_to_item[sample.trajectory_b.id]
            if not has_same_source_and_view(item_a, item_b):
                raise RuntimeError(f"Strict matching invariant failed for {dataset_name} index {sample_index}")
            view = camera_view_from_trajectory(item_a)
            record = {
                "sample_index": sample_index,
                "task": sample.trajectory_a.task,
                "data_source": sample.trajectory_a.data_source,
                "camera_view": view,
                "trajectory_a_id": sample.trajectory_a.id,
                "trajectory_b_id": sample.trajectory_b.id,
                "trajectory_a_sampled_frames": int(sample.trajectory_a.frames_shape[0]),
                "trajectory_b_sampled_frames": int(sample.trajectory_b.frames_shape[0]),
                "trajectory_a_frames": _display_frames(sample.trajectory_a, args.display_frames),
                "trajectory_b_frames": _display_frames(sample.trajectory_b, args.display_frames),
            }
            render_records.append(record)
            manifest_records.append({
                key: value
                for key, value in record.items()
                if key not in {"trajectory_a_frames", "trajectory_b_frames"}
            })

        _render_dataset_sheet(sheet_path, dataset_name, render_records, args.display_frames)
        manifest["datasets"][dataset_name] = {
            "sheet": sheet_path.name,
            "eligible_pairs": len(dataset),
            "pairs": manifest_records,
        }
        print(f"Rendered {dataset_name}: {sheet_path}")

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
