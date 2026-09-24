#!/usr/bin/env python3
"""Render exact evaluated alignment pairs as labeled side-by-side MP4 videos."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
from evaluate_libero_alignment_checkpoint import load_experiment_config
from PIL import Image, ImageDraw, ImageFont
from visualize_libero_alignment_checkpoint import _build_datasets

from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.datasets.base import resolve_dataset_keys

DEFAULT_PAIRS = ("seen_heldout:7", "seen_heldout:9", "unseen:3")


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    image = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    panel = Image.new("RGB", (width, height), (12, 12, 12))
    panel.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return panel


def _source_positions(trajectory, frame_count: int) -> list[float]:
    metadata = trajectory.metadata or {}
    source_length = int(metadata.get("alignment_source_length", frame_count))
    indices = metadata.get("alignment_frame_indices", list(range(frame_count)))
    denominator = max(source_length - 1, 1)
    return [float(index) / denominator for index in indices]


def _draw_progress_bar(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, progress: float) -> None:
    draw.rounded_rectangle((x0, y, x1, y + 10), radius=5, fill=(65, 65, 65))
    draw.rounded_rectangle((x0, y, x0 + round((x1 - x0) * progress), y + 10), radius=5, fill=(50, 220, 100))


def _render_pair(
    output_path: Path,
    split_name: str,
    pair_index: int,
    record: dict,
    trajectory_a,
    trajectory_b,
    fps: int,
    preserve_raw_timing: bool = False,
) -> None:
    frames_a = convert_frames_to_pil_images(trajectory_a.frames, trajectory_a.frames_shape)
    frames_b = convert_frames_to_pil_images(trajectory_b.frames, trajectory_b.frames_shape)
    positions_a = _source_positions(trajectory_a, len(frames_a))
    positions_b = _source_positions(trajectory_b, len(frames_b))
    frame_count = max(len(frames_a), len(frames_b))
    panel_size = 512
    header_height = 108
    width, height = panel_size * 2, panel_size + header_height
    title_font = _font(23)
    label_font = _font(20)
    small_font = _font(16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("Failed to open ffmpeg input pipe")
    try:
        for frame_index in range(frame_count):
            if preserve_raw_timing:
                # Advance both trajectories by exactly one source frame. Hold the
                # shorter trajectory's final frame while the longer one finishes.
                index_a = min(frame_index, len(frames_a) - 1)
                index_b = min(frame_index, len(frames_b) - 1)
            else:
                index_a = round(frame_index * (len(frames_a) - 1) / max(frame_count - 1, 1))
                index_b = round(frame_index * (len(frames_b) - 1) / max(frame_count - 1, 1))
            progress_a = positions_a[index_a]
            progress_b = positions_b[index_b]
            canvas = Image.new("RGB", (width, height), (22, 22, 22))
            canvas.paste(_fit_image(frames_a[index_a], panel_size, panel_size), (0, header_height))
            canvas.paste(_fit_image(frames_b[index_b], panel_size, panel_size), (panel_size, header_height))
            draw = ImageDraw.Draw(canvas)
            task = record["task"]
            if len(task) > 75:
                task = f"{task[:72]}..."
            draw.text((width // 2, 7), task, fill="white", font=title_font, anchor="ma")
            draw.text(
                (panel_size // 2, 42),
                f"A  {record['trajectory_a_id'][-8:]}",
                fill=(105, 190, 255),
                font=label_font,
                anchor="ma",
            )
            draw.text(
                (panel_size + panel_size // 2, 42),
                f"B  {record['trajectory_b_id'][-8:]}",
                fill=(255, 175, 90),
                font=label_font,
                anchor="ma",
            )
            draw.text(
                (panel_size // 2, 69),
                f"source progress {progress_a:.3f}",
                fill=(220, 220, 220),
                font=small_font,
                anchor="ma",
            )
            draw.text(
                (panel_size + panel_size // 2, 69),
                f"source progress {progress_b:.3f}",
                fill=(220, 220, 220),
                font=small_font,
                anchor="ma",
            )
            _draw_progress_bar(draw, 30, panel_size - 30, 91, progress_a)
            _draw_progress_bar(draw, panel_size + 30, width - 30, 91, progress_b)
            draw.line((panel_size, header_height, panel_size, height), fill=(240, 240, 240), width=2)
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit status {return_code}")
    print(f"Rendered {split_name} pair {pair_index:02d}: {output_path}")


def _load_raw_trajectory(dataset, task: str, trajectory_id: str):
    """Load every source frame for an evaluated trajectory ID."""
    for trajectory_idx in dataset._eligible_by_task.get(task, []):
        item = dataset.dataset[trajectory_idx]
        if str(item.get("id")) == trajectory_id:
            return dataset._trajectory_loader._get_traj_from_data(
                item,
                pad_frames=False,
                truncate_to_max_frames=False,
            )
    raise KeyError(f"Could not find raw trajectory {trajectory_id!r} for task {task!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pair", action="append", dest="pairs", help="Pair selection formatted as SPLIT:INDEX")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--processed-datasets", type=Path, default=Path("libero_processed_datasets"))
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument(
        "--raw-frames",
        action="store_true",
        help="Render every source frame at the same FPS without duration normalization",
    )
    args = parser.parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")

    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    checkpoint = Path(manifest["checkpoint"])
    output = (args.output or manifest_path.parent / "videos").resolve()
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())
    cfg = load_experiment_config(checkpoint)
    cfg.data.train_datasets = resolve_dataset_keys(cfg.data.train_datasets, split="train")
    cfg.data.eval_datasets = resolve_dataset_keys(cfg.data.eval_datasets, split="eval")
    datasets = _build_datasets(cfg)

    for selection in args.pairs or DEFAULT_PAIRS:
        split_name, raw_index = selection.rsplit(":", 1)
        pair_index = int(raw_index)
        record = manifest["splits"][split_name]["pairs"][pair_index]
        sample = datasets[split_name][record["sample_index"]]
        if sample.trajectory_a.id != record["trajectory_a_id"] or sample.trajectory_b.id != record["trajectory_b_id"]:
            raise RuntimeError(f"Reconstructed pair does not match manifest for {split_name}:{pair_index}")
        trajectory_a = sample.trajectory_a
        trajectory_b = sample.trajectory_b
        suffix = "a_left_b_right"
        if args.raw_frames:
            trajectory_a = _load_raw_trajectory(
                datasets[split_name], record["task"], record["trajectory_a_id"]
            )
            trajectory_b = _load_raw_trajectory(
                datasets[split_name], record["task"], record["trajectory_b_id"]
            )
            suffix = "raw_a_left_b_right"
        output_path = output / f"{split_name}_pair_{pair_index:02d}_{suffix}.mp4"
        _render_pair(
            output_path,
            split_name,
            pair_index,
            record,
            trajectory_a,
            trajectory_b,
            args.fps,
            preserve_raw_timing=args.raw_frames,
        )


if __name__ == "__main__":
    main()
