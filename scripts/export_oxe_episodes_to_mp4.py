#!/usr/bin/env python3
"""Export the first episodes of an OXE/TFDS dataset as MP4 videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# OXE decoding is CPU-only; hiding GPUs avoids TensorFlow reserving training memory.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import imageio.v2 as imageio
import numpy as np
import tensorflow_datasets as tfds


def _decode_text(value) -> str:
    value = value.numpy()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _pad_to_even(image: np.ndarray) -> np.ndarray:
    """Pad odd image dimensions by edge replication for H.264 yuv420p."""
    height, width = image.shape[:2]
    return np.pad(
        image,
        ((0, height % 2), (0, width % 2), (0, 0)),
        mode="edge",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True, help="TFDS builder directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    if args.count < 1 or args.fps <= 0:
        raise ValueError("--count and --fps must be positive")

    dataset_path = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    builder = tfds.builder_from_directory(str(dataset_path))
    split_info = builder.info.splits[args.split]
    episodes = builder.as_dataset(split=args.split, shuffle_files=False)
    manifest = {
        "dataset": builder.name,
        "version": str(builder.version),
        "source": str(dataset_path),
        "split": args.split,
        "split_num_episodes": int(split_info.num_examples),
        "selection": f"first {args.count} episodes from deterministic shuffle_files=False iteration",
        "fps": args.fps,
        "videos": [],
    }

    for episode_index, episode in enumerate(episodes.take(args.count)):
        steps = episode["steps"]
        writer = None
        frame_count = 0
        instruction = None
        success = None
        declared_sequence_length = None
        source_shape = None
        encoded_shape = None
        video_name = f"episode_{episode_index:03d}.mp4"
        video_path = output / video_name
        try:
            for step in steps:
                observation = step["observation"]
                frame = observation["image"].numpy()
                if writer is None:
                    instruction = _decode_text(observation["natural_language_instruction"])
                    success = float(observation["episode_success"].numpy())
                    declared_sequence_length = int(observation["sequence_length"].numpy())
                    source_shape = list(frame.shape)
                    encoded_frame = _pad_to_even(frame)
                    encoded_shape = list(encoded_frame.shape)
                    writer = imageio.get_writer(
                        video_path,
                        fps=args.fps,
                        codec="libx264",
                        pixelformat="yuv420p",
                        macro_block_size=2,
                        ffmpeg_log_level="error",
                    )
                else:
                    encoded_frame = _pad_to_even(frame)
                writer.append_data(encoded_frame)
                frame_count += 1
        finally:
            if writer is not None:
                writer.close()

        if frame_count == 0:
            raise RuntimeError(f"Episode {episode_index} contains no image frames")
        manifest["videos"].append({
            "episode_index": episode_index,
            "file": video_name,
            "instruction": instruction,
            "episode_success": success,
            "declared_sequence_length": declared_sequence_length,
            "exported_frames": frame_count,
            "source_shape": source_shape,
            "encoded_shape": encoded_shape,
        })
        print(
            f"[{episode_index + 1:03d}/{args.count:03d}] {video_name}: "
            f"{frame_count} frames, success={success:g}, {instruction}"
        )

    manifest["num_exported"] = len(manifest["videos"])
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {len(manifest['videos'])} videos and {manifest_path}")


if __name__ == "__main__":
    main()
