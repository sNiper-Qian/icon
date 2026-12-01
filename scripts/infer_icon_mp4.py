#!/usr/bin/env python3
"""Score up to eight frames of an MP4 with ICON-4B.

The optional context MP4 should show a different successful execution of the
same task, preferably in the same camera view and environment.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


FRAME_CAP = 8


def sample_video(path: Path, *, pad_query: bool) -> tuple[np.ndarray, list[int], int, float | None]:
    """Decode RGB frames evenly, including both endpoints; pad short queries."""
    import decord

    if not path.is_file():
        raise FileNotFoundError(path)
    reader = decord.VideoReader(str(path), num_threads=1)
    total = len(reader)
    if total == 0:
        raise ValueError(f"Video contains no frames: {path}")

    indices = np.rint(np.linspace(0, total - 1, min(FRAME_CAP, total))).astype(int).tolist()
    frames = reader.get_batch(indices).asnumpy()  # decord returns RGB uint8
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 frames from {path}, got {frames.shape} {frames.dtype}")
    if pad_query and len(indices) < FRAME_CAP:
        frames = np.concatenate(
            [frames, np.repeat(frames[-1:], FRAME_CAP - len(indices), axis=0)], axis=0
        )

    fps = float(reader.get_avg_fps())
    if not math.isfinite(fps) or fps <= 0:
        fps = None
    return frames, indices, total, fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Query MP4 to score")
    parser.add_argument("--instruction", required=True, help="Natural-language task instruction")
    parser.add_argument(
        "--context-video", type=Path,
        help="Optional distinct successful MP4 of the same task (recommended)",
    )
    parser.add_argument("--model-path", default="sniper-qian/ICON-4B", help="Hub ID or local checkpoint")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    if not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if args.context_video is not None and args.video.resolve() == args.context_video.resolve():
        parser.error("--context-video must be a different execution from --video")

    query_frames, query_indices, query_total, fps = sample_video(args.video, pad_query=True)
    context_frames = None
    context_indices = None
    if args.context_video is not None:
        context_frames, context_indices, _, _ = sample_video(args.context_video, pad_query=False)

    from robometer.data.dataset_types import ProgressSample, Trajectory
    from robometer.evals.baselines.rbm_model import RBMModel

    model = RBMModel(args.model_path)
    config = model.exp_config.data
    if config.max_frames != FRAME_CAP or config.context_frames != FRAME_CAP:
        raise ValueError("This example expects an ICON-4B checkpoint configured for eight frames")
    if config.conditioning_mode != "language_context" or not config.include_language_with_context:
        raise ValueError("This example expects a language-plus-context ICON-4B checkpoint")

    query = Trajectory(
        frames=query_frames, frames_shape=tuple(query_frames.shape), task=args.instruction
    )
    context = None
    if context_frames is not None:
        context = Trajectory(
            frames=context_frames, frames_shape=tuple(context_frames.shape), task=args.instruction
        )
    prediction = model.compute_batched_progress(
        [ProgressSample(trajectory=query, context_trajectory=context)]
    )[0]
    if len(prediction) != FRAME_CAP or not all(math.isfinite(float(x)) for x in prediction):
        raise ValueError(f"Expected {FRAME_CAP} finite progress predictions, got {prediction}")
    progress = [float(x) for x in prediction[: len(query_indices)]]
    result = {
        "model": args.model_path,
        "video": str(args.video),
        "instruction": args.instruction,
        "conditioning": "language+context" if context is not None else "language-only fallback",
        "context_video": str(args.context_video) if context is not None else None,
        "source_frame_count": query_total,
        "source_frame_indices": query_indices,
        "source_times_seconds": [round(i / fps, 3) for i in query_indices] if fps else None,
        "context_frame_indices": context_indices,
        "predicted_progress": progress,
        "final_sampled_progress": progress[-1],
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
