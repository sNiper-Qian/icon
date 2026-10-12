#!/usr/bin/env python3
"""Match exported OXE episodes to videos in raw Robometer datasets."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from datasets import load_from_disk


def _endpoint_features(item: tuple[str, int]) -> tuple[str, int, list[int], list[int]]:
    path, size = item
    capture = cv2.VideoCapture(path)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_first, first = capture.read()
    if frame_count > 1:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
    ok_last, last = capture.read()
    capture.release()
    if not ok_first:
        raise RuntimeError(f"Could not decode first frame: {path}")
    if not ok_last:
        last = first
    first = cv2.resize(first, (size, size), interpolation=cv2.INTER_AREA)
    last = cv2.resize(last, (size, size), interpolation=cv2.INTER_AREA)
    return path, frame_count, first.reshape(-1).tolist(), last.reshape(-1).tolist()


def _source_features(path: Path, source_shape: list[int], size: int) -> tuple[int, np.ndarray, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_first, first = capture.read()
    if frame_count > 1:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
    ok_last, last = capture.read()
    capture.release()
    if not ok_first:
        raise RuntimeError(f"Could not decode first frame: {path}")
    if not ok_last:
        last = first

    # The OXE export pads odd image dimensions for H.264. Remove that padding
    # before comparing with Robometer's square-resized copy.
    height, width = source_shape[:2]
    first = first[:height, :width]
    last = last[:height, :width]
    first = cv2.resize(first, (size, size), interpolation=cv2.INTER_AREA)
    last = cv2.resize(last, (size, size), interpolation=cv2.INTER_AREA)
    return frame_count, first.reshape(-1), last.reshape(-1)


def _sequence_features(
    path: str | Path, size: int, num_samples: int, source_shape: list[int] | None = None
) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if source_shape is not None:
            height, width = source_shape[:2]
            frame = frame[:height, :width]
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not decode frames: {path}")
    indices = np.rint(np.linspace(0, len(frames) - 1, num_samples)).astype(int)
    return np.asarray([frames[index].reshape(-1) for index in indices], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache",
        action="append",
        nargs=2,
        metavar=("SPLIT", "PATH"),
        required=True,
        help="Raw metadata cache label and metadata_dataset path.",
    )
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--feature-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-k", type=int, default=10)
    parser.add_argument("--sequence-frames", type=int, default=8)
    parser.add_argument("--sequence-feature-size", type=int, default=24)
    args = parser.parse_args()

    manifest_path = args.export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    episodes = manifest["videos"]
    wanted_tasks = {episode["instruction"] for episode in episodes}

    candidates: list[dict] = []
    for split, cache_path in args.cache:
        dataset = load_from_disk(cache_path)
        for index, row in enumerate(dataset):
            if row["task"] in wanted_tasks:
                candidates.append(
                    {
                        "split": split,
                        "index": index,
                        "id": row["id"],
                        "task": row["task"],
                        "path": row["frames_path"],
                    }
                )

    feature_inputs = [(candidate["path"], args.feature_size) for candidate in candidates]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        decoded = list(executor.map(_endpoint_features, feature_inputs, chunksize=16))

    by_task: dict[str, list[dict]] = {}
    for candidate, (_, frame_count, first, last) in zip(candidates, decoded):
        candidate["frame_count"] = frame_count
        candidate["first"] = first
        candidate["last"] = last
        by_task.setdefault(candidate["task"], []).append(candidate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for episode in episodes:
        source_path = args.export_dir / episode["file"]
        source_count, source_first, source_last = _source_features(
            source_path, episode["source_shape"], args.feature_size
        )
        pool = by_task[episode["instruction"]]
        first = np.asarray([row["first"] for row in pool], dtype=np.float32)
        last = np.asarray([row["last"] for row in pool], dtype=np.float32)
        scores = (
            np.abs(first - source_first.astype(np.float32)).mean(axis=1)
            + np.abs(last - source_last.astype(np.float32)).mean(axis=1)
        ) / 2.0
        endpoint_order = np.argsort(scores)[: args.rerank_k]
        source_sequence = _sequence_features(
            source_path,
            args.sequence_feature_size,
            args.sequence_frames,
            episode["source_shape"],
        )
        sequence_scores = []
        for rank in endpoint_order:
            candidate_sequence = _sequence_features(
                pool[int(rank)]["path"],
                args.sequence_feature_size,
                args.sequence_frames,
            )
            sequence_scores.append(float(np.abs(candidate_sequence - source_sequence).mean()))
        reranked = sorted(
            zip(endpoint_order.tolist(), sequence_scores), key=lambda pair: pair[1]
        )[: args.top_k]
        ranked = []
        for rank, sequence_score in reranked:
            row = pool[int(rank)]
            ranked.append(
                {
                    "score_sequence_mae": sequence_score,
                    "score_endpoint_mae": float(scores[rank]),
                    "split": row["split"],
                    "dataset_index": row["index"],
                    "id": row["id"],
                    "task": row["task"],
                    "raw_video": row["path"],
                    "raw_frame_count": row["frame_count"],
                }
            )
        best = ranked[0]
        suffix = Path(best["raw_video"]).parts[-3] + "_" + Path(best["raw_video"]).parts[-2]
        link = args.output_dir / f"{source_path.stem}__{best['split']}__{suffix}.mp4"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(best["raw_video"])
        results.append(
            {
                "episode_index": episode["episode_index"],
                "source_video": str(source_path.resolve()),
                "source_frame_count": source_count,
                "instruction": episode["instruction"],
                "match_link": str(link.absolute()),
                "candidates_with_same_instruction": len(pool),
                "top_matches": ranked,
            }
        )

    output = {
        "method": (
            "same instruction; shortlist by endpoint RGB MAE, then rank using MAE over "
            f"{args.sequence_frames} uniformly sampled RGB frames"
        ),
        "source_manifest": str(manifest_path.resolve()),
        "num_sources": len(episodes),
        "num_raw_candidates": len(candidates),
        "matches": results,
    }
    (args.output_dir / "matches.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {len(results)} matches to {args.output_dir / 'matches.json'}")


if __name__ == "__main__":
    main()
