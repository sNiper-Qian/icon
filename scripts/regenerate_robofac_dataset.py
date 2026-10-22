#!/usr/bin/env python3
"""Regenerate an RBM-format RoboFAC dataset from the official source tree.

Output video names are derived from the official relative source path rather
than from enumeration order. This makes interrupted or repeated conversions
safe when the source discovery order changes.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import datasets
import imageio_ffmpeg
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from dataset_upload.dataset_loaders.robofac_loader import (
    _discover_robofac_trajectories,
    _load_test_qa_annos,
    _load_training_qa,
)
from dataset_upload.helpers import create_trajectory_video_optimized


ID_NAMESPACE = uuid.UUID("be46af6a-dbc7-5269-b2ed-98b815e442b6")


def _ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg"):
        return
    wrapper_dir = Path(tempfile.mkdtemp(prefix="robofac_ffmpeg_"))
    (wrapper_dir / "ffmpeg").symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PATH"] = str(wrapper_dir) + os.pathsep + os.environ.get("PATH", "")


def _stable_key(source_relative_path: str) -> str:
    return hashlib.sha256(source_relative_path.encode("utf-8")).hexdigest()[:24]


def _load_frames_with_bundled_ffmpeg(source_path: str) -> np.ndarray:
    """Decode videos in software, including AV1 files unsupported by OpenCV."""
    reader = imageio_ffmpeg.read_frames(source_path, pix_fmt="rgb24")
    metadata = next(reader)
    width, height = metadata["size"]
    try:
        frames = [
            np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3).copy()
            for frame in reader
        ]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"No frames decoded from {source_path}")
    return np.stack(frames)


def _encode_one(args: tuple[str, str, int, int, int | None, bool]) -> tuple[str, int]:
    source_path, output_path, max_frames, fps, shortest_edge_size, center_crop = args
    frames = _load_frames_with_bundled_ffmpeg(source_path)
    create_trajectory_video_optimized(
        frames,
        output_path,
        max_frames=max_frames,
        fps=fps,
        shortest_edge_size=shortest_edge_size,
        center_crop=center_crop,
    )
    capture = cv2.VideoCapture(output_path)
    output_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    capture.release()
    if output_frames <= 0:
        raise RuntimeError(f"Encoded video is unreadable: {output_path}")
    return output_path, output_frames


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--shortest-edge-size", type=int, default=240)
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument(
        "--language-vector-parquet",
        type=Path,
        help="Reuse task language vectors from an existing RBM parquet file.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    subset_dir = output_dir / "robofac"
    video_dir = subset_dir / "videos"
    parquet_path = subset_dir / "train-00000-of-00001.parquet"

    if parquet_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite completed metadata: {parquet_path}. "
            "Choose a fresh --output-dir."
        )
    video_dir.mkdir(parents=True, exist_ok=True)
    _ensure_ffmpeg()

    video_id_to_desc, task_folder_to_desc = _load_training_qa(source_dir)
    test_video_desc, test_task_desc = _load_test_qa_annos(source_dir)
    video_id_to_desc.update(test_video_desc)
    task_folder_to_desc.update(test_task_desc)
    discovered = _discover_robofac_trajectories(
        source_dir,
        video_id_to_desc=video_id_to_desc,
        task_folder_to_desc=task_folder_to_desc,
    )
    if args.max_trajectories is not None:
        discovered = discovered[: args.max_trajectories]
    if not discovered:
        raise RuntimeError(f"No RoboFAC MP4 files found below {source_dir}")

    rows: list[dict] = []
    encode_args = []
    seen_keys: set[str] = set()
    for source_path, task, quality_label, data_source in discovered:
        source_relative_path = source_path.relative_to(source_dir).as_posix()
        stable_key = _stable_key(source_relative_path)
        if stable_key in seen_keys:
            raise RuntimeError(f"Stable-key collision for {source_relative_path}: {stable_key}")
        seen_keys.add(stable_key)
        output_path = video_dir / f"trajectory_{stable_key}.mp4"
        relative_output_path = output_path.relative_to(output_dir).as_posix()
        rows.append(
            {
                "id": str(uuid.uuid5(ID_NAMESPACE, source_relative_path)),
                "task": task,
                "data_source": data_source,
                "frames": relative_output_path,
                "is_robot": True,
                "quality_label": quality_label,
                "partial_success": 1.0 if quality_label == "successful" else 0.0,
                "source_path": source_relative_path,
            }
        )
        encode_args.append(
            (
                str(source_path),
                str(output_path),
                args.max_frames,
                args.fps,
                args.shortest_edge_size,
                args.center_crop,
            )
        )

    print(f"Discovered {len(rows)} videos across {len({row['task'] for row in rows})} tasks")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        encoded = list(
            tqdm(
                executor.map(_encode_one, encode_args, chunksize=1),
                total=len(encode_args),
                desc="Encoding RoboFAC videos",
                unit="video",
            )
        )
    if len(encoded) != len(rows):
        raise RuntimeError(f"Encoded {len(encoded)} videos for {len(rows)} metadata rows")

    tasks = sorted({row["task"] for row in rows})
    if args.language_vector_parquet is not None:
        vector_table = pq.read_table(
            str(args.language_vector_parquet), columns=["task", "lang_vector"]
        )
        task_vectors = {}
        for item in vector_table.to_pylist():
            task_vectors.setdefault(
                item["task"], np.asarray(item["lang_vector"], dtype=np.float32).tolist()
            )
        missing_tasks = sorted(set(tasks) - set(task_vectors))
        if missing_tasks:
            raise RuntimeError(
                "Language-vector parquet is missing task annotations: "
                + ", ".join(missing_tasks)
            )
    else:
        from sentence_transformers import SentenceTransformer

        language_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        task_vectors = {
            task: np.asarray(language_model.encode(task), dtype=np.float32).tolist()
            for task in tasks
        }
    for row in rows:
        row["lang_vector"] = task_vectors[row["task"]]

    features = datasets.Features(
        {
            "id": datasets.Value("string"),
            "task": datasets.Value("string"),
            "lang_vector": datasets.Sequence(datasets.Value("float32")),
            "data_source": datasets.Value("string"),
            "frames": datasets.Value("string"),
            "is_robot": datasets.Value("bool"),
            "quality_label": datasets.Value("string"),
            "partial_success": datasets.Value("float32"),
            "source_path": datasets.Value("string"),
        }
    )
    dataset = datasets.Dataset.from_list(rows, features=features)
    dataset.to_parquet(str(parquet_path))
    print(f"Saved {len(dataset)} trajectories to {parquet_path}")


if __name__ == "__main__":
    main()
