#!/usr/bin/env python3
"""Render matched successful/failure RoboFAC reward curves for two checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import textwrap
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

QUALITY_ORDER = ("successful", "failure")
COLORS = {"language": "#e67e22", "context": "#2980b9"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language-results", type=Path, required=True)
    parser.add_argument("--context-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--context-config",
        type=Path,
        required=True,
        help="Training config for the context-conditioned checkpoint.",
    )
    parser.add_argument("--context-dataset", default="aliangdw_robofac_rbm_robofac")
    parser.add_argument(
        "--require-same-source-and-view",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reconstruct contexts with strict dataset source/view matching.",
    )
    parser.add_argument("--raw-dataset-root", type=Path, default=Path("/share/cqian/robometer_raw_datasets"))
    parser.add_argument(
        "--raw-metadata-cache-root",
        type=Path,
        default=Path("/share/cqian/robometer_raw_metadata_cache"),
    )
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-ms", type=int, default=160)
    return parser.parse_args()


def load_results(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text())
    return {str(row["id"]): row for row in rows}


def reconstruct_context_trajectories(
    context_results_path: Path,
    selected_ids: set[str],
    config_path: Path,
    dataset_name: str,
    raw_dataset_root: Path,
    raw_metadata_cache_root: Path,
    require_same_source_and_view: bool,
) -> tuple[dict[str, dict], int]:
    """Reconstruct the exact deterministic context chosen during evaluation."""
    os.environ["ROBOMETER_DATASET_PATH"] = str(raw_dataset_root.resolve())
    os.environ["ROBOMETER_RAW_METADATA_CACHE_PATH"] = str(raw_metadata_cache_root.resolve())

    import yaml

    from robometer.configs.experiment_configs import DataConfig
    from robometer.data.datasets.base import has_same_source_and_view
    from robometer.utils.setup_utils import setup_custom_eval_dataset

    raw_data_config = yaml.safe_load(config_path.read_text())["data"]
    valid_fields = {item.name for item in fields(DataConfig)}
    data_config = DataConfig(**{key: value for key, value in raw_data_config.items() if key in valid_fields})
    overrides = {
        "progress_pred_type": "absolute_wrt_total_frames",
        "dtw_label_cache_path": None,
        "dtw_pair_cache_require_hit": False,
        "dataset_backend": "raw",
        "load_embeddings": False,
        "require_same_source_and_view": require_same_source_and_view,
        "dataset_type": "rbm",
        "eval_datasets": [dataset_name],
    }
    for key, value in overrides.items():
        setattr(data_config, key, value)

    dataset = setup_custom_eval_dataset(
        cfg=data_config,
        sampler_type="policy_ranking",
        verbose=False,
        sampler_kwargs={
            "random_seed": 42,
            "require_context_trajectory": True,
            "trajectory_num_shards": 1,
            "trajectory_shard_index": 0,
            "num_examples_per_quality_pr": None,
            # RoboFAC carries numeric partial_success values, so policy ranking
            # uses the RoboArena-style branch. This large cap means all rows.
            "num_partial_successes": 1_000_000_000,
            "max_tasks": None,
            "use_frame_steps": False,
            "pad_frames": True,
        },
    )
    result_rows = json.loads(context_results_path.read_text())
    successful_indices = frozenset(dataset._combined_indices["quality_indices"].get("successful", []))
    index_by_id = {
        str(trajectory_id): index
        for index, trajectory_id in enumerate(dataset._cached_ids)
        if trajectory_id is not None
    }
    context_by_query: dict[str, dict] = {}
    model_context_frames = int(data_config.context_frames)
    for query_id in sorted(selected_ids):
        result_row = next((row for row in result_rows if str(row["id"]) == query_id), None)
        if result_row is None:
            raise RuntimeError(f"Selected query {query_id!r} is absent from context results")
        task = str(result_row["task"])
        reference_index = index_by_id.get(query_id)
        if reference_index is None:
            raise RuntimeError(f"Selected query {query_id!r} is absent from the reconstructed dataset")
        reference_row = dataset.dataset[reference_index]
        candidate_indices = [
            candidate_index
            for candidate_index in dataset._combined_indices["task_indices"].get(task, [])
            if candidate_index in successful_indices
            and dataset._cached_ids[candidate_index] is not None
            and str(dataset._cached_ids[candidate_index]) != query_id
            and (
                not require_same_source_and_view
                or has_same_source_and_view(reference_row, dataset.dataset[candidate_index])
            )
        ]
        if not candidate_indices:
            raise RuntimeError(f"No successful context exists for selected query {query_id!r}")
        context_key = f"{dataset._index_sampling_seed}\0{task}\0{query_id}".encode()
        context_position = int.from_bytes(hashlib.blake2b(context_key, digest_size=8).digest(), "little")
        context_index = candidate_indices[context_position % len(candidate_indices)]
        context_row = dataset.dataset[context_index]
        video_path = context_row.get("frames") or context_row.get("frames_path")
        if not isinstance(video_path, str):
            raise RuntimeError(f"Context {context_row.get('id')!r} has no raw video path")
        context_by_query[query_id] = {
            "id": str(context_row["id"]),
            "task": str(context_row["task"]),
            "quality_label": str(context_row["quality_label"]),
            "video_path": video_path,
            "data_source": str(context_row.get("data_source", "")),
        }
    return context_by_query, model_context_frames


def load_video(path: str, size: tuple[int, int] = (384, 216)) -> list[Image.Image]:
    capture = cv2.VideoCapture(path)
    frames: list[Image.Image] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not decode any frames from {path}")
    return frames


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return value[:90] or "task"


def reward_at(values: np.ndarray, fraction: float) -> float:
    if len(values) == 1:
        return float(values[0])
    return float(np.interp(fraction, np.linspace(0.0, 1.0, len(values)), values))


def draw_curve(
    draw: ImageDraw.ImageDraw,
    values: np.ndarray,
    bounds: tuple[int, int, int, int],
    color: str,
) -> None:
    x0, y0, x1, y1 = bounds
    xs = np.linspace(x0, x1, len(values))
    ys = y1 - np.clip(values, 0.0, 1.0) * (y1 - y0)
    points = [(int(x), int(y)) for x, y in zip(xs, ys, strict=False)]
    if len(points) > 1:
        draw.line(points, fill=color, width=4)
    for point in points:
        draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=color)


def select_examples(
    language: dict[str, dict],
    context: dict[str, dict],
    *,
    num_tasks: int,
    seed: int,
    require_same_camera: bool = False,
) -> list[tuple[str, dict[str, str]]]:
    by_task: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for trajectory_id, row in language.items():
        if trajectory_id not in context:
            continue
        other = context[trajectory_id]
        for field in ("task", "quality_label", "video_path", "source_sha256"):
            if row.get(field) != other.get(field):
                raise ValueError(f"Checkpoint results refer to different {field}: {trajectory_id}")
        by_task[str(row["task"])][str(row["quality_label"])].append(trajectory_id)

    eligible = sorted(
        task
        for task, qualities in by_task.items()
        if qualities["successful"] and qualities["failure"]
    )
    camera_groups = {}
    if require_same_camera:
        from robometer.data.datasets.base import context_source_and_view

        # The success and failure queries must share a camera too, not merely
        # have separate individually camera-matched contexts.
        for task in eligible:
            success_keys = {context_source_and_view(language[key]) for key in by_task[task]["successful"]}
            failure_keys = {context_source_and_view(language[key]) for key in by_task[task]["failure"]}
            shared = success_keys.intersection(failure_keys) - {None}
            if shared:
                camera_groups[task] = sorted(shared)
        eligible = [task for task in eligible if task in camera_groups]
    if len(eligible) < num_tasks:
        raise RuntimeError(f"Only {len(eligible)} tasks have both successful and failure trajectories")

    rng = random.Random(seed)
    tasks = sorted(rng.sample(eligible, num_tasks))
    selected: list[tuple[str, dict[str, str]]] = []
    for task in tasks:
        successes = sorted(by_task[task]["successful"])
        failures = sorted(by_task[task]["failure"])
        if require_same_camera:
            camera_key = camera_groups[task][rng.randrange(len(camera_groups[task]))]
            successes = [key for key in successes if context_source_and_view(language[key]) == camera_key]
            failures = [key for key in failures if context_source_and_view(language[key]) == camera_key]
        success_id = successes[rng.randrange(len(successes))]
        failure_id = failures[rng.randrange(len(failures))]
        selected.append(
            (
                task,
                {
                    "successful": success_id,
                    "failure": failure_id,
                },
            )
        )
    return selected


def filter_verified_camera_pairs(language: dict[str, dict], context: dict[str, dict]):
    """Exclude recorded pairs with unknown/different views before rendering."""
    from robometer.data.datasets.base import context_source_and_view, has_same_source_and_view

    accepted, excluded = set(), []
    for trajectory_id in language.keys() & context.keys():
        row = context[trajectory_id]
        reference = {
            "data_source": row.get("context_data_source"),
            "source_path": row.get("context_source_path"),
            "source_sha256": row.get("context_source_sha256"),
        }
        if not row.get("source_sha256") or not reference["source_sha256"]:
            raise ValueError("Strict RoboFAC rendering requires verified source provenance; rerun inference first")
        if has_same_source_and_view(row, reference):
            accepted.add(trajectory_id)
        else:
            excluded.append({
                "id": trajectory_id, "task": row["task"], "quality_label": row["quality_label"],
                "reason": "unknown_or_different_camera", "query_key": context_source_and_view(row),
                "context_key": context_source_and_view(reference),
            })
    return ({key: row for key, row in language.items() if key in accepted},
            {key: row for key, row in context.items() if key in accepted}, excluded)


def render_task(
    task: str,
    selected_ids: dict[str, str],
    language: dict[str, dict],
    context: dict[str, dict],
    context_trajectories: dict[str, dict],
    model_context_frames: int,
    output_path: Path,
    duration_ms: int,
) -> list[dict]:
    cell_width = 330
    video_size = (300, 169)
    title_height = 92
    chart_height = 210
    canvas_width = cell_width * len(QUALITY_ORDER) * 2
    canvas_height = title_height + video_size[1] + chart_height

    records = []
    query_videos: dict[str, list[Image.Image]] = {}
    context_videos: dict[str, list[Image.Image]] = {}
    for quality in QUALITY_ORDER:
        trajectory_id = selected_ids[quality]
        row_l = language[trajectory_id]
        row_c = context[trajectory_id]
        context_row = context_trajectories[trajectory_id]
        query_videos[quality] = load_video(str(row_l["video_path"]), size=video_size)
        context_videos[quality] = load_video(str(context_row["video_path"]), size=video_size)
        records.append(
            {
                "display_quality": quality,
                "official_quality_label": row_l["quality_label"],
                "id": trajectory_id,
                "video_path": row_l["video_path"],
                "num_video_frames": len(query_videos[quality]),
                "context_trajectory_id": context_row["id"],
                "context_video_path": context_row["video_path"],
                "context_quality_label": context_row["quality_label"],
                "context_num_video_frames": len(context_videos[quality]),
                "model_context_frames": model_context_frames,
                "language_rewards": row_l["progress_pred"],
                "context_rewards": row_c["progress_pred"],
                "language_final_reward": float(row_l["progress_pred"][-1]),
                "context_final_reward": float(row_c["progress_pred"][-1]),
                "source_path": row_l.get("source_path"),
                "source_sha256": row_l.get("source_sha256"),
                "context_source_path": row_c.get("context_source_path"),
                "context_source_sha256": row_c.get("context_source_sha256"),
            }
        )

    total_frames = max(
        len(value)
        for video_group in (query_videos, context_videos)
        for value in video_group.values()
    )
    title_font = font(22, bold=True)
    label_font = font(18, bold=True)
    small_font = font(14)
    frames_out: list[Image.Image] = []

    for animation_index in range(total_frames):
        fraction = animation_index / max(total_frames - 1, 1)
        canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
        draw = ImageDraw.Draw(canvas)
        title_lines = textwrap.wrap(task, width=92)[:2]
        for line_index, line in enumerate(title_lines):
            box = draw.textbbox((0, 0), line, font=title_font)
            draw.text(((canvas_width - (box[2] - box[0])) / 2, 8 + 27 * line_index), line, fill="black", font=title_font)
        note = f"Each query is paired with its exact successful context; model sampled {model_context_frames} evenly spaced context frames"
        note_box = draw.textbbox((0, 0), note, font=small_font)
        draw.text(((canvas_width - (note_box[2] - note_box[0])) / 2, 62), note, fill="#555555", font=small_font)

        for quality_index, quality in enumerate(QUALITY_ORDER):
            trajectory_id = selected_ids[quality]
            row_l = language[trajectory_id]
            row_c = context[trajectory_id]
            query_video = query_videos[quality]
            context_video = context_videos[quality]
            query_source_index = round(fraction * (len(query_video) - 1))
            context_source_index = round(fraction * (len(context_video) - 1))

            context_column = quality_index * 2
            x_context_cell = context_column * cell_width
            x_context_video = x_context_cell + (cell_width - video_size[0]) // 2
            canvas.paste(context_video[context_source_index], (x_context_video, title_height))
            context_label = f"Context for {quality.title()}"
            context_label_box = draw.textbbox((0, 0), context_label, font=label_font)
            draw.rectangle(
                (x_context_cell, title_height, x_context_cell + cell_width, title_height + 28),
                fill=(255, 255, 255, 215),
            )
            draw.text(
                (x_context_cell + (cell_width - (context_label_box[2] - context_label_box[0])) / 2, title_height + 3),
                context_label,
                fill="black",
                font=label_font,
            )
            context_id = context_trajectories[trajectory_id]["id"]
            context_note = f"Successful demonstration\nID: {context_id[:8]}…"
            draw.multiline_text(
                (x_context_cell + 22, title_height + video_size[1] + 48),
                context_note,
                fill="#333333",
                font=small_font,
                spacing=8,
                align="center",
            )

            query_column = context_column + 1
            x_cell = query_column * cell_width
            x_video = x_cell + (cell_width - video_size[0]) // 2
            canvas.paste(query_video[query_source_index], (x_video, title_height))

            display = quality.replace("_", " ").title()
            label_box = draw.textbbox((0, 0), display, font=label_font)
            label_x = x_cell + (cell_width - (label_box[2] - label_box[0])) / 2
            draw.rectangle((x_cell, title_height, x_cell + cell_width, title_height + 28), fill=(255, 255, 255, 215))
            draw.text((label_x, title_height + 3), display, fill="black", font=label_font)

            chart_left = x_cell + 40
            chart_right = x_cell + cell_width - 18
            chart_top = title_height + video_size[1] + 42
            chart_bottom = canvas_height - 28
            bounds = (chart_left, chart_top, chart_right, chart_bottom)
            draw.line((chart_left, chart_top, chart_left, chart_bottom), fill="#555555", width=2)
            draw.line((chart_left, chart_bottom, chart_right, chart_bottom), fill="#555555", width=2)
            draw.text((chart_left - 32, chart_top - 8), "1.0", fill="#555555", font=small_font)
            draw.text((chart_left - 25, chart_bottom - 8), "0", fill="#555555", font=small_font)

            values_l = np.asarray(row_l["progress_pred"], dtype=float)
            values_c = np.asarray(row_c["progress_pred"], dtype=float)
            draw_curve(draw, values_l, bounds, COLORS["language"])
            draw_curve(draw, values_c, bounds, COLORS["context"])
            current_x = int(chart_left + fraction * (chart_right - chart_left))
            draw.line((current_x, chart_top, current_x, chart_bottom), fill="#888888", width=2)
            for values, color in ((values_l, COLORS["language"]), (values_c, COLORS["context"])):
                current_reward = reward_at(values, fraction)
                current_y = int(chart_bottom - current_reward * (chart_bottom - chart_top))
                draw.ellipse((current_x - 6, current_y - 6, current_x + 6, current_y + 6), fill=color, outline="white", width=2)

            legend = f"Language {values_l[-1]:.3f}   Context {values_c[-1]:.3f}"
            legend_box = draw.textbbox((0, 0), legend, font=small_font)
            draw.text((x_cell + (cell_width - (legend_box[2] - legend_box[0])) / 2, chart_top - 25), legend, fill="#333333", font=small_font)

        frames_out.append(canvas)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_out[0].save(
        output_path,
        save_all=True,
        append_images=frames_out[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return records


def main() -> None:
    args = parse_args()
    language = load_results(args.language_results)
    context = load_results(args.context_results)
    camera_exclusions = []
    if args.require_same_source_and_view:
        language, context, camera_exclusions = filter_verified_camera_pairs(language, context)
    selections = select_examples(
        language,
        context,
        num_tasks=args.num_tasks,
        seed=args.seed,
        require_same_camera=args.require_same_source_and_view,
    )
    all_selected_ids = {
        trajectory_id
        for _, selected_ids in selections
        for trajectory_id in selected_ids.values()
    }
    if all(context[key].get("context_video_path") and context[key].get("context_num_frames") for key in all_selected_ids):
        # Use the context actually passed to inference, not a newly sampled one.
        context_trajectories = {
            key: {
                "id": context[key]["context_trajectory_id"],
                "task": context[key]["context_task"],
                "quality_label": context[key]["context_quality_label"],
                "video_path": context[key]["context_video_path"],
                "data_source": context[key]["context_data_source"],
            }
            for key in all_selected_ids
        }
        frame_counts = {context[key]["context_num_frames"] for key in all_selected_ids}
        if len(frame_counts) != 1:
            raise ValueError("Selected results have different context frame counts")
        model_context_frames = frame_counts.pop()
    else:
        context_trajectories, model_context_frames = reconstruct_context_trajectories(
            args.context_results,
            all_selected_ids,
            args.context_config,
            args.context_dataset,
            args.raw_dataset_root,
            args.raw_metadata_cache_root,
            args.require_same_source_and_view,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "language_results": str(args.language_results.resolve()),
        "context_results": str(args.context_results.resolve()),
        "context_config": str(args.context_config.resolve()),
        "context_dataset": args.context_dataset,
        "model_context_frames": model_context_frames,
        "require_same_source_and_view": args.require_same_source_and_view,
        "camera_matching": "verified_source_bound_view_groups" if args.require_same_source_and_view else "not_required",
        "camera_exclusions": camera_exclusions,
        "seed": args.seed,
        "num_tasks": args.num_tasks,
        "quality_note": "RoboFAC has binary official labels. One successful and one failure trajectory are selected deterministically per task.",
        "tasks": [],
    }
    for task_index, (task, selected_ids) in enumerate(selections, start=1):
        gif_path = args.output_dir / f"{task_index:02d}_{slugify(task)}.gif"
        records = render_task(
            task,
            selected_ids,
            language,
            context,
            context_trajectories,
            model_context_frames,
            gif_path,
            args.duration_ms,
        )
        manifest["tasks"].append(
            {
                "task_index": task_index,
                "task": task,
                "gif": str(gif_path.resolve()),
                "trajectories": records,
            }
        )
        print(f"Rendered {task_index}/{len(selections)}: {gif_path}")

    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
