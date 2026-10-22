#!/usr/bin/env python3
"""Render first/middle/last frames for camera review; audit recorded context pairs."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-matches", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for task in manifest["tasks"]:
        canvas = Image.new("RGB", (1280, 780), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), f"{task['task_index']:02d}: {task['task']}", fill="black")
        pair_results = []
        for pair_index, record in enumerate(task["trajectories"]):
            for context in (True, False):
                col = pair_index * 2 + int(not context)
                path = record["context_video_path" if context else "video_path"]
                draw.text(
                    (col * 320 + 5, 25),
                    f"{record['display_quality']} {'context' if context else 'query'}",
                    fill="black",
                )
                capture = cv2.VideoCapture(path)
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if count < 1:
                    raise ValueError(f"Unreadable video: {path}")
                for position, index in enumerate([0, (count - 1) // 2, count - 1]):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {path} frame {index}")
                    frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frame.thumbnail((312, 238))
                    canvas.paste(frame, (col * 320 + 4, position * 245 + 43))
                capture.release()
            if args.audit_matches:
                from robometer.data.datasets.base import context_source_and_view, has_same_source_and_view

                def row(prefix, record=record):
                    return {
                        "data_source": "simulation_data/success_data"
                        if "success_data/" in record[prefix + "source_path"]
                        else "simulation_data/simulation_data",
                        "source_path": record[prefix + "source_path"],
                        "source_sha256": record[prefix + "source_sha256"],
                    }

                query, context_row = row(""), row("context_")
                pair_results.append({
                    "id": record["id"],
                    "quality": record["display_quality"],
                    "context_id": record["context_trajectory_id"],
                    "query_key": context_source_and_view(query),
                    "context_key": context_source_and_view(context_row),
                    "same_verified_camera": has_same_source_and_view(query, context_row),
                })
        plot = args.output_dir / f"task_{task['task_index']:02d}_camera_review.jpg"
        canvas.save(plot)
        report.append({
            "task_index": task["task_index"],
            "task": task["task"],
            "contact_sheet": str(plot),
            "pairs": pair_results,
        })
    (args.output_dir / "camera_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
