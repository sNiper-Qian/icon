#!/usr/bin/env python3
"""Commit metadata for a cache whose large artifacts were synced separately."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def is_complete(cache_dir: Path) -> bool:
    return (
        (cache_dir / "processed_dataset").is_dir()
        and (cache_dir / "index_mappings.json").is_file()
        and (cache_dir / "dataset_info.json").is_file()
    )


def atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.publishing-{os.getpid()}")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def finalize(stage: Path, final: Path) -> None:
    if not is_complete(stage):
        raise RuntimeError(f"Staged cache is incomplete: {stage}")

    if is_complete(final):
        print(f"Final cache already complete: {final}", flush=True)
        shutil.rmtree(stage)
        return

    final.mkdir(parents=True, exist_ok=True)

    # Keep an interrupted commit visibly incomplete. dataset_info.json is the
    # final completion marker used by the dataset preprocessor.
    for filename in ("dataset_info.json", "index_mappings.json"):
        (final / filename).unlink(missing_ok=True)

    temporary_dataset = final / f".processed_dataset.publishing-{os.getpid()}"
    shutil.rmtree(temporary_dataset, ignore_errors=True)
    try:
        shutil.copytree(stage / "processed_dataset", temporary_dataset)
        final_dataset = final / "processed_dataset"
        shutil.rmtree(final_dataset, ignore_errors=True)
        os.replace(temporary_dataset, final_dataset)

        atomic_copy(stage / "index_mappings.json", final / "index_mappings.json")
        atomic_copy(stage / "dataset_info.json", final / "dataset_info.json")
    finally:
        shutil.rmtree(temporary_dataset, ignore_errors=True)

    if not is_complete(final):
        raise RuntimeError(f"Final cache verification failed: {final}")

    shutil.rmtree(stage)
    print(f"Published and removed staging cache: {final}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("final", type=Path)
    args = parser.parse_args()
    finalize(args.stage, args.final)


if __name__ == "__main__":
    main()
