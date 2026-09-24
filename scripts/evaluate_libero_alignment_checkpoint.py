#!/usr/bin/env python3
"""Evaluate an alignment checkpoint on held-out seen-task and unseen-task LIBERO cohorts."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import yaml
from omegaconf import OmegaConf
from torch.utils.data import Subset
from transformers import TrainingArguments

from robometer.configs.experiment_configs import ExperimentConfig
from robometer.data.datasets.alignment import AlignmentDataset
from robometer.data.datasets.base import resolve_dataset_keys
from robometer.trainers.alignment_trainer import AlignmentTrainer
from robometer.utils.config_utils import convert_hydra_to_dataclass
from robometer.utils.setup_utils import (
    model_has_peft,
    setup_batch_collator,
    setup_model_and_processor,
    setup_peft_model,
)


def _checkpoint_step(path: Path) -> int:
    state_path = path / "trainer_state.json"
    if not state_path.is_file():
        return -1
    return int(json.loads(state_path.read_text()).get("global_step", -1))


def newest_checkpoint(run_dir: Path) -> Path:
    candidates = [path for path in run_dir.iterdir() if path.is_dir() and (path / "trainer_state.json").is_file()]
    if not candidates:
        raise FileNotFoundError(f"No complete checkpoint found below {run_dir}")
    return max(
        candidates,
        key=lambda path: (
            _checkpoint_step(path),
            (path / "peft_target_module.json").is_file(),
            path.stat().st_mtime,
        ),
    )


def load_experiment_config(checkpoint: Path) -> ExperimentConfig:
    candidates = (checkpoint / "config.yaml", checkpoint.parent / "config.yaml")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(f"No config.yaml found for {checkpoint}")
    return convert_hydra_to_dataclass(OmegaConf.create(yaml.safe_load(config_path.read_text())), ExperimentConfig)


def eligible_ids(dataset: AlignmentDataset) -> set[str]:
    return {
        str(dataset.dataset[index]["id"])
        for indices in dataset._eligible_by_task.values()
        for index in indices
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("logs/libero_host_alignment"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--processed-datasets", type=Path, default=Path("libero_processed_datasets"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, help="Deterministically sample at most this many pairs per split")
    parser.add_argument(
        "--split",
        choices=("both", "train", "seen_heldout", "unseen"),
        default="both",
        help="Evaluation cohort to run (default: both)",
    )
    parser.add_argument("--standard-loader", action="store_true", help="Disable Unsloth while loading the checkpoint")
    args = parser.parse_args()

    checkpoint = args.checkpoint or newest_checkpoint(args.run_dir)
    checkpoint = checkpoint.resolve()
    os.environ["ROBOMETER_PROCESSED_DATASETS_PATH"] = str(args.processed_datasets.resolve())
    cfg = load_experiment_config(checkpoint)
    cfg.data.train_datasets = resolve_dataset_keys(cfg.data.train_datasets, split="train")
    cfg.data.eval_datasets = resolve_dataset_keys(cfg.data.eval_datasets, split="eval")
    if args.standard_loader:
        cfg.model.use_unsloth = False

    reference_cfg = copy.deepcopy(cfg.data)
    reference_cfg.eval_datasets = copy.deepcopy(cfg.data.train_datasets)
    training_reference = AlignmentDataset(reference_cfg, is_evaluation=True)
    seen_tasks = set(training_reference._eligible_by_task)
    seen_trajectory_ids = eligible_ids(training_reference)

    heldout_seen = AlignmentDataset(
        cfg.data,
        is_evaluation=True,
        allowed_tasks=seen_tasks,
        excluded_trajectory_ids=seen_trajectory_ids,
    )
    completely_unseen = AlignmentDataset(cfg.data, is_evaluation=True, excluded_tasks=seen_tasks)

    tokenizer, processor, model = setup_model_and_processor(
        cfg.model,
        hf_model_id=str(checkpoint),
        peft_config=cfg.peft,
    )
    if cfg.model.use_peft and not model_has_peft(model):
        model = setup_peft_model(model, cfg.peft)
    model.eval()
    collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)

    output = args.output or checkpoint / "alignment_split_eval"
    output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output),
        per_device_eval_batch_size=args.batch_size,
        bf16=cfg.training.bf16,
        fp16=cfg.training.fp16,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=cfg.data.dataloader_pin_memory,
    )
    trainer = AlignmentTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        config=cfg,
    )

    metrics = {}
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_step": _checkpoint_step(checkpoint),
        "split_definition": {
            "train": "successful trajectories from the alignment training-source datasets",
            "seen_heldout": "eval-source trajectories from training tasks, excluding every training trajectory ID",
            "unseen": "eval-source trajectories whose task text is absent from alignment training",
        },
        "metrics": metrics,
    }
    result_path = output / "metrics.json"
    # Keep the original held-out/unseen positions stable so their deterministic
    # sampling seeds do not change when the training-source cohort is requested.
    split_datasets = (
        ("seen_heldout", heldout_seen),
        ("unseen", completely_unseen),
        ("train", training_reference),
    )
    for split_index, (name, dataset) in enumerate(split_datasets):
        if args.split != "both" and name != args.split:
            continue
        sample_indices = list(range(len(dataset)))
        if args.max_samples is not None and args.max_samples < len(sample_indices):
            split_rng = random.Random(cfg.data.seed + 10_007 * (split_index + 1))
            sample_indices = sorted(split_rng.sample(sample_indices, args.max_samples))
        eval_dataset = Subset(dataset, sample_indices)
        sampled_tasks = {dataset._anchors[index % len(dataset._anchors)][0] for index in sample_indices}
        split_metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix=f"eval_{name}")
        metrics[name] = {
            "num_pairs": len(eval_dataset),
            "num_tasks": len(sampled_tasks),
            "sample_indices": sample_indices,
            **split_metrics,
        }
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True))

    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Saved {result_path}")


if __name__ == "__main__":
    main()
