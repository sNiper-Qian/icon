#!/usr/bin/env bash
set -euo pipefail

export ROBOMETER_DATASET_PATH="${ROBOMETER_DATASET_PATH:-/data/robometer_raw_datasets}"
export ROBOMETER_RAW_METADATA_CACHE_PATH="${ROBOMETER_RAW_METADATA_CACHE_PATH:-/data/robometer_raw_metadata_cache}"
export ROBOMETER_PROCESSED_DATASETS_PATH="${ROBOMETER_PROCESSED_DATASETS_PATH:-/share/cqian/robometer_processed_datasets}"
: "${DTW_PAIR_LABEL_CACHE:?Set DTW_PAIR_LABEL_CACHE to the pair-keyed DTW cache}"
: "${DTW_COVERAGE_AUDIT_OUTPUT:?Set DTW_COVERAGE_AUDIT_OUTPUT to an output .jsonl path}"
export DTW_COVERAGE_AUDIT_WORKERS="${DTW_COVERAGE_AUDIT_WORKERS:-32}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
"${PYTHON_BIN}" scripts/audit_training_dtw_pair_coverage.py \
    data.dataset_type=strategy_first \
    data.dataset_backend=processed \
    data.conditioning_mode=language_context \
    data.context_frames=8 \
    data.require_same_source_and_view=true \
    'data.train_datasets=[rbm-1m-id]' \
    'data.eval_datasets=[rbm-1m-ood]' \
    data.max_frames=8 \
    data.max_frames_after_preprocessing=64 \
    data.min_frames_per_trajectory=5 \
    data.max_trajectories=-1 \
    data.load_embeddings=false \
    data.dataset_preference_ratio=0.7 \
    data.traj_same_source_prob=0.5 \
    data.partial_success_threshold=0.2 \
    data.min_success=0.5 \
    data.max_success=1.0 \
    'data.sample_type_ratio=[1,0,0]' \
    'data.preference_strategy_ratio=[1,1,1,1]' \
    'data.progress_strategy_ratio=[1,1,1,1]' \
    data.seed=42 \
    loss.progress_loss_type=discrete \
    loss.progress_discrete_bins=10 \
    "$@"
