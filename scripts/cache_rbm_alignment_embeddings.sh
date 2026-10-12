#!/usr/bin/env bash
set -euo pipefail

export ROBOMETER_DATASET_PATH="${ROBOMETER_DATASET_PATH:-/data/robometer_raw_datasets}"
export ROBOMETER_RAW_METADATA_CACHE_PATH="${ROBOMETER_RAW_METADATA_CACHE_PATH:-/data/robometer_raw_metadata_cache}"
export ROBOMETER_PROCESSED_DATASETS_PATH="${ROBOMETER_PROCESSED_DATASETS_PATH:-/share/cqian/robometer_processed_datasets}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NUM_PROCESSES="${NUM_PROCESSES:-2}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
if [[ "${ACCELERATE_BIN}" == "accelerate" && -x .venv/bin/accelerate ]]; then
    ACCELERATE_BIN=.venv/bin/accelerate
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" "${ACCELERATE_BIN}" launch \
    --config_file robometer/configs/distributed/ddp.yaml \
    --num_processes "${NUM_PROCESSES}" \
    scripts/cache_rbm_alignment_embeddings.py \
    --dataset-backend processed \
    --processed-datasets "${ROBOMETER_PROCESSED_DATASETS_PATH}" \
    --frames 16 \
    "$@"
