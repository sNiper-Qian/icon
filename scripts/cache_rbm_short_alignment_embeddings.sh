#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
if [[ "${ACCELERATE_BIN}" == "accelerate" && -x .venv/bin/accelerate ]]; then
    ACCELERATE_BIN=.venv/bin/accelerate
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" "${ACCELERATE_BIN}" launch \
    --config_file robometer/configs/distributed/ddp.yaml \
    --num_processes "${NUM_PROCESSES}" \
    scripts/cache_rbm_short_alignment_embeddings.py \
    "$@"
