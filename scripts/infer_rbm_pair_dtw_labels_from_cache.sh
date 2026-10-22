#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
: "${DTW_PAIR_MANIFEST:?Set DTW_PAIR_MANIFEST to the planned .jsonl file}"
: "${RBM_ALIGNMENT_EMBEDDING_CACHE:?Set RBM_ALIGNMENT_EMBEDDING_CACHE to the embedding-cache directory}"

NUM_PROCESSES="${NUM_PROCESSES:-2}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
if [[ "${ACCELERATE_BIN}" == "accelerate" && -x .venv/bin/accelerate ]]; then
    ACCELERATE_BIN=.venv/bin/accelerate
fi

INFERENCE_SCRIPT=scripts/infer_rbm_pair_dtw_labels_from_cache.py
EXTRA_CACHE_ARGS=()
if [[ -n "${RBM_SHORT_ALIGNMENT_EMBEDDING_CACHE:-}" ]]; then
    INFERENCE_SCRIPT=scripts/infer_rbm_pair_dtw_labels_from_mixed_cache.py
    EXTRA_CACHE_ARGS+=(--extra-embedding-cache "${RBM_SHORT_ALIGNMENT_EMBEDDING_CACHE}")
fi
if [[ -n "${RBM_MISSING_ALIGNMENT_EMBEDDING_CACHE:-}" ]]; then
    INFERENCE_SCRIPT=scripts/infer_rbm_pair_dtw_labels_from_mixed_cache.py
    EXTRA_CACHE_ARGS+=(--extra-embedding-cache "${RBM_MISSING_ALIGNMENT_EMBEDDING_CACHE}")
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" "${ACCELERATE_BIN}" launch \
    --config_file robometer/configs/distributed/ddp.yaml \
    --num_processes "${NUM_PROCESSES}" \
    "${INFERENCE_SCRIPT}" \
    --embedding-cache "${RBM_ALIGNMENT_EMBEDDING_CACHE}" \
    "${EXTRA_CACHE_ARGS[@]}" \
    --pair-manifest "${DTW_PAIR_MANIFEST}" \
    "$@"
