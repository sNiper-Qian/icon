#!/usr/bin/env bash
set -euo pipefail

# Context-conditioned variant of the published aliangdw/Robometer-4B config.
# Intentional differences from that config:
#   1. context-only conditioning instead of task-language conditioning;
#   2. pair-keyed DTW progress labels planned for the processed backend.
#
# The published config resumed from an internal step-3000 checkpoint that is
# not publicly available with optimizer state. Set ROBOMETER_RESUME_FROM_CHECKPOINT
# to a compatible local Trainer checkpoint when a true resume is desired.

export ROBOMETER_DATASET_PATH="${ROBOMETER_DATASET_PATH:-/data/robometer_raw_datasets}"
export ROBOMETER_RAW_METADATA_CACHE_PATH="${ROBOMETER_RAW_METADATA_CACHE_PATH:-/data/robometer_raw_metadata_cache}"
export ROBOMETER_PROCESSED_DATASETS_PATH="${ROBOMETER_PROCESSED_DATASETS_PATH:-/share/cqian/robometer_processed_datasets}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

NUM_PROCESSES="${NUM_PROCESSES:-2}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_PAIR_DTW_LABEL_CACHE="${REPO_ROOT}/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict/dtw_pair_label_cache_monotonic"
DEFAULT_MIXED_PAIR_DTW_LABEL_CACHE="${REPO_ROOT}/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict/dtw_pair_label_cache_monotonic_with_short"
DEFAULT_PROCESSED_PAIR_DTW_LABEL_CACHE="${REPO_ROOT}/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict/dtw_pair_label_cache_monotonic_processed_complete"
if [[ -z "${DTW_PAIR_LABEL_CACHE:-}" \
    && -f "${DEFAULT_PROCESSED_PAIR_DTW_LABEL_CACHE}/manifest.json" ]] \
    && grep -q '"complete": true' "${DEFAULT_PROCESSED_PAIR_DTW_LABEL_CACHE}/manifest.json"; then
    DTW_PAIR_LABEL_CACHE="${DEFAULT_PROCESSED_PAIR_DTW_LABEL_CACHE}"
elif [[ -z "${DTW_PAIR_LABEL_CACHE:-}" \
    && -f "${DEFAULT_MIXED_PAIR_DTW_LABEL_CACHE}/manifest.json" ]] \
    && grep -q '"complete": true' "${DEFAULT_MIXED_PAIR_DTW_LABEL_CACHE}/manifest.json"; then
    DTW_PAIR_LABEL_CACHE="${DEFAULT_MIXED_PAIR_DTW_LABEL_CACHE}"
elif [[ -z "${DTW_PAIR_LABEL_CACHE:-}" \
    && -f "${DEFAULT_PAIR_DTW_LABEL_CACHE}/manifest.json" ]] \
    && grep -q '"complete": true' "${DEFAULT_PAIR_DTW_LABEL_CACHE}/manifest.json"; then
    DTW_PAIR_LABEL_CACHE="${DEFAULT_PAIR_DTW_LABEL_CACHE}"
fi

PAIR_DTW_OVERRIDES=()
if [[ -n "${DTW_PAIR_LABEL_CACHE:-}" ]]; then
    PAIR_DTW_OVERRIDES+=(
        data.progress_pred_type=dtw
        "data.dtw_label_cache_path='${DTW_PAIR_LABEL_CACHE}'"
        data.dtw_pair_cache_require_hit=true
    )
fi


accelerate launch \
    --config_file robometer/configs/distributed/fsdp.yaml \
    --num_processes "${NUM_PROCESSES}" \
    train.py \
    trainer_cls=rbm_heads \
    model.base_model_id=Qwen/Qwen3-VL-4B-Instruct \
    model.model_type=default \
    model.torch_dtype=bfloat16 \
    model.use_peft=false \
    model.use_unsloth=true \
    model.quantization=false \
    model.train_language_model=true \
    model.train_vision_encoder=false \
    model.train_progress_head=true \
    model.train_preference_head=true \
    model.train_success_head=true \
    model.train_alignment_head=false \
    model.average_temporal_patches=true \
    model.frame_pooling=mean \
    model.frame_pooling_attn_temperature=1.0 \
    model.use_multi_image=true \
    model.use_per_frame_progress_token=true \
    data.dataset_type=strategy_first \
    data.dataset_backend=processed \
    data.conditioning_mode=language_context \
    data.include_language_with_context=true \
    data.language_condition_dropout_prob=1.0 \
    data.context_condition_dropout_prob=0.0 \
    data.context_frames=8 \
    data.add_context_progress_tokens=true \
    data.require_same_source_and_view=true \
    'data.train_datasets=[rbm-1m-id]' \
    'data.eval_datasets=[rbm-1m-ood]' \
    data.max_frames=8 \
    data.max_frames_after_preprocessing=64 \
    data.min_frames_per_trajectory=5 \
    data.max_trajectories=-1 \
    data.load_embeddings=false \
    data.progress_pred_type=absolute_wrt_total_frames \
    data.predict_last_frame_partial_progress=false \
    data.dataset_preference_ratio=0.7 \
    data.traj_same_source_prob=0.5 \
    data.partial_success_threshold=0.2 \
    data.min_success=0.5 \
    data.max_success=1.0 \
    'data.sample_type_ratio=[1,0,0]' \
    'data.preference_strategy_ratio=[1,1,1,1]' \
    'data.progress_strategy_ratio=[1,1,1,1]' \
    data.shuffle=true \
    data.seed=42 \
    data.dataloader_num_workers=8 \
    data.dataloader_persistent_workers=true \
    data.dataloader_pin_memory=true \
    loss.progress_loss_type=discrete \
    loss.progress_discrete_bins=10 \
    loss.predict_last_frame_progress=false \
    loss.success_positive_weight=1.0 \
    training.num_gpus="${NUM_PROCESSES}" \
    training.predict_pref_progress=true \
    training.per_device_train_batch_size=64 \
    training.per_device_eval_batch_size=64 \
    training.gradient_accumulation_steps=1 \
    training.gradient_checkpointing=false \
    training.detect_anomaly=false \
    training.bf16=true \
    training.fp16=false \
    training.learning_rate=2e-5 \
    training.weight_decay=0.01 \
    training.warmup_steps=0 \
    training.warmup_ratio=0.1 \
    training.lr_scheduler_type=cosine \
    training.max_grad_norm=10.0 \
    training.max_steps=15000 \
    training.evaluation_strategy=steps \
    training.eval_steps=250 \
    training.custom_eval_steps=250 \
    training.do_eval=true \
    training.run_default_eval=false \
    training.prediction_loss_only=true \
    training.remove_unused_columns=false \
    training.save_strategy=no \
    training.save_steps=250 \
    training.overwrite_output_dir=false \
    training.vision_encoder_lr=5e-6 \
    training.vision_encoder_num_layers=3 \
    training.logging_steps=1 \
    training.exp_name=rbm_1m_context_processed_full_parameter \
    'custom_eval.eval_types=[reward_alignment,policy_ranking]' \
    'custom_eval.reward_alignment=[rbm-1m-ood]' \
    'custom_eval.policy_ranking=[rbm-1m-ood]' \
    'custom_eval.confusion_matrix=[mw]' \
    'custom_eval.quality_preference=[mw]' \
    custom_eval.comparisons_per_task=5 \
    custom_eval.num_examples_per_quality_pr=5 \
    custom_eval.num_partial_successes=5 \
    custom_eval.policy_ranking_max_tasks=100 \
    custom_eval.reward_alignment_max_trajectories=10 \
    custom_eval.custom_eval_random_seed=42 \
    custom_eval.use_frame_steps=true \
    custom_eval.subsample_n_frames=null \
    custom_eval.pad_frames=true \
    'logging.save_best.metric_names=[eval_p_rank/kendall_last_utd_so101_clean_top,eval_p_rank/kendall_last_usc_xarm,eval_p_rank/kendall_last_usc_franka,eval_p_rank/kendall_last_rfm_new_mit_franka_nowrist,eval_p_rank/kendall_last_usc_trossen]' \
    'logging.save_best.greater_is_better=[true,true,true,true,true]' \
    logging.save_best.keep_top_k=3 \
    logging.save_best.save_every=250 \
    'logging.log_to=[wandb]' \
    logging.wandb_project=robometer \
    "${PAIR_DTW_OVERRIDES[@]}" \
    "$@"
