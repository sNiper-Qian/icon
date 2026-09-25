#!/usr/bin/env bash
set -euo pipefail

export ROBOMETER_DATASET_PATH="${ROBOMETER_DATASET_PATH:-/data/robometer_raw_datasets}"
export ROBOMETER_RAW_METADATA_CACHE_PATH="${ROBOMETER_RAW_METADATA_CACHE_PATH:-/data/robometer_raw_metadata_cache}"
CUDA_VISIBLE_DEVICES=0 accelerate launch \
    --config_file robometer/configs/distributed/ddp.yaml \
    --num_processes 1 \
    train.py \
    trainer_cls=rbm_heads \
    "training.load_from_checkpoint='logs/libero_host_alignment/ckpt-eval_loss=-0.9314_step=500'" \
    training.load_backbone_only=true \
    training.reset_progress_token=false \
    model.base_model_id=Qwen/Qwen3-VL-4B-Instruct \
    model.use_peft=true \
    model.use_unsloth=true \
    model.train_language_model=true \
    model.train_vision_encoder=false \
    model.train_progress_head=true \
    model.train_preference_head=true \
    model.train_success_head=false \
    model.average_temporal_patches=true \
    model.use_multi_image=true \
    model.use_per_frame_progress_token=true \
    data.dataset_type=strategy_first \
    data.dataset_backend=raw \
    data.conditioning_mode=language_context \
    data.language_condition_dropout_prob=1.0 \
    data.context_condition_dropout_prob=0.0 \
    data.context_frames=4 \
    'data.train_datasets=[libero_pi0]' \
    'data.eval_datasets=[libero_pi0]' \
    data.max_frames=4 \
    data.min_frames_per_trajectory=1 \
    data.progress_pred_type=absolute_wrt_total_frames \
    'data.sample_type_ratio=[1,0,0]' \
    'data.preference_strategy_ratio=[1,1,1,1]' \
    'data.progress_strategy_ratio=[1,1,1,1]' \
    loss.progress_loss_type=discrete \
    loss.progress_discrete_bins=32 \
    training.predict_pref_progress=true \
    training.per_device_train_batch_size=128 \
    training.per_device_eval_batch_size=128 \
    training.gradient_accumulation_steps=1 \
    training.gradient_checkpointing=true \
    training.learning_rate=2.5e-5 \
    training.weight_decay=0.05 \
    training.warmup_ratio=0.1 \
    training.max_steps=2000 \
    training.eval_steps=100 \
    training.custom_eval_steps=100 \
    training.save_strategy=no \
    training.save_steps=200 \
    training.overwrite_output_dir=false \
    training.exp_name=libero_context_from_host_step500_raw_data \
    'custom_eval.eval_types=[reward_alignment,policy_ranking]' \
    'custom_eval.reward_alignment=[libero_pi0]' \
    'custom_eval.policy_ranking=[libero_pi0]' \
    custom_eval.pad_frames=true \
    'logging.save_best.metric_names=["eval_p_rank/kendall_rewind_last_libero_90","eval_p_rank/avg_succ_fail_diff_last_libero_90","eval_rew_align/pearson_libero_90"]' \
    'logging.save_best.greater_is_better=[true,true,true]' \
    logging.save_best.save_every=100 \
    "$@"
