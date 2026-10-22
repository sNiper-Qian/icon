#!/usr/bin/env bash
set -euo pipefail

export ROBOMETER_DATASET_PATH=/data/robometer_raw_datasets
export ROBOMETER_RAW_METADATA_CACHE_PATH=/data/robometer_raw_metadata_cache
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
    --config_file robometer/configs/distributed/fsdp.yaml \
    --num_processes 2 \
    train.py \
    trainer_cls=alignment \
    model.base_model_id=Qwen/Qwen3-VL-4B-Instruct \
    model.model_type=default \
    model.use_peft=false \
    model.use_unsloth=true \
    model.train_language_model=true \
    model.train_vision_encoder=false \
    model.train_progress_head=false \
    model.train_preference_head=false \
    model.train_success_head=false \
    model.train_alignment_head=true \
    model.alignment_dim=128 \
    model.alignment_projection_bias=false \
    model.use_multi_image=true \
    model.use_per_frame_progress_token=true \
    data.dataset_type=alignment \
    data.use_multi_image=true \
    data.use_per_frame_progress_token=true \
    data.alignment_min_frames=8 \
    data.alignment_max_frames=16 \
    data.alignment_frame_jitter=0.15 \
    data.alignment_include_language=true \
    data.alignment_image_augmentation=false \
    data.require_same_source_and_view=true \
    data.min_frames_per_trajectory=1 \
    data.dataset_backend=raw \
    'data.train_datasets=[rbm-1m-id]' \
    'data.eval_datasets=[rbm-1m-ood]' \
    training.per_device_train_batch_size=64 \
    training.per_device_eval_batch_size=64 \
    training.gradient_accumulation_steps=1 \
    training.detect_anomaly=false \
    training.gradient_checkpointing=false \
    training.learning_rate=2.5e-5 \
    training.weight_decay=0.05 \
    training.warmup_ratio=0.1 \
    training.lr_scheduler_type=cosine \
    training.max_grad_norm=3.0 \
    training.max_steps=15000 \
    training.evaluation_strategy=steps \
    training.eval_steps=250 \
    training.do_eval=true \
    training.save_strategy=steps \
    training.save_steps=250 \
    training.overwrite_output_dir=false \
    training.exp_name=rgb_1m_host_alignment_raw_data_full_parameter \
    'custom_eval.eval_types=[]' \
    'logging.save_best.metric_names=[eval_loss]' \
    'logging.save_best.greater_is_better=[false]' \
    'logging.log_to=[wandb]' \
    logging.wandb_project=robometer-alignment \
    "$@"
