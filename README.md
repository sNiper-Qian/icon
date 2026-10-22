# Robometer: Scaling General-Purpose Robotic Reward Models via Trajectory Comparisons

[![arXiv](https://img.shields.io/badge/arXiv-2603.02115-b31b1b.svg)](https://arxiv.org/abs/2603.02115)
[![GitHub](https://img.shields.io/badge/GitHub-robometer-181717?logo=github)](https://github.com/robometer/robometer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Model](https://img.shields.io/badge/Model-FFD21E?logo=huggingface)](https://huggingface.co/robometer/Robometer-4B)
[![Dataset](https://img.shields.io/badge/Dataset-RBM--1M-FFD21E?logo=huggingface)](https://huggingface.co/datasets/)
[![RBM-1M Visualizer](https://img.shields.io/badge/Visualizer-RBM--FFD21E?logo=huggingface)](https://huggingface.co/spaces/rewardfm/visualizer)
[![RewardEval UI](https://img.shields.io/badge/%20RewardEval%20UI-FFD21E?logo=huggingface)](https://huggingface.co/spaces/rewardfm/rewardeval_ui)

<p align="center">
  <img src="assets/robometer.jpg" alt="Robometer" width="100%"/>
</p>

---

## Abstract

General-purpose robot reward models are typically trained to predict absolute task progress from expert demonstrations, providing only local, frame-level supervision. While effective for expert demonstrations, this paradigm scales poorly to large-scale robotics datasets where failed and suboptimal trajectories are abundant and assigning dense progress labels is ambiguous. We introduce **Robometer**, a scalable reward modeling framework that combines intra-trajectory progress supervision with inter-trajectory preference supervision. Robometer is trained with a dual objective: a frame-level progress loss that anchors reward magnitude on expert data, and a trajectory-comparison preference loss that imposes global ordering constraints across trajectories of the same task, enabling effective learning from both real and augmented failed trajectories. To support this formulation at scale, we curate **RBM-1M**, a reward-learning dataset comprising over one million trajectories spanning diverse robot embodiments and tasks, including substantial suboptimal and failure data. Across benchmarks and real-world evaluations, Robometer learns more generalizable reward functions than prior methods and improves robot learning performance across a diverse set of downstream applications.

---

## 📦 Package structure

```
robometer/
├── robometer/              # Main package
│   ├── data/               # Datasets and preprocessing
│   ├── configs/            # Hydra and experiment configs
│   ├── models/             # Model definitions
│   └── evals/              # Baseline evals (GVL, VLAC, Robodopamine, etc.)
├── eval_commands/          # Shell scripts for baseline evals
├── train.py                # Training entrypoint
└── pyproject.toml          # Dependencies (uv)
```

---

## 🛠️ Setup

### Prerequisites

- Git, Python 3.10+
- NVIDIA drivers (GPU)
- [uv](https://github.com/astral-sh/uv#installation) (recommended)

### Install (main env)

```bash
git clone https://github.com/aliang8/robometer.git
cd robometer

# Create venv and install
uv sync
```

### Dataset setup

```bash
hf auth
export ROBOMETER_PROCESSED_DATASETS_PATH=/path/to/save/processed_datasets
./scripts/download_processed_datasets.sh
./scripts/untar_processed_datasets.sh
```

For raw download and preprocessing, see [📥 Download raw datasets](#-download-raw-datasets-optional) below.

---

## 🔍 Inference

Inference runs a **pretrained RBM model** on your own videos to get per-frame progress, per-frame success, and (for two trajectories) preference scores.

**Pretrained models (Hugging Face):**

- **[Robometer-4B](https://huggingface.co/robometer/Robometer-4B)** — general-purpose, trained on RBM-1M
- **[Robometer-LIBERO](https://huggingface.co/jesbu1/robometer-4b-fft-libero)** - fine-tuned Robometer checkpoint on LIBERO-90, Object, Goal, Spatial, 10 + associated failure data. Try this if you need to do LIBERO-90 RL or if the default Robometer checkpoint doesn't perform as well.

### Inference via HTTP server

Start the eval server on your machine, then call it with a video and task:

```bash
uv run python robometer/evals/eval_server.py \
  server_url=0.0.0.0 \
  server_port=8000
```

Then run the client (no robometer dependency):

```bash
# SOAR
uv run python scripts/example_inference.py \
  --eval-server-url http://localhost:8000 \
  --video scripts/example_videos/soar_put_green_stick_in_brown_bowl.mp4 \
  --task "Put green stick in brown bowl" \
  --fps 3

# Berkeley RPT (Wrist)
uv run python scripts/example_inference.py \
  --eval-server-url http://localhost:8000 \
  --video scripts/example_videos/berkeley_rpt_stack_cup.mp4 \
  --task "Pick up the yellow cup and stack it on the other cup" \
  --fps 3

# Your own video
uv run python scripts/example_inference.py \
  --eval-server-url http://localhost:8000 \
  --video /path/to/video.mp4 \
  --task "your task description"
```

To run the model locally (loads checkpoint from Hugging Face, no server):

```bash
uv run python scripts/example_inference_local.py \
  --model-path robometer/Robometer-4B \
  --video /path/to/video.mp4 \
  --task "your task description"
```

---

## 🏋️ Training

### HOST-style DTW/TCC alignment

Train the standalone alignment module on pairs of distinct successful trajectories from the same task:

```bash
bash scripts/train_libero_alignment.sh
```

Every selected frame is encoded by Qwen as its own one-image sequence followed by
`<|prog_token|>`. Task text and context trajectories are not passed to the model, and frames
cannot attend to other frames before Smooth-DTW. The trainer projects the final-layer hidden
state at `<|prog_token|>` to a normalized 128-dimensional embedding and optimizes symmetric
temporal cycle-consistency plus Smooth-DTW path cost.

The LIBERO script evaluates the `libero_pi0` evaluation split every 250 steps and logs the
dataset-wide `eval_alignment_tcc`, `eval_alignment_dtw`, and combined `eval_loss` metrics.

### Training

**Train on RBM-1M in-distribution and evaluate on RBM-1M-OOD**
First, modify `robometer/configs/config.yaml`'s `wandb_entity` flag to your WandB entity. To disable WandB logging, remove "wandb" from the `log_to` list in the config yaml file.
See more flags in the config file (e.g., batch size, learning rates, etc.)

```bash
uv run accelerate launch --config_file robometer/configs/distributed/fsdp.yaml --num_processes=N_GPUS_YOU_HAVE train.py \
  data.train_datasets=[rbm-1m-id] \
  data.eval_datasets=[rbm-1m-ood] \
  data.max_frames=8 \
  model.train_progress_head=true \
  model.train_preference_head=true \
  training.max_steps=15000 \
  custom_eval.reward_alignment=[rbm-1m-ood] \
  custom_eval.policy_ranking=[rbm-1m-ood] \
  custom_eval.confusion_matrix=[rbm-1m-ood] \
```

**LIBERO: train on 10 / object / spatial / goal, test on 90.**
First, modify `robometer/configs/config.yaml`'s `wandb_entity` flag to your WandB entity. To disable WandB logging, remove "wandb" from the `log_to` list in the config yaml file.

```bash
uv run accelerate launch --config_file robometer/configs/distributed/fsdp.yaml train.py \
  data.train_datasets=[libero_pi0] \
  data.eval_datasets=[libero_pi0] \
  data.max_frames=8 \
  model.train_progress_head=true \
  model.train_preference_head=true \
  training.max_steps=5000 \
  custom_eval.reward_alignment=[libero_pi0] \
  custom_eval.policy_ranking=[libero_pi0]
```

```bash
  CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
    --config_file robometer/configs/distributed/ddp.yaml \
    --num_processes 2 \
    train.py \
    trainer_cls=rbm_heads \
    model.base_model_id=/mnt/cpfs/shared/models/base/Qwen3-VL-4B-Instruct \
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
    training.per_device_train_batch_size=64 \
    training.per_device_eval_batch_size=64 \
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
    training.exp_name=libero_released_config_repro \
    'custom_eval.eval_types=[reward_alignment,policy_ranking]' \
    'custom_eval.reward_alignment=[libero_pi0]' \
    'custom_eval.policy_ranking=[libero_pi0]' \
    custom_eval.pad_frames=true \
    'logging.save_best.metric_names=["eval_p_rank/kendall_rewind_last_libero_90","eval_p_rank/avg_succ_fail_diff_last_libero_90","eval_rew_align/pearson_libero_90"]' \
    'logging.save_best.greater_is_better=[true,true,true]' \
    logging.save_best.save_every=100
```

### Train with cached DTW progress targets

Set `data.progress_pred_type=dtw` and point `data.dtw_label_cache_path` at a completed label cache. The loader linearly interpolates each cached 16-point DTW curve at the frames actually sampled for training. Forward, reverse, and rewind samples therefore receive labels in their sampled temporal order. By default, successful trajectories absent from the strict cache use normalized absolute-time targets; set `data.dtw_cache_miss_policy=mask` to exclude them from progress loss. Failure and suboptimal cache misses remain masked, while explicit fractional `partial_success` endpoint labels are retained.

```bash
bash scripts/train_rbm_context.sh \
  data.progress_pred_type=dtw \
  data.dtw_cache_miss_policy=absolute \
  'data.dtw_label_cache_path="/data/robometer-v2/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict/dtw_label_cache_monotonic"'
```

#### Pair-keyed DTW targets for the exact deterministic training samples

Context selection is a deterministic function of the dataset index. Generate a
deduplicated manifest for every sample the configured dataset can return without
decoding videos:

```bash
export DTW_PAIR_MANIFEST_OUTPUT="${PWD}/artifacts/rbm_context_pairs.jsonl"
bash scripts/plan_rbm_context_dtw_pairs.sh
```

Then infer labels only for manifest pairs whose query and context both exist in
the strict alignment-embedding cache:

```bash
export DTW_PAIR_MANIFEST="${PWD}/artifacts/rbm_context_pairs.jsonl"
export RBM_ALIGNMENT_EMBEDDING_CACHE="${PWD}/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_16frames_strict"
bash scripts/infer_rbm_pair_dtw_labels_from_cache.sh
```

To include successful raw trajectories with 5–15 frames, first cache their
alignment embeddings using every available frame, then pass that cache during
pair inference. Mixed-length DTW outputs are padded only for storage and record
their true label lengths; training interpolation ignores the padding.

```bash
bash scripts/cache_rbm_short_alignment_embeddings.sh

export RBM_SHORT_ALIGNMENT_EMBEDDING_CACHE="${PWD}/logs/rbm_1m_host_alignment_processed_full_parameter_strict_matching/ckpt-eval_loss=-1.0172_step=3250/embedding_cache_rbm_1m_id_short_all_frames"
bash scripts/infer_rbm_pair_dtw_labels_from_cache.sh
```

Train with exact `(query_id, context_id)` lookup by setting the generated cache:

```bash
export DTW_PAIR_LABEL_CACHE="${RBM_ALIGNMENT_EMBEDDING_CACHE}/dtw_pair_label_cache_monotonic"
bash scripts/train_rbm_context.sh
```

When the short cache is included, use
`dtw_pair_label_cache_monotonic_with_short`; the training script prefers that
completed cache automatically.

For the checkpoint/cache path shown above, `train_rbm_context.sh` also detects
the completed pair cache automatically, so the export is optional once the
cache exists locally.

The planner enumerates all deterministic dataset indices, which is a safe
superset of the shuffled indices reached before `max_steps`. Verify a generated
cache with the same metadata-only sample stream before training:

```bash
export DTW_PAIR_LABEL_CACHE="${RBM_ALIGNMENT_EMBEDDING_CACHE}/dtw_pair_label_cache_monotonic"
export DTW_COVERAGE_AUDIT_OUTPUT="${PWD}/artifacts/rbm_context_dtw_coverage_misses.jsonl"
bash scripts/audit_rbm_context_dtw_coverage.sh
```

The audit exits nonzero and writes every missing applicable pair when coverage
is incomplete. `train_rbm_context.sh` also enables
`data.dtw_pair_cache_require_hit=true` for pair-keyed caches, so an applicable
same-task miss can never silently use an absolute or masked fallback. Missing
context, fractional `partial_success`, failed/suboptimal queries, and intentional
different-task negative examples remain exempt.

### Train the DINOv3 + cached-T5 causal model on LIBERO

This model keeps the DINOv3 ViT-S/16+ patch tokens, uses precomputed T5-base task-token embeddings, and trains the lightweight causal fusion transformer and reward heads. Use DDP rather than the Qwen-specific FSDP configuration. The command assumes the T5 cache has already been generated and DINOv3 has been downloaded to `models/dinov3-vits16plus`; omit the `vision_model_id` override to download it from Hugging Face automatically.

```bash
export ROBOMETER_PROCESSED_DATASETS_PATH="${PWD}/libero_processed_datasets"
export HF_HOME="${PWD}/.hf-cache"
export HF_ENDPOINT=https://hf-mirror.com

accelerate launch \
  --config_file robometer/configs/distributed/ddp.yaml \
  --num_processes=2 \
  train.py \
  --config-name dinov3_vision_t5_causal \
  model.qwen_vision_t5.vision_model_id="${PWD}/models/dinov3-vits16plus" \
  model.qwen_vision_t5.text_embedding_cache="${PWD}/libero_processed_datasets/t5-base-task-embeddings.safetensors" \
  'data.train_datasets=[libero_pi0]' \
  'data.eval_datasets=[libero_pi0]' \
  data.max_frames=8 \
  training.exp_name=libero_dinov3_t5_causal \
  training.max_steps=5000 \
  training.per_device_train_batch_size=2 \
  training.gradient_accumulation_steps=8 \
  training.gradient_checkpointing=true \
  'custom_eval.eval_types=[reward_alignment,policy_ranking]' \
  'custom_eval.reward_alignment=[libero_pi0]' \
  'custom_eval.policy_ranking=[libero_pi0]'
```

With two processes, batch size 2, and eight accumulation steps, the effective global batch size is 32. Increase the per-device batch size after checking accelerator memory. The DINOv3 checkpoint is gated, so accept its license and run `HF_HOME="${PWD}/.hf-cache" hf auth login` before automatic download.

See `robometer/configs/experiment_configs.py` for more config options.

---

## 🔧 LoRA fine-tune Robometer for new dataset

Preprocess a new dataset, LoRA fine-tune from **Robometer-4B** on your own data, upload the model to the Hub, and run inference:

- **Preprocessing:** Add your dataset to the preprocess config and run the preprocessor; for raw videos (e.g. [MINT-SJTU/RoboFAC-dataset](https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset)), convert to RBM format first via `dataset_upload`, then preprocess.
- **Fine-tuning:** Set `model.use_peft=true` and `training.load_from_checkpoint=robometer/Robometer-4B`, then train on your dataset.
- **Upload & inference:** Use `robometer/utils/upload_to_hub.py` to push checkpoints; run `scripts/example_inference_local.py` with your Hub model.

**RoboFAC pairing warning:** Do not infer a video's identity from a numbered
`trajectory_XXXX.mp4` filename. The old ordering-based repair is disabled because
its metadata checks did not verify video content. Use
`scripts/rebuild_robofac_verified_pairing.py` with an official source checkout
and metadata containing `source_path`. It checks annotations, downloads and
verifies each official source's SHA256, and produces source-keyed videos plus
per-video provenance. `--selection-manifest` rebuilds only selected queries and
their exact contexts. `--activate-input` is allowed only for a full rebuild and
atomically replaces metadata after all videos pass, keeping a backup; the raw
metadata/index cache then invalidates automatically. Existing processed caches
must be regenerated separately. For comparable reruns, use
`scripts/eval_selected_robofac_strict_context.py --pin-manifest-contexts`.

For RoboFAC, `data.require_same_source_and_view=true` additionally requires a
reviewed camera group bound to the official source path and SHA256 (see
`robometer/data/robofac_camera_views.py`). Same environment or two unknown views
are not a match. Unreviewed/mismatched views are excluded from strict-context
evaluation and alignment pairing. The registry currently covers only the
explicitly reviewed clips, not the entire dataset. Rebuilding verified videos
does not by itself certify camera views; expand camera annotations only after
reviewing fixed scene geometry or obtaining camera calibration metadata.

Full step-by-step: **[FINETUNE_ROBOMETER.md](FINETUNE_ROBOMETER.md)**.

---

## 📊 Evaluation

Evaluation runs **benchmark evals** (reward alignment, policy ranking, confusion matrix) on fixed datasets to measure model quality. Use this to reproduce paper results or compare checkpoints.

### Robometer evaluation

Run RBM with `reward_model=rbm`; override `model_path` and `custom_eval.*` as needed. See `eval_commands/*.sh` for ReWIND, Robo-Dopamine, VLAC, RoboReward.

**Reward alignment**

```bash
uv run python robometer/evals/run_baseline_eval.py \
    reward_model=rbm \
    model_path=robometer/Robometer-4B \
    custom_eval.eval_types=[reward_alignment] \
    custom_eval.reward_alignment=[rbm-1m-id,rbm-1m-ood] \
    custom_eval.use_frame_steps=true \
    custom_eval.subsample_n_frames=5 \
    custom_eval.reward_alignment_max_trajectories=30 \
    max_frames=8 \
    model_config.batch_size=32
```

**Policy ranking**

```bash
uv run python robometer/evals/run_baseline_eval.py \
    reward_model=rbm \
    model_path=robometer/Robometer-4B \
    custom_eval.eval_types=[policy_ranking] \
    custom_eval.policy_ranking=[rbm-1m-ood] \
    custom_eval.use_frame_steps=false \
    custom_eval.num_examples_per_quality_pr=1000 \
    max_frames=8 \
    model_config.batch_size=32
```

**Confusion matrix**

```bash
uv run python robometer/evals/run_baseline_eval.py \
    reward_model=rbm \
    model_path=robometer/Robometer-4B \
    custom_eval.eval_types=[confusion_matrix] \
    custom_eval.confusion_matrix=[[aliangdw_usc_franka_policy_ranking_usc_franka_policy_ranking,jesbu1_utd_so101_clean_policy_ranking_top_utd_so101_clean_policy_ranking_top,aliangdw_usc_xarm_policy_ranking_usc_xarm_policy_ranking]] \
    max_frames=8 \
    model_config.batch_size=32
```

Details: [robometer/evals/README.md](robometer/evals/README.md).

### Baseline evaluation (all models)

- **RBM:** use the [reward alignment](#robometer-evaluation), [policy ranking](#robometer-evaluation), or [confusion matrix](#robometer-evaluation) commands above; set `model_path` to your checkpoint.
- **ReWIND, Robo-Dopamine, VLAC, RoboReward:** see [robometer/evals/README.md](robometer/evals/README.md) and `eval_commands/reward_alignment.sh`, `eval_commands/policy_ranking.sh`, `eval_commands/confusion_matrix.sh`. For Robo-Dopamine use `.venv-robodopamine/bin/python` (vLLM) instead of `uv run`.

---

## 📊 Dataset generation

Supported: **AgiBotWorld** (streaming), **LIBERO** (HDF5), and custom configs.

```bash
# AgiBotWorld
uv run python dataset_upload/generate_hf_dataset.py --config_path=dataset_upload/configs/data_gen_configs/agibot_world.yaml

# LIBERO
uv run python dataset_upload/generate_hf_dataset.py --config_path=dataset_upload/configs/data_gen.yaml \
  --dataset.dataset_path=LIBERO/libero/datasets/libero_90 --dataset.dataset_name=libero_90
```

See dataset_upload README and dataset_guides for adding datasets.

---

## 📥 Download raw datasets (optional)

If you prefer not to use the processed datasets:

```bash
export ROBOMETER_DATASET_PATH=/path/to/your/robometer_dataset
./scripts/download_data.sh

# Train directly from parquet metadata and MP4 files. Metadata/video-length
# indices are cached once; decoded frame arrays are not materialized on disk.
export ROBOMETER_RAW_METADATA_CACHE_PATH=/path/to/raw_metadata_cache
uv run python train.py data.dataset_backend=raw \
  data.train_datasets=[rbm-1m-id] data.eval_datasets=[rbm-1m-ood]
```

Alternatively, create the expanded NPZ frame caches before training:

```bash
export ROBOMETER_DATASET_PATH=/path/to/your/robometer_dataset

# Preprocess
uv run python -m robometer.data.scripts.preprocess_datasets --config robometer/configs/preprocess.yaml
export ROBOMETER_PROCESSED_DATASETS_PATH=/path/to/save/processed_datasets
```

---

## 📑 License

This project is licensed under the [MIT License](LICENSE).

## BibTeX
```
@inproceedings{liang2026robometer,
  title     = {Robometer: Scaling General-Purpose Robotic Reward Models via Trajectory Comparisons},
  author={Anthony Liang and Yigit Korkmaz and Jiahui Zhang and Minyoung Hwang and Abrar Anwar and Sidhant Kaushik and Aditya Shah and Alex S. Huang and Luke Zettlemoyer and Dieter Fox and Yu Xiang and Anqi Li and Andreea Bobu and Abhishek Gupta and Stephen Tu and Erdem Biyik and Jesse Zhang},
  year={2026},
  booktitle={Robotics: Science and Systems 2026},
}
```
