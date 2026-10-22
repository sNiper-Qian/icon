#!/usr/bin/env python3
"""
Experiment configurations for RBM training.
This file contains all the dataclass configurations that can be reused
across different training scripts.
"""

from dataclasses import dataclass, field
from typing import Any

from transformers import PretrainedConfig


@dataclass
class ModelConfig(PretrainedConfig):
    """Config for model settings"""

    base_model_id: str = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    model_type: str = field(default="default")
    torch_dtype: str = field(default="bfloat16")
    trust_remote_code: bool = field(default=True)
    train_vision_encoder: bool = field(default=False, metadata={"help": "Whether to train the vision encoder"})
    train_language_model: bool = field(default=True, metadata={"help": "Whether to train the language model"})

    train_progress_head: bool = field(default=False, metadata={"help": "Whether to train the progress prediction head"})
    train_preference_head: bool = field(
        default=False, metadata={"help": "Whether to train the preference prediction head"}
    )
    train_success_head: bool = field(default=False, metadata={"help": "Whether to train the success prediction head"})
    train_alignment_head: bool = field(
        default=False, metadata={"help": "Whether to train the trajectory-alignment projection head"}
    )
    alignment_dim: int = field(default=128, metadata={"help": "Dimension of normalized alignment embeddings"})
    alignment_projection_bias: bool = field(
        default=False, metadata={"help": "Whether the alignment projection uses a bias"}
    )

    average_temporal_patches: bool = field(
        default=False,
        metadata={
            "help": "If True, average all tokens within each temporal patch group for progress prediction. If False, use the last token (boundary) of each temporal patch group."
        },
    )

    frame_pooling: str = field(
        default="mean",
        metadata={
            "help": "How to pool vision tokens into a per-frame embedding for progress/success heads in multi-image mode. "
            "Options: 'mean' (average over patch tokens), 'boundary' (use last patch token), 'attention' (learned attention pooling)."
        },
    )
    frame_pooling_attn_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Softmax temperature for attention pooling over patch tokens (only used when frame_pooling='attention')."
        },
    )

    use_per_frame_progress_token: bool = field(
        default=False,
        metadata={
            "help": "If True, add a <|prog_token|> after each frame and use those token embeddings "
            "for per-frame progress prediction. Requires use_multi_image=True."
        },
    )

    use_multi_image: bool = field(
        default=False,
        metadata={
            "help": "If True, feed frames as a list of images instead of converting to video (avoids encoding overhead). "
            "If False, detect automatically based on number of vision_start tokens in the sequence."
        },
    )

    use_peft: bool = field(default=False, metadata={"help": "Whether to use PEFT/LoRA or train full model"})
    peft_vision_encoder: bool = field(default=False, metadata={"help": "Whether to attach LoRA to the vision encoder"})

    # use bitsandbytes for quantization
    quantization: bool = field(default=False, metadata={"help": "Whether to use bitsandbytes for quantization"})

    # use unsloth for faster training
    use_unsloth: bool = field(
        default=False, metadata={"help": "Whether to use unsloth for faster vision model training"}
    )

    progress_loss_type: str = field(
        default="l2",
        metadata={"help": "Type of progress loss: 'l1', 'l2', or 'discrete'"},
    )
    progress_discrete_bins: int | None = field(
        default=None,
        metadata={"help": "Number of discrete bins for progress when using discrete loss (None for continuous)"},
    )
    # rewind sub-config
    rewind: dict[str, Any] | None = field(default=None)

    # Qwen vision encoder + cached T5 language + causal fusion transformer.
    # Kept optional so the original RBM configuration and construction path are unchanged.
    qwen_vision_t5: dict[str, Any] | None = field(default=None)

    def __post_init__(self):
        from robometer.models.rewind_transformer import ReWINDTransformerConfig

        if self.rewind is not None and isinstance(self.rewind, dict):
            # Pass progress_loss_type and progress_discrete_bins from parent config if not set in rewind dict
            if "progress_loss_type" not in self.rewind:
                self.rewind["progress_loss_type"] = self.progress_loss_type
            if "progress_discrete_bins" not in self.rewind:
                self.rewind["progress_discrete_bins"] = self.progress_discrete_bins or 10
            if "use_per_frame_progress_token" not in self.rewind:
                self.rewind["use_per_frame_progress_token"] = self.use_per_frame_progress_token

            self.rewind = ReWINDTransformerConfig(**self.rewind)


@dataclass
class PEFTConfig:
    """Config for PEFT/LoRA settings"""

    r: int = field(default=32)
    lora_alpha: int = field(default=64)
    lora_dropout: float = field(default=0.05)
    bias: str = field(default="none")
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    peft_vision_encoder: bool = field(default=False, metadata={"help": "Whether to attach LoRA to the vision encoder"})


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""

    dataset_backend: str = field(
        default="processed",
        metadata={"help": "Dataset storage backend: 'processed' NPZ caches or raw parquet/MP4 datasets"},
    )
    raw_dataset_path: str = field(
        default="",
        metadata={"help": "Raw dataset root; falls back to ROBOMETER_DATASET_PATH"},
    )
    raw_metadata_cache_dir: str = field(
        default="",
        metadata={"help": "Raw metadata/index cache root; falls back to ROBOMETER_RAW_METADATA_CACHE_PATH"},
    )
    raw_video_frame_cap: int = field(
        default=32,
        metadata={"help": "Uniform raw-video frame cap matching preprocessing's max_frames_for_preprocessing"},
    )
    raw_metadata_num_threads: int = field(
        default=16,
        metadata={"help": "Threads used to inspect video headers when first building a raw metadata cache"},
    )

    # Dataset paths
    train_datasets: list[str] = field(
        default_factory=lambda: ["abraranwar/libero_rfm"], metadata={"help": "List of training dataset names"}
    )
    eval_datasets: list[str] = field(
        default_factory=lambda: ["abraranwar/libero_rfm"], metadata={"help": "List of evaluation dataset names"}
    )

    # Dataset type and configuration
    dataset_type: str = field(
        default="default",
        metadata={"help": "Dataset type: 'default', 'rewound', 'success_failure'"},
    )

    max_frames_after_preprocessing: int = field(
        default=64, metadata={"help": "Maximum number of frames to extract from videos after preprocessing"}
    )
    max_frames: int = field(default=8, metadata={"help": "Maximum number of frames to extract from videos"})
    min_frames_per_trajectory: int = field(
        default=5,
        metadata={
            "help": "Minimum number of frames required per trajectory (trajectories with fewer frames will be filtered out)"
        },
    )
    resized_height: int | None = field(default=None, metadata={"help": "Height to resize video frames to"})
    resized_width: int | None = field(default=None, metadata={"help": "Width to resize video frames to"})

    # Video/image processing mode
    use_multi_image: bool = field(
        default=False,
        metadata={
            "help": "If True, feed frames as a list of images instead of converting to video. "
            "This avoids video encoding overhead and works for both SmolVLM and Qwen models."
        },
    )
    traj_same_source_prob: float = field(
        default=0.5,
        metadata={
            "help": "Probability of sampling a different task instruction from the same data source "
            "when generating negative instructions. Remaining probability samples across all sources."
        },
    )
    shuffle_progress_frames: bool = field(
        default=False,
        metadata={
            "help": "If True, shuffle progress trajectory frames (except the first frame) "
            "and their corresponding target progress labels during training for RBM heads."
        },
    )

    use_per_frame_progress_token: bool = field(
        default=False,
        metadata={
            "help": "If True, add a <|prog_token|> after each frame for per-frame progress prediction. "
            "Requires use_multi_image=True."
        },
    )

    add_context_progress_tokens: bool = field(
        default=False,
        metadata={
            "help": "If True, add a <|prog_token|> after every context frame. Context token states "
            "condition the query but are excluded from progress and success supervision. "
            "Requires use_per_frame_progress_token=True."
        },
    )

    conditioning_mode: str = field(
        default="language",
        metadata={
            "help": "Conditioning mode: 'language' for instruction-only training or 'language_context' "
            "for language plus a same-task context trajectory."
        },
    )
    include_language_with_context: bool = field(
        default=False,
        metadata={
            "help": "If True, always include the task language whenever a context trajectory is used. "
            "This overrides language-condition dropout for context-conditioned samples."
        },
    )
    language_condition_dropout_prob: float = field(
        default=0.0,
        metadata={"help": "Probability of dropping the language instruction in language_context mode."},
    )
    context_condition_dropout_prob: float = field(
        default=0.0,
        metadata={"help": "Probability of dropping the context trajectory in language_context mode."},
    )
    context_frames: int = field(
        default=16,
        metadata={
            "help": "Number of deterministic, evenly spaced frames sampled from each context trajectory."
        },
    )
    require_same_source_and_view: bool = field(
        default=False,
        metadata={
            "help": "If True, same-task context and alignment trajectory pairs must also share "
            "the same data_source and camera view. Camera view is inferred from frames_path using "
            "the dataset's supported naming convention; unlabeled sources are treated as single-view."
        },
    )

    alignment_num_frames: int = field(
        default=24,
        metadata={
            "help": "Legacy fixed frame count used when alignment_min_frames/alignment_max_frames are unset"
        },
    )
    alignment_min_frames: int | None = field(
        default=None,
        metadata={"help": "Minimum independently sampled alignment trajectory length"},
    )
    alignment_max_frames: int | None = field(
        default=None,
        metadata={"help": "Maximum independently sampled alignment trajectory length"},
    )
    alignment_frame_jitter: float = field(
        default=0.15,
        metadata={"help": "Interior-frame jitter as a fraction of uniform frame spacing"},
    )
    alignment_include_language: bool = field(
        default=False,
        metadata={
            "help": "Prepend the trajectory task language to every independently encoded alignment frame"
        },
    )
    alignment_image_augmentation: bool = field(
        default=False,
        metadata={"help": "Apply slight random image augmentation to alignment training frames only"},
    )
    alignment_aug_brightness: float = field(default=0.20)
    alignment_aug_contrast: float = field(default=0.20)
    alignment_aug_saturation: float = field(default=0.15)
    alignment_aug_hue: float = field(default=0.03)
    alignment_aug_crop_scale: list[float] = field(default_factory=lambda: [0.90, 1.00])
    alignment_aug_crop_ratio: list[float] = field(default_factory=lambda: [0.95, 1.05])
    alignment_aug_gaussian_blur_p: float = field(default=0.10)
    alignment_aug_blur_sigma: list[float] = field(default_factory=lambda: [0.10, 1.00])
    alignment_aug_grayscale_p: float = field(default=0.03)
    alignment_aug_noise_p: float = field(default=0.10)
    alignment_aug_noise_std: float = field(default=0.01)

    # Data generation parameters
    sample_type_ratio: list[float] = field(
        default_factory=lambda: [1, 1, 1], metadata={"help": "Ratio of pref and progress samples"}
    )
    dataset_preference_ratio: float = field(
        default=0.8, metadata={"help": "Ratio of dataset preference samples to generated preference samples"}
    )
    # [rewind, suboptimal_same_task, different_task, reverse_progress]
    preference_strategy_ratio: list[float] = field(default_factory=lambda: [1, 1, 1, 1])
    # [different_task, forward_progress, reverse_progress, rewind]
    progress_strategy_ratio: list[float] = field(default_factory=lambda: [1, 1, 1, 1])

    data_source_weights: dict[str, float] | None = field(
        default=None,
        metadata={
            "help": "Dictionary mapping data source names to sampling weights (e.g., {'metaworld': 0.2, 'libero': 0.8})"
        },
    )

    # Processing parameters
    shuffle: bool = field(default=True, metadata={"help": "Whether to shuffle the dataset"})
    seed: int = field(default=42, metadata={"help": "Random seed for reproducibility"})

    # Evaluation parameters
    eval_subset_size: int | None = field(default=None, metadata={"help": "Number of samples to use for evaluation"})

    # Dataloader parameters
    dataloader_pin_memory: bool = field(default=True, metadata={"help": "Whether to pin memory in dataloader"})
    dataloader_num_workers: int = field(default=0, metadata={"help": "Number of worker processes for dataloader"})
    dataloader_persistent_workers: bool = field(
        default=False,
        metadata={
            "help": "If True, the data loader will not shut down the worker processes after a dataset has been consumed once. This allows to maintain the workers dataset instances alive."
        },
    )

    max_trajectories: int = field(default=-1, metadata={"help": "Maximum number of trajectories to use for dataset"})

    # Embedding loading parameters
    load_embeddings: bool = field(
        default=False,
        metadata={"help": "Whether to load precomputed embeddings instead of processing frames (ReWiND only)"},
    )

    progress_pred_type: str = field(
        default="absolute_wrt_total_frames",
        metadata={
            "help": "Progress targets: 'absolute_first_frame', 'relative_first_frame', "
            "'absolute_wrt_total_frames', or cached 'dtw' labels"
        },
    )
    dtw_label_cache_path: str | None = field(
        default=None,
        metadata={
            "help": "Completed DTW label-cache directory; required when progress_pred_type='dtw'"
        },
    )
    dtw_cache_miss_policy: str = field(
        default="absolute",
        metadata={
            "help": "Progress supervision for successful trajectories absent from the DTW cache: "
            "'absolute' uses normalized absolute-time targets; 'mask' disables progress loss"
        },
    )
    dtw_pair_cache_require_hit: bool = field(
        default=False,
        metadata={
            "help": "Fail instead of silently falling back when an applicable query-context "
            "pair is absent from a pair-keyed DTW cache. Samples without context, fractional "
            "partial-success labels, failed/suboptimal queries, and intentional different-task "
            "negatives are exempt."
        },
    )

    # Success prediction thresholds
    min_success: float = field(
        default=0.0, metadata={"help": "Minimum progress threshold for success prediction (label=0, failure)"}
    )
    max_success: float = field(
        default=1.0, metadata={"help": "Maximum progress threshold for success prediction (label=1, success)"}
    )
    dataset_success_cutoff_file: str | None = field(
        default=None,
        metadata={"help": "Path to dataset-specific success cutoff file (CSV format: dataset_name,success_percentage)"},
    )

    # Partial success threshold (for datasets with partial_success like RoboArena and RoboReward)
    partial_success_threshold: float = field(
        default=0.2,
        metadata={
            "help": "Minimum difference in partial_success required between chosen and rejected trajectories for preference sampling"
        },
    )

    # Predict last frame partial progress mask
    predict_last_frame_partial_progress: bool = field(
        default=False,
        metadata={
            "help": "If True, create a mask that marks the last frame for partial_success trajectories (< 1.0). "
            "If False, the mask is all 1.0s (no masking)."
        },
    )

    # Progress loss configuration
    progress_loss_type: str = field(
        default="l2",
        metadata={"help": "Type of progress loss: 'l1', 'l2', or 'discrete' (synced from loss config)"},
    )
    progress_discrete_bins: int = field(
        default=10,
        metadata={"help": "Number of discrete bins for progress when using discrete loss (synced from loss config)"},
    )

    def __post_init__(self):
        if self.dataset_backend not in {"processed", "raw"}:
            raise ValueError(
                f"dataset_backend must be either 'processed' or 'raw', got {self.dataset_backend!r}"
            )
        if self.raw_video_frame_cap < 1:
            raise ValueError(f"raw_video_frame_cap must be at least 1, got {self.raw_video_frame_cap}")
        if self.raw_metadata_num_threads < 1:
            raise ValueError(
                f"raw_metadata_num_threads must be at least 1, got {self.raw_metadata_num_threads}"
            )
        if self.dataset_backend == "raw" and self.load_embeddings:
            raise ValueError("dataset_backend='raw' does not support precomputed embeddings")
        if self.dtw_cache_miss_policy not in {"absolute", "mask"}:
            raise ValueError(
                "dtw_cache_miss_policy must be either 'absolute' or 'mask', "
                f"got {self.dtw_cache_miss_policy!r}"
            )
        if self.conditioning_mode not in {"language", "language_context"}:
            raise ValueError(
                "conditioning_mode must be either 'language' or 'language_context', "
                f"got {self.conditioning_mode!r}"
            )
        for name in ("language_condition_dropout_prob", "context_condition_dropout_prob"):
            probability = getattr(self, name)
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {probability}")
        if self.context_frames < 1:
            raise ValueError(f"context_frames must be at least 1, got {self.context_frames}")
        if self.add_context_progress_tokens and not self.use_per_frame_progress_token:
            raise ValueError(
                "add_context_progress_tokens=True requires use_per_frame_progress_token=True"
            )
        if self.alignment_num_frames < 2:
            raise ValueError(f"alignment_num_frames must be at least 2, got {self.alignment_num_frames}")
        if (self.alignment_min_frames is None) != (self.alignment_max_frames is None):
            raise ValueError("alignment_min_frames and alignment_max_frames must be set together")
        if self.alignment_min_frames is not None and self.alignment_max_frames is not None:
            if self.alignment_min_frames < 2:
                raise ValueError(f"alignment_min_frames must be at least 2, got {self.alignment_min_frames}")
            if self.alignment_max_frames <= self.alignment_min_frames:
                raise ValueError(
                    "alignment_max_frames must be greater than alignment_min_frames so paired trajectories "
                    f"can have different lengths, got {self.alignment_min_frames} and {self.alignment_max_frames}"
                )
        if not 0.0 <= self.alignment_frame_jitter < 0.5:
            raise ValueError(f"alignment_frame_jitter must be in [0, 0.5), got {self.alignment_frame_jitter}")
        for name in ("alignment_aug_brightness", "alignment_aug_contrast", "alignment_aug_saturation"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        if not 0.0 <= self.alignment_aug_hue <= 0.5:
            raise ValueError(f"alignment_aug_hue must be in [0, 0.5], got {self.alignment_aug_hue}")
        for name in ("alignment_aug_gaussian_blur_p", "alignment_aug_grayscale_p", "alignment_aug_noise_p"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        for name in ("alignment_aug_crop_scale", "alignment_aug_crop_ratio", "alignment_aug_blur_sigma"):
            bounds = getattr(self, name)
            if len(bounds) != 2 or bounds[0] <= 0.0 or bounds[1] < bounds[0]:
                raise ValueError(f"{name} must contain two ordered positive values, got {bounds}")
        if self.alignment_aug_crop_scale[1] > 1.0:
            raise ValueError(f"alignment_aug_crop_scale cannot exceed 1.0, got {self.alignment_aug_crop_scale}")
        if self.alignment_aug_noise_std < 0.0:
            raise ValueError(f"alignment_aug_noise_std must be non-negative, got {self.alignment_aug_noise_std}")


@dataclass
class CustomEvaluationConfig:
    """Config for custom evaluation settings"""

    eval_types: list[str] = field(default_factory=lambda: ["policy_ranking", "confusion_matrix", "reward_alignment"])
    policy_ranking: list[str] = field(default_factory=lambda: ["aliangdw_metaworld_metaworld_eval"])
    confusion_matrix: list[str] = field(default_factory=lambda: ["aliangdw_metaworld_metaworld_eval"])
    reward_alignment: list[str] = field(default_factory=lambda: ["aliangdw_metaworld_metaworld_eval"])
    quality_preference: list[str] = field(default_factory=lambda: ["aliangdw_metaworld_metaworld_eval"])
    require_context_trajectory: bool = field(
        default=False,
        metadata={
            "help": (
                "Exclude custom-evaluation trajectories that cannot be paired with a distinct successful "
                "context under the configured task/source/view matching rule"
            )
        },
    )
    trajectory_num_shards: int = field(
        default=1,
        metadata={"help": "Deterministically shard eligible custom-evaluation trajectories"},
    )
    trajectory_shard_index: int = field(
        default=0,
        metadata={"help": "Zero-based custom-evaluation trajectory shard to run"},
    )
    comparisons_per_task: int | None = field(
        default=None,
        metadata={
            "help": "Limit number of quality preference comparisons per task. None = use all comparisons. Uniformly samples if limit is set."
        },
    )
    max_comparisons: int | None = field(
        default=None,
        metadata={
            "help": "Limit total number of quality preference comparisons across all tasks. None = use all comparisons. Uniformly samples if limit is set."
        },
    )
    num_examples_per_quality_pr: int | None = field(
        default=None,
        metadata={
            "help": "Number of trajectories to sample per quality label for policy ranking evaluation. Only tasks with multiple quality labels are used. If None = use all."
        },
    )
    num_partial_successes: int | None = field(
        default=None,
        metadata={
            "help": "For RoboArena datasets: Number of total trajectories to sample using circular sampling across partial_success values. None = use num_examples_per_quality_pr per partial_success group."
        },
    )
    confusion_matrix_n_trajectories_per_source: int | None = field(
        default=None,
        metadata={
            "help": "Number of trajectories to sample per data source for confusion matrix evaluation. None = use all trajectories."
        },
    )
    policy_ranking_max_tasks: int | None = field(
        default=100,
        metadata={
            "help": "Maximum number of tasks to use for policy ranking evaluation. None = use all tasks with multiple quality labels."
        },
    )
    custom_eval_random_seed: int = field(
        default=42,
        metadata={
            "help": "Random seed for sampling trajectories in custom evaluation samplers. Ensures all ranks sample the same trajectories to prevent hangs when dataloaders have different lengths."
        },
    )
    reward_alignment_max_trajectories: int | None = field(
        default=10,
        metadata={
            "help": "Maximum number of trajectories to use for reward alignment evaluation. None = use all trajectories."
        },
    )
    use_frame_steps: bool = field(
        default=True,
        metadata={
            "help": "Whether to use frame steps (subsequences) for reward_alignment and policy_ranking evaluations. True = generate subsequences (0:frame_step, 0:2*frame_step, etc.), False = use whole trajectory."
        },
    )
    subsample_n_frames: int | None = field(
        default=None,
        metadata={"help": "Number of frames to subsample for reward alignment evaluation. null = use all frames."},
    )
    pad_frames: bool = field(
        default=True,
        metadata={
            "help": "Whether to pad frames for reward alignment and policy ranking evaluations. True = pad frames, False = use original frames."
        },
    )


@dataclass
class TrainingConfig:
    """Config for training settings"""

    # Hardware settings
    num_gpus: int = field(default=2, metadata={"help": "Number of GPUs to use for training"})

    # Output and logging
    output_dir: str = field(default="./logs")
    exp_name: str = field(default="rbm")
    max_seq_length: int = field(default=1024)
    beta: float = field(default=0.1)
    resume_from_checkpoint: str | None = field(default=None)
    load_from_checkpoint: str | None = field(default=None)
    load_backbone_only: bool = field(
        default=False,
        metadata={
            "help": "Load backbone/adapter weights while keeping the current stage config and newly initialized heads"
        },
    )
    reset_progress_token: bool = field(
        default=False,
        metadata={
            "help": (
                "Replace only the <|prog_token|> input-embedding row with a fresh initialization after loading "
                "model/checkpoint weights; this does not change whether the embedding table is trainable"
            )
        },
    )
    overwrite_output_dir: bool = field(
        default=False,
        metadata={
            "help": "If True, overwrite the output directory if it exists. If False, raise an error if it exists."
        },
    )

    # Training arguments
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=16)
    learning_rate: float = field(default=5e-7)
    num_train_epochs: int | None = field(default=1)  # Default to 1 epoch if not specified
    save_strategy: str = field(default="steps")
    logging_steps: int = field(default=10)
    bf16: bool = field(default=False)
    fp16: bool = field(default=True)
    remove_unused_columns: bool = field(default=False)
    detect_anomaly: bool = field(
        default=True,
        metadata={"help": "Enable PyTorch autograd anomaly detection for debugging backward-pass failures"},
    )
    gradient_checkpointing: bool = field(default=True)
    ddp_find_unused_parameters: bool = field(default=False)
    ddp_bucket_cap_mb: int = field(default=25)
    max_steps: int | None = field(default=-1)  # -1 means no limit, use num_train_epochs instead
    save_steps: int = field(default=100)
    dataloader_pin_memory: bool = field(default=True)
    dataloader_num_workers: int = field(default=0)
    dataloader_persistent_workers: bool = field(default=False)

    # Evaluation settings
    evaluation_strategy: str = field(default="no", metadata={"help": "Evaluation strategy: 'no', 'steps', 'epoch'"})
    eval_steps: int | None = field(
        default=None, metadata={"help": "Number of steps between evaluations (required if evaluation_strategy='steps')"}
    )
    run_default_eval: bool = field(
        default=False, metadata={"help": "Whether to run default evaluation during training"}
    )
    custom_eval_steps: int | None = field(
        default=None,
        metadata={"help": "Number of steps between custom evaluations (required if evaluation_strategy='steps')"},
    )
    per_device_eval_batch_size: int = field(default=1, metadata={"help": "Batch size for evaluation"})
    do_eval: bool = field(default=False, metadata={"help": "Whether to run evaluation during training"})
    prediction_loss_only: bool = field(default=True, metadata={"help": "Only compute loss for the prediction head"})

    # Optimizer settings
    lr_scheduler_type: str = field(default="cosine")
    warmup_steps: int = field(default=0)
    warmup_ratio: float = field(default=0.1)
    max_grad_norm: float = field(default=1.0)
    weight_decay: float = field(default=0.01, metadata={"help": "Weight decay for optimizer"})

    # Vision encoder fine-tuning settings
    vision_encoder_lr: float | None = field(
        default=None,
        metadata={
            "help": "Learning rate for last N vision encoder layers. If None, uses the same LR as other parameters."
        },
    )
    vision_encoder_num_layers: int = field(
        default=2,
        metadata={
            "help": "Number of last vision encoder layers to fine-tune with vision_encoder_lr. Only used if vision_encoder_lr is set."
        },
    )

    # RBM-specific settings
    predict_pref_progress: bool = field(
        default=False, metadata={"help": "Whether to predict progress for preference samples"}
    )


@dataclass
class LossConfig:
    """Config for loss computation settings"""

    success_positive_weight: float = field(
        default=1.0,
        metadata={"help": "Positive class weight for BCEWithLogits loss in success prediction (pos_weight)."},
    )
    predict_last_frame_progress: bool = field(
        default=False,
        metadata={"help": "If True, only compute progress loss for the last frame in the sequence"},
    )
    progress_loss_type: str = field(
        default="l2",
        metadata={"help": "Type of progress loss: 'l1', 'l2', or 'discrete'"},
    )
    progress_discrete_bins: int = field(
        default=10,
        metadata={"help": "Number of discrete bins for progress when using discrete loss (default: 10)"},
    )
    alignment_loss_type: str = field(
        default="host",
        metadata={"help": "Alignment loss: 'host' (Smooth-DTW + TCC) or 'tcc_only' (direct beta + TCC)"},
    )
    alignment_softmax_temperature: float = field(default=0.1, metadata={"help": "HOST kappa temperature"})
    alignment_sdtw_temperature: float = field(default=1.0, metadata={"help": "Smooth-DTW soft-min temperature"})
    alignment_column_temperature: float = field(
        default=0.1, metadata={"help": "Smooth-DTW column-normalization temperature"}
    )
    alignment_variance_weight: float = field(default=0.001, metadata={"help": "TCC variance weight"})
    alignment_label_smoothing: float = field(default=0.1, metadata={"help": "TCC cycle-distribution smoothing"})
    alignment_dtw_weight: float = field(default=0.3, metadata={"help": "Weight of normalized DTW path cost"})
    alignment_variance_epsilon: float = field(default=1e-4, metadata={"help": "TCC variance floor"})


@dataclass
class SaveBestConfig:
    """Configuration for SaveBestCallback"""

    # Metric monitoring
    metric_names: list[str] = field(
        default_factory=lambda: ["custom_eval/p_rank_spearman_mw"],
        metadata={"help": "List of metric names to monitor for saving best models (will be averaged)"},
    )
    greater_is_better: list[bool] = field(
        default_factory=lambda: [True],
        metadata={"help": "Whether higher values are better for each metric (must match length of metric_names)"},
    )
    keep_top_k: int = field(default=1, metadata={"help": "Number of best checkpoints/uploads to keep"})
    save_every: int | None = field(
        default=None,
        metadata={"help": "Save 'latest' checkpoint every N steps (should be multiple of eval_steps). None disables."},
    )

    # Hub upload configuration
    upload_to_hub: bool = field(default=False, metadata={"help": "Whether to upload best models to HuggingFace Hub"})
    hub_save_every: int | None = field(
        default=None,
        metadata={
            "help": "Frequency (in steps) to upload to Hub. None = upload every checkpoint. Local saves always happen regardless."
        },
    )
    hub_token: str | None = field(default=None, metadata={"help": "HuggingFace token (or set HF_TOKEN env var)"})
    hub_private: bool = field(default=False, metadata={"help": "Whether to make the Hub model private"})

    def __post_init__(self):
        """Validate that metric_names and greater_is_better have the same length"""
        if len(self.metric_names) != len(self.greater_is_better):
            raise ValueError(
                f"metric_names ({len(self.metric_names)}) and greater_is_better ({len(self.greater_is_better)}) must have the same length"
            )


@dataclass
class LoggingConfig:
    """Config for logging settings"""

    save_model: bool = field(default=True)
    save_processor: bool = field(default=True)
    # Logging backends
    log_to: list[str] = field(
        default_factory=list,
        metadata={"help": "List of logging backends to use, e.g., ['wandb', 'tensorboard']"},
    )
    # Wandb configuration
    wandb_project: str = field(default="rbm-model", metadata={"help": "Wandb project name"})
    wandb_entity: str | None = field(default=None, metadata={"help": "Wandb entity/username"})
    wandb_notes: str | None = field(
        default=None, metadata={"help": "Optional notes/comment to add to the wandb run"}
    )
    wandb_mode: str | None = field(
        default=None,
        metadata={
            "help": "Wandb mode: 'online' (default), 'offline' (local files only, no network I/O), or 'disabled'. "
            "Offline mode prevents network I/O blocking that can cause deadlocks in distributed training."
        },
    )
    # Log level: "TRACE", "DEBUG2", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    log_level: str = field(
        default="INFO",
        metadata={
            "help": "Logging level for console output. Options: TRACE (most verbose), DEBUG2, DEBUG, INFO, WARNING, ERROR, CRITICAL"
        },
    )

    # SaveBest configuration
    save_best: SaveBestConfig | None = field(default=None, metadata={"help": "SaveBestCallback configuration"})


@dataclass
class ExperimentConfig:
    """Main experiment configuration"""

    mode: str = field(default="train", metadata={"help": "Mode: 'train' or 'evaluate'"})
    debug: bool = field(default=False, metadata={"help": "Whether to run in debug mode"})
    trainer_cls: str = field(
        default="rbm_heads",
        metadata={"help": "Trainer class: 'rbm_heads', 'alignment', or a rewind trainer"},
    )
    model: ModelConfig = field(default_factory=ModelConfig)
    peft: PEFTConfig = field(default_factory=PEFTConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    custom_eval: CustomEvaluationConfig = field(default_factory=CustomEvaluationConfig)

    def __post_init__(self):
        if isinstance(self.loss, dict):
            self.loss = LossConfig(**self.loss)

        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)

        if isinstance(self.peft, dict):
            self.peft = PEFTConfig(**self.peft)

        if isinstance(self.data, dict):
            self.data.pop("roboarena_partial_success_threshold", None)
            self.data = DataConfig(**self.data)

        if isinstance(self.training, dict):
            self.training = TrainingConfig(**self.training)

        if isinstance(self.logging, dict):
            self.logging = LoggingConfig(**self.logging)

        # Handle nested SaveBestConfig in LoggingConfig
        if hasattr(self.logging, "save_best") and isinstance(self.logging.save_best, dict):
            self.logging.save_best = SaveBestConfig(**self.logging.save_best)
        elif self.logging.save_best is None:
            # Set default SaveBestConfig if not provided
            self.logging.save_best = SaveBestConfig()

        if isinstance(self.custom_eval, dict):
            self.custom_eval = CustomEvaluationConfig(**self.custom_eval)
