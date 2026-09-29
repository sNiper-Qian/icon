import json
import os
import shutil
from copy import deepcopy
from dataclasses import asdict

# Unsloth must patch Transformers and PEFT before either library is imported.
import unsloth  # noqa: F401

# isort: split
import datasets
import torch
import torch.distributed as dist
import yaml
from hydra import main as hydra_main
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig
from peft import prepare_model_for_kbit_training
from rich import print as rprint
from rich.panel import Panel

from robometer.configs.experiment_configs import (
    CustomEvaluationConfig,
    DataConfig,
    ExperimentConfig,
    LoggingConfig,
    LossConfig,
    ModelConfig,
    PEFTConfig,
    SaveBestConfig,
    TrainingConfig,
)
from robometer.data.datasets.base import resolve_dataset_key_groups, resolve_dataset_keys
from robometer.data.datasets.helpers import show_available_datasets
from robometer.trainers import AlignmentTrainer, RBMHeadsTrainer, ReWiNDTrainer
from robometer.utils.config_utils import convert_hydra_to_dataclass, display_config
from robometer.utils.distributed import banner, is_rank_0
from robometer.utils.fsdp_utils import normalize_fsdp_parameter_dtypes
from robometer.utils.logger import Logger, rank_0_info
from robometer.utils.save import (
    SaveBestCallback,
    infer_checkpoint_step,
    resolve_checkpoint_path,
    save_final_checkpoint,
    update_cfg_with_pretrained_ckpt,
    validate_full_resume_checkpoint,
)
from robometer.utils.setup_utils import (
    create_training_arguments,
    model_has_peft,
    reset_token_embedding_row,
    setup_batch_collator,
    setup_dataset,
    setup_model_and_processor,
    setup_peft_model,
)
from robometer.utils.timer import _timer

datasets.logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Register structured configs with Hydra
cs = ConfigStore.instance()
cs.store(name="base_config", node=ExperimentConfig)
cs.store(group="model", name="model_config", node=ModelConfig)
cs.store(group="peft", name="peft_config", node=PEFTConfig)
cs.store(group="data", name="data_config", node=DataConfig)
cs.store(group="training", name="training_config", node=TrainingConfig)
cs.store(group="loss", name="loss_config", node=LossConfig)
cs.store(group="logging", name="logging_config", node=LoggingConfig)
cs.store(group="logging/save_best", name="save_best_config", node=SaveBestConfig)
cs.store(group="custom_eval", name="custom_eval_config", node=CustomEvaluationConfig)


torch.set_num_threads(64)
torch.set_num_interop_threads(8)


def train(cfg: ExperimentConfig):
    timing_raw = {}
    torch.autograd.set_detect_anomaly(cfg.training.detect_anomaly)

    if cfg.trainer_cls == "alignment":
        if cfg.data.dataset_type != "alignment":
            raise ValueError("trainer_cls=alignment requires data.dataset_type=alignment")
        if not cfg.model.train_alignment_head:
            raise ValueError("trainer_cls=alignment requires model.train_alignment_head=true")
        if any((
            cfg.model.train_progress_head,
            cfg.model.train_preference_head,
            cfg.model.train_success_head,
        )):
            raise ValueError("Progress, preference, and success heads must be disabled for alignment training")
        if not cfg.model.use_multi_image or not cfg.model.use_per_frame_progress_token:
            raise ValueError(
                "Alignment training requires model.use_multi_image=true and model.use_per_frame_progress_token=true"
            )

    run_name = cfg.training.exp_name
    if cfg.debug:
        run_name += "_debug"
        cfg.training.logging_steps = 1
        cfg.training.eval_steps = 5
        # cfg.data.eval_subset_size = 100
        cfg.training.custom_eval_steps = 5
        cfg.logging.save_best.save_every = 5
        cfg.data.dataloader_num_workers = 0
        cfg.data.dataloader_persistent_workers = False

        # cfg.custom_eval.num_examples_per_quality_pr = 1
        # cfg.custom_eval.policy_ranking_max_tasks = 10

    # Set memory management
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Resolve and validate full resumes before loading the model or constructing
    # the dataset. A model-only checkpoint must not silently restart warmup while
    # retaining a non-zero Trainer global step.
    resume_hub_token = cfg.logging.save_best.hub_token or os.environ.get("HF_TOKEN")
    resume_path = (
        resolve_checkpoint_path(cfg.training.resume_from_checkpoint, hub_token=resume_hub_token)
        if cfg.training.resume_from_checkpoint
        else None
    )
    incomplete_resume_step = None
    if resume_path and not validate_full_resume_checkpoint(resume_path):
        incomplete_resume_step = infer_checkpoint_step(resume_path)
        rank_0_info(
            f"Legacy checkpoint has no optimizer/scheduler state. The optimizer will start fresh and "
            f"the LR scheduler will be recovered at step {incomplete_resume_step}."
        )

    checkpoint_to_load = cfg.training.load_from_checkpoint or resume_path
    if checkpoint_to_load:
        rank_0_info(f"Loading model from checkpoint: {checkpoint_to_load}")
    if cfg.training.reset_progress_token and cfg.training.resume_from_checkpoint:
        raise ValueError(
            "training.reset_progress_token cannot be combined with training.resume_from_checkpoint; "
            "use training.load_from_checkpoint so the reset is not overwritten by Trainer resume"
        )
    if cfg.training.load_backbone_only:
        if cfg.training.resume_from_checkpoint:
            raise ValueError("training.load_backbone_only cannot be combined with training.resume_from_checkpoint")
        if not cfg.training.load_from_checkpoint:
            raise ValueError("training.load_backbone_only requires training.load_from_checkpoint")
        # Preserve this stage's head shapes and trainability flags. The checkpoint
        # loader still restores the full Qwen backbone and its LoRA adapters.
        cfg.model._load_checkpoint_heads = False
        rank_0_info("Backbone-only stage load: preserving runtime config and initializing fresh prediction heads")
    else:
        update_cfg_with_pretrained_ckpt(cfg, checkpoint_to_load)

    banner("Setting up model and processor")
    with _timer("time/setup_model_and_processor", timing_raw=timing_raw):
        tokenizer, processor, rbm_model = setup_model_and_processor(
            cfg.model,
            hf_model_id=checkpoint_to_load or "",
            peft_config=cfg.peft,
        )

    # Apply PEFT if enabled
    if cfg.model.use_peft:
        if model_has_peft(rbm_model):
            peft_rbm_model = rbm_model
            rank_0_info("PEFT already configured on the model; skipping re-application.")
        else:
            peft_rbm_model = setup_peft_model(rbm_model, cfg.peft)
    else:
        peft_rbm_model = rbm_model
        rank_0_info("PEFT not enabled, using full model")

    if cfg.training.reset_progress_token:
        reset_token_embedding_row(
            peft_rbm_model,
            tokenizer,
            "<|prog_token|>",
            seed=int(cfg.data.seed),
        )
        rank_0_info(
            "Reset <|prog_token|> to a different fresh embedding without changing embedding trainability"
        )

    if cfg.model.quantization:
        peft_rbm_model = prepare_model_for_kbit_training(peft_rbm_model)

    # FSDP1 flattens each wrapped module into a single tensor and therefore
    # cannot wrap mixed FP32/BF16 transformer blocks. Optimized loaders such as
    # Unsloth may intentionally retain normalization weights in FP32. Normalize
    # only FSDP-managed parameters here; Accelerate's ignored modules keep their
    # original precision.
    if os.environ.get("ACCELERATE_USE_FSDP", "").lower() == "true":
        target_dtype = getattr(torch, cfg.model.torch_dtype, None)
        if not isinstance(target_dtype, torch.dtype):
            raise ValueError(f"Unknown model.torch_dtype for FSDP: {cfg.model.torch_dtype!r}")
        converted_names, converted_numel = normalize_fsdp_parameter_dtypes(
            peft_rbm_model,
            target_dtype,
            ignored_modules_pattern=os.environ.get("FSDP_IGNORED_MODULES"),
        )
        if converted_names:
            preview = ", ".join(converted_names[:4])
            if len(converted_names) > 4:
                preview += f", ... (+{len(converted_names) - 4} more)"
            rank_0_info(
                f"Normalized {len(converted_names)} FSDP-managed parameters "
                f"({converted_numel:,} elements) to {target_dtype}: {preview}"
            )

    output_dir = os.path.join(cfg.training.output_dir, run_name)

    training_args = create_training_arguments(cfg.training, output_dir)

    # Handle output directory existence (works with accelerate/distributed training)
    overwrite_output_dir = getattr(cfg.training, "overwrite_output_dir", False)

    # Check if distributed training is initialized (for proper synchronization)
    # This is important for accelerate/FSDP setups where multiple processes run
    dist_initialized = dist.is_available() and dist.is_initialized()

    # Check if output directory exists (only on rank 0 to avoid race conditions)
    if is_rank_0() and os.path.exists(output_dir):
        if overwrite_output_dir:
            rank_0_info(f"Output directory {output_dir} already exists. Overwriting (overwrite_output_dir=True)...")
            shutil.rmtree(output_dir)
        else:
            raise ValueError(
                f"Output directory {output_dir} already exists. "
                f"Set overwrite_output_dir=True in config to overwrite it, or use a different output directory."
            )

    # Synchronize all processes before creating directory (important for distributed training)
    # This ensures rank 0 finishes checking/removing before other processes try to create it
    if dist_initialized:
        dist.barrier()

    banner("Creating output directory", f"Logging to: {output_dir}")
    # Create output directory (all processes need to do this for distributed training)
    # os.makedirs is safe to call multiple times (exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Synchronize after directory creation to ensure all processes see it
    if dist_initialized:
        dist.barrier()

    # Initialize logger (works with wandb/tensorboard)
    log_to = cfg.logging.log_to
    log_level = cfg.logging.log_level
    logger = Logger(log_to=log_to, output_dir=output_dir, is_main_process=is_rank_0(), log_level=log_level)
    config_save_path = os.path.join(output_dir, "config.yaml")
    config_dict = asdict(cfg)
    with open(config_save_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    rank_0_info(f"Saved training config to: {config_save_path}")

    # Try to load existing wandb info if resuming training
    wandb_info_path = os.path.join(output_dir, "wandb_info.json")
    resume_id = None
    if os.path.exists(wandb_info_path):
        try:
            with open(wandb_info_path) as f:
                wandb_info = json.load(f)
            resume_id = wandb_info.get("wandb_id")
            if resume_id:
                rank_0_info(f"Found existing wandb run ID: {resume_id}, will resume run")
        except Exception as e:
            rank_0_info(f"Could not load wandb info: {e}")

    # Initialize wandb via logger if requested
    if "wandb" in (cfg.logging.log_to or []) and is_rank_0():
        # Convert config to dict for wandb using dataclass asdict
        config_dict = asdict(cfg)
        logger.init_wandb(
            project=cfg.logging.wandb_project,
            entity=cfg.logging.wandb_entity,
            name=run_name,
            config=config_dict,
            notes=cfg.logging.wandb_notes,
            mode=cfg.logging.wandb_mode,
            resume_id=resume_id,
        )
        if resume_id:
            rank_0_info(f"Wandb resumed run: {run_name} (ID: {resume_id})")
        else:
            rank_0_info(f"Wandb initialized: {run_name}")
        if cfg.logging.wandb_notes:
            rank_0_info(f"Wandb notes: {cfg.logging.wandb_notes}")

    logger.write_wandb_info(output_dir, run_name)

    # Use the shared utilities for batch collator and dataset

    if is_rank_0():
        show_available_datasets(cfg.data)

    banner("Resolving dataset keys")
    requested_eval_dataset_keys = list(cfg.data.eval_datasets)
    cfg.data.train_datasets = resolve_dataset_keys(cfg.data.train_datasets, split="train")
    rank_0_info(f"Resolved train datasets: {cfg.data.train_datasets}")

    if cfg.data.eval_datasets:
        cfg.data.eval_datasets = resolve_dataset_keys(cfg.data.eval_datasets, split="eval")
        rank_0_info(f"Resolved eval datasets: {cfg.data.eval_datasets}")

    # Resolve custom evaluation dataset keys once (replace in place)
    for eval_type in cfg.custom_eval.eval_types:
        datasets = getattr(cfg.custom_eval, eval_type, None)
        if datasets:
            resolved = resolve_dataset_keys(datasets, split="eval")
            setattr(cfg.custom_eval, eval_type, resolved)
            rank_0_info(f"Resolved {eval_type} datasets: {resolved}")

    rank_0_info("Dataset keys resolved")

    banner("Setting up training and evaluation datasets and collator")
    with _timer("time/setup_data", timing_raw=timing_raw):
        batch_collator = setup_batch_collator(processor, tokenizer, cfg, is_eval=False)
        train_dataset = setup_dataset(cfg.data)
        num_train_samples = len(train_dataset)
        rank_0_info(f"Training dataset created with {num_train_samples} samples")
        rank_0_info("=" * 100)

    # Set up evaluation dataset if evaluation is enabled
    eval_dataset = None
    if cfg.training.do_eval:
        if cfg.data.eval_subset_size is not None:
            dataset_kwargs = {"max_samples": cfg.data.eval_subset_size}
        else:
            dataset_kwargs = {}

        if cfg.trainer_cls == "alignment" and len(requested_eval_dataset_keys) > 1:
            eval_dataset = {}
            eval_groups = resolve_dataset_key_groups(requested_eval_dataset_keys, split="eval")
            for group_name, resolved_datasets in eval_groups.items():
                group_config = deepcopy(cfg.data)
                group_config.eval_datasets = resolved_datasets
                group_dataset = setup_dataset(group_config, is_eval=True, **dataset_kwargs)
                eval_dataset[group_name] = group_dataset
                rank_0_info(
                    f"Evaluation dataset {group_name!r} created with {len(group_dataset)} samples: "
                    f"{resolved_datasets}"
                )
        else:
            eval_dataset = setup_dataset(cfg.data, is_eval=True, **dataset_kwargs)
            rank_0_info(f"Evaluation dataset created with {len(eval_dataset)} samples")

    banner("Setting up trainer", f"Trainer class: {cfg.trainer_cls}")
    trainer_cls = {
        "rbm_heads": RBMHeadsTrainer,
        "alignment": AlignmentTrainer,
        "rewind_transformer": ReWiNDTrainer,
        "rewind_scale_transformer": ReWiNDTrainer,
    }[cfg.trainer_cls]

    # Add SaveBestCallback to automatically save and upload best models
    save_best_cfg = cfg.logging.save_best
    save_callback = SaveBestCallback(
        **asdict(save_best_cfg),
        base_model=cfg.model.base_model_id,
    )

    trainer = trainer_cls(
        model=peft_rbm_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=batch_collator,
        config=cfg,
        logger=logger,
        callbacks=[save_callback],
    )

    if incomplete_resume_step is not None:
        trainer.set_incomplete_checkpoint_resume_step(incomplete_resume_step)

    # Set trainer reference in the callback so it can access trainer methods
    save_callback.setup_trainer_reference(trainer)

    # Debug: Check if callback was added
    rank_0_info(f"🔧 DEBUG: Trainer callbacks: {[type(cb).__name__ for cb in trainer.callback_handler.callbacks]}")

    metrics_info = []
    for name, is_better in zip(save_best_cfg.metric_names, save_best_cfg.greater_is_better, strict=False):
        direction = "↗️ higher" if is_better else "↘️ lower"
        metrics_info.append(f"{name} ({direction})")

    rank_0_info(f"💾 SaveBest monitoring: {', '.join(metrics_info)}")
    rank_0_info(f"📁 Keeping top {save_best_cfg.keep_top_k} checkpoint(s) and upload(s)")

    if is_rank_0():
        print("\n" + "=" * 80)
        print("--- PRE-TRAINING FSDP DIAGNOSTICS ---")
        # The Trainer creates its own Accelerator instance. Let's check its state.
        if hasattr(trainer, "accelerator"):
            print("Trainer's Accelerator object found.")
            fsdp_plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
            if fsdp_plugin:
                print("FSDP Plugin found in Accelerator state.")
                # This is the configuration the accelerator will ACTUALLY use for wrapping.
                print(f"VERIFY: Actual FSDP plugin config being used: {fsdp_plugin}")
            else:
                print("ERROR: FSDP Plugin NOT found in the Trainer's accelerator state!")
        else:
            print("ERROR: Trainer has no 'accelerator' attribute yet. This check needs to be later.")
        print("=" * 80 + "\n")

    # log timing_raw via logger
    if is_rank_0():
        logger.log_scalars(timing_raw)

    rank_0_info(f"Timing raw: {timing_raw}")

    # Full resume: restore optimizer state and step counter (load_from_checkpoint only loads weights at setup)
    if resume_path:
        rank_0_info(f"Resuming training from checkpoint: {resume_path}")
    else:
        rank_0_info("Training from step 0 (no resume)")

    # Restore random state from checkpoint only when doing full resume
    if resume_path and os.path.isdir(resume_path):
        random_state_file = os.path.join(resume_path, "dataset_random_state.json")
        if os.path.exists(random_state_file):
            try:
                with open(random_state_file) as f:
                    random_state = json.load(f)
                # Handle RepeatedDataset wrapper if present
                train_dataset = train_dataset.dataset if hasattr(train_dataset, "dataset") else train_dataset
                if hasattr(train_dataset, "set_random_state"):
                    train_dataset.set_random_state(random_state)
                    rank_0_info(f"Restored dataset random state from {random_state_file}")
                else:
                    rank_0_info("Dataset does not support random state restoration")
            except Exception as e:
                rank_0_info(f"Could not restore random state: {e}")
        else:
            rank_0_info("No dataset_random_state.json found in checkpoint, starting with fresh random state")

    if cfg.debug:
        rank_0_info("🐛 DEBUG MODE: eval_steps=2, custom_eval_steps=2, eval_subset_size=10")

    trainer.train(resume_from_checkpoint=resume_path)
    save_final_checkpoint(trainer, cfg.training.output_dir, step=trainer.state.global_step)
    if is_rank_0():
        shutil.copy(os.path.join(output_dir, "config.yaml"), os.path.join(cfg.training.output_dir, "config.yaml"))
    if dist.is_initialized():
        dist.barrier()
    rank_0_info(f"Training complete! Check {cfg.training.output_dir} for checkpoints and final model.")


@hydra_main(version_base=None, config_path="robometer/configs", config_name="config")
def main(cfg: DictConfig):
    banner("Starting Robometer Training")

    # Convert Hydra config to dataclass
    exp_cfg = convert_hydra_to_dataclass(cfg, ExperimentConfig)

    # Display the configuration in a nice Rich format
    display_config(exp_cfg)

    if exp_cfg.mode == "train":
        if is_rank_0():
            rprint(Panel.fit("🚀 Starting Robometer Training", style="bold green"))
        train(exp_cfg)
    else:
        raise ValueError(f"Unknown mode: {exp_cfg.mode}. Must be 'train' or 'evaluate'")


if __name__ == "__main__":
    main()
