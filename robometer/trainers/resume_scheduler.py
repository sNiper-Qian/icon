"""LR scheduler recovery for legacy checkpoints without training state files."""

from __future__ import annotations

import warnings

from torch.optim.lr_scheduler import ReduceLROnPlateau

from robometer.utils.logger import get_logger

logger = get_logger()


class ResumeSchedulerRecoveryMixin:
    """Fast-forward a fresh scheduler when a legacy checkpoint has no scheduler state."""

    def set_incomplete_checkpoint_resume_step(self, step: int) -> None:
        if step < 0:
            raise ValueError(f"Resume scheduler step must be non-negative, got {step}")
        self._incomplete_checkpoint_resume_step = int(step)
        self._incomplete_checkpoint_scheduler_recovered = False

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        scheduler = super().create_scheduler(num_training_steps, optimizer=optimizer)
        resume_step = getattr(self, "_incomplete_checkpoint_resume_step", None)
        already_recovered = getattr(self, "_incomplete_checkpoint_scheduler_recovered", False)
        if resume_step is None or already_recovered:
            return scheduler

        if isinstance(scheduler, ReduceLROnPlateau):
            raise ValueError(
                "Cannot reconstruct a ReduceLROnPlateau scheduler from a checkpoint step alone; "
                "its state depends on historical evaluation metrics."
            )

        # Passing the explicit epoch/step makes LambdaLR-based warmup/cosine
        # schedules evaluate directly at the saved global step. The optimizer is
        # intentionally fresh, but its parameter-group LRs are updated here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            scheduler.step(resume_step)

        self._incomplete_checkpoint_scheduler_recovered = True
        learning_rates = scheduler.get_last_lr()
        logger.warning(
            f"Recovered LR scheduler phase at global step {resume_step} with fresh optimizer; "
            f"learning rates: {learning_rates}"
        )
        return scheduler
