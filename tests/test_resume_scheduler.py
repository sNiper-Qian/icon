import pytest
import torch
from transformers import get_cosine_schedule_with_warmup

from robometer.trainers.resume_scheduler import ResumeSchedulerRecoveryMixin


class _SchedulerFactory:
    def __init__(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([parameter], lr=2e-5)

    def create_scheduler(self, num_training_steps, optimizer=None):
        optimizer = optimizer or self.optimizer
        warmup_steps = 1_500

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            return 1.0

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return self.lr_scheduler


class _Trainer(ResumeSchedulerRecoveryMixin, _SchedulerFactory):
    pass


def test_incomplete_resume_fast_forwards_scheduler_and_optimizer_lr():
    trainer = _Trainer()
    trainer.set_incomplete_checkpoint_resume_step(750)

    scheduler = trainer.create_scheduler(15_000)

    assert scheduler.last_epoch == 750
    assert scheduler.get_last_lr() == pytest.approx([1e-5])
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)

    trainer.optimizer.step()
    scheduler.step()
    assert scheduler.last_epoch == 751


class _CosineSchedulerFactory(_SchedulerFactory):
    def create_scheduler(self, num_training_steps, optimizer=None):
        optimizer = optimizer or self.optimizer
        self.lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=1_500,
            num_training_steps=num_training_steps,
        )
        return self.lr_scheduler


class _CosineTrainer(ResumeSchedulerRecoveryMixin, _CosineSchedulerFactory):
    pass


def test_incomplete_resume_recovers_original_cosine_lr_at_step_2500():
    trainer = _CosineTrainer()
    trainer.set_incomplete_checkpoint_resume_step(2_500)

    scheduler = trainer.create_scheduler(15_000)

    assert scheduler.last_epoch == 2_500
    assert scheduler.get_last_lr() == pytest.approx([1.973044870579824e-5])
