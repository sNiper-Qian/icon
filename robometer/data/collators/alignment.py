"""Collator that encodes every alignment frame as an independent Qwen sequence."""

from __future__ import annotations

import torch

from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.dataset_types import AlignmentSample


class AlignmentBatchCollator(RBMBatchCollator):
    """Create one image + one progress-token example per frame, with no task text."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("use_multi_image", None)
        kwargs.pop("use_per_frame_progress_token", None)
        kwargs.pop("conditioning_mode", None)
        super().__init__(
            *args,
            use_multi_image=True,
            use_per_frame_progress_token=True,
            conditioning_mode="language",
            **kwargs,
        )
        if "Qwen" not in self.base_model_id:
            raise ValueError("Alignment training currently requires a Qwen vision-language backbone")

    def __call__(self, samples) -> dict[str, object]:
        sample_objects = [
            sample if isinstance(sample, AlignmentSample) else AlignmentSample(**sample) for sample in samples
        ]
        conversations = []
        lengths: list[int] = []

        # Keep all A sequences first and all B sequences second so pair reconstruction is unambiguous.
        for side in ("trajectory_a", "trajectory_b"):
            for sample in sample_objects:
                trajectory = getattr(sample, side)
                frames = convert_frames_to_pil_images(trajectory.frames, trajectory.frames_shape)
                lengths.append(len(frames))
                for frame in frames:
                    image_field, image_extras = self._prepare_frames_for_conversation([frame], prefix="alignment")
                    content = []
                    self._add_vision_content_to_list(content, image_field, image_extras, add_progress_tokens=True)
                    conversations.append([{"role": "user", "content": content}])

        model_inputs = self._process_conversation(conversations)
        progress_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|prog_token|>")
        token_counts = (model_inputs["input_ids"] == progress_token_id).sum(dim=1)
        if not torch.equal(token_counts, torch.ones_like(token_counts)):
            raise ValueError("Each independently encoded alignment frame must contain exactly one <|prog_token|>")

        return {
            "model_inputs": model_inputs,
            "trajectory_lengths": torch.tensor(lengths, dtype=torch.long),
            "num_pairs": len(sample_objects),
        }
