"""Collator that encodes every alignment frame as an independent Qwen sequence."""

from __future__ import annotations

import torch
from PIL import Image

from robometer.data.collators.rbm_heads import RBMBatchCollator
from robometer.data.collators.utils import convert_frames_to_pil_images
from robometer.data.dataset_types import AlignmentSample


class AlignmentImageAugmenter:
    """Slight geometry and appearance augmentation for individual alignment frames."""

    def __init__(
        self,
        *,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float,
        crop_scale,
        crop_ratio,
        gaussian_blur_p: float,
        blur_sigma,
        grayscale_p: float,
        noise_p: float,
        noise_std: float,
    ):
        from torchvision.transforms import ColorJitter, RandomResizedCrop, functional as vision_f
        from torchvision.transforms.functional import InterpolationMode

        self._random_resized_crop = RandomResizedCrop
        self._vision_f = vision_f
        self._bicubic_interpolation = InterpolationMode.BICUBIC
        self.color_jitter = ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )
        self.crop_scale = tuple(float(value) for value in crop_scale)
        self.crop_ratio = tuple(float(value) for value in crop_ratio)
        self.gaussian_blur_p = float(gaussian_blur_p)
        self.blur_sigma = tuple(float(value) for value in blur_sigma)
        self.grayscale_p = float(grayscale_p)
        self.noise_p = float(noise_p)
        self.noise_std = float(noise_std)

    def __call__(self, image: Image.Image) -> Image.Image:
        top, left, height, width = self._random_resized_crop.get_params(image, self.crop_scale, self.crop_ratio)
        image = self._vision_f.resized_crop(
            image,
            top,
            left,
            height,
            width,
            [image.height, image.width],
            interpolation=self._bicubic_interpolation,
            antialias=True,
        )
        image = self.color_jitter(image)
        if torch.rand(()) < self.gaussian_blur_p:
            sigma = float(torch.empty(()).uniform_(*self.blur_sigma))
            image = self._vision_f.gaussian_blur(image, kernel_size=[5, 5], sigma=[sigma, sigma])
        if torch.rand(()) < self.grayscale_p:
            image = self._vision_f.rgb_to_grayscale(image, num_output_channels=3)
        if self.noise_std > 0.0 and torch.rand(()) < self.noise_p:
            image_tensor = self._vision_f.pil_to_tensor(image).float().div_(255.0)
            image_tensor = (image_tensor + torch.randn_like(image_tensor) * self.noise_std).clamp_(0.0, 1.0)
            image = self._vision_f.to_pil_image(image_tensor)
        return image


class AlignmentBatchCollator(RBMBatchCollator):
    """Create one independently encoded image + progress-token example per frame."""

    def __init__(
        self,
        *args,
        alignment_include_language: bool = False,
        alignment_image_augmentation: bool = False,
        alignment_aug_brightness: float = 0.20,
        alignment_aug_contrast: float = 0.20,
        alignment_aug_saturation: float = 0.15,
        alignment_aug_hue: float = 0.03,
        alignment_aug_crop_scale=(0.90, 1.00),
        alignment_aug_crop_ratio=(0.95, 1.05),
        alignment_aug_gaussian_blur_p: float = 0.10,
        alignment_aug_blur_sigma=(0.10, 1.00),
        alignment_aug_grayscale_p: float = 0.03,
        alignment_aug_noise_p: float = 0.10,
        alignment_aug_noise_std: float = 0.01,
        **kwargs,
    ):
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
        self.alignment_include_language = bool(alignment_include_language)
        self.image_augmenter = None
        if alignment_image_augmentation:
            self.image_augmenter = AlignmentImageAugmenter(
                brightness=alignment_aug_brightness,
                contrast=alignment_aug_contrast,
                saturation=alignment_aug_saturation,
                hue=alignment_aug_hue,
                crop_scale=alignment_aug_crop_scale,
                crop_ratio=alignment_aug_crop_ratio,
                gaussian_blur_p=alignment_aug_gaussian_blur_p,
                blur_sigma=alignment_aug_blur_sigma,
                grayscale_p=alignment_aug_grayscale_p,
                noise_p=alignment_aug_noise_p,
                noise_std=alignment_aug_noise_std,
            )

    def __call__(self, samples) -> dict[str, object]:
        sample_objects = [
            sample if isinstance(sample, AlignmentSample) else AlignmentSample(**sample) for sample in samples
        ]
        conversations = []
        lengths: list[int] = []
        positions: list[torch.Tensor] = []
        trajectory_ids: list[str] = []
        trajectory_tasks: list[str] = []

        # Keep all A sequences first and all B sequences second so pair reconstruction is unambiguous.
        for side in ("trajectory_a", "trajectory_b"):
            for sample in sample_objects:
                trajectory = getattr(sample, side)
                frames = convert_frames_to_pil_images(trajectory.frames, trajectory.frames_shape)
                lengths.append(len(frames))
                metadata = trajectory.metadata or {}
                image_augmenter = getattr(self, "image_augmenter", None)
                if (
                    image_augmenter is not None
                    and not getattr(self, "inference", False)
                    and not bool(metadata.get("alignment_is_evaluation", False))
                ):
                    frames = [image_augmenter(frame) for frame in frames]
                source_length = int(metadata.get("alignment_source_length", len(frames)))
                frame_indices = metadata.get("alignment_frame_indices", list(range(len(frames))))
                if len(frame_indices) != len(frames):
                    raise ValueError("Alignment frame-index metadata must match the sampled trajectory length")
                denominator = max(source_length - 1, 1)
                positions.append(torch.tensor(frame_indices, dtype=torch.float32) / denominator)
                trajectory_ids.append(str(trajectory.id))
                trajectory_tasks.append(str(trajectory.task))
                for frame in frames:
                    image_field, image_extras = self._prepare_frames_for_conversation([frame], prefix="alignment")
                    content = []
                    if getattr(self, "alignment_include_language", False):
                        content.append({
                            "type": "text",
                            "text": f"The task for the robot is '{trajectory.task}'.",
                        })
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
            "trajectory_positions": torch.cat(positions),
            "trajectory_ids": trajectory_ids,
            "trajectory_tasks": trajectory_tasks,
            "num_pairs": len(sample_objects),
        }
