"""Batched GPU image augmentation for Qwen alignment inputs."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torchvision.transforms import _functional_tensor as vision_tensor_f


class BatchedAlignmentPatchAugmenter:
    """Augment independently sampled Qwen image patches without returning to PIL.

    Qwen's image processor packs each image into spatial/temporal patches before the
    trainer sees it. This class temporarily restores those patches to images, applies
    one batched GPU transform, and restores the exact packed layout expected by the
    vision encoder.
    """

    def __init__(
        self,
        *,
        patch_size: int,
        temporal_patch_size: int,
        merge_size: int,
        image_mean,
        image_std,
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
        chunk_size: int = 128,
    ):
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.image_mean = tuple(float(value) for value in image_mean)
        self.image_std = tuple(float(value) for value in image_std)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.crop_scale = tuple(float(value) for value in crop_scale)
        self.crop_ratio = tuple(float(value) for value in crop_ratio)
        self.gaussian_blur_p = float(gaussian_blur_p)
        self.blur_sigma = tuple(float(value) for value in blur_sigma)
        self.grayscale_p = float(grayscale_p)
        self.noise_p = float(noise_p)
        self.noise_std = float(noise_std)
        self.chunk_size = int(chunk_size)

    def _unpack_images(self, patches: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        batch_size = patches.shape[0]
        patch = self.patch_size
        temporal = self.temporal_patch_size
        merge = self.merge_size
        channels = patches.shape[-1] // (temporal * patch * patch)
        if channels * temporal * patch * patch != patches.shape[-1]:
            raise ValueError(f"Invalid Qwen patch feature dimension: {patches.shape[-1]}")
        if grid_h % merge or grid_w % merge:
            raise ValueError(f"Qwen image grid {(grid_h, grid_w)} is not divisible by merge size {merge}")

        packed = patches.reshape(
            batch_size,
            1,
            grid_h // merge,
            grid_w // merge,
            merge,
            merge,
            channels,
            temporal,
            patch,
            patch,
        )
        frames = packed.permute(0, 1, 7, 6, 2, 4, 8, 3, 5, 9).reshape(
            batch_size, temporal, channels, grid_h * patch, grid_w * patch
        )
        # Static images are repeated along Qwen's temporal patch dimension.
        return frames[:, 0]

    def _pack_images(self, images: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        batch_size, channels = images.shape[:2]
        patch = self.patch_size
        temporal = self.temporal_patch_size
        merge = self.merge_size
        frames = images.unsqueeze(1).expand(-1, temporal, -1, -1, -1)
        packed = frames.reshape(
            batch_size,
            1,
            temporal,
            channels,
            grid_h // merge,
            merge,
            patch,
            grid_w // merge,
            merge,
            patch,
        )
        return packed.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(
            batch_size,
            grid_h * grid_w,
            channels * temporal * patch * patch,
        )

    @staticmethod
    def _grayscale(images: torch.Tensor) -> torch.Tensor:
        weights = images.new_tensor((0.2989, 0.5870, 0.1140)).view(1, 3, 1, 1)
        return (images * weights).sum(dim=1, keepdim=True)

    def _random_resized_crop(self, images: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = images.shape
        device = images.device
        dtype = images.dtype
        area = height * width
        target_area = torch.empty(batch_size, device=device).uniform_(*self.crop_scale) * area
        log_ratio = torch.empty(batch_size, device=device).uniform_(
            math.log(self.crop_ratio[0]), math.log(self.crop_ratio[1])
        )
        aspect_ratio = log_ratio.exp()
        crop_width = (target_area * aspect_ratio).sqrt().round().clamp_(1, width)
        crop_height = (target_area / aspect_ratio).sqrt().round().clamp_(1, height)
        left = (torch.rand(batch_size, device=device) * (width - crop_width + 1)).floor()
        top = (torch.rand(batch_size, device=device) * (height - crop_height + 1)).floor()

        theta = torch.zeros(batch_size, 2, 3, device=device, dtype=dtype)
        theta[:, 0, 0] = crop_width / width
        theta[:, 1, 1] = crop_height / height
        theta[:, 0, 2] = (2 * left + crop_width) / width - 1
        theta[:, 1, 2] = (2 * top + crop_height) / height - 1
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        return F.grid_sample(images, grid, mode="bicubic", padding_mode="border", align_corners=False)

    def _color_jitter(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        factor_shape = (batch_size, 1, 1, 1)
        if self.brightness:
            factor = torch.empty(factor_shape, device=images.device).uniform_(
                max(0.0, 1.0 - self.brightness), 1.0 + self.brightness
            )
            images = images * factor
        if self.contrast:
            factor = torch.empty(factor_shape, device=images.device).uniform_(
                max(0.0, 1.0 - self.contrast), 1.0 + self.contrast
            )
            mean = self._grayscale(images).mean(dim=(-3, -2, -1), keepdim=True)
            images = images * factor + mean * (1.0 - factor)
        if self.saturation:
            factor = torch.empty(factor_shape, device=images.device).uniform_(
                max(0.0, 1.0 - self.saturation), 1.0 + self.saturation
            )
            grayscale = self._grayscale(images)
            images = images * factor + grayscale * (1.0 - factor)
        if self.hue:
            hsv = vision_tensor_f._rgb2hsv(images.clamp(0.0, 1.0))
            hue_shift = torch.empty((batch_size, 1, 1), device=images.device).uniform_(-self.hue, self.hue)
            hsv[:, 0] = (hsv[:, 0] + hue_shift).remainder(1.0)
            images = vision_tensor_f._hsv2rgb(hsv)
        return images

    def _gaussian_blur(self, images: torch.Tensor) -> torch.Tensor:
        selected = torch.rand(images.shape[0], device=images.device) < self.gaussian_blur_p
        if not selected.any():
            return images
        selected_images = images[selected]
        count, channels = selected_images.shape[:2]
        sigma = torch.empty(count, device=images.device).uniform_(*self.blur_sigma)
        coordinates = torch.arange(-2, 3, device=images.device, dtype=images.dtype)
        kernels = torch.exp(-coordinates.square().view(1, -1) / (2 * sigma.square().view(-1, 1)))
        kernels = kernels / kernels.sum(dim=1, keepdim=True)
        horizontal = kernels[:, None, None, :].repeat_interleave(channels, dim=0)
        vertical = kernels[:, None, :, None].repeat_interleave(channels, dim=0)
        grouped = selected_images.reshape(1, count * channels, *selected_images.shape[-2:])
        grouped = F.conv2d(F.pad(grouped, (2, 2, 0, 0), mode="reflect"), horizontal, groups=count * channels)
        grouped = F.conv2d(F.pad(grouped, (0, 0, 2, 2), mode="reflect"), vertical, groups=count * channels)
        result = images.clone()
        result[selected] = grouped.reshape_as(selected_images)
        return result

    def _augment_images(self, images: torch.Tensor) -> torch.Tensor:
        images = self._random_resized_crop(images)
        images = self._color_jitter(images)
        if self.gaussian_blur_p:
            images = self._gaussian_blur(images)
        if self.grayscale_p:
            selected = torch.rand(images.shape[0], device=images.device) < self.grayscale_p
            if selected.any():
                images[selected] = self._grayscale(images[selected]).expand(-1, 3, -1, -1)
        if self.noise_p and self.noise_std:
            selected = (torch.rand(images.shape[0], device=images.device) < self.noise_p).view(-1, 1, 1, 1)
            images = images + torch.randn_like(images) * self.noise_std * selected
        return images.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Return augmented pixel values in the original Qwen packed-patch layout."""
        grids = [tuple(int(value) for value in row) for row in image_grid_thw.detach().cpu().tolist()]
        patch_counts = [grid_t * grid_h * grid_w for grid_t, grid_h, grid_w in grids]
        if sum(patch_counts) != pixel_values.shape[0]:
            raise ValueError("Qwen image-grid metadata does not match packed alignment pixel values")
        if any(grid_t != 1 for grid_t, _, _ in grids):
            raise ValueError("Alignment augmentation expects independently encoded static images")

        packed_images = list(torch.split(pixel_values, patch_counts, dim=0))
        grouped_indices: dict[tuple[int, int], list[int]] = {}
        for index, (_, grid_h, grid_w) in enumerate(grids):
            grouped_indices.setdefault((grid_h, grid_w), []).append(index)

        mean = pixel_values.new_tensor(self.image_mean).view(1, -1, 1, 1)
        std = pixel_values.new_tensor(self.image_std).view(1, -1, 1, 1)
        for (grid_h, grid_w), indices in grouped_indices.items():
            for start in range(0, len(indices), self.chunk_size):
                chunk_indices = indices[start : start + self.chunk_size]
                patches = torch.stack([packed_images[index] for index in chunk_indices])
                images = self._unpack_images(patches, grid_h, grid_w)
                images = images * std + mean
                images = self._augment_images(images)
                repacked = self._pack_images((images - mean) / std, grid_h, grid_w)
                for index, packed in zip(chunk_indices, repacked, strict=True):
                    packed_images[index] = packed
        return torch.cat(packed_images, dim=0)
