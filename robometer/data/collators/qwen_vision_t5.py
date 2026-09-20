"""RBM collator that augments the existing Qwen batch with cached T5 tokens."""

from __future__ import annotations

from robometer.data.text_embedding_cache import TextEmbeddingCache

from .rbm_heads import RBMBatchCollator


class QwenVisionT5BatchCollator(RBMBatchCollator):
    def __init__(
        self,
        *args,
        text_embedding_cache: str,
        text_encoder_id: str,
        text_encoder_revision: str | None,
        text_max_length: int,
        text_hidden_size: int,
        vision_encoder_type: str = "qwen",
        vision_image_processor=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.vision_encoder_type = vision_encoder_type
        self.vision_image_processor = vision_image_processor
        if self.vision_encoder_type == "dinov3" and self.vision_image_processor is None:
            raise ValueError("A DINOv3 image processor is required for vision_encoder_type=dinov3")
        self.text_cache = TextEmbeddingCache(
            text_embedding_cache,
            expected_model_id=text_encoder_id,
            expected_model_revision=text_encoder_revision,
            expected_max_length=text_max_length,
            expected_hidden_size=text_hidden_size,
        )

    def _process_conversation(self, conversations, add_generation_prompt: bool = False):
        batch_inputs = super()._process_conversation(conversations, add_generation_prompt=add_generation_prompt)
        if self.vision_encoder_type != "dinov3":
            return batch_inputs

        # Preserve the exact image order used to create Qwen's boundary tokens, but
        # replace Qwen-formatted pixels with DINOv3-normalized NCHW images.
        images = []
        for conversation in conversations:
            for message in conversation:
                for content in message.get("content", []):
                    if content.get("type") == "image":
                        images.append(content["image"])
        if not images:
            raise ValueError("No images were found for DINOv3 preprocessing")
        dino_inputs = self.vision_image_processor(images=images, return_tensors="pt")
        batch_inputs["pixel_values"] = dino_inputs["pixel_values"]
        return batch_inputs

    def _attach_text_embeddings(self, batch_inputs: dict) -> dict:
        tasks = batch_inputs.get("task")
        if not tasks:
            raise ValueError("The Qwen vision/T5 collator requires a task string for every sample")
        embeddings, mask = self.text_cache.lookup(tasks)
        batch_inputs["text_embeddings"] = embeddings
        batch_inputs["text_attention_mask"] = mask
        return batch_inputs

    def _process_progress_batch(self, progress_samples):
        return self._attach_text_embeddings(super()._process_progress_batch(progress_samples))

    def _process_preference_batch(self, preference_samples):
        return self._attach_text_embeddings(super()._process_preference_batch(preference_samples))
