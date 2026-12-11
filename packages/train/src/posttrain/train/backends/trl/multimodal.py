"""Image-and-text SFT batches for the TRL backend.

Rendering keeps only token ids, labels, per-token modality and each example's image parts. Pixel tensors are rebuilt
per batch here with the same pinned image processor the renderer used: holding every example's tensors for a whole
dataset would cost gigabytes of host memory per dataloader worker. The processor resizes and normalises
deterministically, so a batch's tensors are identical however often it is built.
"""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ...rendering import RenderedSFTExample

# The column that ties a trainer row back to its rendered example (train and validation share one collator).
MULTIMODAL_KEY = "multimodal_key"


def decode_image(part: Mapping[str, Any]) -> Any:
    """Open an ``image_url`` part (an inline data URL or a resolved asset file) as an RGB PIL image."""

    from PIL import Image

    url = str(part["image_url"]["url"])
    if url.startswith("file://"):
        image = Image.open(Path(unquote(urlparse(url).path)))
    elif url.startswith("data:"):
        _, _, body = url.partition(",")
        image = Image.open(io.BytesIO(base64.b64decode(body)))
    else:
        raise ValueError("image parts must be data URLs or resolved asset files")
    return image.convert("RGB") if image.mode != "RGB" else image


def language_model_exclusion(base: Any) -> str:
    """A ``LoraConfig.exclude_modules`` pattern for every module outside the model's language decoder.

    A vision tower adapter would be refused by vLLM serving the language model only, and the first version of
    multimodal SFT trains the language model alone. The decoder's path comes from the model itself, so no family
    names its own module layout here.
    """

    decoder = base.get_decoder()
    path = next(name for name, module in base.named_modules() if module is decoder)
    return rf"^(?!{re.escape(path)}\.).*$"


class MultimodalSFTCollator:
    """Pad a batch of rendered image examples and attach their freshly processed image tensors."""

    def __init__(
        self,
        rendered: Mapping[str, RenderedSFTExample],
        image_processor: Any,
        pad_token_id: int,
        model_input_names: Iterable[str],
    ) -> None:
        self.rendered = rendered
        self.image_processor = image_processor
        self.pad_token_id = pad_token_id
        self.model_input_names = frozenset(model_input_names)

    def __call__(self, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
        import torch

        examples = [self.rendered[str(row[MULTIMODAL_KEY])] for row in rows]
        width = max(len(example.input_ids) for example in examples)
        shape = (len(examples), width)
        input_ids = torch.full(shape, self.pad_token_id, dtype=torch.long)
        labels = torch.full(shape, -100, dtype=torch.long)
        attention_mask = torch.zeros(shape, dtype=torch.long)
        modality = torch.zeros(shape, dtype=torch.long)
        images: dict[str, list[Any]] = {}
        expected_image_tokens = 0
        for index, example in enumerate(examples):
            length = len(example.input_ids)
            input_ids[index, :length] = torch.tensor(example.input_ids)
            labels[index, :length] = torch.tensor(example.labels)
            attention_mask[index, :length] = 1
            if example.mm_token_type_ids is not None:
                modality[index, :length] = torch.tensor(example.mm_token_type_ids)
            # Image features are matched to placeholder tokens by order: keep example order, then part order.
            for part in example.image_parts:
                processed = self.image_processor(images=[decode_image(part)], return_tensors="pt")
                expected_image_tokens += self._image_tokens(processed)
                for name, value in processed.items():
                    if name in self.model_input_names:
                        images.setdefault(name, []).append(torch.as_tensor(value))
        placeholders = int((modality == 1).sum())
        if expected_image_tokens and placeholders != expected_image_tokens:
            # The model matches image features to placeholder tokens one for one; a mismatch means the batch's images
            # were processed differently from how they were rendered.
            raise ValueError(
                f"batch has {placeholders} image placeholder tokens but its images produce {expected_image_tokens}"
            )
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "mm_token_type_ids": modality,
        }
        batch.update({name: torch.cat(values) for name, values in images.items()})
        return batch

    def _image_tokens(self, processed: Mapping[str, Any]) -> int:
        """Placeholder tokens one processed image occupies, when the processor reports it (0 when it does not)."""

        if "num_soft_tokens_per_image" in processed:  # Gemma 4
            return int(processed["num_soft_tokens_per_image"].sum())
        merge = getattr(self.image_processor, "merge_size", None)
        if "image_grid_thw" in processed and merge:  # Qwen3.5 and Qwen3-VL
            return int(processed["image_grid_thw"].prod(dim=-1).sum()) // (merge * merge)
        return 0


__all__ = ["MULTIMODAL_KEY", "MultimodalSFTCollator", "decode_image", "language_model_exclusion"]
