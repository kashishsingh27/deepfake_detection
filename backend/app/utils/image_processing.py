"""Image decoding and model-input preprocessing helpers."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


def load_rgb_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Validate raw bytes and decode them into an RGB Pillow Image."""
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source.load()
            transposed = ImageOps.exif_transpose(source)
            return transposed.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image file. Please provide a valid PNG, JPEG, or WebP image."
        ) from exc


def preprocess_face_crop(face_crop: Image.Image) -> np.ndarray:
    """Convert a 224x224 RGB face crop into a float32 batch in the 0-255 range.

    Matches the Phase 1 training and inference pipeline in model-ipynb.ipynb,
    where EfficientNetB0 handles internal rescaling.
    """
    array = np.asarray(face_crop, dtype=np.float32)
    return np.expand_dims(array, axis=0)
