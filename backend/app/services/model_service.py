"""Keras EfficientNetB0 model loading and inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before the model is loaded."""


class ModelInferenceError(RuntimeError):
    """Raised when model prediction fails."""


class ModelService:
    """Manages the trained DeepGuard EfficientNetB0 Keras model."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model: tf.keras.Model | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the Keras model is loaded and ready."""
        return self.model is not None

    @property
    def model_name(self) -> str:
        """Return the model filename."""
        return self.model_path.name

    def load(self) -> None:
        """Load the trained Keras model once at startup."""
        if not self.model_path.exists():
            self.load_error = f"Model file not found at {self.model_path}"
            raise FileNotFoundError(self.load_error)

        try:
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.load_error = f"Failed to load model: {exc}"
            raise RuntimeError(self.load_error) from exc

    def predict_real_probability(self, batch: np.ndarray) -> float:
        """Run inference and return the positive-class (REAL) probability in [0, 1]."""
        if self.model is None:
            raise ModelNotLoadedError(
                self.load_error or "DeepGuard model is not loaded."
            )

        try:
            predictions: Any = self.model.predict(batch, verbose=0)
            real_prob = float(predictions[0][0])
            return max(0.0, min(1.0, real_prob))
        except Exception as exc:
            raise ModelInferenceError(f"Model inference failed: {exc}") from exc
