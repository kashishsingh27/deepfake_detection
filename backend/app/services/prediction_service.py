"""End-to-end prediction orchestration service."""

from __future__ import annotations

from typing import Any

from app.config import Settings
from app.services.face_detection import FaceDetectionService
from app.services.model_service import ModelNotLoadedError, ModelService
from app.utils.image_processing import (
    load_rgb_image_from_bytes,
    preprocess_face_crop,
)


class PredictionService:
    """Coordinates image decoding, MTCNN face extraction, and EfficientNetB0 inference."""

    def __init__(
        self,
        settings: Settings,
        face_detection_service: FaceDetectionService,
        model_service: ModelService,
    ) -> None:
        self.settings = settings
        self.face_detection_service = face_detection_service
        self.model_service = model_service

    def predict_from_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Run full DeepGuard inference pipeline on raw uploaded image bytes."""
        if not self.model_service.is_loaded:
            raise ModelNotLoadedError(
                self.model_service.load_error or "Model is not loaded."
            )

        rgb_image = load_rgb_image_from_bytes(image_bytes)
        extraction = self.face_detection_service.extract_largest_face(rgb_image)

        if extraction.face_crop is None:
            return {
                "status": "NO_FACE_FOUND",
                "prediction": "NO_FACE_FOUND",
                "real_probability": None,
                "fake_probability": None,
                "confidence": None,
                "faces_detected": 0,
                "message": (
                    "No qualifying face detected "
                    f"(requires confidence >= {self.settings.minimum_detection_confidence:.2f} "
                    f"and face size >= {self.settings.minimum_face_side}px)."
                ),
            }

        batch = preprocess_face_crop(extraction.face_crop)
        real_probability = self.model_service.predict_real_probability(batch)
        fake_probability = 1.0 - real_probability

        if real_probability >= self.settings.threshold:
            prediction = "REAL"
            confidence = real_probability
        else:
            prediction = "FAKE"
            confidence = fake_probability

        return {
            "status": "success",
            "prediction": prediction,
            "real_probability": round(real_probability, 6),
            "fake_probability": round(fake_probability, 6),
            "confidence": round(confidence, 6),
            "faces_detected": extraction.qualifying_faces_count,
        }
