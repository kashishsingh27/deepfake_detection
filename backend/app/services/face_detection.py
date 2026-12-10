"""MTCNN face detection and cropping service matching Phase 1 training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mtcnn import MTCNN
from PIL import Image


@dataclass(frozen=True)
class FaceExtractionResult:
    """Result of MTCNN face detection and largest-face extraction."""

    face_crop: Image.Image | None
    qualifying_faces_count: int
    total_detections_count: int


class FaceDetectionService:
    """Detects faces with MTCNN and extracts the largest qualifying face."""

    def __init__(
        self,
        image_size: tuple[int, int] = (224, 224),
        min_confidence: float = 0.90,
        min_face_side: int = 60,
        padding_fraction: float = 0.20,
    ) -> None:
        self.image_size = image_size
        self.min_confidence = min_confidence
        self.min_face_side = min_face_side
        self.padding_fraction = padding_fraction
        self._detector: MTCNN | None = None

    @property
    def detector(self) -> MTCNN:
        """Lazily initialize the MTCNN detector once."""
        if self._detector is None:
            self._detector = MTCNN()
        return self._detector

    def initialize(self) -> None:
        """Eagerly initialize the MTCNN detector at startup."""
        _ = self.detector

    def extract_largest_face(self, image: Image.Image) -> FaceExtractionResult:
        """Detect faces, filter by confidence and size, pad by 20%, and resize."""
        rgb_image = image.convert("RGB") if image.mode != "RGB" else image
        image_array = np.asarray(rgb_image)
        detections = self.detector.detect_faces(image_array) or []

        valid: list[dict] = []
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            box = detection.get("box", [0, 0, 0, 0])
            if len(box) != 4:
                continue
            _, _, w, h = box

            if confidence < self.min_confidence:
                continue
            if w < self.min_face_side or h < self.min_face_side:
                continue

            valid.append(detection)

        if not valid:
            return FaceExtractionResult(
                face_crop=None,
                qualifying_faces_count=0,
                total_detections_count=len(detections),
            )

        largest_face = max(
            valid,
            key=lambda item: max(0, item["box"][2]) * max(0, item["box"][3]),
        )

        x, y, w, h = [int(v) for v in largest_face["box"]]
        pad_x = int(w * self.padding_fraction)
        pad_y = int(h * self.padding_fraction)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(rgb_image.width, x + w + pad_x)
        y2 = min(rgb_image.height, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return FaceExtractionResult(
                face_crop=None,
                qualifying_faces_count=0,
                total_detections_count=len(detections),
            )

        crop = rgb_image.crop((x1, y1, x2, y2))
        crop = crop.resize(self.image_size, Image.Resampling.LANCZOS)

        return FaceExtractionResult(
            face_crop=crop,
            qualifying_faces_count=len(valid),
            total_detections_count=len(detections),
        )
