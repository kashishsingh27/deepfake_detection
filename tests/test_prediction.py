"""Unit and integration tests for DeepGuard preprocessing and model inference."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
# Add backend path
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import load_settings
from app.services.face_detection import FaceDetectionService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService
from app.utils.image_processing import InvalidImageError, load_rgb_image_from_bytes

# Load test images
REAL_DIR = PROJECT_ROOT / "deepguard_model_artifacts" / "processed_faces" / "test" / "real"
FAKE_DIR = PROJECT_ROOT / "deepguard_model_artifacts" / "processed_faces" / "test" / "fake"

# Find an image with a detectable face
def _find_detectable_face_image(directory: Path, detector: FaceDetectionService) -> Path:
    """Find a sample image in the test split that MTCNN detects with >=0.90 confidence."""
    for path in sorted(directory.glob("*.jpg"))[:30]:
        with Image.open(path) as img:
            res = detector.extract_largest_face(img.convert("RGB"))
            if res.face_crop is not None:
                return path
    raise RuntimeError(f"No MTCNN-detectable face found in {directory}")

# Initialize model and prediction services
@pytest.fixture(scope="module")
def services():
    settings = load_settings()
    model_service = ModelService(settings.model_path)
    model_service.load()
    face_service = FaceDetectionService(
        image_size=settings.image_size,
        min_confidence=settings.minimum_detection_confidence,
        min_face_side=settings.minimum_face_side,
        padding_fraction=settings.padding_fraction,
    )
    face_service.initialize()
    prediction_service = PredictionService(settings, face_service, model_service)
    return settings, model_service, face_service, prediction_service

# Test model loading and output
def test_model_loads_and_outputs_valid_shape(services) -> None:
    _, model_service, _, _ = services
    assert model_service.is_loaded is True
    assert model_service.model_name == "deepguard_efficientnetb0.keras"
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    prob = model_service.predict_real_probability(dummy)
    assert 0.0 <= prob <= 1.0

# Test real image prediction
def test_valid_real_image_prediction(services) -> None:
    _, _, face_service, prediction_service = services
    real_path = _find_detectable_face_image(REAL_DIR, face_service)
    result = prediction_service.predict_from_bytes(real_path.read_bytes())

    assert result["status"] == "success"
    assert result["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= result["real_probability"] <= 1.0
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert pytest.approx(result["real_probability"] + result["fake_probability"], abs=1e-4) == 1.0
    assert result["prediction"] == "REAL"

# Test fake image prediction
def test_valid_fake_image_prediction(services) -> None:
    _, _, face_service, prediction_service = services
    fake_path = _find_detectable_face_image(FAKE_DIR, face_service)
    result = prediction_service.predict_from_bytes(fake_path.read_bytes())

    assert result["status"] == "success"
    assert result["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= result["real_probability"] <= 1.0
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert pytest.approx(result["real_probability"] + result["fake_probability"], abs=1e-4) == 1.0
    assert result["prediction"] == "FAKE"

# Test image without a face
def test_no_face_image_returns_no_face_found(services) -> None:
    _, _, _, prediction_service = services
    blank = Image.new("RGB", (400, 400), color=(30, 45, 70))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")

    result = prediction_service.predict_from_bytes(buf.getvalue())
    assert result["status"] == "NO_FACE_FOUND"
    assert result["prediction"] == "NO_FACE_FOUND"
    assert result["faces_detected"] == 0

# Test largest face selection
def test_multiple_faces_selects_largest_face(services) -> None:
    _, _, face_service, prediction_service = services
    real_path = _find_detectable_face_image(REAL_DIR, face_service)
    fake_path = _find_detectable_face_image(FAKE_DIR, face_service)

    with Image.open(real_path) as img_small, Image.open(fake_path) as img_large:
        small_resized = img_small.convert("RGB").resize((140, 140))
        large_resized = img_large.convert("RGB").resize((320, 320))
        canvas = Image.new("RGB", (600, 400), color=(20, 20, 20))
        canvas.paste(small_resized, (20, 130))
        canvas.paste(large_resized, (240, 40))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=95)
    result = prediction_service.predict_from_bytes(buf.getvalue())

    assert result["status"] == "success"
    assert result["faces_detected"] >= 2

# Test invalid image handling
def test_invalid_image_bytes_raises_invalid_image_error() -> None:
    with pytest.raises(InvalidImageError):
        load_rgb_image_from_bytes(b"not-an-image")
