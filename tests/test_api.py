"""FastAPI endpoint tests for DeepGuard."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
# Add backend path
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app

# Load test images
REAL_DIR = PROJECT_ROOT / "deepguard_model_artifacts" / "processed_faces" / "test" / "real"
FAKE_DIR = PROJECT_ROOT / "deepguard_model_artifacts" / "processed_faces" / "test" / "fake"

# Reusable API test client
@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client

# Find an image with a detectable face
def _get_detectable_sample(client: TestClient, directory: Path) -> bytes:
    for path in sorted(directory.glob("*.jpg"))[:30]:
        img_bytes = path.read_bytes()
        resp = client.post(
            "/predict",
            files={"file": (path.name, img_bytes, "image/jpeg")},
        )
        if resp.status_code == 200 and resp.json().get("status") == "success":
            return img_bytes
    raise RuntimeError(f"No detectable sample found in {directory}")

# Check API and model status
def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"] == "deepguard_efficientnetb0.keras"
    assert data["face_detector"] == "MTCNN"

# Test real image prediction
def test_predict_real_image(client: TestClient) -> None:
    img_bytes = _get_detectable_sample(client, REAL_DIR)
    response = client.post(
        "/predict",
        files={"file": ("real_sample.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["prediction"] == "REAL"
    assert 0.5 <= data["real_probability"] <= 1.0
    assert pytest.approx(data["real_probability"] + data["fake_probability"], abs=1e-4) == 1.0

# Test fake image prediction
def test_predict_fake_image(client: TestClient) -> None:
    img_bytes = _get_detectable_sample(client, FAKE_DIR)
    response = client.post(
        "/predict",
        files={"file": ("fake_sample.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["prediction"] == "FAKE"
    assert 0.5 < data["fake_probability"] <= 1.0
    assert pytest.approx(data["real_probability"] + data["fake_probability"], abs=1e-4) == 1.0


# Test image without a detectable face
def test_predict_no_face_found(client: TestClient) -> None:
    blank = Image.new("RGB", (300, 300), color=(15, 23, 42))
    buf = io.BytesIO()
    blank.save(buf, format="PNG")

    response = client.post(
        "/predict",
        files={"file": ("blank.png", buf.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "NO_FACE_FOUND"
    assert data["prediction"] == "NO_FACE_FOUND"

# Test corrupted image handling
def test_predict_invalid_image_returns_400(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("corrupt.jpg", b"invalid-image-bytes", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "Invalid or corrupted image" in response.json()["detail"]

# Test rejection of non-image files
def test_predict_non_image_content_type_returns_400(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
