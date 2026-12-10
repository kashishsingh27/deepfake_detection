"""Health and prediction API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from app.services.model_service import ModelInferenceError, ModelNotLoadedError
from app.utils.image_processing import InvalidImageError

router = APIRouter()


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Return backend status, model loading status, and model metadata."""
    model_service = request.app.state.model_service
    settings = request.app.state.settings

    return {
        "status": "ok" if model_service.is_loaded else "degraded",
        "model_loaded": model_service.is_loaded,
        "model_name": model_service.model_name,
        "face_detector": settings.face_detector,
        "error": model_service.load_error,
    }


@router.post("/predict")
async def predict_image(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Analyze an uploaded image and return REAL/FAKE probabilities or NO_FACE_FOUND."""
    settings = request.app.state.settings
    prediction_service = request.app.state.prediction_service

    if file.content_type and not file.content_type.startswith("image/"):
        # Allow application/octet-stream when extension/bytes are valid, reject obvious non-images
        if file.content_type != "application/octet-stream":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported content type '{file.content_type}'. Expected an image file.",
            )

    image_bytes = await file.read()
    if len(image_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {settings.max_upload_bytes // (1024 * 1024)} MB.",
        )

    try:
        return prediction_service.predict_from_bytes(image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ModelInferenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
