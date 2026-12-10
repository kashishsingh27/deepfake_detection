"""FastAPI application entry point for DeepGuard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import load_settings
from app.routes.prediction import router as prediction_router
from app.services.face_detection import FaceDetectionService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService

logger = logging.getLogger("deepguard")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the EfficientNetB0 model and MTCNN detector once on startup."""
    settings = load_settings()
    model_service = ModelService(model_path=settings.model_path)
    face_detection_service = FaceDetectionService(
        image_size=settings.image_size,
        min_confidence=settings.minimum_detection_confidence,
        min_face_side=settings.minimum_face_side,
        padding_fraction=settings.padding_fraction,
    )

    try:
        model_service.load()
        logger.info("Loaded model: %s", model_service.model_name)
    except Exception as exc:
        logger.error("Model failed to load on startup: %s", exc)

    try:
        face_detection_service.initialize()
        logger.info("Initialized MTCNN face detector.")
    except Exception as exc:
        logger.error("MTCNN detector failed to initialize: %s", exc)

    app.state.settings = settings
    app.state.model_service = model_service
    app.state.face_detection_service = face_detection_service
    app.state.prediction_service = PredictionService(
        settings=settings,
        face_detection_service=face_detection_service,
        model_service=model_service,
    )

    yield


def create_app() -> FastAPI:
    """Create and configure the DeepGuard FastAPI application."""
    app = FastAPI(
        title="DeepGuard API",
        description="AI-powered deepfake face detection backend using MTCNN and EfficientNetB0.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(prediction_router)
    return app


app = create_app()
