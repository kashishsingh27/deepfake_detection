"""Configuration loader for DeepGuard backend."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "deepguard_model_artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "deepguard_efficientnetb0.keras"
DEFAULT_CONFIG_PATH = DEFAULT_ARTIFACTS_DIR / "inference_config.json"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from inference_config.json."""

    model_path: Path
    config_path: Path
    model_name: str
    image_size: tuple[int, int]
    face_detector: str
    minimum_detection_confidence: float
    minimum_face_side: int
    padding_fraction: float
    threshold: float
    positive_class: str
    class_mapping: dict[str, int]
    input_range: str
    max_upload_bytes: int = 20 * 1024 * 1024


def load_settings(
    model_path: Path = DEFAULT_MODEL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Settings:
    """Load inference configuration from disk."""
    raw_config: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            raw_config = json.load(handle)

    image_size_raw = raw_config.get("image_size", [224, 224])
    image_size = (int(image_size_raw[0]), int(image_size_raw[1]))

    return Settings(
        model_path=model_path,
        config_path=config_path,
        model_name=model_path.name,
        image_size=image_size,
        face_detector=str(raw_config.get("face_detector", "MTCNN")),
        minimum_detection_confidence=float(
            raw_config.get("minimum_detection_confidence", 0.90)
        ),
        minimum_face_side=int(raw_config.get("minimum_face_side", 60)),
        padding_fraction=float(raw_config.get("padding_fraction", 0.20)),
        threshold=float(raw_config.get("threshold", 0.5)),
        positive_class=str(raw_config.get("positive_class", "real")),
        class_mapping=dict(raw_config.get("class_mapping", {"fake": 0, "real": 1})),
        input_range=str(raw_config.get("input_range", "0_to_255")),
    )
