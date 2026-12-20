import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    version: str
    model_path: Path
    sha256: str
    image_size: int
    smoke_confidence: float
    fire_confidence: float
    iou_threshold: float
    smoke_class_id: int
    fire_class_id: int
    production_ready: bool


def validate_probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(f"Invalid {name}: {value}")

    value = float(value)

    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"Invalid {name}: {value}")

    return value


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_model_config(config_path: Path) -> ModelConfig:
    config_path = Path(config_path).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if config["task"] != "detect":
        raise ValueError("Unsupported model task")

    if config["classes"] != {
        "0": "smoke",
        "1": "fire"
    }:
        raise ValueError("Invalid model class mapping")

    model_file = config["model_file"]

    if Path(model_file).name != model_file:
        raise ValueError("Invalid model filename")

    model_path = (
        config_path.parent / model_file
    ).resolve()

    if model_path.parent != config_path.parent:
        raise ValueError("Invalid model path")

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    actual_hash = calculate_sha256(model_path)

    if actual_hash != config["sha256"]:
        raise ValueError("Model SHA256 mismatch")

    image_size = config["image_size"]

    if (
        type(image_size) is not int
        or image_size <= 0
        or image_size % 32 != 0
    ):
        raise ValueError("Invalid image size")

    if type(config["production_ready"]) is not bool:
        raise ValueError("Invalid production status")

    thresholds = config["thresholds"]

    return ModelConfig(
        version=config["model_version"],
        model_path=model_path,
        sha256=actual_hash,
        image_size=image_size,
        smoke_confidence=validate_probability(
            thresholds["smoke"],
            "smoke confidence"
        ),
        fire_confidence=validate_probability(
            thresholds["fire"],
            "fire confidence"
        ),
        iou_threshold=validate_probability(
            config["nms_iou"],
            "NMS IoU"
        ),
        smoke_class_id=0,
        fire_class_id=1,
        production_ready=config["production_ready"]
    )