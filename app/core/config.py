import os
from pathlib import Path

from dotenv import load_dotenv

from app.core.model_config import load_model_config


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


class Settings:

    # Application
    APP_NAME = os.getenv("APP_NAME", "FireSmokeAI")
    APP_VERSION = os.getenv("APP_VERSION", "2.0.0")
    APP_ENV = os.getenv("APP_ENV", "development")

    # TCP Server
    SERVER_HOST = os.getenv("SERVER_HOST", "127.0.0.1")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "9002"))
    SOCKET_TIMEOUT = int(os.getenv("SOCKET_TIMEOUT", "45"))

    # Model configuration
    MODEL_CONFIG_PATH = BASE_DIR / os.getenv(
        "MODEL_CONFIG_PATH",
        "models/model_config.json"
    )

    MODEL_CONFIG = load_model_config(MODEL_CONFIG_PATH)

    # AI Model
    MODEL_PATH = MODEL_CONFIG.model_path
    MODEL_VERSION = MODEL_CONFIG.version
    MODEL_SHA256 = MODEL_CONFIG.sha256

    MODEL_DEVICE = os.getenv("MODEL_DEVICE", "cpu")

    IMAGE_SIZE = MODEL_CONFIG.image_size

    # Detection
    FIRE_CONFIDENCE = MODEL_CONFIG.fire_confidence
    SMOKE_CONFIDENCE = MODEL_CONFIG.smoke_confidence
    IOU_THRESHOLD = MODEL_CONFIG.iou_threshold

    # Class IDs
    SMOKE_CLASS_ID = MODEL_CONFIG.smoke_class_id
    FIRE_CLASS_ID = MODEL_CONFIG.fire_class_id

    # Model status
    MODEL_PRODUCTION_READY = MODEL_CONFIG.production_ready

    # Request Limits
    MAX_IMAGE_BYTES = int(
        os.getenv("MAX_IMAGE_BYTES", "2097152")
    )

    MAX_REQUEST_BYTES = int(
        os.getenv("MAX_REQUEST_BYTES", "10485760")
    )

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()