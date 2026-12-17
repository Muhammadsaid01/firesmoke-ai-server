import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


class Settings:

    # Application
    APP_NAME = os.getenv("APP_NAME", "FireSmokeAI")
    APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
    APP_ENV = os.getenv("APP_ENV", "development")

    # TCP Server
    SERVER_HOST = os.getenv("SERVER_HOST", "127.0.0.1")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "9002"))
    SOCKET_TIMEOUT = int(os.getenv("SOCKET_TIMEOUT", "45"))

    # AI Model
    MODEL_PATH = BASE_DIR / os.getenv(
        "MODEL_PATH",
        "models/firesmoke_v1.pt"
    )

    MODEL_DEVICE = os.getenv("MODEL_DEVICE", "cpu")
    IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))

    # Detection
    FIRE_CONFIDENCE = float(
        os.getenv("FIRE_CONFIDENCE", "0.25")
    )

    SMOKE_CONFIDENCE = float(
        os.getenv("SMOKE_CONFIDENCE", "0.25")
    )

    IOU_THRESHOLD = float(
        os.getenv("IOU_THRESHOLD", "0.45")
    )

    # Class IDs
    SMOKE_CLASS_ID = int(
        os.getenv("SMOKE_CLASS_ID", "0")
    )

    FIRE_CLASS_ID = int(
        os.getenv("FIRE_CLASS_ID", "1")
    )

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