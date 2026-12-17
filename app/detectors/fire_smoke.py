import logging
from pathlib import Path
from threading import Lock

import numpy as np
from ultralytics import YOLO

from app.core.config import settings


logger = logging.getLogger(__name__)


class FireSmokeDetector:

    def __init__(self, model_path=None):

        self.model_path = Path(
            model_path or settings.MODEL_PATH
        )

        self.device = settings.MODEL_DEVICE
        self.image_size = settings.IMAGE_SIZE

        self.fire_confidence = settings.FIRE_CONFIDENCE
        self.smoke_confidence = settings.SMOKE_CONFIDENCE

        self.fire_class_id = settings.FIRE_CLASS_ID
        self.smoke_class_id = settings.SMOKE_CLASS_ID

        self.model = None
        self._lock = Lock()

        self.load_model()

    def load_model(self):

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        logger.info(
            "Loading model: %s",
            self.model_path
        )

        model = YOLO(str(self.model_path))

        expected_classes = {
            self.smoke_class_id: "smoke",
            self.fire_class_id: "fire"
        }

        if model.names != expected_classes:
            raise ValueError(
                f"Unexpected model classes: {model.names}"
            )

        self.model = model

        logger.info("Model loaded successfully")
        logger.info("Classes: %s", self.model.names)
        logger.info("Device: %s", self.device)

    def detect(self, image: np.ndarray) -> list[dict]:

        if (
            not isinstance(image, np.ndarray)
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError("Invalid input image")

        with self._lock:

            results = self.model.predict(
                source=image,
                conf=min(
                    self.fire_confidence,
                    self.smoke_confidence
                ),
                iou=settings.IOU_THRESHOLD,
                imgsz=self.image_size,
                device=self.device,
                classes=[
                    self.smoke_class_id,
                    self.fire_class_id
                ],
                verbose=False
            )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                if class_id == self.fire_class_id:

                    if confidence < self.fire_confidence:
                        continue

                    class_name = "fire"

                elif class_id == self.smoke_class_id:

                    if confidence < self.smoke_confidence:
                        continue

                    class_name = "smoke"

                else:
                    continue

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2)
                    }
                })

        return detections

    def get_model_info(self) -> dict:

        return {
            "model": self.model_path.name,
            "loaded": self.model is not None,
            "device": self.device,
            "image_size": self.image_size,
            "classes": self.model.names,
            "fire_confidence": self.fire_confidence,
            "smoke_confidence": self.smoke_confidence
        }