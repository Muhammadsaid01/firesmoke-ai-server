import logging
import time

from app.detectors.fire_smoke import FireSmokeDetector
from app.utils.image_decoder import (
    ImageDecoder,
    ImageDecodeError,
)


logger = logging.getLogger(__name__)


class DetectionService:

    def __init__(self, detector=None):

        self.detector = (
            detector if detector is not None
            else FireSmokeDetector()
        )

    def process(
        self,
        image_bytes: bytes,
        uid: str
    ) -> dict:

        started_at = time.perf_counter()

        try:

            image = ImageDecoder.decode(image_bytes)

            dimensions = ImageDecoder.get_dimensions(
                image
            )

            detections = self.detector.detect(image)

            fire_detections = [
                item for item in detections
                if item["class_name"] == "fire"
            ]

            smoke_detections = [
                item for item in detections
                if item["class_name"] == "smoke"
            ]

            processing_time = round(
                (time.perf_counter() - started_at) * 1000,
                2
            )

            response = {
                "uid": uid,
                "success": True,

                "fire": {
                    "detected": bool(fire_detections),
                    "count": len(fire_detections),
                    "confidence": max(
                        (
                            item["confidence"]
                            for item in fire_detections
                        ),
                        default=0.0
                    )
                },

                "smoke": {
                    "detected": bool(smoke_detections),
                    "count": len(smoke_detections),
                    "confidence": max(
                        (
                            item["confidence"]
                            for item in smoke_detections
                        ),
                        default=0.0
                    )
                },

                "detections": detections,
                "image": dimensions,
                "processing_time_ms": processing_time
            }

            logger.info(
                "UID=%s | Fire=%s | Smoke=%s | Time=%sms",
                uid,
                response["fire"]["detected"],
                response["smoke"]["detected"],
                processing_time
            )

            return response

        except ImageDecodeError as exc:

            logger.warning(
                "Invalid image: UID=%s | %s",
                uid,
                exc
            )

            return self.error_response(
                uid,
                "INVALID_IMAGE",
                str(exc),
                started_at
            )

        except Exception:

            logger.exception(
                "Detection failed: UID=%s",
                uid
            )

            return self.error_response(
                uid,
                "DETECTION_ERROR",
                "Image processing failed",
                started_at
            )

    @staticmethod
    def error_response(
        uid: str,
        code: str,
        message: str,
        started_at: float
    ) -> dict:

        return {
            "uid": uid,
            "success": False,
            "error": {
                "code": code,
                "message": message
            },
            "processing_time_ms": round(
                (time.perf_counter() - started_at) * 1000,
                2
            )
        }

    def health(self) -> dict:

        return {
            "status": "ready",
            "model": self.detector.get_model_info()
        }