from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from app.core.config import settings


class ImageDecodeError(ValueError):
    pass


class ImageDecoder:

    ALLOWED_FORMATS = {"JPEG", "PNG"}
    MAX_IMAGE_PIXELS = 20_000_000

    @staticmethod
    def validate(image_bytes: bytes) -> None:

        if not isinstance(image_bytes, bytes):
            raise ImageDecodeError(
                "Image must be bytes"
            )

        if not image_bytes:
            raise ImageDecodeError(
                "Image data is empty"
            )

        if len(image_bytes) > settings.MAX_IMAGE_BYTES:
            raise ImageDecodeError(
                "Image exceeds maximum allowed size"
            )

        try:
            with Image.open(BytesIO(image_bytes)) as image:

                if image.format not in ImageDecoder.ALLOWED_FORMATS:
                    raise ImageDecodeError(
                        "Unsupported image format"
                    )

                width, height = image.size

                if width <= 0 or height <= 0:
                    raise ImageDecodeError(
                        "Invalid image dimensions"
                    )

                if width * height > ImageDecoder.MAX_IMAGE_PIXELS:
                    raise ImageDecodeError(
                        "Image resolution is too large"
                    )

                image.verify()

        except ImageDecodeError:
            raise

        except Exception as exc:
            raise ImageDecodeError(
                "Invalid or corrupted image"
            ) from exc

    @staticmethod
    def decode(image_bytes: bytes) -> np.ndarray:

        ImageDecoder.validate(image_bytes)

        buffer = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        try:
            image = cv2.imdecode(
                buffer,
                cv2.IMREAD_COLOR
            )

        except cv2.error as exc:
            raise ImageDecodeError(
                "Failed to decode image"
            ) from exc

        if image is None or image.size == 0:
            raise ImageDecodeError(
                "Failed to decode image"
            )

        return image

    @staticmethod
    def get_dimensions(image: np.ndarray) -> dict:

        height, width = image.shape[:2]

        return {
            "width": width,
            "height": height,
            "channels": image.shape[2]
        }