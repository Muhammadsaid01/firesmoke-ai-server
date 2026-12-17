import cv2
import numpy as np
import pytest

from app.core.config import settings
from app.utils.image_decoder import (
    ImageDecoder,
    ImageDecodeError
)


@pytest.fixture
def valid_image_bytes():

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image
    )

    assert success

    return encoded.tobytes()


def test_decode_valid_image(valid_image_bytes):

    image = ImageDecoder.decode(
        valid_image_bytes
    )

    assert isinstance(image, np.ndarray)
    assert image.shape == (480, 640, 3)


def test_empty_image():

    with pytest.raises(ImageDecodeError):
        ImageDecoder.decode(b"")


def test_invalid_image():

    with pytest.raises(ImageDecodeError):
        ImageDecoder.decode(b"invalid-image")


def test_invalid_type():

    with pytest.raises(ImageDecodeError):
        ImageDecoder.decode("not-bytes")


def test_oversized_image():

    image_bytes = b"x" * (
        settings.MAX_IMAGE_BYTES + 1
    )

    with pytest.raises(ImageDecodeError):
        ImageDecoder.decode(image_bytes)


def test_get_dimensions(valid_image_bytes):

    image = ImageDecoder.decode(
        valid_image_bytes
    )

    dimensions = ImageDecoder.get_dimensions(image)

    assert dimensions == {
        "width": 640,
        "height": 480,
        "channels": 3
    }


def test_png_image():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    assert success

    decoded = ImageDecoder.decode(
        encoded.tobytes()
    )

    assert decoded.shape == (100, 100, 3)