from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from app.services.detection_service import DetectionService


@pytest.fixture
def image_bytes():

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    success, encoded = cv2.imencode(".jpg", image)

    assert success

    return encoded.tobytes()


@pytest.fixture
def detector():

    return Mock()


@pytest.fixture
def service(detector):

    return DetectionService(detector=detector)


def test_fire_detection(service, detector, image_bytes):

    detector.detect.return_value = [
        {
            "class_id": 1,
            "class_name": "fire",
            "confidence": 0.95,
            "bbox": {
                "x1": 100,
                "y1": 100,
                "x2": 200,
                "y2": 200
            }
        }
    ]

    result = service.process(image_bytes, "test-001")

    assert result["success"] is True
    assert result["fire"]["detected"] is True
    assert result["fire"]["count"] == 1
    assert result["fire"]["confidence"] == 0.95
    assert result["smoke"]["detected"] is False


def test_smoke_detection(service, detector, image_bytes):

    detector.detect.return_value = [
        {
            "class_id": 0,
            "class_name": "smoke",
            "confidence": 0.89,
            "bbox": {
                "x1": 50,
                "y1": 50,
                "x2": 300,
                "y2": 300
            }
        }
    ]

    result = service.process(image_bytes, "test-002")

    assert result["success"] is True
    assert result["smoke"]["detected"] is True
    assert result["fire"]["detected"] is False


def test_fire_and_smoke(service, detector, image_bytes):

    detector.detect.return_value = [
        {
            "class_id": 1,
            "class_name": "fire",
            "confidence": 0.95
        },
        {
            "class_id": 0,
            "class_name": "smoke",
            "confidence": 0.88
        }
    ]

    result = service.process(image_bytes, "test-003")

    assert result["success"] is True
    assert result["fire"]["detected"] is True
    assert result["smoke"]["detected"] is True
    assert len(result["detections"]) == 2


def test_no_detection(service, detector, image_bytes):

    detector.detect.return_value = []

    result = service.process(image_bytes, "test-004")

    assert result["success"] is True
    assert result["fire"]["detected"] is False
    assert result["smoke"]["detected"] is False
    assert result["detections"] == []


def test_invalid_image(service, detector):

    result = service.process(
        b"invalid-image",
        "test-005"
    )

    assert result["success"] is False
    assert result["error"]["code"] == "INVALID_IMAGE"

    detector.detect.assert_not_called()


def test_detection_error(service, detector, image_bytes):

    detector.detect.side_effect = RuntimeError(
        "Model inference failed"
    )

    result = service.process(image_bytes, "test-006")

    assert result["success"] is False
    assert result["error"]["code"] == "DETECTION_ERROR"
    assert "fire" not in result
    assert "smoke" not in result


def test_response_uid(service, detector, image_bytes):

    detector.detect.return_value = []

    result = service.process(image_bytes, "unique-123")

    assert result["uid"] == "unique-123"


def test_processing_time(service, detector, image_bytes):

    detector.detect.return_value = []

    result = service.process(image_bytes, "test-008")

    assert result["processing_time_ms"] >= 0


def test_health(service, detector):

    detector.get_model_info.return_value = {
        "loaded": True
    }

    result = service.health()

    assert result["status"] == "ready"
    assert result["model"]["loaded"] is True