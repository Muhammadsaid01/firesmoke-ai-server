from app.protocols.tcp_protocol import DetectionRequest
from app.protocols.response_adapter import ResponseAdapter


def make_request():

    return DetectionRequest(
        uid="test-001",
        kind="fire",
        camera_index=0,
        lane_index=1,
        keep_alive=True,
        fname="fire.jpg",
        time=None,
        content=b"image"
    )


def test_success_response():

    result = {
        "success": True,

        "fire": {
            "detected": True,
            "count": 1,
            "confidence": 0.95
        },

        "smoke": {
            "detected": False,
            "count": 0,
            "confidence": 0.0
        },

        "detections": [],
        "image": {
            "width": 640,
            "height": 480,
            "channels": 3
        },
        "processing_time_ms": 25.5
    }

    response = ResponseAdapter.build(
        make_request(),
        result
    )

    assert response["ok"] is True
    assert response["uid"] == "test-001"
    assert response["detected"] is True
    assert response["confidence"] == 0.95


def test_error_response():

    result = {
        "success": False,
        "error": {
            "code": "INVALID_IMAGE",
            "message": "Invalid image"
        }
    }

    response = ResponseAdapter.build(
        make_request(),
        result
    )

    assert response["ok"] is False
    assert response["uid"] == "test-001"
    assert response["error"]["code"] == "INVALID_IMAGE"
    assert "detected" not in response