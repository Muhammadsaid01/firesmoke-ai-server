import json
import socket
import time

from threading import Thread
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.server import FireSmokeTCPServer
from app.services.detection_service import DetectionService


START_DELIMITER = b"#####"
END_DELIMITER = b"$$$$$"

TEST_HOST = "127.0.0.1"
TEST_TIMEOUT = 5


@pytest.fixture
def mock_detector():
    detector = Mock()

    detector.detect.return_value = [
        {
            "class_id": 1,
            "class_name": "fire",
            "confidence": 0.95,
            "bbox": {
                "x1": 10.0,
                "y1": 10.0,
                "x2": 50.0,
                "y2": 50.0,
            },
        }
    ]

    detector.get_model_info.return_value = {
        "model": "mock_model",
        "loaded": True,
        "device": "cpu",
        "classes": {
            0: "smoke",
            1: "fire",
        },
    }

    return detector

@pytest.fixture
def tcp_server(mock_detector):
    service = DetectionService(
        detector=mock_detector
    )

    server = FireSmokeTCPServer(
        host=TEST_HOST,
        port=0,
        detection_service=service,
        max_clients=8,
    )

    thread = Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )

    thread.start()

    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def image_bytes():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
    )

    assert success is True

    return encoded.tobytes()


def build_request(
    image_bytes: bytes,
    keep_alive: bool = False,
    uid: str | None = None,
) -> dict:

    return {
        "kind": "fire",
        "uid": uid or str(uuid4()),
        "camera_index": 0,
        "lane_index": 0,
        "keep_alive": keep_alive,
        "fname": "test.jpg",
        "time": int(time.time() * 1000),
        "content": list(image_bytes),
    }



def encode_request(request: dict) -> bytes:
    payload = json.dumps(
        request,
        ensure_ascii=True,
        separators=(",", ":"),
    )

    payload = payload.replace(
        "$",
        "\\u0024",
    )

    return (
        START_DELIMITER
        + payload.encode("utf-8")
        + END_DELIMITER
    )


def receive_response(client: socket.socket) -> dict:
    buffer = bytearray()

    while True:
        chunk = client.recv(65536)

        if not chunk:
            raise ConnectionError(
                "Connection closed before response"
            )

        buffer.extend(chunk)

        if len(buffer) > 2 * 1024 * 1024:
            raise ValueError("Response too large")

        end_index = buffer.find(END_DELIMITER)

        if end_index == -1:
            continue

        assert buffer.startswith(
            START_DELIMITER
        )

        assert (
            end_index + len(END_DELIMITER)
            == len(buffer)
        )

        payload = bytes(
            buffer[
                len(START_DELIMITER):end_index
            ]
        )

        return json.loads(
            payload.decode("utf-8")
        )


def connect_client(server):
    return socket.create_connection(
        server.server_address,
        timeout=TEST_TIMEOUT,
    )



def test_single_image_request(
    tcp_server,
    image_bytes,
):
    request = build_request(image_bytes)

    with connect_client(tcp_server) as client:
        client.sendall(
            encode_request(request)
        )

        response = receive_response(client)

    assert response["ok"] is True
    assert response["uid"] == request["uid"]
    assert response["kind"] == "fire"

    assert response["detected"] is True
    assert response["fire"]["detected"] is True
    assert response["fire"]["count"] == 1
    assert response["fire"]["confidence"] == 0.95

    assert response["smoke"]["detected"] is False
    assert len(response["detections"]) == 1


def test_smoke_detection_response(
    tcp_server,
    image_bytes,
    mock_detector,
):
    mock_detector.detect.return_value = [
        {
            "class_id": 0,
            "class_name": "smoke",
            "confidence": 0.87,
            "bbox": {
                "x1": 5.0,
                "y1": 5.0,
                "x2": 80.0,
                "y2": 80.0,
            },
        }
    ]

    request = build_request(image_bytes)

    with connect_client(tcp_server) as client:
        client.sendall(
            encode_request(request)
        )

        response = receive_response(client)

    assert response["ok"] is True
    assert response["detected"] is True

    assert response["fire"]["detected"] is False
    assert response["smoke"]["detected"] is True
    assert response["smoke"]["count"] == 1
    assert response["smoke"]["confidence"] == 0.87


def test_no_detection(
    tcp_server,
    image_bytes,
    mock_detector,
):
    mock_detector.detect.return_value = []

    request = build_request(image_bytes)

    with connect_client(tcp_server) as client:
        client.sendall(
            encode_request(request)
        )

        response = receive_response(client)

    assert response["ok"] is True
    assert response["detected"] is False
    assert response["confidence"] == 0.0

    assert response["fire"]["detected"] is False
    assert response["smoke"]["detected"] is False

    assert response["detections"] == []


def test_image_dimensions(
    tcp_server,
    image_bytes,
):
    request = build_request(image_bytes)

    with connect_client(tcp_server) as client:
        client.sendall(
            encode_request(request)
        )

        response = receive_response(client)

    assert response["ok"] is True

    assert response["image"] == {
        "width": 100,
        "height": 100,
        "channels": 3,
    }


def test_keep_alive(
    tcp_server,
    image_bytes,
):
    with connect_client(tcp_server) as client:

        for index in range(3):

            request = build_request(
                image_bytes,
                keep_alive=index < 2,
            )

            client.sendall(
                encode_request(request)
            )

            response = receive_response(client)

            assert response["ok"] is True
            assert response["uid"] == request["uid"]

        assert client.recv(1) == b""


def test_fragmented_request(
    tcp_server,
    image_bytes,
):
    request = build_request(image_bytes)

    frame = encode_request(request)

    with connect_client(tcp_server) as client:

        for index in range(0, len(frame), 128):
            client.sendall(
                frame[index:index + 128]
            )

        response = receive_response(client)

    assert response["ok"] is True
    assert response["uid"] == request["uid"]


def test_response_metadata(
    tcp_server,
    image_bytes,
):
    request = build_request(image_bytes)

    request["camera_index"] = 3
    request["lane_index"] = 2
    request["fname"] = "camera_3.jpg"

    with connect_client(tcp_server) as client:
        client.sendall(
            encode_request(request)
        )

        response = receive_response(client)

    assert response["ok"] is True

    assert response["camera_index"] == 3
    assert response["lane_index"] == 2
    assert response["fname"] == "camera_3.jpg"
    assert response["time"] == request["time"]

    assert response["processing_time_ms"] >= 0