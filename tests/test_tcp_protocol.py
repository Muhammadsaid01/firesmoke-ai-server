import json

import pytest

from app.protocols.tcp_protocol import (
    TCPProtocol,
    ProtocolError,
    START_DELIMITER,
    END_DELIMITER
)

from app.core.config import settings


@pytest.fixture
def message():

    return {
        "kind": "fire",
        "uid": "test-001",
        "camera_index": 0,
        "lane_index": 1,
        "keep_alive": True,
        "fname": "fire.jpg",
        "time": "2026-12-17T21:00:00",
        "content": [255, 216, 255, 217]
    }


def test_complete_packet(message):

    protocol = TCPProtocol()

    packet = protocol.encode_response(message)

    results = protocol.feed(packet)

    assert len(results) == 1
    assert results[0] == message


def test_fragmented_packet(message):

    protocol = TCPProtocol()

    packet = protocol.encode_response(message)

    assert protocol.feed(packet[:3]) == []
    assert protocol.feed(packet[3:20]) == []

    results = protocol.feed(packet[20:])

    assert len(results) == 1
    assert results[0] == message


def test_multiple_packets(message):

    protocol = TCPProtocol()

    packet = protocol.encode_response(message)

    results = protocol.feed(packet + packet)

    assert len(results) == 2


def test_invalid_start_delimiter():

    protocol = TCPProtocol()

    with pytest.raises(ProtocolError):
        protocol.feed(b"invalid packet")


def test_invalid_json():

    protocol = TCPProtocol()

    packet = (
        START_DELIMITER
        + b"invalid-json"
        + END_DELIMITER
    )

    with pytest.raises(ProtocolError):
        protocol.feed(packet)


def test_parse_request(message):

    request = TCPProtocol.parse_request(message)

    assert request.uid == "test-001"
    assert request.kind == "fire"
    assert request.keep_alive is True

    assert request.content == bytes(
        [255, 216, 255, 217]
    )


def test_invalid_uid(message):

    message["uid"] = ""

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_invalid_kind(message):

    message["kind"] = "unknown"

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_empty_content(message):

    message["content"] = []

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_invalid_byte_values(message):

    message["content"] = [256, -1]

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_oversized_image(message):

    message["content"] = [0] * (
        settings.MAX_IMAGE_BYTES + 1
    )

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_oversized_packet():

    protocol = TCPProtocol()

    protocol.max_request_bytes = 10

    with pytest.raises(ProtocolError):

        protocol.feed(
            START_DELIMITER
            + b"x" * 20
        )


def test_response_encoding():

    response = {
        "ok": True,
        "uid": "test-001"
    }

    packet = TCPProtocol.encode_response(response)

    assert packet.startswith(START_DELIMITER)
    assert packet.endswith(END_DELIMITER)

    payload = packet[
        len(START_DELIMITER):-len(END_DELIMITER)
    ]

    assert json.loads(payload) == response


def test_delimiter_inside_json(message):

    protocol = TCPProtocol()

    message["fname"] = "test$$$$$.jpg"

    packet = protocol.encode_response(message)

    results = protocol.feed(packet)

    assert results[0]["fname"] == "test$$$$$.jpg"


def test_invalid_keep_alive(message):

    message["keep_alive"] = "invalid"

    with pytest.raises(ProtocolError):
        TCPProtocol.parse_request(message)


def test_reset(message):

    protocol = TCPProtocol()

    packet = protocol.encode_response(message)

    protocol.feed(packet[:10])

    protocol.reset()

    assert protocol.buffer == bytearray()

    assert protocol.feed(packet) == [message]