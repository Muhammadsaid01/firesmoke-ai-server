import json
from dataclasses import dataclass
from typing import Any

from app.core.config import settings


START_DELIMITER = b"#####"
END_DELIMITER = b"$$$$$"


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class DetectionRequest:

    uid: str
    kind: str
    camera_index: Any
    lane_index: Any
    keep_alive: bool
    fname: Any
    time: Any
    content: bytes


class TCPProtocol:

    def __init__(self):

        self.buffer = bytearray()
        self.max_request_bytes = settings.MAX_REQUEST_BYTES

    def feed(self, data: bytes) -> list[dict]:

        self.buffer.extend(data)

        messages = []

        while self.buffer:

            if len(self.buffer) < len(START_DELIMITER):

                if not START_DELIMITER.startswith(
                    self.buffer
                ):
                    raise ProtocolError(
                        "Invalid start delimiter"
                    )

                break

            if not self.buffer.startswith(
                START_DELIMITER
            ):
                raise ProtocolError(
                    "Invalid start delimiter"
                )

            end_index = self.buffer.find(
                END_DELIMITER,
                len(START_DELIMITER)
            )

            if end_index == -1:

                max_frame_size = (
                    self.max_request_bytes
                    + len(START_DELIMITER)
                    + len(END_DELIMITER) - 1
                )

                if len(self.buffer) > max_frame_size:
                    raise ProtocolError(
                        "Request exceeds maximum size"
                    )

                break

            payload = bytes(
                self.buffer[
                    len(START_DELIMITER):end_index
                ]
            )

            if len(payload) > self.max_request_bytes:
                raise ProtocolError(
                    "Request exceeds maximum size"
                )

            del self.buffer[
                :end_index + len(END_DELIMITER)
            ]

            message = self.decode_json(payload)

            messages.append(message)

        return messages

    @staticmethod
    def decode_json(payload: bytes) -> dict:

        try:

            message = json.loads(
                payload.decode("utf-8")
            )

        except (UnicodeDecodeError, json.JSONDecodeError) as exc:

            raise ProtocolError(
                "Invalid JSON payload"
            ) from exc

        if not isinstance(message, dict):
            raise ProtocolError(
                "Request must be a JSON object"
            )

        return message

    @staticmethod
    def parse_request(
        message: dict
    ) -> DetectionRequest:

        uid = message.get("uid")
        kind = message.get("kind")
        content = message.get("content")
        keep_alive = message.get("keep_alive", False)

        if (
            not isinstance(uid, str)
            or not uid.strip()
            or len(uid) > 128
        ):
            raise ProtocolError("Invalid UID")

        if kind != "fire":
            raise ProtocolError(
                "Unsupported request kind"
            )

        if type(keep_alive) is bool:
            pass

        elif (
            type(keep_alive) is int
            and keep_alive in (0, 1)
        ):
            keep_alive = bool(keep_alive)

        else:
            raise ProtocolError(
                "Invalid keep_alive value"
            )

        if not isinstance(content, list):
            raise ProtocolError(
                "Content must be a byte array"
            )

        if not content:
            raise ProtocolError(
                "Image content is empty"
            )

        if len(content) > settings.MAX_IMAGE_BYTES:
            raise ProtocolError(
                "Image exceeds maximum size"
            )

        if any(
            type(value) is not int
            or not 0 <= value <= 255
            for value in content
        ):
            raise ProtocolError(
                "Invalid image byte values"
            )

        return DetectionRequest(
            uid=uid,
            kind=kind,
            camera_index=message.get("camera_index"),
            lane_index=message.get("lane_index"),
            keep_alive=keep_alive,
            fname=message.get("fname"),
            time=message.get("time"),
            content=bytes(content)
        )

    @staticmethod
    def encode_response(response: dict) -> bytes:

        payload = json.dumps(
            response,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":")
        )

        # Prevent delimiter collisions inside JSON strings
        payload = payload.replace("$", "\\u0024")

        return (
            START_DELIMITER
            + payload.encode("utf-8")
            + END_DELIMITER
        )

    def reset(self) -> None:

        self.buffer.clear()