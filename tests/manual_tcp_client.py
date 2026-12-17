import json
import socket
import time

from pathlib import Path
from uuid import uuid4

from app.core.config import settings

from app.protocols.tcp_protocol import TCPProtocol


def main():

    image_path = Path("samples/fire.jpg")

    assert image_path.is_file(), "Sample image not found"

    image_bytes = image_path.read_bytes()

    uid = str(uuid4())

    request = {
        "kind": "fire",
        "uid": uid,
        "camera_index": 0,
        "lane_index": 1,
        "keep_alive": False,
        "fname": image_path.name,
        "time": int(time.time() * 1000),
        "content": list(image_bytes)
    }

    packet = TCPProtocol.encode_response(request)

    protocol = TCPProtocol()

    print("Connecting to server...")

    with socket.create_connection(
        (
            settings.SERVER_HOST,
            settings.SERVER_PORT
        ),
        timeout=settings.SOCKET_TIMEOUT
    ) as client:

        client.settimeout(
            settings.SOCKET_TIMEOUT
        )

        started_at = time.perf_counter()

        client.sendall(packet)

        print("Request sent:", uid)
        print("Waiting for response...")

        while True:

            data = client.recv(65536)

            if not data:

                raise ConnectionError(
                    "Server closed without response"
                )

            messages = protocol.feed(data)

            if messages:

                response = messages[0]

                assert response["uid"] == uid

                print(
                    json.dumps(
                        response,
                        indent=4,
                        ensure_ascii=False
                    )
                )

                elapsed = (
                    time.perf_counter() - started_at
                ) * 1000

                print(
                    f"\nTotal response time: "
                    f"{elapsed:.2f} ms"
                )

                if not response.get("ok"):

                    raise RuntimeError(
                        "Server returned an error"
                    )

                print("TCP integration test passed!")

                return


if __name__ == "__main__":

    main()