import logging
import socket
import socketserver

from threading import BoundedSemaphore, Event

from app.core.config import settings

from app.protocols.tcp_protocol import (
    TCPProtocol,
    ProtocolError,
)

from app.protocols.response_adapter import ResponseAdapter
from app.services.detection_service import DetectionService


logger = logging.getLogger(__name__)


class FireSmokeRequestHandler(
    socketserver.BaseRequestHandler
):

    BUFFER_SIZE = 65536

    def setup(self):

        self.protocol = TCPProtocol()

        self.request.settimeout(
            settings.SOCKET_TIMEOUT
        )

        logger.info(
            "Client connected: %s:%s",
            *self.client_address
        )

    def send_response(self, response: dict):

        packet = TCPProtocol.encode_response(
            response
        )

        self.request.sendall(packet)

    def send_error(
        self,
        uid,
        code: str,
        message: str
    ):

        response = ResponseAdapter.error(
            uid=uid,
            code=code,
            message=message
        )

        self.send_response(response)

    def handle(self):

        try:

            while not self.server.stop_event.is_set():

                data = self.request.recv(
                    self.BUFFER_SIZE
                )

                if not data:

                    logger.info(
                        "Client closed connection: %s",
                        self.client_address
                    )

                    break

                try:

                    messages = self.protocol.feed(data)

                except ProtocolError as exc:

                    self.send_error(
                        uid=None,
                        code="PROTOCOL_ERROR",
                        message=str(exc)
                    )

                    break

                for message in messages:

                    if self.server.stop_event.is_set():
                        return

                    should_continue = (
                        self.process_message(message)
                    )

                    if not should_continue:
                        return

        except socket.timeout:

            logger.warning(
                "Client timeout: %s",
                self.client_address
            )

        except (
            ConnectionResetError,
            BrokenPipeError
        ):

            logger.warning(
                "Connection lost: %s",
                self.client_address
            )

        except OSError:

            logger.exception(
                "Socket error: %s",
                self.client_address
            )

        except Exception:

            logger.exception(
                "Unexpected server error"
            )

            try:

                self.send_error(
                    uid=None,
                    code="INTERNAL_ERROR",
                    message="Internal server error"
                )

            except OSError:
                pass

    def process_message(self, message: dict) -> bool:

        uid = message.get("uid")

        try:

            detection_request = (
                TCPProtocol.parse_request(message)
            )

        except ProtocolError as exc:

            self.send_error(
                uid=uid if isinstance(uid, str) else None,
                code="INVALID_REQUEST",
                message=str(exc)
            )

            return False

        logger.info(
            "Processing UID=%s | Camera=%s | Lane=%s",
            detection_request.uid,
            detection_request.camera_index,
            detection_request.lane_index
        )

        result = self.server.detection_service.process(
            image_bytes=detection_request.content,
            uid=detection_request.uid
        )

        response = ResponseAdapter.build(
            request=detection_request,
            result=result
        )

        self.send_response(response)

        logger.info(
            "Response sent: UID=%s | OK=%s",
            detection_request.uid,
            response["ok"]
        )

        return detection_request.keep_alive

    def finish(self):

        self.protocol.reset()

        logger.info(
            "Client disconnected: %s",
            self.client_address
        )


class FireSmokeTCPServer(
    socketserver.ThreadingTCPServer
):

    allow_reuse_address = True

    daemon_threads = False
    block_on_close = True

    request_queue_size = 16

    def __init__(
        self,
        host: str,
        port: int,
        detection_service=None,
        max_clients: int = 8
    ):

        self.detection_service = (
            detection_service
            if detection_service is not None
            else DetectionService()
        )

        self.stop_event = Event()

        self.client_slots = BoundedSemaphore(
            max_clients
        )

        super().__init__(
            (host, port),
            FireSmokeRequestHandler
        )

    def process_request(
        self,
        request,
        client_address
    ):

        if not self.client_slots.acquire(
            blocking=False
        ):

            logger.warning(
                "Maximum clients reached: %s",
                client_address
            )

            self.shutdown_request(request)

            return

        try:

            super().process_request(
                request,
                client_address
            )

        except BaseException:

            self.client_slots.release()

            raise

    def process_request_thread(
        self,
        request,
        client_address
    ):

        try:

            super().process_request_thread(
                request,
                client_address
            )

        finally:

            self.client_slots.release()

    def server_close(self):

        self.stop_event.set()

        super().server_close()