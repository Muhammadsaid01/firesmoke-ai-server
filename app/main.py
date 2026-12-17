import logging

from app.core.config import settings
from app.services.detection_service import DetectionService
from app.server import FireSmokeTCPServer


def configure_logging():

    logging.basicConfig(
        level=getattr(
            logging,
            settings.LOG_LEVEL.upper(),
            logging.INFO
        ),

        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),

        datefmt="%Y-%m-%d %H:%M:%S"
    )


def main():

    configure_logging()

    logger = logging.getLogger("FireSmokeAI")

    logger.info("=" * 60)
    logger.info("FireSmoke AI Detection Server")
    logger.info("Version: %s", settings.APP_VERSION)
    logger.info("Environment: %s", settings.APP_ENV)
    logger.info("=" * 60)

    try:

        detection_service = DetectionService()

        health = detection_service.health()

        logger.info(
            "Model information: %s",
            health["model"]
        )

    except Exception:

        logger.exception(
            "Failed to initialize AI model"
        )

        return 1

    try:

        server = FireSmokeTCPServer(
            host=settings.SERVER_HOST,
            port=settings.SERVER_PORT,
            detection_service=detection_service,
            max_clients=8
        )

    except OSError:

        logger.exception(
            "Failed to start TCP server"
        )

        return 1

    try:

        logger.info(
            "Server listening on %s:%s",
            *server.server_address
        )

        logger.info(
            "Waiting for client connections..."
        )

        server.serve_forever(
            poll_interval=0.2
        )

    except KeyboardInterrupt:

        logger.info(
            "Shutdown requested..."
        )

    finally:

        server.server_close()

        logger.info(
            "Server stopped successfully"
        )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())