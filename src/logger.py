"""Loguru-based logging setup. Imported by every module as `from src.logger import logger`."""

import sys

from loguru import logger

from src.config import settings


def setup_logging() -> None:
    """Configure loguru based on settings. Idempotent — safe to call from tests."""
    logger.remove()  # remove the default stderr handler

    if settings.log.JSON_LOGS:
        logger.add(sys.stdout, level=settings.log.LEVEL, serialize=True)
    else:
        logger.add(
            sys.stdout,
            level=settings.log.LEVEL,
            format=(
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                "<level>{message}</level>"
            ),
            colorize=True,
        )


setup_logging()
