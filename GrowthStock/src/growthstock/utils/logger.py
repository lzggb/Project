"""Unified logging via loguru."""

from __future__ import annotations

import sys

from loguru import logger

from growthstock.config import get_settings


def setup_logger() -> None:
  """Idempotent logger setup."""
  logger.remove()
  level = get_settings().log_level
  logger.add(
    sys.stderr,
    level=level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<7}</level> | "
    "<cyan>{name}:{function}:{line}</cyan> | {message}",
    enqueue=True,
    backtrace=True,
    diagnose=False,
  )


# auto setup on import
setup_logger()

__all__ = ["logger"]
