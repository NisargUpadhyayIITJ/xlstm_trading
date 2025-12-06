"""
Centralized Loguru configuration helpers.
"""
from pathlib import Path
from typing import Optional
import sys

from loguru import logger

_CONFIGURED = False


def setup_logging(log_file: Optional[str] = None):
    """
    Configure Loguru once and reuse the global logger.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return logger

    logger.remove()
    logger.add(sys.stdout, level="INFO", enqueue=True, backtrace=False, diagnose=False)

    if log_file:
        log_path = Path(log_file)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logger.add(log_path, level="INFO", rotation="10 MB", retention=5, enqueue=True)
        except OSError as exc:
            logger.warning("Unable to create log file {}: {}", log_path, exc)

    _CONFIGURED = True
    return logger


__all__ = ["setup_logging", "logger"]
