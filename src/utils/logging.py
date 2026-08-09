"""
Application logging configuration.

Log output:
    - Console: INFO level (development convenience)
    - File:    DEBUG level, rotating (5 MB × 3 backups)

Location: <AppPaths.log_file()>  (platform-dependent)

Privacy: OCR text and image content are NOT logged by default because
documents may contain sensitive information.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from src.utils.paths import AppPaths

_CONFIGURED = False

LOG_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)-28s  %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(*, console_level: int = logging.INFO,
                  file_level: int = logging.DEBUG) -> None:
    """Configure the root logger with console and rotating-file handlers.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # ── Console handler ──────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(console_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # ── Rotating file handler ────────────────────────────────────
    try:
        log_path = AppPaths.log_file()
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,   # 5 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("Could not create log file: %s", exc)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (convenience wrapper)."""
    return logging.getLogger(name)
