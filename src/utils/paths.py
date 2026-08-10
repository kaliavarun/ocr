"""
Platform-appropriate application data directories.

Follows OS conventions:
    macOS:   ~/Library/Application Support/OCR Studio/
    Windows: %APPDATA%/OCR Studio/
    Linux:   ~/.local/share/ocr-studio/  (XDG_DATA_HOME)
"""

import os
import sys
from pathlib import Path

_APP_NAME = "OCR Studio"
_APP_NAME_UNIX = "ocr-studio"

# ── PaddleOCR model cache ─────────────────────────────────────────
# Redirect all PaddleOCR / PaddleX model downloads to the project's
# models directory so that models are never read from (or written to)
# the user's home directory (~/.paddlex).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_PADDLE_CACHE_DIR = _PROJECT_ROOT / "models" / "paddleocr"


def configure_paddle_cache() -> Path:
    """Set ``PADDLE_PDX_CACHE_HOME`` so PaddleOCR stores models in the
    project tree instead of the user's home directory.

    Must be called **before** ``paddle`` / ``paddleocr`` are imported for
    the first time (the cache dir is read at import time of
    ``paddlex.utils.cache``).
    """
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(_PADDLE_CACHE_DIR)
    return _PADDLE_CACHE_DIR


def _get_data_root() -> Path:
    """Return the platform-appropriate application data root directory."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / _APP_NAME
    elif sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / _APP_NAME
        return Path.home() / "AppData" / "Roaming" / _APP_NAME
    else:
        # Linux / Unix — respect XDG_DATA_HOME
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg:
            return Path(xdg) / _APP_NAME_UNIX
        return Path.home() / ".local" / "share" / _APP_NAME_UNIX


class AppPaths:
    """Centralised access to all application file-system paths.

    Directories are created lazily on first access.
    """

    _root: Path | None = None

    @classmethod
    def root(cls) -> Path:
        if cls._root is None:
            cls._root = _get_data_root()
        cls._root.mkdir(parents=True, exist_ok=True)
        return cls._root

    @classmethod
    def set_root(cls, path: Path) -> None:
        """Override the root directory (useful for testing)."""
        cls._root = path

    # ── Sub-directories ──────────────────────────────────────────

    @classmethod
    def logs_dir(cls) -> Path:
        p = cls.root() / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def log_file(cls) -> Path:
        return cls.logs_dir() / "app.log"
