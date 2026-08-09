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
    def models_dir(cls) -> Path:
        p = cls.root() / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def paddleocr_models_dir(cls) -> Path:
        p = cls.models_dir() / "paddleocr"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def llm_models_dir(cls) -> Path:
        p = cls.models_dir() / "llm"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def cache_dir(cls) -> Path:
        p = cls.root() / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def logs_dir(cls) -> Path:
        p = cls.root() / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def settings_dir(cls) -> Path:
        p = cls.root() / "settings"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def log_file(cls) -> Path:
        return cls.logs_dir() / "app.log"
