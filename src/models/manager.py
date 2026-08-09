"""
Central model manager.

Co-ordinates model detection, status reporting, and download triggering.
Acts as the single entry-point that the GUI consults for anything
model-related.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.models.downloader import ModelDownloader
from src.models.registry import ModelEntry, ModelRegistry

log = logging.getLogger(__name__)


class ModelStatus(Enum):
    INSTALLED = "Installed"
    NOT_INSTALLED = "Not installed"
    DOWNLOADING = "Downloading"
    ERROR = "Error"


@dataclass
class ModelState:
    """Runtime state of a single model."""
    entry: ModelEntry
    status: ModelStatus
    local_path: Path | None = None
    error_message: str | None = None


class ModelManager:
    """High-level model management facade."""

    def __init__(self) -> None:
        self._downloader = ModelDownloader()
        self._states: dict[str, ModelState] = {}
        self._refresh_states()

    # ── Queries ──────────────────────────────────────────────────

    def all_model_states(self) -> list[ModelState]:
        """Return the current state of every known model."""
        self._refresh_states()
        return list(self._states.values())

    def llm_model_states(self) -> list[ModelState]:
        return [s for s in self.all_model_states()
                if s.entry.category == "llm"]

    def ocr_model_states(self) -> list[ModelState]:
        return [s for s in self.all_model_states()
                if s.entry.category == "ocr"]

    def get_state(self, model_id: str) -> ModelState | None:
        self._refresh_states()
        return self._states.get(model_id)

    def is_installed(self, model_id: str) -> bool:
        state = self.get_state(model_id)
        return state is not None and state.status == ModelStatus.INSTALLED

    # ── Actions ──────────────────────────────────────────────────

    def download_llm(self, model_id: str) -> Path:
        """Download an LLM model.  Blocks until complete."""
        state = self._states.get(model_id)
        if state:
            state.status = ModelStatus.DOWNLOADING
        path = self._downloader.download_llm(model_id)
        self._refresh_states()
        return path

    @property
    def downloader(self) -> ModelDownloader:
        """Expose the downloader for connecting Qt signals."""
        return self._downloader

    # ── Internal ─────────────────────────────────────────────────

    def _refresh_states(self) -> None:
        """Re-scan installed models and update states."""
        for entry in ModelRegistry.all_models():
            if entry.category == "ocr":
                # PaddleOCR models are auto-managed — always "installed"
                self._states[entry.model_id] = ModelState(
                    entry=entry,
                    status=ModelStatus.INSTALLED,
                )
            elif entry.category == "llm":
                local_path = ModelDownloader.get_local_path(entry.model_id)
                cached = local_path is not None
                prev = self._states.get(entry.model_id)
                # Don't overwrite a DOWNLOADING state mid-download
                if prev and prev.status == ModelStatus.DOWNLOADING:
                    continue
                self._states[entry.model_id] = ModelState(
                    entry=entry,
                    status=ModelStatus.INSTALLED if cached
                           else ModelStatus.NOT_INSTALLED,
                    local_path=local_path,
                )
