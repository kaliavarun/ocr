"""
Background workers for expensive inference operations.

All ML work runs off the GUI thread via QThread subclasses.
Workers communicate results back to the GUI via Qt signals —
never by mutating shared state directly.
"""

from __future__ import annotations

import logging
import traceback

import numpy as np
from PIL import Image as PILImage
from PyQt6.QtCore import QThread, pyqtSignal

from src.llm.openai_backend import OpenAICompatBackend
from src.ocr.base import OCRBackend

log = logging.getLogger(__name__)


# ── OCR Worker ───────────────────────────────────────────────────

class OCRWorker(QThread):
    """Run OCR inference on a background thread.

    Signals:
        started     — emitted when inference begins
        finished    — emitted with the OCRResult on success
        error       — emitted with a user-friendly error message
    """

    started = pyqtSignal()
    finished = pyqtSignal(object)   # OCRResult
    error = pyqtSignal(str)

    def __init__(
        self,
        backend: OCRBackend,
        image: np.ndarray,
        language: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._image = image
        self._language = language

    def run(self) -> None:
        try:
            self.started.emit()

            # Initialise / switch language if needed
            if (not self._backend.is_initialized()
                    or self._backend.current_language() != self._language):
                self._backend.initialize(self._language)

            result = self._backend.recognize(self._image)
            self.finished.emit(result)

        except Exception as exc:
            msg = str(exc)
            log.error("OCR worker error: %s\n%s", msg, traceback.format_exc())
            self.error.emit(msg)


# ── AI (API) Worker ──────────────────────────────────────────────

class AIWorker(QThread):
    """Call the configured OpenAI-compatible API on a background thread.

    The call only runs after local OCR has produced text — the worker
    receives the OCR output as input and never initiates OCR itself.

    Signals:
        started     — emitted when processing begins
        finished    — emitted with the generated text
        error       — emitted with a user-friendly error message
    """

    started = pyqtSignal()
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(
        self,
        backend: OpenAICompatBackend,
        ocr_text: str,
        instruction: str,
        image: PILImage.Image | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._ocr_text = ocr_text
        self._instruction = instruction
        self._image = image

    def run(self) -> None:
        try:
            self.started.emit()

            if self._image is not None:
                result = self._backend.process_with_image(
                    self._image, self._ocr_text, self._instruction
                )
            else:
                result = self._backend.process_text(
                    self._ocr_text, self._instruction
                )

            self.finished.emit(result)

        except Exception as exc:
            msg = str(exc)
            log.error("AI worker error: %s\n%s", msg, traceback.format_exc())
            self.error.emit(msg)