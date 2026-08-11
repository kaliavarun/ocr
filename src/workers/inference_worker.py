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
from src.ocr.result import LayoutMode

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
        layout_mode: LayoutMode = LayoutMode.READING_ORDER,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._image = image
        self._language = language
        self._layout_mode = layout_mode

    def run(self) -> None:
        try:
            log.info(
                "OCRWorker started — language=%s, layout_mode=%s",
                self._language, self._layout_mode.value,
            )
            self.started.emit()

            if (not self._backend.is_initialized()
                    or self._backend.current_language() != self._language):
                log.info("Initialising OCR backend for language: %s", self._language)
                self._backend.initialize(self._language)

            if self._layout_mode == LayoutMode.LAYOUT_PRESERVE:
                log.debug("Calling backend.recognize_layout()")
                result = self._backend.recognize_layout(self._image)
            else:
                log.debug("Calling backend.recognize()")
                result = self._backend.recognize(self._image)

            log.info("OCRWorker finished — %d blocks detected", len(result.blocks))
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
            log.info("AIWorker started — instruction=%r", self._instruction[:50])
            self.started.emit()

            if self._image is not None:
                log.info("AI processing with vision mode (image included)")
                result = self._backend.process_with_image(
                    self._image, self._ocr_text, self._instruction
                )
            else:
                log.info("AI processing text-only")
                result = self._backend.process_text(
                    self._ocr_text, self._instruction
                )

            log.info("AIWorker finished — %d characters received", len(result))
            self.finished.emit(result)

        except Exception as exc:
            msg = str(exc)
            log.error("AI worker error: %s\n%s", msg, traceback.format_exc())
            self.error.emit(msg)
