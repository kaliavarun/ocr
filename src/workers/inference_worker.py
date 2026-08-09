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


# ── LLM Worker ───────────────────────────────────────────────────

class LLMWorker(QThread):
    """Run LLM inference on a background thread.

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
        backend: LLMBackend,  # noqa: F821
        ocr_text: str,
        instruction: str,
        image: PILImage.Image | None = None,
        model_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._ocr_text = ocr_text
        self._instruction = instruction
        self._image = image
        self._model_id = model_id

    def run(self) -> None:
        try:
            self.started.emit()

            # Load model if not already loaded (or if switching)
            if self._model_id and (
                not self._backend.is_loaded()
                or self._backend.current_model_id() != self._model_id
            ):
                self._backend.load_model(self._model_id)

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
            log.error("LLM worker error: %s\n%s", msg, traceback.format_exc())
            self.error.emit(msg)


# ── Model Download Worker ────────────────────────────────────────

class ModelDownloadWorker(QThread):
    """Download a model on a background thread.

    Signals:
        progress    — (model_id, percent)
        finished    — (model_id)
        error       — (model_id, error_message)
    """

    progress = pyqtSignal(str, int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str, str)

    def __init__(self, model_manager: ModelManager,  # noqa: F821
                 model_id: str, parent=None) -> None:
        super().__init__(parent)
        self._manager = model_manager
        self._model_id = model_id

    def run(self) -> None:
        try:
            # Connect downloader signals to our signals
            dl = self._manager.downloader
            dl.progress.connect(self.progress.emit)
            dl.finished.connect(self.finished.emit)
            dl.error.connect(self.error.emit)

            self._manager.download_llm(self._model_id)

        except Exception as exc:
            msg = str(exc)
            log.error("Download worker error: %s\n%s",
                      msg, traceback.format_exc())
            self.error.emit(self._model_id, msg)
