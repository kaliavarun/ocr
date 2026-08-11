"""
Abstract base class for OCR backends.

All OCR implementations must conform to this interface so that the GUI
layer never depends on a specific OCR library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.ocr.result import OCRResult


class OCRBackend(ABC):
    """Contract that every OCR engine must satisfy."""

    @abstractmethod
    def initialize(self, language: str = "en") -> None:
        """Prepare the backend for the given language.

        May download models on first call. Implementations should be
        idempotent when called repeatedly with the same language.
        """

    @abstractmethod
    def recognize(self, image: np.ndarray) -> OCRResult:
        """Run OCR on an image (BGR or RGB numpy array).

        Returns a structured ``OCRResult`` with blocks, bounding boxes,
        and confidence scores. Text is rendered in reading-order mode.

        Raises RuntimeError if the backend is not initialized.
        """

    @abstractmethod
    def recognize_layout(self, image: np.ndarray) -> OCRResult:
        """Run OCR with layout-preserving text rendering.

        Works like :meth:`recognize` but preserves the original spatial
        layout (indentation, columns, tables as ASCII grids) by rendering
        text onto a monospace grid derived from bounding-box coordinates.

        Requires word-level bounding boxes (``return_word_box=True``).

        Raises RuntimeError if the backend is not initialized.
        """

    @abstractmethod
    def supported_languages(self) -> dict[str, str]:
        """Return a mapping of language_code → display_name.

        Example: {"en": "English", "fr": "French", "nl": "Dutch"}
        """

    @abstractmethod
    def is_initialized(self) -> bool:
        """Return True if the backend is ready for inference."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources held by the backend."""

    @abstractmethod
    def current_language(self) -> str | None:
        """Return the language code the backend is currently configured for."""
