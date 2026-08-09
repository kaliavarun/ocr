"""
Abstract base class for LLM / vision-language model backends.

The GUI programs against this interface so that the underlying model
framework (Transformers, llama.cpp, MLX, etc.) can be swapped without
touching the rest of the application.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image as PILImage


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a selectable LLM."""

    model_id: str         # e.g. "google/gemma-4-E4B-it"
    display_name: str     # e.g. "Gemma 4 E4B"
    size_gb: float        # approximate disk/memory footprint
    supports_vision: bool
    description: str = ""


class LLMBackend(ABC):
    """Contract that every LLM integration must satisfy."""

    @abstractmethod
    def load_model(self, model_id: str) -> None:
        """Load (or switch to) the specified model.

        May download weights on first call.  Must be safe to call from
        a worker thread.
        """

    @abstractmethod
    def process_text(self, ocr_text: str, instruction: str) -> str:
        """Process OCR text according to the user instruction.

        Text-only mode — no image is sent to the model.
        """

    @abstractmethod
    def process_with_image(
        self,
        image: PILImage.Image,
        ocr_text: str,
        instruction: str,
    ) -> str:
        """Process OCR text + original image with the user instruction.

        Vision mode — the model receives both the image and the OCR text
        so it can resolve ambiguities and understand layout.
        """

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if a model is currently loaded and ready."""

    @abstractmethod
    def unload(self) -> None:
        """Release the loaded model and reclaim memory."""

    @abstractmethod
    def available_models(self) -> list[ModelInfo]:
        """Return the list of models this backend can serve."""

    @abstractmethod
    def current_model_id(self) -> str | None:
        """Return the model_id of the currently loaded model, or None."""
