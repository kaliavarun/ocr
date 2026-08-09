"""
Static registry of known models.

Provides metadata (name, size, source, license) for every model the
application can use. This is not a dynamic discovery system — it is a
curated list that lets the UI display model information without loading
the models themselves.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelEntry:
    """Metadata for a downloadable / usable model."""

    model_id: str
    display_name: str
    category: str            # "ocr" or "llm"
    size_mb: int             # approximate on-disk size
    source: str              # download origin description
    license: str
    description: str = ""
    supports_vision: bool = False


# ── PaddleOCR models ─────────────────────────────────────────────
# PaddleOCR models are auto-managed by the PaddleOCR library itself.
# We list them here for informational purposes only.

_OCR_MODELS: list[ModelEntry] = [
    ModelEntry(
        model_id="paddleocr-ppv6-unified",
        display_name="PP-OCRv6 Unified (50 languages)",
        category="ocr",
        size_mb=50,
        source="PaddleOCR (auto-download)",
        license="Apache 2.0",
        description="Unified detection + recognition model covering "
                    "Chinese, English, Japanese, and 46 Latin-script "
                    "languages. Downloaded automatically by PaddleOCR.",
    ),
]

# ── LLM models ───────────────────────────────────────────────────

_LLM_MODELS: list[ModelEntry] = [
    ModelEntry(
        model_id="Manojb/Qwen3.5-4B-UD-Q4_K_XL.gguf",
        display_name="Qwen 3.5 4B (GGUF Q4_K_XL — Recommended)",
        category="llm",
        size_mb=2910,
        source="Hugging Face Hub",
        license="Apache 2.0",
        description="Ultra-fast, lightweight 4B GGUF model optimized for CPU. "
                    "Loads in ~2.9GB RAM with high reasoning performance.",
        supports_vision=False,
    ),
    ModelEntry(
        model_id="google/gemma-4-E4B-it",
        display_name="Gemma 4 E4B (Vision / Multimodal)",
        category="llm",
        size_mb=15000,
        source="Hugging Face Hub",
        license="Apache 2.0",
        description="Multimodal vision-language model. Supports image and text input.",
        supports_vision=True,
    ),
]


class ModelRegistry:
    """Look up known model metadata."""

    @staticmethod
    def all_models() -> list[ModelEntry]:
        return _OCR_MODELS + _LLM_MODELS

    @staticmethod
    def ocr_models() -> list[ModelEntry]:
        return list(_OCR_MODELS)

    @staticmethod
    def llm_models() -> list[ModelEntry]:
        return list(_LLM_MODELS)

    @staticmethod
    def get(model_id: str) -> ModelEntry | None:
        for entry in _OCR_MODELS + _LLM_MODELS:
            if entry.model_id == model_id:
                return entry
        return None

    @staticmethod
    def format_size(size_mb: int) -> str:
        """Human-readable size string."""
        if size_mb >= 1024:
            return f"{size_mb / 1024:.1f} GB"
        return f"{size_mb} MB"
