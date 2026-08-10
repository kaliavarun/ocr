"""
PaddleOCR backend implementation (PP-OCRv4 / PP-OCRv5 CPU).

Wraps the PaddleOCR library behind the OCRBackend abstraction.
Lazy-initializes the engine on first OCR request and reuses it across
multiple images. Re-initializes only when the language changes.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from src.ocr.base import OCRBackend
from src.ocr.result import OCRResult, TextBlock
from src.utils.paths import configure_paddle_cache

# Redirect PaddleOCR model cache to the project directory *before* paddle
# is imported — PaddleX reads PADDLE_PDX_CACHE_HOME at import time.
configure_paddle_cache()

log = logging.getLogger(__name__)

# Pre-import paddle/paddleocr on the main thread to ensure C-extension
# symbols (such as paddle.tensor) are loaded before any QThread starts.
try:
    import paddle  # noqa: F401
    from paddleocr import PaddleOCR
    _PADDLE_AVAILABLE = True
except Exception:
    _PADDLE_AVAILABLE = False
    PaddleOCR = None

# ── Language registry ────────────────────────────────────────────
# Maps PaddleOCR lang codes → human-readable names.
PADDLE_LANGUAGES: dict[str, str] = {
    # Primary languages
    "en": "English",
    "fr": "French",
    "nl": "Dutch",
    # Major languages
    "ch": "Chinese (Simplified + English)",
    "chinese_cht": "Chinese (Traditional)",
    "japan": "Japanese",
    "korean": "Korean",
    "german": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    # Latin-script languages
    "af": "Afrikaans",
    "az": "Azerbaijani",
    "bs": "Bosnian",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "et": "Estonian",
    "fi": "Finnish",
    "ga": "Irish",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "is": "Icelandic",
    "jv": "Javanese",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mi": "Maori",
    "ms": "Malay",
    "mt": "Maltese",
    "no": "Norwegian",
    "oc": "Occitan",
    "pl": "Polish",
    "ro": "Romanian",
    "rs_latin": "Serbian (Latin)",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sq": "Albanian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    # Additional scripts
    "ta": "Tamil",
    "te": "Telugu",
    "ka": "Kannada",
    "mr": "Marathi",
    "ne": "Nepali",
    "fa": "Persian",
    "uk": "Ukrainian",
    "bg": "Bulgarian",
    "be": "Belarusian",
    "th": "Thai",
    "ug": "Uyghur",
    "ur": "Urdu",
    "mn": "Mongolian",
    "la": "Latin",
}


class PaddleOCRBackend(OCRBackend):
    """OCR backend powered by PaddleOCR (CPU mode)."""

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._language: str | None = None

    # ── OCRBackend interface ─────────────────────────────────────

    def initialize(self, language: str = "en") -> None:
        if self._engine is not None and self._language == language:
            log.debug("PaddleOCR already initialised for '%s'", language)
            return

        log.info("Initialising PaddleOCR (lang=%s, CPU mode)", language)
        self.shutdown()

        if not _PADDLE_AVAILABLE or PaddleOCR is None:
            raise RuntimeError(
                "PaddleOCR is not installed. "
                "Install it with: pip install paddleocr"
            )

        # PaddleOCR 3.7+ / 3.0 initialization attempt
        init_kwargs_options = [
            {"lang": language, "ocr_version": "PP-OCRv4"},
            {"lang": language},
        ]

        last_exc: Exception | None = None
        for kwargs in init_kwargs_options:
            log.debug("Trying PaddleOCR with kwargs: %s", kwargs)
            try:
                log.info("Initialising PaddleOCR engine with %s", kwargs)
                self._engine = PaddleOCR(**kwargs)
                self._language = language
                log.info("PaddleOCR engine ready (lang=%s)", language)
                return
            except Exception as exc:
                last_exc = exc
                log.debug("PaddleOCR init attempt failed with %s: %s", kwargs, exc)

        self._engine = None
        self._language = None
        raise RuntimeError(f"Failed to initialise PaddleOCR: {last_exc}")

    def recognize(self, image: np.ndarray) -> OCRResult:
        if self._engine is None:
            raise RuntimeError("PaddleOCR backend is not initialised. "
                               "Call initialize() first.")

        log.debug("Running OCR inference on image shape %s", getattr(image, "shape", "?"))
        t0 = time.perf_counter()
        try:
            try:
                raw = self._engine.ocr(image)
            except TypeError:
                log.debug("Falling back to ocr(image, cls=True)")
                raw = self._engine.ocr(image, cls=True)
        except Exception as exc:
            log.error("PaddleOCR inference failed: %s", exc)
            raise RuntimeError(f"PaddleOCR inference failed: {exc}") from exc
        elapsed = time.perf_counter() - t0

        blocks = _parse_paddle_result(raw)
        result = OCRResult.from_blocks(
            blocks,
            language=self._language or "",
            processing_time=elapsed,
        )

        log.info(
            "OCR complete: %d blocks, %.1f%% avg confidence, %.2fs",
            len(result.blocks),
            result.average_confidence * 100,
            result.processing_time,
        )
        return result

    def supported_languages(self) -> dict[str, str]:
        return dict(PADDLE_LANGUAGES)

    def is_initialized(self) -> bool:
        return self._engine is not None

    def current_language(self) -> str | None:
        return self._language

    def shutdown(self) -> None:
        if self._engine is not None:
            log.info("Shutting down PaddleOCR backend")
            self._engine = None
            self._language = None


# ── Result parsing ───────────────────────────────────────────────

def _parse_paddle_result(raw: list | None) -> list[TextBlock]:
    """Convert PaddleOCR's native result structure into `TextBlock` list.

    Handles both:
    1. PaddleOCR 3.7+ dict results: `[{'rec_texts': [...], 'rec_scores': [...], 'rec_polys': [...]}]`
    2. Legacy list results: `[[[bbox], ("text", confidence)], ...]`
    """
    blocks: list[TextBlock] = []

    if not raw:
        return blocks

    for page in raw:
        if not page:
            continue

        # PaddleOCR 3.7+ dict result structure
        if isinstance(page, dict):
            rec_texts = page.get("rec_texts", [])
            rec_scores = page.get("rec_scores", [])
            rec_polys = page.get("rec_polys")
            if rec_polys is None:
                rec_polys = page.get("dt_polys", [])

            for idx, text in enumerate(rec_texts):
                text_str = str(text).strip()
                if not text_str:
                    continue

                confidence = float(rec_scores[idx]) if idx < len(rec_scores) else 1.0

                bbox: list[list[float]] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                if idx < len(rec_polys):
                    poly = rec_polys[idx]
                    if hasattr(poly, "tolist"):
                        poly = poly.tolist()
                    if isinstance(poly, (list, tuple)):
                        if len(poly) == 4:
                            bbox = [[float(pt[0]), float(pt[1])] for pt in poly]
                        elif len(poly) == 2:
                            x, y = float(poly[0]), float(poly[1])
                            bbox = [[x, y], [x + 10.0, y], [x + 10.0, y + 10.0], [x, y + 10.0]]

                blocks.append(TextBlock(
                    text=text_str,
                    confidence=confidence,
                    bbox=bbox,
                    block_index=idx,
                ))
            continue

        # Legacy list of lines structure
        if isinstance(page, (list, tuple)):
            for idx, line in enumerate(page):
                try:
                    if not line or not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    bbox_raw = line[0]
                    text = str(line[1][0])
                    confidence = float(line[1][1])
                    bbox = [[float(pt[0]), float(pt[1])] for pt in bbox_raw]

                    blocks.append(TextBlock(
                        text=text,
                        confidence=confidence,
                        bbox=bbox,
                        block_index=idx,
                    ))
                except (IndexError, TypeError, ValueError) as exc:
                    log.warning("Skipping malformed OCR line %d: %s", idx, exc)

    return blocks
