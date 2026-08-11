"""
PaddleOCR backend implementation (PP-OCRv4 / PP-OCRv5 CPU).

Wraps the PaddleOCR library behind the OCRBackend abstraction.
Lazy-initializes the engine on first OCR request and reuses it across
multiple images. Re-initializes only when the language changes.

Supports two recognition modes:
  - ``recognize()``           — reading-order text (line-level blocks, legacy)
  - ``recognize_layout()``    — layout-preserving text (word-level blocks +
                                optional table structure recognition, rendered
                                on a monospace grid)
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from src.ocr.base import OCRBackend
from src.ocr.result import OCRResult, TextBlock
from src.utils.paths import configure_paddle_cache

configure_paddle_cache()

log = logging.getLogger(__name__)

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
        self._table_backend: Any | None = None
        self._table_backend_loaded = False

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

        init_kwargs_options = [
            {
                "lang": language,
                "ocr_version": "PP-OCRv4",
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
            },
            {
                "lang": language,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
            },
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
        """Run OCR in reading-order mode (line-level blocks).

        Returns a structured ``OCRResult`` with text sorted into natural
        reading order. Image dimensions are stored for downstream layout use.
        """
        if self._engine is None:
            raise RuntimeError(
                "PaddleOCR backend is not initialised. Call initialize() first."
            )

        img_h, img_w = self._image_dimensions(image)

        log.debug(
            "Running OCR inference on image shape %s",
            getattr(image, "shape", "?"),
        )
        t0 = time.perf_counter()
        raw = self._safe_predict(image)
        elapsed = time.perf_counter() - t0

        blocks = _parse_paddle_result(raw)
        result = OCRResult.from_blocks(
            blocks,
            language=self._language or "",
            processing_time=elapsed,
            image_width=img_w,
            image_height=img_h,
        )

        log.info(
            "OCR complete: %d blocks, %.1f%% avg confidence, %.2fs",
            len(result.blocks),
            result.average_confidence * 100,
            result.processing_time,
        )
        return result

    def recognize_layout(self, image: np.ndarray) -> OCRResult:
        """Run OCR in layout-preserving mode (word-level blocks + tables).

        Uses ``return_word_box=True`` to obtain word-level bounding boxes,
        and optionally runs :class:`~src.ocr.table_backend.TableStructureBackend`
        for table cell detection. The final text is rendered on a monospace
        grid that preserves indentation, columns, and table structure.
        """
        if self._engine is None:
            raise RuntimeError(
                "PaddleOCR backend is not initialised. Call initialize() first."
            )

        img_h, img_w = self._image_dimensions(image)

        log.debug(
            "Running layout OCR with return_word_box=True on shape %s",
            getattr(image, "shape", "?"),
        )
        t0 = time.perf_counter()

        raw = self._safe_predict(image, return_word_box=True)

        t0_parse = time.perf_counter()
        blocks = _parse_paddle_result_words(raw)
        if not blocks:
            log.debug("Word-level parse yielded no blocks; falling back to line-level")
            blocks = _parse_paddle_result(raw)
        log.debug("Parsing took %.2fs (%d blocks)", time.perf_counter() - t0_parse, len(blocks))

        tables: list[Any] = []
        table_backend = self._get_table_backend()
        if table_backend is not None and table_backend.is_available():
            try:
                tables = table_backend.recognize(image)
                log.info("Table recognition found %d table(s)", len(tables))
            except Exception as exc:
                log.warning("Table recognition failed: %s", exc)

        elapsed = time.perf_counter() - t0

        result = OCRResult.from_blocks_preserve_layout(
            blocks,
            image_width=img_w,
            image_height=img_h,
            language=self._language or "",
            processing_time=elapsed,
            tables=tables if tables else None,
        )

        log.info(
            "Layout OCR complete: %d blocks, %.1f%% avg confidence, "
            "%d table(s), %.2fs",
            len(result.blocks),
            result.average_confidence * 100,
            len(tables),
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
        self._shutdown_table_backend()

    # ── Internal helpers ───────────────────────────────────────────

    def _image_dimensions(self, image: np.ndarray) -> tuple[int, int]:
        """Return (height, width) from a numpy image array."""
        shape = getattr(image, "shape", None)
        if shape is not None and len(shape) >= 2:
            return shape[0], shape[1]
        return 0, 0

    def _safe_predict(
        self, image: np.ndarray, **predict_kwargs: Any
    ) -> list:
        """Call PaddleOCR's predict/ocr with graceful fallbacks.

        Tries ``predict`` first (PaddleOCR 3.x), then ``ocr``
        (PaddleOCR 2.x compatibility). If the first attempt with
        ``return_word_box=True`` fails with a C++ exception, retries
        without it as a last resort.
        """
        kwargs = dict(predict_kwargs)
        # Try primary call
        try:
            return self._engine.predict(image, **kwargs)
        except TypeError:
            pass  # Engine might be PaddleOCR 2.x without predict()
        except Exception as exc:
            if kwargs.get("return_word_box"):
                log.warning(
                    "predict(return_word_box=True) failed (%s); "
                    "retrying without word boxes", exc
                )
                kwargs.pop("return_word_box")
                try:
                    return self._engine.predict(image, **kwargs)
                except TypeError:
                    pass
                except Exception as exc2:
                    return self._fallback_ocr(image, exc2)
            else:
                return self._fallback_ocr(image, exc)

        return self._fallback_ocr(image, None)

    def _fallback_ocr(self, image: np.ndarray, exc: Exception | None) -> list:
        """Fallback to PaddleOCR 2.x-style ocr() call."""
        try:
            return self._engine.ocr(image)
        except Exception as exc2:
            log.error("PaddleOCR inference failed: %s", exc2)
            self._engine = None
            self._language = None
            raise RuntimeError(f"PaddleOCR inference failed: {exc2}") from exc2

    def _get_table_backend(self) -> Any:
        """Lazily initialise and return the TableStructureBackend."""
        if self._table_backend_loaded:
            return self._table_backend

        self._table_backend_loaded = True

        try:
            from src.ocr.table_backend import TableStructureBackend

            if self._table_backend is None:
                self._table_backend = TableStructureBackend()
            if not self._table_backend.is_available():
                self._table_backend.initialize()
            log.info("TableStructureBackend ready")
        except Exception as exc:
            log.warning("TableStructureBackend not available: %s", exc)
            self._table_backend = None

        return self._table_backend

    def _shutdown_table_backend(self) -> None:
        if self._table_backend is not None:
            try:
                self._table_backend.shutdown()
            except Exception as exc:
                log.warning("Error shutting down table backend: %s", exc)
        self._table_backend = None
        self._table_backend_loaded = False


# ── Result parsing ───────────────────────────────────────────────

def _to_list(arr: Any) -> list:
    """Convert numpy arrays or other array-likes to a plain list."""
    if hasattr(arr, "tolist"):
        return arr.tolist()
    if isinstance(arr, (list, tuple)):
        return list(arr)
    return []


def _poly_to_bbox(poly: Any) -> list[list[float]]:
    """Convert a polygon (list of points or numpy array) to a 4-corner bbox.

    Handles shapes ``(4, 2)`` and ``(4, 1, 2)`` (OpenCV contour format).
    """
    if isinstance(poly, np.ndarray):
        poly = poly.squeeze().tolist()
    if isinstance(poly, (list, tuple)):
        if len(poly) == 4:
            return [[float(pt[0]), float(pt[1])] for pt in poly]
        elif len(poly) == 2:
            x, y = float(poly[0]), float(poly[1])
            return [[x, y], [x + 10.0, y], [x + 10.0, y + 10.0], [x, y + 10.0]]
    return [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def _parse_paddle_result(raw: list | None) -> list[TextBlock]:
    """Convert PaddleOCR's native result structure into ``TextBlock`` list.

    Handles both:
    1. PaddleOCR 3.7+ dict results: ``[{'rec_texts': [...], ...}]``
    2. Legacy list results: ``[[[bbox], ("text", confidence)], ...]``
    """
    blocks: list[TextBlock] = []

    if not raw:
        return blocks

    for page in raw:
        if not page:
            continue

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

                confidence = (
                    float(rec_scores[idx]) if idx < len(rec_scores) else 1.0
                )

                bbox = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                if idx < len(rec_polys):
                    bbox = _poly_to_bbox(rec_polys[idx])

                blocks.append(TextBlock(
                    text=text_str,
                    confidence=confidence,
                    bbox=bbox,
                    block_index=idx,
                ))
            continue

        if isinstance(page, (list, tuple)):
            for idx, line in enumerate(page):
                try:
                    if not line or not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    bbox_raw = line[0]
                    text = str(line[1][0])
                    confidence = float(line[1][1])
                    bbox = _poly_to_bbox(bbox_raw)

                    blocks.append(TextBlock(
                        text=text,
                        confidence=confidence,
                        bbox=bbox,
                        block_index=idx,
                    ))
                except (IndexError, TypeError, ValueError) as exc:
                    log.warning("Skipping malformed OCR line %d: %s", idx, exc)

    return blocks


def _parse_paddle_result_words(raw: list | None) -> list[TextBlock]:
    """Parse PaddleOCR results with ``return_word_box=True`` into per-word blocks.

    With word-level output, each text line is split into individual words,
    each with its own bounding box. These word-level blocks enable the
    layout renderer to place text precisely on the character grid.

    Expected in the result dict:
      - ``rec_texts``     — list of line-level text strings
      - ``rec_scores``    — list of line-level confidence scores
      - ``text_word``     — list of lists: words per line
      - ``text_word_region`` — list of lists: polygon bboxes per word
      - ``text_word_boxes``  — list of lists: axis-aligned bboxes per word
        (computed from ``text_word_region`` via ``convert_points_to_boxes``)
    """
    blocks: list[TextBlock] = []

    if not raw:
        return blocks

    for page in raw:
        if not page:
            continue

        if isinstance(page, dict):
            rec_texts = page.get("rec_texts", [])
            rec_scores = page.get("rec_scores", [])
            text_word = page.get("text_word", [])
            text_word_boxes = page.get("text_word_boxes", [])

            if not text_word and rec_texts:
                rec_polys = page.get("rec_polys", [])
                if not rec_polys:
                    rec_polys = page.get("dt_polys", [])
                for idx, text in enumerate(rec_texts):
                    text_str = str(text).strip()
                    if not text_str:
                        continue
                    confidence = (
                        float(rec_scores[idx])
                        if idx < len(rec_scores)
                        else 1.0
                    )
                    bbox = (
                        _poly_to_bbox(rec_polys[idx])
                        if idx < len(rec_polys)
                        else [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                    )
                    for word in text_str.split():
                        blocks.append(TextBlock(
                            text=word,
                            confidence=confidence,
                            bbox=bbox,
                            block_index=len(blocks),
                        ))
                continue

            for line_idx, words_in_line in enumerate(text_word):
                confidence = (
                    float(rec_scores[line_idx])
                    if line_idx < len(rec_scores)
                    else 1.0
                )

                word_boxes = (
                    text_word_boxes[line_idx]
                    if line_idx < len(text_word_boxes)
                    else []
                )

                if len(word_boxes) == 0:
                    # Fallback: use the line-level text as a single block
                    if line_idx < len(rec_texts):
                        text_str = str(rec_texts[line_idx]).strip()
                        if text_str:
                            rec_polys = page.get("rec_polys", [])
                            rec_poly = (
                                rec_polys[line_idx]
                                if line_idx < len(rec_polys)
                                else None
                            )
                            bbox = (
                                _poly_to_bbox(rec_poly)
                                if rec_poly is not None
                                else [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                            )
                            blocks.append(TextBlock(
                                text=text_str,
                                confidence=confidence,
                                bbox=bbox,
                                block_index=len(blocks),
                            ))
                    continue

                for word_idx, word in enumerate(words_in_line):
                    word_str = str(word).strip()
                    if not word_str:
                        continue

                    if word_idx < len(word_boxes):
                        box = word_boxes[word_idx]
                        box_list = _to_list(box)

                        if len(box_list) == 4:
                            left, top, right, bottom = (
                                float(box_list[0]),
                                float(box_list[1]),
                                float(box_list[2]),
                                float(box_list[3]),
                            )
                            bbox = [
                                [left, top],
                                [right, top],
                                [right, bottom],
                                [left, bottom],
                            ]
                        else:
                            bbox = _poly_to_bbox(box_list)
                    else:
                        bbox = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

                    blocks.append(TextBlock(
                        text=word_str,
                        confidence=confidence,
                        bbox=bbox,
                        block_index=len(blocks),
                    ))
            continue

        if isinstance(page, (list, tuple)):
            for idx, line in enumerate(page):
                try:
                    if not line or not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    bbox_raw = line[0]
                    text = str(line[1][0])
                    confidence = float(line[1][1])
                    bbox = _poly_to_bbox(bbox_raw)

                    for word in text.split():
                        blocks.append(TextBlock(
                            text=word,
                            confidence=confidence,
                            bbox=bbox,
                            block_index=len(blocks),
                        ))
                except (IndexError, TypeError, ValueError) as exc:
                    log.warning("Skipping malformed OCR line %d: %s", idx, exc)

    return blocks
