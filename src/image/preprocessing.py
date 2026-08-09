"""
Optional image preprocessing pipeline.

Provides configurable preprocessing modes that can improve OCR quality on
difficult documents.  All operations use Pillow — no OpenCV dependency.

Modes:
    Original  — no processing (pass-through)
    Auto      — orientation correction + mild sharpen
    Document  — grayscale + contrast + sharpen (optimized for printed text)
    Low-light — brightness/contrast boost + denoise
"""

from __future__ import annotations

import logging
from enum import Enum

from PIL import Image as PILImage
from PIL import ImageEnhance, ImageFilter, ImageOps

log = logging.getLogger(__name__)


class PreprocessMode(Enum):
    ORIGINAL = "Original"
    AUTO = "Auto"
    DOCUMENT = "Document"
    LOW_LIGHT = "Low-light"


def preprocess(img: PILImage.Image,
               mode: PreprocessMode = PreprocessMode.AUTO) -> PILImage.Image:
    """Apply preprocessing according to the selected mode.

    Always returns a new PIL Image (never mutates the original).
    """
    if mode == PreprocessMode.ORIGINAL:
        return img.copy()

    log.info("Preprocessing image (mode=%s)", mode.value)

    if mode == PreprocessMode.AUTO:
        return _auto(img)
    elif mode == PreprocessMode.DOCUMENT:
        return _document(img)
    elif mode == PreprocessMode.LOW_LIGHT:
        return _low_light(img)

    return img.copy()


def _auto(img: PILImage.Image) -> PILImage.Image:
    """Light-touch preprocessing: orientation + mild sharpen."""
    out = _fix_orientation(img)
    out = ImageEnhance.Sharpness(out).enhance(1.3)
    return out


def _document(img: PILImage.Image) -> PILImage.Image:
    """Optimised for printed documents: grayscale, contrast, sharpen."""
    out = _fix_orientation(img)
    out = ImageOps.grayscale(out)
    out = ImageOps.autocontrast(out, cutoff=1)
    out = ImageEnhance.Sharpness(out).enhance(1.5)
    # Convert back to RGB for consistent downstream handling
    out = out.convert("RGB")
    return out


def _low_light(img: PILImage.Image) -> PILImage.Image:
    """Boost brightness/contrast and reduce noise for dark images."""
    out = _fix_orientation(img)
    out = ImageEnhance.Brightness(out).enhance(1.4)
    out = ImageEnhance.Contrast(out).enhance(1.5)
    # Mild Gaussian blur as a simple noise reduction step
    out = out.filter(ImageFilter.GaussianBlur(radius=0.5))
    out = ImageEnhance.Sharpness(out).enhance(1.3)
    return out


def _fix_orientation(img: PILImage.Image) -> PILImage.Image:
    """Apply EXIF orientation tag and return a correctly oriented image."""
    try:
        out = ImageOps.exif_transpose(img)
        return out if out is not None else img.copy()
    except Exception:
        return img.copy()
