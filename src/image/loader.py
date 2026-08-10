"""
Image loading utilities.

Handles loading images from files, QImage objects (clipboard/drag-drop),
and conversion between QImage ↔ PIL Image ↔ numpy array.

Supported formats: PNG, JPEG/JPG, WEBP, TIFF, BMP, GIF (first frame).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from PyQt6.QtGui import QImage

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif",
    ".bmp", ".gif",
}

# Safety limit — images beyond this are warned about but not rejected
MAX_SAFE_DIMENSION = 10_000
MAX_SAFE_PIXELS = 100_000_000  # 100 megapixels


def is_supported_format(path: str | Path) -> bool:
    """Check whether a file path has a supported image extension."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def load_from_path(path: str | Path) -> PILImage.Image:
    """Load an image from a file path.

    GIF images are reduced to the first frame.
    Raises FileNotFoundError or ValueError on problems.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {ext}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    log.info("Loading image: %s", path.name)
    img = PILImage.open(path)

    # GIF — use the first frame
    if hasattr(img, "n_frames") and img.n_frames > 1:
        img.seek(0)
        log.info("GIF with %d frames — using first frame", img.n_frames)

    # Convert palette / LA / other modes to RGB/RGBA
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA" if "A" in (img.mode or "") else "RGB")

    _check_dimensions(img)
    return img


def load_from_qimage(qimage: QImage) -> PILImage.Image:
    """Convert a Qt QImage to a PIL Image without writing to disk."""
    from PyQt6.QtGui import QImage

    log.info("Loading image from QImage (%dx%d)", qimage.width(), qimage.height())

    if qimage.isNull():
        raise ValueError("QImage is null — no image data")

    # Ensure 32-bit ARGB format for straightforward byte access
    qimage = qimage.convertToFormat(QImage.Format.Format_RGBA8888)
    width = qimage.width()
    height = qimage.height()
    bits = qimage.bits()
    if bits is None:
        raise ValueError("Could not access QImage pixel data")

    # sip wraps the pointer; asarray gives us the raw bytes
    raw = bytes(bits.asarray(height * width * 4))
    img = PILImage.frombytes("RGBA", (width, height), raw)
    _check_dimensions(img)
    return img


def pil_to_numpy(img: PILImage.Image) -> np.ndarray:
    """Convert a PIL Image to a numpy array (RGB, uint8).

    PaddleOCR expects RGB numpy arrays.
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img)


def numpy_to_pil(arr: np.ndarray) -> PILImage.Image:
    """Convert a numpy array (RGB, uint8) to a PIL Image."""
    return PILImage.fromarray(arr)


def pil_to_qimage(img: PILImage.Image) -> QImage:
    """Convert a PIL Image to a Qt QImage."""
    from PyQt6.QtGui import QImage

    if img.mode == "RGBA":
        data = img.tobytes("raw", "RGBA")
        fmt = QImage.Format.Format_RGBA8888
    else:
        img = img.convert("RGB")
        data = img.tobytes("raw", "RGB")
        fmt = QImage.Format.Format_RGB888

    qimg = QImage(data, img.width, img.height, fmt)
    # QImage doesn't own the data — we must make a deep copy
    return qimg.copy()


def _check_dimensions(img: PILImage.Image) -> None:
    """Log a warning for very large images."""
    w, h = img.size
    pixels = w * h
    if w > MAX_SAFE_DIMENSION or h > MAX_SAFE_DIMENSION:
        log.warning(
            "Very large image: %dx%d (%d megapixels). "
            "Processing may be slow.",
            w, h, pixels // 1_000_000,
        )
    elif pixels > MAX_SAFE_PIXELS:
        log.warning("Image has %d megapixels — may use significant memory.",
                     pixels // 1_000_000)
