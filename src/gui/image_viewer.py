"""
Graphics-view based image viewer.

Requirements satisfied:
  • QGraphicsView / QGraphicsScene / QGraphicsPixmapItem architecture
  • Smooth zoom in, zoom out, 100%, fit-to-window
  • Mouse-wheel zoom & click-and-drag panning
  • High-quality image rendering (SmoothTransformation)
  • Non-destructive image scaling (preserves original QImage/QPixmap)
  • Drag & drop image loading
  • Clean empty-state prompt
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image as PILImage
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from src.gui.styles import COLORS
from src.image.loader import load_from_path, load_from_qimage, pil_to_qimage

log = logging.getLogger(__name__)

ZOOM_FACTOR = 1.25
MIN_ZOOM = 0.05
MAX_ZOOM = 50.0


class ImageViewer(QGraphicsView):
    """High-performance interactive image viewer built on QGraphicsView."""

    # Signals
    image_loaded = pyqtSignal(object)   # PILImage
    image_cleared = pyqtSignal()
    zoom_changed = pyqtSignal(float)    # zoom level (1.0 = 100%)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._pil_image: PILImage.Image | None = None
        self._zoom_level: float = 1.0

        # Panning state
        self._is_panning = False
        self._pan_start = QPointF()

        self._setup_view()

    def _setup_view(self) -> None:
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        # Enable drag & drop
        self.setAcceptDrops(True)

    # ── Image Loading ────────────────────────────────────────────

    def load_file(self, path: str | Path) -> None:
        """Load an image file into the viewer."""
        try:
            pil_img = load_from_path(path)
            self.set_pil_image(pil_img)
        except Exception as exc:
            log.error("Failed to load image file %s: %s", path, exc)
            raise

    def load_qimage(self, qimg: QImage) -> None:
        """Load a QImage into the viewer (e.g. from clipboard)."""
        try:
            pil_img = load_from_qimage(qimg)
            self.set_pil_image(pil_img)
        except Exception as exc:
            log.error("Failed to load QImage: %s", exc)
            raise

    def set_pil_image(self, pil_img: PILImage.Image) -> None:
        """Set the active PIL image and update the display."""
        log.info("Setting image in viewer (%dx%d, mode=%s)",
                 pil_img.width, pil_img.height, pil_img.mode)
        self._pil_image = pil_img.copy()
        qimg = pil_to_qimage(self._pil_image)
        pixmap = QPixmap.fromImage(qimg)

        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        self._scene.setSceneRect(QRectF(pixmap.rect()))

        self.fit_to_window()
        self.image_loaded.emit(self._pil_image)

    def clear(self) -> None:
        """Clear the current image."""
        log.info("Clearing image viewer")
        self._pil_image = None
        self._pixmap_item = None
        self._scene.clear()
        self.resetTransform()
        self._zoom_level = 1.0
        self.viewport().update()
        self.image_cleared.emit()

    def get_pil_image(self) -> PILImage.Image | None:
        return self._pil_image

    def has_image(self) -> bool:
        return self._pil_image is not None

    # ── Zoom Controls ────────────────────────────────────────────

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom_level * ZOOM_FACTOR)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom_level / ZOOM_FACTOR)

    def zoom_100(self) -> None:
        self.resetTransform()
        self._zoom_level = 1.0
        self.zoom_changed.emit(self._zoom_level)

    def fit_to_window(self) -> None:
        if not self._pixmap_item:
            return
        self.resetTransform()
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

        # Calculate current scale factor
        transform = self.transform()
        self._zoom_level = transform.m11()
        self.zoom_changed.emit(self._zoom_level)

    def set_zoom(self, zoom: float) -> None:
        zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))
        if abs(zoom - self._zoom_level) < 1e-4:
            return

        factor = zoom / self._zoom_level
        self.scale(factor, factor)
        self._zoom_level = zoom
        self.zoom_changed.emit(self._zoom_level)

    def current_zoom(self) -> float:
        return self._zoom_level

    # ── Event Handlers ───────────────────────────────────────────

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.has_image():
            return
        angle = event.angleDelta().y()
        if angle > 0:
            self.zoom_in()
        elif angle < 0:
            self.zoom_out()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.has_image():
            self._is_panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                int(self.horizontalScrollBar().value() - delta.x())
            )
            self.verticalScrollBar().setValue(
                int(self.verticalScrollBar().value() - delta.y())
            )
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._is_panning:
            self._is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        file_path = urls[0].toLocalFile()
        if file_path:
            try:
                self.load_file(file_path)
                event.acceptProposedAction()
            except Exception as exc:
                log.warning("Drop rejected: %s", exc)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Draw background and empty state prompt if no image is loaded."""
        painter.fillRect(rect, QColor(COLORS["bg_surface"]))

        if not self.has_image():
            painter.save()
            painter.setPen(QColor(COLORS["text_muted"]))
            font = painter.font()
            font.setPointSize(14)
            font.setBold(True)
            painter.setFont(font)

            text = "Drop an image here\nor click Upload / Paste from clipboard"
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                text,
            )
            painter.restore()
