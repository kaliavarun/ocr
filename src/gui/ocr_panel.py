"""
OCR Output panel containing editable text editor and export actions.

Features:
  • QPlainTextEdit for editable OCR output
  • Export buttons: Copy, Save TXT, Save MD, Save JSON
  • Status label with confidence score display
  • Structured output validation for JSON saving
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ocr.result import OCRResult

log = logging.getLogger(__name__)


def _block_to_dict(b: object) -> dict:
    """Serialise a TextBlock to a plain dict for JSON export."""
    return {
        "text": getattr(b, "text", ""),
        "confidence": getattr(b, "confidence", 0.0),
        "bbox": getattr(b, "bbox", []),
        "block_index": getattr(b, "block_index", 0),
    }


def _merge_word_blocks(blocks: list) -> list:
    """Merge word-level blocks back into line-level blocks.

    Words on the same horizontal line (within the median height threshold)
    are concatenated with spaces, and the bounding box is unioned.
    This provides a compact JSON representation for users who prefer
    line-level over word-level detail.
    """
    if not blocks:
        return blocks

    from src.ocr.result import _sort_reading_order

    sorted_blocks = _sort_reading_order(blocks)
    if not sorted_blocks:
        return blocks

    heights = sorted(b.height for b in sorted_blocks if b.height > 0)
    median_h = heights[len(heights) // 2] if heights else 20.0
    threshold = median_h * 0.5

    lines: list[list] = []
    current: list = [sorted_blocks[0]]

    for blk in sorted_blocks[1:]:
        if abs(blk.center_y - current[0].center_y) <= threshold:
            current.append(blk)
        else:
            lines.append(current)
            current = [blk]
    lines.append(current)

    merged: list = []
    for i, line in enumerate(lines):
        text_parts = [w.text for w in line if w.text]
        merged_text = " ".join(text_parts)
        if not merged_text:
            continue

        all_pts = [pt for w in line for pt in w.bbox]
        avg_conf = sum(w.confidence for w in line) / len(line)

        merged.append(type(line[0])(
            text=merged_text,
            confidence=avg_conf,
            bbox=[
                [min(p[0] for p in all_pts), min(p[1] for p in all_pts)],
                [max(p[0] for p in all_pts), min(p[1] for p in all_pts)],
                [max(p[0] for p in all_pts), max(p[1] for p in all_pts)],
                [min(p[0] for p in all_pts), max(p[1] for p in all_pts)],
            ],
            block_index=i,
        ))

    return merged


class OCRPanel(QWidget):
    """Right pane widget managing OCR text display and export."""

    # Signals
    text_changed = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._current_result: OCRResult | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header bar
        header_layout = QHBoxLayout()

        title_label = QLabel("OCR Result")
        title_label.setObjectName("label_section")
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("label_status")
        header_layout.addWidget(self.status_label)

        layout.addLayout(header_layout)

        # Text Editor
        self.text_edit = QPlainTextEdit()
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text_edit.setPlaceholderText("Extracted text will appear here...")
        self.text_edit.textChanged.connect(self._on_text_changed)
        layout.addWidget(self.text_edit, stretch=1)

        # Export Action Bar
        action_layout = QHBoxLayout()

        self.btn_copy = QPushButton("Copy")
        self.btn_copy.setObjectName("btn_copy")
        self.btn_copy.setToolTip("Copy text to clipboard (Ctrl+C)")
        self.btn_copy.clicked.connect(self.copy_to_clipboard)
        action_layout.addWidget(self.btn_copy)

        self.btn_save_txt = QPushButton("Save TXT")
        self.btn_save_txt.setObjectName("btn_save")
        self.btn_save_txt.clicked.connect(lambda: self.save_file("txt"))
        action_layout.addWidget(self.btn_save_txt)

        self.btn_save_md = QPushButton("Save Markdown")
        self.btn_save_md.setObjectName("btn_save")
        self.btn_save_md.clicked.connect(lambda: self.save_file("md"))
        action_layout.addWidget(self.btn_save_md)

        self.btn_save_json = QPushButton("Save JSON")
        self.btn_save_json.setObjectName("btn_save")
        self.btn_save_json.clicked.connect(lambda: self.save_file("json"))
        action_layout.addWidget(self.btn_save_json)

        self.cb_word_level_json = QCheckBox("Word-level")
        self.cb_word_level_json.setToolTip(
            "In JSON export, store individual word blocks "
            "(preserves layout positioning) instead of merged lines"
        )
        self.cb_word_level_json.setChecked(True)
        action_layout.addWidget(self.cb_word_level_json)

        action_layout.addStretch()

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.clear)
        action_layout.addWidget(self.btn_clear)

        layout.addLayout(action_layout)

    # ── Logic ────────────────────────────────────────────────────

    def set_result(self, result: OCRResult) -> None:
        """Populate text editor from an OCRResult object."""
        self._current_result = result
        self.text_edit.setPlainText(result.text)

        if result.text.strip():
            conf_str = (
                f" · {result.average_confidence * 100:.1f}% confidence"
                if result.average_confidence > 0 else ""
            )
            time_str = f" in {result.processing_time:.2f}s" if result.processing_time > 0 else ""
            self.status_label.setText(f"OCR complete{conf_str}{time_str}")
        else:
            self.status_label.setText("No text detected")

    def set_ai_text(self, text: str) -> None:
        """Update display with AI-processed output."""
        self.text_edit.setPlainText(text)
        self.status_label.setText("AI processing complete")

    def text(self) -> str:
        return self.text_edit.toPlainText()

    def is_layout_preserve(self) -> bool:
        """Placeholder — actual toggle is in MainWindow."""
        return False

    def is_word_level_json(self) -> bool:
        """Return True if JSON export should use individual word blocks."""
        return self.cb_word_level_json.isChecked()

    def clear(self) -> None:
        self.text_edit.clear()
        self._current_result = None
        self.status_label.setText("Ready")

    def _on_text_changed(self) -> None:
        self.text_changed.emit(self.text_edit.toPlainText())

    def copy_to_clipboard(self) -> None:
        """Copy active editor text to system clipboard."""
        from PyQt6.QtWidgets import QApplication

        content = self.text()
        if not content:
            return
        cb = QApplication.clipboard()
        cb.setText(content)
        self.status_label.setText("Copied to clipboard!")

    def save_file(self, fmt: str) -> None:
        """Save text editor contents to file in requested format."""
        content = self.text()
        if not content:
            QMessageBox.information(
                self, "Save Result", "No text to save."
            )
            return

        if fmt == "json":
            try:
                json.loads(content)
            except json.JSONDecodeError:
                if self._current_result:
                    blocks = self._current_result.blocks
                    if not self.cb_word_level_json.isChecked():
                        blocks = _merge_word_blocks(blocks)
                    struct_data = {
                        "text": self._current_result.text,
                        "confidence": self._current_result.average_confidence,
                        "language": self._current_result.language,
                        "image_width": self._current_result.image_width,
                        "image_height": self._current_result.image_height,
                        "layout_mode": self._current_result.layout_mode.value,
                        "blocks": [_block_to_dict(b) for b in blocks],
                    }
                    content = json.dumps(struct_data, indent=2)
                else:
                    QMessageBox.warning(
                        self,
                        "JSON Save",
                        "The editor text is not valid JSON. Formatting as text JSON wrapper.",
                    )
                    content = json.dumps({"text": content}, indent=2)

        filters = {
            "txt": "Text Files (*.txt);;All Files (*)",
            "md": "Markdown Files (*.md);;All Files (*)",
            "json": "JSON Files (*.json);;All Files (*)",
        }
        selected_filter = filters.get(fmt, "All Files (*)")
        ext = f".{fmt}"

        path_str, _ = QFileDialog.getSaveFileName(
            self,
            f"Save OCR Output as {fmt.upper()}",
            f"ocr_result{ext}",
            selected_filter,
        )

        if not path_str:
            log.info("Save cancelled by user")
            return

        path = Path(path_str)
        log.info("Saving OCR output: %s (format=%s)", path.name, fmt)
        try:
            path.write_text(content, encoding="utf-8")
            self.status_label.setText(f"Saved to {path.name}")
        except Exception as exc:
            log.error("Failed to save file %s: %s", path, exc)
            QMessageBox.critical(
                self, "Save Error", f"Could not save file: {exc}"
            )
