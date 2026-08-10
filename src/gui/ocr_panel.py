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
            conf_str = f" · {result.average_confidence * 100:.1f}% confidence" if result.average_confidence > 0 else ""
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
            # Check if text is valid JSON or try to structure it
            try:
                # If already valid JSON
                json.loads(content)
            except json.JSONDecodeError:
                # If not valid JSON, wrap internal result if available
                if self._current_result:
                    struct_data = {
                        "text": self._current_result.text,
                        "confidence": self._current_result.average_confidence,
                        "language": self._current_result.language,
                        "blocks": [
                            {
                                "text": b.text,
                                "confidence": b.confidence,
                                "bbox": b.bbox,
                            }
                            for b in self._current_result.blocks
                        ],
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
