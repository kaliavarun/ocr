"""
AI Processing panel widget.

Allows the user to specify custom instructions sent to the configured
OpenAI-compatible API after OCR completes. Supports text-only and
optional vision (image + text) modes.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger(__name__)

EXAMPLE_INSTRUCTIONS = [
    "Format the result as clean Markdown with headings",
    "Extract only invoice number, date, and total amount as JSON",
    "Correct obvious OCR mistakes but preserve original meaning",
    "Translate the result to English",
    "Return as a structured Markdown table",
]


class AIPanel(QWidget):
    """Panel for configuring AI processing requests."""

    # Signals
    process_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(6)

        # Header with AI enable toggle
        header_layout = QHBoxLayout()

        title_label = QLabel("AI Processing")
        title_label.setObjectName("label_section")
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        self.cb_enable_ai = QCheckBox("Enable AI")
        self.cb_enable_ai.setChecked(True)
        self.cb_enable_ai.toggled.connect(self._on_ai_toggled)
        header_layout.addWidget(self.cb_enable_ai)

        layout.addLayout(header_layout)

        # Main AI Container
        self.ai_container = QWidget()
        container_layout = QVBoxLayout(self.ai_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(6)

        # Instruction Text Area
        self.txt_instruction = QPlainTextEdit()
        self.txt_instruction.setPlaceholderText(
            "Tell the AI how you want the OCR result processed...\n"
            "e.g. 'Format as Markdown', 'Extract invoice details as JSON', 'Translate to English'"
        )
        self.txt_instruction.setMaximumHeight(80)
        container_layout.addWidget(self.txt_instruction)

        # Controls row
        ctrl_layout = QHBoxLayout()

        # Vision checkbox
        self.cb_include_image = QCheckBox("Include image (Vision mode)")
        self.cb_include_image.setToolTip(
            "Send the source image along with the OCR text — useful when the "
            "configured model supports image input"
        )
        ctrl_layout.addWidget(self.cb_include_image)

        ctrl_layout.addStretch()

        # Examples dropdown button / menu quick picker
        self.combo_examples = QComboBox()
        self.combo_examples.addItem("Example Prompts...")
        for ex in EXAMPLE_INSTRUCTIONS:
            self.combo_examples.addItem(ex)
        self.combo_examples.currentIndexChanged.connect(self._on_example_selected)
        ctrl_layout.addWidget(self.combo_examples)

        # Process Button
        self.btn_process = QPushButton("Process with AI")
        self.btn_process.setObjectName("btn_process_ai")
        self.btn_process.setToolTip("Send OCR result to the configured AI API")
        self.btn_process.clicked.connect(self.process_requested.emit)
        ctrl_layout.addWidget(self.btn_process)

        container_layout.addLayout(ctrl_layout)
        layout.addWidget(self.ai_container)

    # ── Logic ────────────────────────────────────────────────────

    def instruction(self) -> str:
        return self.txt_instruction.toPlainText().strip()

    def include_image(self) -> bool:
        return self.cb_include_image.isChecked()

    def is_ai_enabled(self) -> bool:
        return self.cb_enable_ai.isChecked()

    def set_ai_enabled(self, enabled: bool) -> None:
        self.cb_enable_ai.setChecked(enabled)

    def _on_ai_toggled(self, checked: bool) -> None:
        self.ai_container.setVisible(checked)

    def _on_example_selected(self, index: int) -> None:
        if index > 0:
            text = self.combo_examples.currentText()
            self.txt_instruction.setPlainText(text)
            self.combo_examples.setCurrentIndex(0)
