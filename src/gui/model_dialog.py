"""
Model Manager Dialog.

Displays available local LLM and OCR models, their installation status,
size, and license, with options to trigger background downloads.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.gui.styles import COLORS
from src.models.manager import ModelManager, ModelStatus
from src.models.registry import ModelRegistry
from src.workers.inference_worker import ModelDownloadWorker

log = logging.getLogger(__name__)


class ModelManagerDialog(QDialog):
    """Dialog for inspecting and downloading models."""

    def __init__(self, manager: ModelManager, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model Manager — OCR Studio")
        self.setMinimumSize(640, 480)
        self._manager = manager
        self._download_workers: dict[str, ModelDownloadWorker] = {}
        self._rows: dict[str, _ModelRowWidget] = {}
        self._setup_ui()
        self._refresh()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Scrollable model list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        self.list_layout = QVBoxLayout(scroll_content)
        self.list_layout.setSpacing(10)
        self.list_layout.addStretch()

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        # Bottom buttons
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

    def _refresh(self) -> None:
        # Clear existing rows
        for row in self._rows.values():
            row.setParent(None)
        self._rows.clear()

        # Add LLM models
        lbl_llm_hdr = QLabel("LOCAL VISION-LANGUAGE MODELS (OPTIONAL)")
        lbl_llm_hdr.setObjectName("label_section")
        self.list_layout.insertWidget(self.list_layout.count() - 1, lbl_llm_hdr)

        for state in self._manager.llm_model_states():
            row = _ModelRowWidget(state.entry, state.status, self)
            row.download_requested.connect(self._start_download)
            self._rows[state.entry.model_id] = row
            self.list_layout.insertWidget(self.list_layout.count() - 1, row)

        # Add OCR models
        lbl_ocr_hdr = QLabel("OCR MODELS (AUTO-MANAGED)")
        lbl_ocr_hdr.setObjectName("label_section")
        self.list_layout.insertWidget(self.list_layout.count() - 1, lbl_ocr_hdr)

        for state in self._manager.ocr_model_states():
            row = _ModelRowWidget(state.entry, state.status, self)
            self._rows[state.entry.model_id] = row
            self.list_layout.insertWidget(self.list_layout.count() - 1, row)

    def _start_download(self, model_id: str) -> None:
        if model_id in self._download_workers:
            return

        row = self._rows.get(model_id)
        if row:
            row.set_downloading()

        worker = ModelDownloadWorker(self._manager, model_id, self)
        worker.progress.connect(self._on_download_progress)
        worker.finished.connect(self._on_download_finished)
        worker.error.connect(self._on_download_error)

        self._download_workers[model_id] = worker
        worker.start()

    def _on_download_progress(self, model_id: str, percent: int) -> None:
        row = self._rows.get(model_id)
        if row:
            row.update_progress(percent)

    def _on_download_finished(self, model_id: str) -> None:
        if model_id in self._download_workers:
            del self._download_workers[model_id]
        row = self._rows.get(model_id)
        if row:
            row.set_installed()

    def _on_download_error(self, model_id: str, error_msg: str) -> None:
        if model_id in self._download_workers:
            del self._download_workers[model_id]
        row = self._rows.get(model_id)
        if row:
            row.set_error(error_msg)


class _ModelRowWidget(QWidget):
    """Widget displaying a single model in the Model Manager list."""

    download_requested = pyqtSignal(str)

    def __init__(self, entry, status: ModelStatus, parent=None) -> None:
        super().__init__(parent)
        self.entry = entry
        self._status = status
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        self.setStyleSheet(
            f"background-color: {COLORS['bg_surface']}; "
            f"border: 1px solid {COLORS['border']}; "
            f"border-radius: 6px; padding: 10px;"
        )

        top_layout = QHBoxLayout()

        # Status badge label (pill style)
        self.badge_label = QLabel()
        self.badge_label.setStyleSheet("font-weight: bold; font-size: 11px; padding: 2px 8px; border-radius: 4px;")
        top_layout.addWidget(self.badge_label)

        lbl_name = QLabel(self.entry.display_name)
        lbl_name.setStyleSheet("font-weight: bold; font-size: 14px;")
        top_layout.addWidget(lbl_name)

        top_layout.addStretch()

        size_str = ModelRegistry.format_size(self.entry.size_mb)
        lbl_size = QLabel(f"Size: ~{size_str}")
        lbl_size.setObjectName("label_status")
        top_layout.addWidget(lbl_size)

        lbl_lic = QLabel(f"License: {self.entry.license}")
        lbl_lic.setObjectName("label_status")
        top_layout.addWidget(lbl_lic)

        # Download / Status action button
        self.btn_download = QPushButton("Download")
        self.btn_download.clicked.connect(
            lambda: self.download_requested.emit(self.entry.model_id)
        )
        top_layout.addWidget(self.btn_download)

        layout.addLayout(top_layout)

        # Description
        if self.entry.description:
            lbl_desc = QLabel(self.entry.description)
            lbl_desc.setWordWrap(True)
            lbl_desc.setStyleSheet(f"color: {COLORS['text_secondary']}; margin-top: 4px;")
            layout.addWidget(lbl_desc)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self._update_status_ui()

    def _update_status_ui(self) -> None:
        if self.entry.category == "ocr":
            self.badge_label.setText("AUTO-MANAGED")
            self.badge_label.setStyleSheet(
                f"background-color: {COLORS['bg_elevated']}; color: {COLORS['text_secondary']}; "
                f"padding: 2px 8px; border-radius: 4px; font-weight: bold;"
            )
            self.btn_download.setVisible(False)
        elif self._status == ModelStatus.INSTALLED:
            self.badge_label.setText("✓ INSTALLED")
            self.badge_label.setStyleSheet(
                f"background-color: {COLORS['secondary']}; color: #ffffff; "
                f"padding: 2px 8px; border-radius: 4px; font-weight: bold;"
            )
            self.btn_download.setText("Installed")
            self.btn_download.setEnabled(False)
        elif self._status == ModelStatus.DOWNLOADING:
            self.badge_label.setText("DOWNLOADING...")
            self.badge_label.setStyleSheet(
                f"background-color: {COLORS['accent']}; color: #ffffff; "
                f"padding: 2px 8px; border-radius: 4px; font-weight: bold;"
            )
            self.btn_download.setEnabled(False)
            self.progress_bar.setVisible(True)
        else:
            self.badge_label.setText("NOT INSTALLED")
            self.badge_label.setStyleSheet(
                f"background-color: {COLORS['bg_elevated']}; color: {COLORS['text_muted']}; "
                f"padding: 2px 8px; border-radius: 4px; font-weight: bold;"
            )
            self.btn_download.setText("Download Model")
            self.btn_download.setEnabled(True)

    def set_downloading(self) -> None:
        self._status = ModelStatus.DOWNLOADING
        self._update_status_ui()

    def update_progress(self, percent: int) -> None:
        self.progress_bar.setValue(percent)

    def set_installed(self) -> None:
        self._status = ModelStatus.INSTALLED
        self.progress_bar.setVisible(False)
        self._update_status_ui()

    def set_error(self, msg: str) -> None:
        self._status = ModelStatus.ERROR
        self.badge_label.setText("ERROR")
        self.badge_label.setStyleSheet(
            f"background-color: {COLORS['error']}; color: #ffffff; "
            f"padding: 2px 8px; border-radius: 4px; font-weight: bold;"
        )
        self.progress_bar.setVisible(False)
        self.btn_download.setText("Retry Download")
        self.btn_download.setEnabled(True)
