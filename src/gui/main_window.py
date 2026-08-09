"""
Main Application Window.

Assembles the complete application UI:
  • Two-pane resizable splitter (Left: ImageViewer, Right: OCRPanel)
  • Top Toolbar (Upload, Paste, Zoom -, 100%, Zoom +)
  • Bottom Controls (Language Selector, Run OCR, AIPanel)
  • Menu bar (File, Edit, View, Tools, Help)
  • Status bar displaying hardware compute acceleration and state
  • Off-thread OCR & LLM worker management (non-freezing GUI)
  • Clipboard image paste handling & keyboard shortcuts
  • State persistence via QSettings
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.gui.ai_panel import AIPanel
from src.gui.image_viewer import ImageViewer
from src.gui.model_dialog import ModelManagerDialog
from src.gui.ocr_panel import OCRPanel
from src.gui.settings_dialog import SettingsDialog
from src.gui.styles import APP_STYLESHEET
from src.gui.widgets import SearchableComboBox
from src.hardware.detection import detect_hardware
from src.image.preprocessing import PreprocessMode, preprocess
from src.llm.transformers_backend import TransformersBackend, is_transformers_available
from src.models.manager import ModelManager
from src.ocr.paddle_backend import PaddleOCRBackend
from src.workers.inference_worker import LLMWorker, OCRWorker

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Primary Application Window for OCR Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("OCR Studio")
        self.setMinimumSize(950, 650)

        # Core Backends
        self._ocr_backend = PaddleOCRBackend()
        self._llm_backend = TransformersBackend() if is_transformers_available() else None
        self._model_manager = ModelManager()
        self._preprocess_mode = PreprocessMode.AUTO

        # Workers
        self._ocr_worker: OCRWorker | None = None
        self._llm_worker: LLMWorker | None = None

        # Settings
        self._settings = QSettings("OCRStudio", "OCRStudioApp")

        # UI Setup
        self.setStyleSheet(APP_STYLESHEET)
        self._setup_ui()
        self._setup_menus()
        self._setup_shortcuts()
        self._restore_settings()

    def _setup_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ── Top Toolbar ──────────────────────────────────────────────
        toolbar_layout = QHBoxLayout()

        self.btn_upload = QPushButton("Upload Image")
        self.btn_upload.setToolTip("Open an image file from disk (Ctrl+O)")
        self.btn_upload.clicked.connect(self.open_image_dialog)
        toolbar_layout.addWidget(self.btn_upload)

        self.btn_paste = QPushButton("Paste Image")
        self.btn_paste.setToolTip("Paste image from clipboard (Ctrl+V)")
        self.btn_paste.clicked.connect(self.paste_from_clipboard)
        toolbar_layout.addWidget(self.btn_paste)

        toolbar_layout.addSpacing(16)

        self.btn_zoom_out = QPushButton("Zoom -")
        self.btn_zoom_out.clicked.connect(lambda: self.image_viewer.zoom_out())
        toolbar_layout.addWidget(self.btn_zoom_out)

        self.btn_zoom_100 = QPushButton("100%")
        self.btn_zoom_100.clicked.connect(lambda: self.image_viewer.zoom_100())
        toolbar_layout.addWidget(self.btn_zoom_100)

        self.btn_zoom_in = QPushButton("Zoom +")
        self.btn_zoom_in.clicked.connect(lambda: self.image_viewer.zoom_in())
        toolbar_layout.addWidget(self.btn_zoom_in)

        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.clicked.connect(lambda: self.image_viewer.fit_to_window())
        toolbar_layout.addWidget(self.btn_zoom_fit)

        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setObjectName("label_status")
        toolbar_layout.addWidget(self.lbl_zoom)

        toolbar_layout.addStretch()

        # Settings button on top right
        self.btn_settings = QPushButton("Settings")
        self.btn_settings.clicked.connect(self.open_settings_dialog)
        toolbar_layout.addWidget(self.btn_settings)

        main_layout.addLayout(toolbar_layout)

        # ── Main Two-Pane Splitter ────────────────────────────────────
        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Image Viewer
        self.image_viewer = ImageViewer()
        self.image_viewer.zoom_changed.connect(
            lambda z: self.lbl_zoom.setText(f"{int(z * 100)}%")
        )
        self.image_viewer.image_loaded.connect(self._on_image_loaded)
        self.image_viewer.image_cleared.connect(self._on_image_cleared)
        self.splitter.addWidget(self.image_viewer)

        # Right: OCR Panel
        self.ocr_panel = OCRPanel()
        self.splitter.addWidget(self.ocr_panel)

        self.splitter.setSizes([475, 475])
        main_layout.addWidget(self.splitter, stretch=1)

        # ── Bottom Control Bar ───────────────────────────────────────
        bottom_layout = QVBoxLayout()

        ocr_ctrl_layout = QHBoxLayout()

        lbl_lang = QLabel("Language:")
        ocr_ctrl_layout.addWidget(lbl_lang)

        self.combo_lang = SearchableComboBox()
        self.combo_lang.set_items(self._ocr_backend.supported_languages())
        ocr_ctrl_layout.addWidget(self.combo_lang)

        self.btn_run_ocr = QPushButton("Run OCR")
        self.btn_run_ocr.setObjectName("btn_run_ocr")
        self.btn_run_ocr.setEnabled(False)
        self.btn_run_ocr.clicked.connect(self.run_ocr)
        ocr_ctrl_layout.addWidget(self.btn_run_ocr)

        ocr_ctrl_layout.addStretch()
        bottom_layout.addLayout(ocr_ctrl_layout)

        # AI Panel
        self.ai_panel = AIPanel()
        if self._llm_backend:
            self.ai_panel.set_available_models(self._llm_backend.available_models())
        else:
            self.ai_panel.set_ai_enabled(False)
            self.ai_panel.setEnabled(False)
            self.ai_panel.setToolTip("PyTorch/Transformers not installed — AI layer disabled")

        self.ai_panel.process_requested.connect(self.run_ai_processing)
        bottom_layout.addWidget(self.ai_panel)

        main_layout.addLayout(bottom_layout)

        # ── Status Bar ───────────────────────────────────────────────
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        self.hw_info = detect_hardware()
        self.lbl_hw_status = QLabel(f"Compute: {self.hw_info.display_string}")
        self.statusBar.addPermanentWidget(self.lbl_hw_status)

        self.statusBar.showMessage("Ready. Load an image to begin.")

    # ── Menus & Shortcuts ────────────────────────────────────────

    def _setup_menus(self) -> None:
        mb = self.menuBar()

        # File Menu
        menu_file = mb.addMenu("&File")

        act_open = QAction("&Open Image...", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self.open_image_dialog)
        menu_file.addAction(act_open)

        act_paste = QAction("&Paste Image", self)
        act_paste.setShortcut(QKeySequence.StandardKey.Paste)
        act_paste.triggered.connect(self.paste_from_clipboard)
        menu_file.addAction(act_paste)

        menu_file.addSeparator()

        act_save = QAction("&Save Output...", self)
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(lambda: self.ocr_panel.save_file("txt"))
        menu_file.addAction(act_save)

        menu_file.addSeparator()

        act_exit = QAction("E&xit", self)
        act_exit.triggered.connect(self.close)
        menu_file.addAction(act_exit)

        # Edit Menu
        menu_edit = mb.addMenu("&Edit")

        act_copy = QAction("&Copy Output", self)
        act_copy.setShortcut(QKeySequence.StandardKey.Copy)
        act_copy.triggered.connect(self.ocr_panel.copy_to_clipboard)
        menu_edit.addAction(act_copy)

        # Tools Menu
        menu_tools = mb.addMenu("&Tools")

        act_models = QAction("&Model Manager...", self)
        act_models.triggered.connect(self.open_model_manager)
        menu_tools.addAction(act_models)

        act_settings = QAction("&Settings...", self)
        act_settings.triggered.connect(self.open_settings_dialog)
        menu_tools.addAction(act_settings)

        # Help Menu
        menu_help = mb.addMenu("&Help")

        act_about = QAction("&About OCR Studio", self)
        act_about.triggered.connect(self.show_about)
        menu_help.addAction(act_about)

    def _setup_shortcuts(self) -> None:
        # Standard Qt shortcuts already attached to QActions
        pass

    # ── Image Operations ─────────────────────────────────────────

    def open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image File",
            "",
            "Image Files (*.png *.jpg *.jpeg *.webp *.tiff *.tif *.bmp *.gif);;All Files (*)",
        )
        if path:
            try:
                self.image_viewer.load_file(path)
                self.statusBar.showMessage(f"Loaded image: {Path(path).name}")
            except Exception as exc:
                QMessageBox.critical(self, "Load Error", f"Could not load image: {exc}")

    def paste_from_clipboard(self) -> None:
        cb = QApplication.clipboard()
        mime_data = cb.mimeData()

        if mime_data.hasImage():
            qimg = cb.image()
            if not qimg.isNull():
                try:
                    self.image_viewer.load_qimage(qimg)
                    self.statusBar.showMessage("Pasted image from clipboard")
                    return
                except Exception as exc:
                    QMessageBox.warning(self, "Paste Error", f"Could not process clipboard image: {exc}")
                    return

        self.statusBar.showMessage("No image found in clipboard.")
        QMessageBox.information(self, "Clipboard", "No image data found in system clipboard.")

    def _on_image_loaded(self, pil_img) -> None:
        self.btn_run_ocr.setEnabled(True)

    def _on_image_cleared(self) -> None:
        self.btn_run_ocr.setEnabled(False)
        self.ocr_panel.clear()

    # ── Off-Thread Workers ───────────────────────────────────────

    def run_ocr(self) -> None:
        pil_img = self.image_viewer.get_pil_image()
        if not pil_img:
            return

        lang_code = self.combo_lang.current_code() or "en"
        log.info("Starting OCR worker for language: %s", lang_code)

        # Apply preprocessing
        processed_pil = preprocess(pil_img, self._preprocess_mode)
        # Convert to numpy array for PaddleOCR
        from src.image.loader import pil_to_numpy
        np_img = pil_to_numpy(processed_pil)

        self._set_busy(True, "Recognizing image with PaddleOCR...")

        self._ocr_worker = OCRWorker(self._ocr_backend, np_img, lang_code, self)
        self._ocr_worker.finished.connect(self._on_ocr_finished)
        self._ocr_worker.error.connect(self._on_ocr_error)
        self._ocr_worker.start()

    def _on_ocr_finished(self, result) -> None:
        self._set_busy(False, "OCR complete")
        self.ocr_panel.set_result(result)

    def _on_ocr_error(self, err_msg: str) -> None:
        self._set_busy(False, "OCR failed")
        log.error("OCR error: %s", err_msg)
        QMessageBox.critical(self, "OCR Error", f"OCR inference failed:\n{err_msg}")

    def run_ai_processing(self) -> None:
        if not self._llm_backend:
            QMessageBox.warning(self, "AI Processing", "AI processing layer is not available.")
            return

        ocr_text = self.ocr_panel.text()
        if not ocr_text.strip():
            QMessageBox.information(self, "AI Processing", "Please run OCR first to get text output.")
            return

        instruction = self.ai_panel.instruction()
        model_id = self.ai_panel.selected_model_id()
        include_image = self.ai_panel.include_image()

        if not model_id:
            QMessageBox.warning(self, "AI Processing", "Please select a valid AI model.")
            return

        # Check if model is downloaded
        if not self._model_manager.is_installed(model_id):
            ans = QMessageBox.question(
                self,
                "Model Not Downloaded",
                f"The model '{model_id}' is not installed locally.\n\n"
                "Would you like to open the Model Manager to download it now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self.open_model_manager()
            return

        source_img = self.image_viewer.get_pil_image() if include_image else None

        self._set_busy(True, "Processing with local AI...")

        self._llm_worker = LLMWorker(
            self._llm_backend,
            ocr_text=ocr_text,
            instruction=instruction,
            image=source_img,
            model_id=model_id,
            parent=self,
        )
        self._llm_worker.finished.connect(self._on_ai_finished)
        self._llm_worker.error.connect(self._on_ai_error)
        self._llm_worker.start()

    def _on_ai_finished(self, text: str) -> None:
        self._set_busy(False, "AI processing complete")
        self.ocr_panel.set_ai_text(text)

    def _on_ai_error(self, err_msg: str) -> None:
        self._set_busy(False, "AI processing failed")
        log.error("AI error: %s", err_msg)
        QMessageBox.critical(self, "AI Error", f"Local AI processing failed:\n{err_msg}")

    def _set_busy(self, busy: bool, message: str) -> None:
        self.btn_run_ocr.setEnabled(not busy and self.image_viewer.has_image())
        self.ai_panel.btn_process.setEnabled(not busy)
        self.statusBar.showMessage(message)
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()

    # ── Dialogs & Settings ───────────────────────────────────────

    def open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self)
        dlg.set_preprocess_mode(self._preprocess_mode)
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            self._preprocess_mode = dlg.current_preprocess_mode()
            self.statusBar.showMessage(f"Preprocessing set to: {self._preprocess_mode.value}")

    def open_model_manager(self) -> None:
        dlg = ModelManagerDialog(self._model_manager, self)
        dlg.exec()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About OCR Studio",
            "<h3>OCR Studio</h3>"
            "<p>A local-first, privacy-focused desktop OCR & document processing application.</p>"
            "<p><b>Engine:</b> PaddleOCR PP-OCRv6<br>"
            "<b>Optional AI:</b> Google Gemma 4<br>"
            "<b>GUI:</b> PyQt6</p>"
            "<p>Licensed under the MIT License.</p>",
        )

    # ── State Persistence ────────────────────────────────────────

    def _restore_settings(self) -> None:
        geometry = self._settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        splitter_state = self._settings.value("splitter_state")
        if splitter_state:
            self.splitter.restoreState(splitter_state)
        lang = self._settings.value("language", "en")
        idx = self.combo_lang.findData(lang)
        if idx >= 0:
            self.combo_lang.setCurrentIndex(idx)

    def closeEvent(self, event) -> None:
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("splitter_state", self.saveSplitter())
        lang_code = self.combo_lang.current_code()
        if lang_code:
            self._settings.setValue("language", lang_code)
        super().closeEvent(event)

    def saveSplitter(self):
        return self.splitter.saveState()
