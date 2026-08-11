"""
Main Application Window.

Assembles the complete application UI:
  • Two-pane resizable splitter (Left: ImageViewer, Right: OCRPanel)
  • Top Toolbar (Upload, Paste, Zoom -, 100%, Zoom +)
  • Bottom Controls (Language Selector, Run OCR, AIPanel)
  • Menu bar (File, Edit, Settings, Help)
  • Status bar displaying CPU hardware info and state
  • Off-thread OCR & AI worker management (non-freezing GUI)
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
    QCheckBox,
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
from src.gui.ocr_panel import OCRPanel
from src.gui.settings_dialog import SettingsDialog
from src.gui.styles import APP_STYLESHEET
from src.gui.widgets import SearchableComboBox
from src.hardware.detection import detect_hardware
from src.image.preprocessing import PreprocessMode, preprocess
from src.llm.openai_backend import APIConfig, OpenAICompatBackend
from src.ocr.paddle_backend import PaddleOCRBackend
from src.ocr.result import LayoutMode
from src.workers.inference_worker import AIWorker, OCRWorker

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Primary Application Window for OCR Studio."""

    def __init__(self) -> None:
        super().__init__()
        log.info("Initializing MainWindow")
        self.setWindowTitle("OCR Studio")
        self.setMinimumSize(950, 650)

        # Core Backends
        log.info("Creating OCR backend")
        self._ocr_backend = PaddleOCRBackend()
        self._ai_backend = OpenAICompatBackend()
        self._preprocess_mode = PreprocessMode.AUTO

        # Workers
        self._ocr_worker: OCRWorker | None = None
        self._ai_worker: AIWorker | None = None

        # Settings
        self._settings = QSettings("OCRStudio", "OCRStudioApp")
        self._load_ai_config()

        # UI Setup
        self.setStyleSheet(APP_STYLESHEET)
        self._setup_ui()
        self._setup_menus()
        self._restore_settings()
        log.info(
            "MainWindow initialised — supported languages: %d",
            len(self._ocr_backend.supported_languages()),
        )

    def _setup_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ── Top Toolbar ──────────────────────────────────────────────
        toolbar_container = QWidget()
        toolbar_container.setObjectName("toolbar_bar")
        toolbar_layout = QHBoxLayout(toolbar_container)
        toolbar_layout.setContentsMargins(8, 6, 8, 6)
        toolbar_layout.setSpacing(8)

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

        main_layout.addWidget(toolbar_container)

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
        control_container = QWidget()
        control_container.setObjectName("control_bar")
        bottom_layout = QVBoxLayout(control_container)
        bottom_layout.setContentsMargins(12, 10, 12, 10)
        bottom_layout.setSpacing(8)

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

        # Layout Preserve toggle
        self.cb_layout_preserve = QCheckBox("Layout Preserve")
        self.cb_layout_preserve.setToolTip(
            "Preserve original document layout (indentation, columns, tables as "
            "ASCII grids) instead of flattening to reading order. "
            "Requires word-level OCR; may be slower."
        )
        self.cb_layout_preserve.setChecked(False)
        ocr_ctrl_layout.addWidget(self.cb_layout_preserve)

        ocr_ctrl_layout.addStretch()
        bottom_layout.addLayout(ocr_ctrl_layout)

        # AI Panel
        self.ai_panel = AIPanel()
        self.ai_panel.process_requested.connect(self.run_ai_processing)
        bottom_layout.addWidget(self.ai_panel)

        main_layout.addWidget(control_container)

        # ── Status Bar ───────────────────────────────────────────────
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        self.hw_info = detect_hardware()
        self.lbl_hw_status = QLabel(f"Compute: {self.hw_info.display_string}")
        self.statusBar.addPermanentWidget(self.lbl_hw_status)

        self.statusBar.showMessage("Ready. Load an image to begin.")

    # ── Menus ─────────────────────────────────────────────────────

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

        # Settings Menu
        menu_settings = mb.addMenu("&Settings")

        act_settings = QAction("&Preferences...", self)
        act_settings.triggered.connect(self.open_settings_dialog)
        menu_settings.addAction(act_settings)

        # Help Menu
        menu_help = mb.addMenu("&Help")

        act_about = QAction("&About OCR Studio", self)
        act_about.triggered.connect(self.show_about)
        menu_help.addAction(act_about)

    # ── Image Operations ─────────────────────────────────────────

    def open_image_dialog(self) -> None:
        log.info("Open image dialog requested")
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image File",
            "",
            "Image Files (*.png *.jpg *.jpeg *.webp *.tiff *.tif *.bmp *.gif);;All Files (*)",
        )
        if path:
            log.info("Opening image file: %s", Path(path).name)
            try:
                self.image_viewer.load_file(path)
                self.statusBar.showMessage(f"Loaded image: {Path(path).name}")
                log.info("Image loaded successfully: %s", Path(path).name)
            except Exception as exc:
                QMessageBox.critical(self, "Load Error", f"Could not load image: {exc}")

    def paste_from_clipboard(self) -> None:
        log.info("Paste from clipboard requested")
        cb = QApplication.clipboard()
        mime_data = cb.mimeData()

        if mime_data.hasImage():
            log.info("Image data found in clipboard")
            qimg = cb.image()
            if not qimg.isNull():
                try:
                    self.image_viewer.load_qimage(qimg)
                    self.statusBar.showMessage("Pasted image from clipboard")
                    log.info("Image pasted from clipboard successfully")
                    return
                except Exception as exc:
                    log.error("Failed to load pasted image: %s", exc)
                    QMessageBox.warning(
                        self, "Paste Error",
                        f"Could not process clipboard image: {exc}",
                    )
                    return

        log.info("No image data found in clipboard")
        self.statusBar.showMessage("No image found in clipboard.")
        QMessageBox.information(self, "Clipboard", "No image data found in system clipboard.")

    def _on_image_loaded(self, pil_img) -> None:
        log.info("Image loaded — enabling OCR button")
        self.btn_run_ocr.setEnabled(True)

    def _on_image_cleared(self) -> None:
        log.info("Image cleared — disabling OCR button, clearing results")
        self.btn_run_ocr.setEnabled(False)
        self.ocr_panel.clear()

    # ── Off-Thread Workers ───────────────────────────────────────

    def run_ocr(self) -> None:
        log.info("Run OCR requested")
        pil_img = self.image_viewer.get_pil_image()
        if not pil_img:
            log.warning("Run OCR requested but no image is loaded")
            return

        lang_code = self.combo_lang.current_code() or "en"
        log.info("Starting OCR worker for language: %s", lang_code)

        layout_mode = (
            LayoutMode.LAYOUT_PRESERVE if self.cb_layout_preserve.isChecked()
            else LayoutMode.READING_ORDER
        )
        log.info("Layout mode: %s", layout_mode.value)

        # Apply preprocessing
        log.debug("Applying preprocessing mode: %s", self._preprocess_mode)
        processed_pil = preprocess(pil_img, self._preprocess_mode)
        log.debug("Preprocessing complete")
        # Convert to numpy array for PaddleOCR
        from src.image.loader import pil_to_numpy
        np_img = pil_to_numpy(processed_pil)
        log.debug("Image converted to numpy array: %s", np_img.shape)

        self._set_busy(True, "Recognizing image with PaddleOCR...")

        self._ocr_worker = OCRWorker(
            self._ocr_backend, np_img, lang_code,
            layout_mode=layout_mode,
            parent=self,
        )
        self._ocr_worker.finished.connect(self._on_ocr_finished)
        self._ocr_worker.error.connect(self._on_ocr_error)
        self._ocr_worker.start()

    def _on_ocr_finished(self, result) -> None:
        log.info("OCR finished — %d text blocks detected", len(result.blocks))
        self._set_busy(False, "OCR complete")
        self.ocr_panel.set_result(result)

    def _on_ocr_error(self, err_msg: str) -> None:
        log.error("OCR error: %s", err_msg)
        self._set_busy(False, "OCR failed")
        QMessageBox.critical(self, "OCR Error", f"OCR inference failed:\n{err_msg}")

    def run_ai_processing(self) -> None:
        log.info("AI processing requested")
        # The API call always runs *after* local OCR has produced text —
        # the OCR output is the input to the AI request.
        ocr_text = self.ocr_panel.text()
        if not ocr_text.strip():
            log.warning("AI processing requested but no OCR text available")
            QMessageBox.information(
                self, "AI Processing",
                "Please run OCR first to get text output.",
            )
            return

        if not self._ai_backend.config.is_configured():
            log.warning("AI processing requested but AI API is not configured")
            QMessageBox.information(
                self,
                "AI Processing",
                "The AI API is not configured yet.\n\n"
                "Open Settings and set your API base URL, key, and model name.",
            )
            return

        instruction = self.ai_panel.instruction()
        include_image = self.ai_panel.include_image()
        log.info("AI processing: instruction=%r, include_image=%s", instruction[:50], include_image)
        source_img = self.image_viewer.get_pil_image() if include_image else None

        self._set_busy(True, "Processing with AI API...")

        self._ai_worker = AIWorker(
            self._ai_backend,
            ocr_text=ocr_text,
            instruction=instruction,
            image=source_img,
            parent=self,
        )
        self._ai_worker.finished.connect(self._on_ai_finished)
        self._ai_worker.error.connect(self._on_ai_error)
        log.info("AI worker started")
        self._ai_worker.start()

    def _on_ai_finished(self, text: str) -> None:
        log.info("AI processing finished — %d characters received", len(text))
        self._set_busy(False, "AI processing complete")
        self.ocr_panel.set_ai_text(text)

    def _on_ai_error(self, err_msg: str) -> None:
        log.error("AI processing error: %s", err_msg)
        self._set_busy(False, "AI processing failed")
        QMessageBox.critical(self, "AI Error", f"AI processing failed:\n{err_msg}")

    def _set_busy(self, busy: bool, message: str) -> None:
        log.info("Set busy=%s — %s", busy, message)
        self.btn_run_ocr.setEnabled(not busy and self.image_viewer.has_image())
        self.ai_panel.btn_process.setEnabled(not busy)
        self.statusBar.showMessage(message)
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()

    # ── Dialogs & Settings ───────────────────────────────────────

    def open_settings_dialog(self) -> None:
        log.info("Settings dialog opening")
        dlg = SettingsDialog(self)
        dlg.set_preprocess_mode(self._preprocess_mode)
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            self._preprocess_mode = dlg.current_preprocess_mode()
            self._load_ai_config()
            self.statusBar.showMessage(f"Preprocessing set to: {self._preprocess_mode.value}")
            log.info("Settings applied: preprocess_mode=%s", self._preprocess_mode.value)

    def _load_ai_config(self) -> None:
        """Load AI API connection settings and apply them to the backend."""
        config = APIConfig(
            api_key=str(self._settings.value("ai/api_key", "", str)),
            base_url=str(self._settings.value("ai/base_url", APIConfig().base_url)),
            model=str(self._settings.value("ai/model", APIConfig().model)),
        )
        self._ai_backend.configure(config)
        if config.is_configured():
            log.info("AI API configured: base_url=%s, model=%s", config.base_url, config.model)
        else:
            log.info("AI API not configured (no base URL / model set)")

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About OCR Studio",
            "<h3>OCR Studio</h3>"
            "<p>A local-first, privacy-focused desktop OCR & document processing application.</p>"
            "<p><b>Engine:</b> PaddleOCR (PP-OCRv4, CPU)<br>"
            "<b>Optional AI:</b> OpenAI-compatible API<br>"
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
        log.info("Close event triggered — shutting down")

        # Stop any running OCR / AI worker threads so the app exits promptly
        for worker in (self._ocr_worker, self._ai_worker):
            if worker is not None and worker.isRunning():
                log.info("Waiting for worker to finish before shutdown")
                worker.quit()
                worker.wait(3000)

        # Shut down the OCR backend (releases model resources)
        self._ocr_backend.shutdown()
        log.info("OCR backend shut down")

        # Persist settings
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("splitter_state", self.saveSplitter())
        lang_code = self.combo_lang.current_code()
        if lang_code:
            self._settings.setValue("language", lang_code)
        log.info("Settings saved")

        event.accept()
        log.info("=== OCR Studio shutting down ===")

    def saveSplitter(self):
        return self.splitter.saveState()
