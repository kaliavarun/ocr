"""
Application Settings dialog.
"""

from __future__ import annotations

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from src.hardware.detection import detect_hardware
from src.image.preprocessing import PreprocessMode
from src.llm.openai_backend import DEFAULT_MODEL, APIConfig
from src.utils.paths import AppPaths


class SettingsDialog(QDialog):
    """Settings dialog for user preferences."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — OCR Studio")
        self.setMinimumWidth(450)
        self._settings = QSettings("OCRStudio", "OCRStudioApp")
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        # AI API settings group
        group_api = QGroupBox("AI API (OpenAI-compatible)")
        api_layout = QFormLayout(group_api)

        self.edit_base_url = QLineEdit()
        self.edit_base_url.setPlaceholderText(
            "e.g. https://api.openai.com/v1 or http://localhost:1234/v1"
        )
        api_layout.addRow("Base URL:", self.edit_base_url)

        self.edit_api_key = QLineEdit()
        self.edit_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_api_key.setPlaceholderText(
            "Leave blank for local servers (LM Studio / Ollama)"
        )
        api_layout.addRow("API Key:", self.edit_api_key)

        self.edit_model = QLineEdit()
        self.edit_model.setPlaceholderText("e.g. gpt-4o-mini, qwen2.5-7b-instruct")
        api_layout.addRow("Model:", self.edit_model)

        layout.addWidget(group_api)

        self._load_api_settings()

        # Preprocessing settings group
        group_prep = QGroupBox("Image Preprocessing")
        prep_layout = QFormLayout(group_prep)

        self.combo_prep = QComboBox()
        for mode in PreprocessMode:
            self.combo_prep.addItem(mode.value, mode)
        prep_layout.addRow("Default Mode:", self.combo_prep)

        layout.addWidget(group_prep)

        # System info group
        group_sys = QGroupBox("System & Hardware")
        sys_layout = QFormLayout(group_sys)

        hw = detect_hardware()
        lbl_hw = QLabel(hw.display_string)
        sys_layout.addRow("Compute Accelerator:", lbl_hw)

        lbl_paths = QLabel(str(AppPaths.root()))
        lbl_paths.setWordWrap(True)
        sys_layout.addRow("App Data Directory:", lbl_paths)

        layout.addWidget(group_sys)

        # Dialog Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load_api_settings(self) -> None:
        self.edit_base_url.setText(
            str(self._settings.value("ai/base_url", APIConfig().base_url))
        )
        self.edit_api_key.setText(
            str(self._settings.value("ai/api_key", "", str))
        )
        self.edit_model.setText(
            str(self._settings.value("ai/model", DEFAULT_MODEL))
        )

    def _save_api_settings(self) -> None:
        self._settings.setValue("ai/base_url", self.edit_base_url.text().strip())
        self._settings.setValue("ai/api_key", self.edit_api_key.text().strip())
        self._settings.setValue("ai/model", self.edit_model.text().strip())

    def accept(self) -> None:
        self._save_api_settings()
        super().accept()

    def current_preprocess_mode(self) -> PreprocessMode:
        return self.combo_prep.currentData()

    def set_preprocess_mode(self, mode: PreprocessMode) -> None:
        idx = self.combo_prep.findData(mode)
        if idx >= 0:
            self.combo_prep.setCurrentIndex(idx)
