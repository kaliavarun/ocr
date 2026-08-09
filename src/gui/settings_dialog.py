"""
Application Settings dialog.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
)

from src.hardware.detection import detect_hardware
from src.image.preprocessing import PreprocessMode
from src.utils.paths import AppPaths


class SettingsDialog(QDialog):
    """Settings dialog for user preferences."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — OCR Studio")
        self.setMinimumWidth(450)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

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

    def current_preprocess_mode(self) -> PreprocessMode:
        return self.combo_prep.currentData()

    def set_preprocess_mode(self, mode: PreprocessMode) -> None:
        idx = self.combo_prep.findData(mode)
        if idx >= 0:
            self.combo_prep.setCurrentIndex(idx)
