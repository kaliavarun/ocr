"""Unit tests for settings persistence."""

from PyQt6.QtCore import QSettings

from src.image.preprocessing import PreprocessMode


def test_qsettings_read_write(tmp_path):
    settings = QSettings(str(tmp_path / "test_settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("language", "fr")
    settings.setValue("preprocess_mode", PreprocessMode.DOCUMENT.value)

    assert settings.value("language") == "fr"
    assert settings.value("preprocess_mode") == "Document"
