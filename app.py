"""
OCR Studio — Main Application Entry Point.

Run with:
    python app.py
"""

import sys

from PyQt6.QtWidgets import QApplication

from src.gui.main_window import MainWindow
from src.utils.logging import setup_logging


def main() -> int:
    setup_logging()

    app = QApplication(sys.argv)
    app.setApplicationName("OCR Studio")
    app.setOrganizationName("OCRStudio")

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
