"""
OCR Studio — Main Application Entry Point.

Run with:
    python app.py
"""

import logging
import signal
import sys

# Configure PaddleOCR model cache directory before any PaddleOCR/paddle
# imports happen, so models are never stored in the user's home directory.
from src.utils.paths import configure_paddle_cache

configure_paddle_cache()

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.gui.main_window import MainWindow  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

log = logging.getLogger(__name__)


def _install_signal_handlers(app: QApplication, window: MainWindow) -> None:
    """Ensure Ctrl+C (SIGINT) and Ctrl+Z (SIGTSTP) cleanly shut down the GUI.

    By default, ``QApplication.exec()`` overrides Python's signal handlers,
    making Ctrl+C do nothing. We restore minimal handlers that trigger
    ``app.quit()`` so the process exits promptly.
    """
    def _handle_signal(signum, frame):
        name = signal.Signals(signum).name
        log.info("Received signal %s — shutting down", name)
        # Close the main window which triggers closeEvent cleanup
        window.close()
        app.quit()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    # On POSIX, also handle SIGTSTP (Ctrl+Z) — note that unlike SIGINT,
    # SIGTSTP normally suspends the process. We intercept it to close
    # gracefully instead.
    if hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, _handle_signal)

    # QTimer keeps the event loop responsive to Python signals. Without it,
    # PySide6/PyQt6 may not process SIGINT until a Qt event occurs.
    sigint_watcher = QTimer()
    sigint_watcher.setSingleShot(True)
    sigint_watcher.timeout.connect(lambda: None)
    sigint_watcher.start(100)


def main() -> int:
    log.info("=== OCR Studio starting ===")
    setup_logging()
    log.info("Logging initialised")

    app = QApplication(sys.argv)
    app.setApplicationName("OCR Studio")
    app.setOrganizationName("OCRStudio")
    log.info("QApplication created")

    window = MainWindow()
    window.show()
    log.info("Main window shown — entering event loop")

    _install_signal_handlers(app, window)

    try:
        exit_code = app.exec()
        log.info("Event loop exited with code %d", exit_code)
        return exit_code
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt received — exiting")
        return 0


if __name__ == "__main__":
    sys.exit(main())
