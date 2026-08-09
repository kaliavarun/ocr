"""
Reusable custom widgets.

    SearchableComboBox  — combo box with type-to-filter
    StatusIndicator     — small coloured circle for status display
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QCompleter, QLabel

from src.gui.styles import COLORS


class SearchableComboBox(QComboBox):
    """Drop-down with built-in type-to-filter search."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)

        completer = QCompleter(self.model(), self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCompletionMode(
            QCompleter.CompletionMode.PopupCompletion
        )
        self.setCompleter(completer)

        # When the line edit is cleared, show all items
        self.lineEdit().textChanged.connect(self._on_text_changed)

    def _on_text_changed(self, text: str) -> None:
        """Reset to a valid selection if the text doesn't match any item."""
        if not text:
            return
        idx = self.findText(text, Qt.MatchFlag.MatchExactly)
        if idx < 0:
            # Partial match — let the completer handle it
            pass

    def set_items(self, items: dict[str, str]) -> None:
        """Populate with code→display_name mapping.

        The display text is shown; the code is stored as item data.
        """
        self.clear()
        for code, name in items.items():
            self.addItem(f"{name}", code)

    def current_code(self) -> str | None:
        """Return the language/model code of the selected item."""
        data = self.currentData()
        return str(data) if data is not None else None


class StatusIndicator(QLabel):
    """Small coloured circle used as a status dot."""

    def __init__(self, parent=None, size: int = 8) -> None:
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size + 4, size + 4)
        self.set_status("idle")

    def set_status(self, status: str) -> None:
        """Set the indicator colour.

        status: 'idle' | 'active' | 'success' | 'error' | 'warning'
        """
        colour_map = {
            "idle":    COLORS["text_muted"],
            "active":  COLORS["accent"],
            "success": COLORS["success"],
            "error":   COLORS["error"],
            "warning": COLORS["warning"],
        }
        colour = colour_map.get(status, COLORS["text_muted"])
        s = self._size
        self.setStyleSheet(
            f"background-color: {colour}; "
            f"border-radius: {s // 2}px; "
            f"min-width: {s}px; max-width: {s}px; "
            f"min-height: {s}px; max-height: {s}px; "
            f"margin: 2px;"
        )
