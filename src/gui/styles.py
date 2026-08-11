"""
Application-wide Qt stylesheet.

Design principles:
    • Clean, modern, flat aesthetic
    • Neutral base with light accent colours
    • Subtle borders, rounded corners, generous spacing
    • No gradients, no excessive shadows, no skeuomorphism
    • Feels like a modern productivity app, not a 2005 Qt utility
"""

# ── Colour palette ───────────────────────────────────────────────
# All colours are defined here so the theme is trivially changeable.

_COLORS = {
    # Base
    "bg":              "#1e1e2e",
    "bg_surface":      "#252535",
    "bg_elevated":     "#2d2d42",
    "bg_input":        "#1a1a2a",

    # Text
    "text":            "#cdd6f4",
    "text_secondary":  "#a6adc8",
    "text_muted":      "#6c7086",
    "text_on_accent":  "#ffffff",

    # Borders
    "border":          "#383850",
    "border_focus":    "#7c8bcc",

    # Accent (soft blue-violet)
    "accent":          "#7287d4",
    "accent_hover":    "#8397e4",
    "accent_pressed":  "#6272b8",

    # Secondary accent (soft teal)
    "secondary":       "#56b6a2",
    "secondary_hover": "#6ec8b4",

    # Status
    "success":         "#a6e3a1",
    "warning":         "#f9e2af",
    "error":           "#f38ba8",

    # Scrollbar
    "scrollbar_bg":    "#252535",
    "scrollbar_handle":"#45455a",
}

# ── Typography ───────────────────────────────────────────────────
# Use the system's best available sans-serif font stack
_FONT_FAMILY = (
    "'Inter', 'SF Pro Text', 'Segoe UI', 'Roboto', "
    "'Helvetica Neue', 'Arial', sans-serif"
)

# ── Stylesheet ───────────────────────────────────────────────────

APP_STYLESHEET = f"""
/* ─── Global ──────────────────────────────────────────────── */

* {{
    font-family: {_FONT_FAMILY};
    font-size: 13px;
    color: {_COLORS['text']};
}}

QMainWindow, QDialog {{
    background-color: {_COLORS['bg']};
}}

QWidget {{
    background-color: transparent;
}}

/* ─── Menu Bar ────────────────────────────────────────────── */

QMenuBar {{
    background-color: {_COLORS['bg_surface']};
    border-bottom: 1px solid {_COLORS['border']};
    padding: 2px 4px;
}}

QMenuBar::item {{
    padding: 5px 10px;
    border-radius: 4px;
}}

QMenuBar::item:selected {{
    background-color: {_COLORS['bg_elevated']};
}}

QMenu {{
    background-color: {_COLORS['bg_elevated']};
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background-color: {_COLORS['accent']};
    color: {_COLORS['text_on_accent']};
}}

QMenu::separator {{
    height: 1px;
    background-color: {_COLORS['border']};
    margin: 4px 8px;
}}

/* ─── Buttons ─────────────────────────────────────────────── */

QPushButton {{
    background-color: {_COLORS['bg_elevated']};
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    padding: 6px 16px;
    min-height: 20px;
    color: {_COLORS['text']};
}}

QPushButton:hover {{
    background-color: {_COLORS['border']};
    border-color: {_COLORS['border_focus']};
}}

QPushButton:pressed {{
    background-color: {_COLORS['bg_input']};
}}

QPushButton:disabled {{
    color: {_COLORS['text_muted']};
    border-color: {_COLORS['bg_elevated']};
}}

/* Primary action buttons */
QPushButton#btn_run_ocr,
QPushButton#btn_process_ai {{
    background-color: {_COLORS['accent']};
    color: {_COLORS['text_on_accent']};
    border: none;
    font-weight: 600;
    padding: 7px 20px;
}}

QPushButton#btn_run_ocr:hover,
QPushButton#btn_process_ai:hover {{
    background-color: {_COLORS['accent_hover']};
}}

QPushButton#btn_run_ocr:pressed,
QPushButton#btn_process_ai:pressed {{
    background-color: {_COLORS['accent_pressed']};
}}

QPushButton#btn_run_ocr:disabled,
QPushButton#btn_process_ai:disabled {{
    background-color: {_COLORS['text_muted']};
    color: {_COLORS['bg']};
}}

/* Secondary action buttons */
QPushButton#btn_copy,
QPushButton#btn_save {{
    background-color: transparent;
    border: 1px solid {_COLORS['border']};
}}

QPushButton#btn_copy:hover,
QPushButton#btn_save:hover {{
    background-color: {_COLORS['bg_elevated']};
    border-color: {_COLORS['secondary']};
    color: {_COLORS['secondary']};
}}

/* ─── Text Editors ────────────────────────────────────────── */

QPlainTextEdit, QTextEdit {{
    background-color: {_COLORS['bg_input']};
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    padding: 8px;
    selection-background-color: {_COLORS['accent']};
    selection-color: {_COLORS['text_on_accent']};
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', 'Monaco', monospace;
    font-size: 13px;
    color: {_COLORS['text']};
}}

QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {_COLORS['border_focus']};
}}

/* ─── Combo Boxes ─────────────────────────────────────────── */

QComboBox {{
    background-color: {_COLORS['bg_elevated']};
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 22px;
    min-width: 120px;
}}

QComboBox:hover {{
    border-color: {_COLORS['border_focus']};
}}

QComboBox::drop-down {{
    border: none;
    padding-right: 8px;
}}

QComboBox QAbstractItemView {{
    background-color: {_COLORS['bg_elevated']};
    border: 1px solid {_COLORS['border']};
    border-radius: 4px;
    selection-background-color: {_COLORS['accent']};
    selection-color: {_COLORS['text_on_accent']};
    padding: 4px;
    outline: none;
}}

/* ─── Line Edit (for searchable combo) ────────────────────── */

QLineEdit {{
    background-color: {_COLORS['bg_input']};
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    padding: 5px 10px;
    min-height: 22px;
    color: {_COLORS['text']};
}}

QLineEdit:focus {{
    border-color: {_COLORS['border_focus']};
}}

/* ─── Labels ──────────────────────────────────────────────── */

QLabel {{
    color: {_COLORS['text']};
    padding: 0;
}}

QLabel#label_section {{
    font-weight: 600;
    font-size: 12px;
    color: {_COLORS['text_secondary']};
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

QLabel#label_status {{
    color: {_COLORS['text_muted']};
    font-size: 12px;
}}

/* ─── Splitter ────────────────────────────────────────────── */

QSplitter::handle {{
    background-color: {_COLORS['border']};
}}

QSplitter::handle:horizontal {{
    width: 2px;
    margin: 0 4px;
}}

QSplitter::handle:vertical {{
    height: 2px;
    margin: 4px 0;
}}

QSplitter::handle:hover {{
    background-color: {_COLORS['accent']};
}}

/* ─── Scroll Bars ─────────────────────────────────────────── */

QScrollBar:vertical {{
    background-color: {_COLORS['scrollbar_bg']};
    width: 10px;
    border: none;
    border-radius: 5px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background-color: {_COLORS['scrollbar_handle']};
    border-radius: 4px;
    min-height: 30px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {_COLORS['accent']};
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar:horizontal {{
    background-color: {_COLORS['scrollbar_bg']};
    height: 10px;
    border: none;
    border-radius: 5px;
    margin: 2px;
}}

QScrollBar::handle:horizontal {{
    background-color: {_COLORS['scrollbar_handle']};
    border-radius: 4px;
    min-width: 30px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {_COLORS['accent']};
}}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal {{
    width: 0;
}}

/* ─── Check Boxes ─────────────────────────────────────────── */

QCheckBox {{
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {_COLORS['border']};
    border-radius: 4px;
    background-color: {_COLORS['bg_input']};
}}

QCheckBox::indicator:checked {{
    background-color: {_COLORS['accent']};
    border-color: {_COLORS['accent']};
}}

QCheckBox::indicator:hover {{
    border-color: {_COLORS['border_focus']};
}}

/* ─── Group Box ───────────────────────────────────────────── */

QGroupBox {{
    border: 1px solid {_COLORS['border']};
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: 600;
    font-size: 12px;
    color: {_COLORS['text_secondary']};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}

/* ─── Status Bar ──────────────────────────────────────────── */

QStatusBar {{
    background-color: {_COLORS['bg_surface']};
    border-top: 1px solid {_COLORS['border']};
    font-size: 12px;
    color: {_COLORS['text_muted']};
    padding: 2px 8px;
}}

QStatusBar::item {{
    border: none;
}}

/* ─── Tool Tips ───────────────────────────────────────────── */

QToolTip {{
    background-color: {_COLORS['bg_elevated']};
    color: {_COLORS['text']};
    border: 1px solid {_COLORS['border']};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 12px;
}}

/* ─── Progress Bar ────────────────────────────────────────── */

QProgressBar {{
    background-color: {_COLORS['bg_input']};
    border: 1px solid {_COLORS['border']};
    border-radius: 4px;
    text-align: center;
    height: 8px;
    font-size: 0;
}}

QProgressBar::chunk {{
    background-color: {_COLORS['accent']};
    border-radius: 3px;
}}

/* ─── Tab Widget ──────────────────────────────────────────── */

QTabWidget::pane {{
    border: 1px solid {_COLORS['border']};
    border-radius: 6px;
    background-color: {_COLORS['bg_surface']};
}}

QTabBar::tab {{
    background-color: {_COLORS['bg_surface']};
    border: 1px solid {_COLORS['border']};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 16px;
    margin-right: 2px;
    color: {_COLORS['text_secondary']};
}}

QTabBar::tab:selected {{
    background-color: {_COLORS['bg_elevated']};
    color: {_COLORS['text']};
}}

QTabBar::tab:hover {{
    color: {_COLORS['text']};
}}

/* ─── Dialog ──────────────────────────────────────────────── */

QDialog {{
    background-color: {_COLORS['bg']};
}}

/* ─── Containers / Cards / Toolbars ───────────────────────── */

QWidget#toolbar_bar,
QWidget#control_bar,
QWidget#card_panel {{
    background-color: {_COLORS['bg_surface']};
    border: 1px solid {_COLORS['border']};
    border-radius: 8px;
    padding: 10px;
}}
"""

# Export colour values for programmatic use
COLORS = dict(_COLORS)
