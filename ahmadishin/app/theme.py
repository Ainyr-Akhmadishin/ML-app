"""Панель стилей приложения."""

from __future__ import annotations

ACCENT = "#7c3aed"
ACCENT_DARK = "#6d28d9"
ACCENT_SOFT = "#ede9fe"
ACCENT_BORDER = "#ddd6fe"

VIOLET = "#7c3aed"
VIOLET_SOFT = "#ede9fe"
VIOLET_BORDER = "#ddd6fe"

TEAL = "#0d9488"
TEAL_SOFT = "#ccfbf1"
TEAL_BORDER = "#99f6e4"

AMBER = "#d97706"
AMBER_SOFT = "#fef3c7"
AMBER_BORDER = "#fde68a"

STYLESHEET = f"""
QWidget {{
    color: #1a2433;
    background: #f3f6fc;
}}
QMainWindow, QDialog {{ background: #f3f6fc; }}

QLabel {{ background: transparent; }}
QLabel#h1 {{ color: #12203c; }}
QLabel#h2 {{ color: #12203c; }}
QLabel#hint {{ color: #6b7a90; }}
QLabel#muted {{ color: #7b8aa5; }}
QLabel#section {{
    color: #12203c;
    font-weight: 700;
    padding-top: 2px;
}}
QLabel#fieldLabel {{ color: #4a5568; }}

/* Input Group: поле и его кнопка — один визуальный компонент */
QFrame#inputGroup {{
    background: #ffffff;
    border: 1px solid #d3def2;
    border-radius: 8px;
    min-height: 40px;
}}
QFrame#inputGroup QComboBox, QFrame#inputGroup QLineEdit,
QFrame#inputGroup QSpinBox, QFrame#inputGroup QDoubleSpinBox {{
    border: none;
    background: transparent;
    border-radius: 8px 0 0 8px;
    padding: 4px 9px;
    min-height: 30px;
}}
QFrame#inputGroup QPushButton {{
    background: {ACCENT_SOFT};
    color: #4c1d95;
    border: none;
    border-left: 1px solid {ACCENT_BORDER};
    border-radius: 0 8px 8px 0;
    padding: 4px 14px;
    min-height: 34px;
    font-weight: 600;
}}
QFrame#inputGroup QPushButton:hover {{ background: #ddd6fe; }}
QFrame#inputGroup QPushButton:disabled {{ color: #a9b3c4; background: #f1f4fa; }}
QFrame#inputGroup:focus-within {{ border: 1px solid {ACCENT}; }}

/* ---------- цветные «пилюли» ---------- */
QLabel#chip {{
    background: {ACCENT_SOFT};
    color: #5b21b6;
    border: 1px solid {ACCENT_BORDER};
    border-radius: 13px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#chipTeal {{
    background: {TEAL_SOFT};
    color: #0f766e;
    border: 1px solid {TEAL_BORDER};
    border-radius: 13px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#chipAmber {{
    background: {AMBER_SOFT};
    color: #b45309;
    border: 1px solid {AMBER_BORDER};
    border-radius: 13px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#pill {{
    background: {VIOLET_SOFT};
    color: #5b21b6;
    border: 1px solid {VIOLET_BORDER};
    border-radius: 13px;
    padding: 5px 14px;
    font-weight: 600;
}}

/* ---------- карточки ---------- */
QFrame#card {{
    background: #ffffff;
    border: 1px solid #e3eaf6;
    border-radius: 12px;
}}
QFrame#tintCard {{
    background: #eef4ff;
    border: 1px solid #d6e4ff;
    border-radius: 12px;
}}

QGroupBox {{
    background: #ffffff;
    border: 1px solid #e3eaf6;
    border-radius: 12px;
    margin-top: 12px;
    padding: 14px 12px 8px 12px;
    font-weight: 700;
    color: #12203c;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 8px;
    background: #ffffff;
    color: {ACCENT_DARK};
}}

/* ---------- аккордеон (прогрессивное раскрытие) ---------- */
QToolBox {{ border: none; background: transparent; }}
QToolBox::tab {{
    background: #ffffff;
    color: #3d4a5c;
    border: 1px solid #e3eaf6;
    border-radius: 9px;
    padding: 10px 14px;
    margin-top: 4px;
    min-height: 36px;
    font-weight: 600;
}}
QToolBox::tab:selected {{
    color: {ACCENT_DARK};
    background: {ACCENT_SOFT};
    border-color: {ACCENT_BORDER};
}}
QToolBox::tab:hover:!selected {{ background: #f7faff; }}
QToolBox > QWidget {{ background: transparent; }}

/* ---------- кнопки ---------- */
QPushButton {{
    background: {ACCENT};
    color: #ffffff;
    border: 1px solid {ACCENT};
    border-radius: 8px;
    padding: 8px 18px;
    min-height: 20px;
    font-weight: 600;
}}
QPushButton:hover {{ background: {ACCENT_DARK}; border-color: {ACCENT_DARK}; }}
QPushButton:pressed {{ background: #6d28d9; border-color: #6d28d9; }}
QPushButton:focus {{ border: 1px solid #4c1d95; }}
QPushButton:disabled {{ background: #dbe2ee; border-color: #dbe2ee; color: #9aa6b8; }}

QPushButton#secondary {{
    background: {VIOLET_SOFT};
    color: #5b21b6;
    border: 1px solid {VIOLET_BORDER};
}}
QPushButton#secondary:hover {{ background: #ddd6fe; }}
QPushButton#secondary:pressed {{ background: #c4b5fd; }}
QPushButton#secondary:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#secondary:disabled {{
    background: #f1f4fa; color: #a9b3c4; border-color: #e3eaf6;
}}

/* Тихое третичное действие: без заливки, чтобы не спорить с главным */
QPushButton#subtle {{
    background: transparent;
    color: #5b21b6;
    border: 1px solid transparent;
    padding: 7px 12px;
}}
QPushButton#subtle:hover {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT_BORDER};
}}
QPushButton#subtle:pressed {{ background: #ddd6fe; }}
QPushButton#subtle:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#subtle:disabled {{ color: #a9b3c4; background: transparent; }}

QPushButton#ghost {{
    background: #ffffff;
    color: {ACCENT_DARK};
    border: 1px solid {ACCENT_BORDER};
}}
QPushButton#ghost:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#ghost:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: #4c1d95;
}}
QPushButton#ghost:pressed {{ background: #ddd6fe; }}
QPushButton#ghost:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#ghost:disabled {{
    background: #ffffff; color: #a9b3c4; border-color: #e6ecf8;
}}

QPushButton#neutral {{
    background: #ffffff;
    color: #1a2433;
    border: 1px solid #cbd5e1;
}}
QPushButton#neutral:hover {{ background: #f1f5f9; border-color: #b6c2d4; }}
QPushButton#neutral:pressed {{ background: #e7edf6; }}
QPushButton#neutral:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#neutral:disabled {{
    background: #ffffff; color: #9aa6b8; border-color: #e2e8f0;
}}

QPushButton#danger {{
    background: #fff1f2;
    color: #b91c1c;
    border: 1px solid #fecdd3;
}}
QPushButton#danger:hover {{ background: #ffe4e6; border-color: #fda4af; }}
QPushButton#danger:pressed {{ background: #fecdd3; }}
QPushButton#danger:focus {{ border: 1px solid #b91c1c; }}
QPushButton#danger:disabled {{
    background: #ffffff; color: #d8a3a3; border-color: #f6e3e3;
}}

QToolButton {{
    background: #ffffff;
    color: #1a2433;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 10px;
    font-weight: 600;
}}
QToolButton:hover {{ background: #f1f5f9; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}

QPushButton#step {{
    background: #ffffff;
    color: {ACCENT_DARK};
    border: 1px solid {ACCENT_BORDER};
    border-radius: 13px;
    padding: 0;
    font-size: 15px;
    font-weight: 700;
}}
QPushButton#step:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#step:disabled {{ background: #f4f7fd; color: #c3cddd; border-color: #e6ecf8; }}

QPushButton#nav {{
    background: {ACCENT};
    font-size: 13px;
    border-radius: 10px;
}}
QPushButton#nav:hover {{ background: {ACCENT_DARK}; }}

/* ---------- поля ввода ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {{
    background: #ffffff;
    border: 1px solid #d3def2;
    border-radius: 8px;
    padding: 6px 9px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #12203c;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QTextEdit:focus, QPlainTextEdit:focus {{
    border: 1px solid {ACCENT};
}}
QTextEdit, QPlainTextEdit {{ padding: 8px; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{
    background: #ffffff;
    border: 1px solid #d3def2;
    border-radius: 8px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #12203c;
    outline: none;
}}

/* ---------- таблицы ---------- */
QTableWidget {{
    background: #ffffff;
    border: 1px solid #e3eaf6;
    border-radius: 10px;
    gridline-color: #eef3fb;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #12203c;
    alternate-background-color: #f7faff;
}}
QHeaderView::section {{
    background: #f1ecfe;
    color: #5b21b6;
    border: none;
    border-bottom: 1px solid #ddd6fe;
    padding: 7px 9px;
    font-weight: 600;
}}
QTableCornerButton::section {{ background: #f1ecfe; border: none; }}

/* ---------- вкладки ---------- */
QTabWidget::pane {{
    border: 1px solid #e3eaf6;
    border-radius: 12px;
    background: #ffffff;
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: #64748b;
    padding: 10px 20px;
    margin-right: 4px;
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    border-radius: 9px;
}}
QTabBar::tab:selected {{
    color: {ACCENT_DARK};
    background: {ACCENT_SOFT};
    border-color: {ACCENT_BORDER};
    font-weight: 600;
}}
QTabBar::tab:hover:!selected {{
    background: #f5f8ff;
    color: {ACCENT_DARK};
}}

/* ---------- слайдер ---------- */
QSlider::groove:horizontal {{ height: 5px; background: #dde6f7; border-radius: 3px; }}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: {ACCENT};
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_DARK}; }}

QProgressBar {{
    border: 1px solid #d3def2;
    border-radius: 8px;
    text-align: center;
    background: #ffffff;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 7px; }}

/* ---------- прокрутка ---------- */
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #bccbe4; border-radius: 5px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: #9fb2d4; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #bccbe4; border-radius: 5px; min-width: 32px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: #dbe6f8; }}

QStatusBar {{ color: #64748b; }}
QMessageBox {{ background: #ffffff; }}
"""


def heading(label, size: int, bold: bool = True) -> None:
    """Шрифт заголовка задаётся кодом — размер не рассогласуется с layout."""
    font = label.font()
    font.setPointSize(size)
    font.setBold(bold)
    label.setFont(font)