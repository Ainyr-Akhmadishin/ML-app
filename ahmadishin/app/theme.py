from __future__ import annotations

ACCENT = "#3e5b46"
ACCENT_DARK = "#2f4736"
ACCENT_SOFT = "#e2e8da"
ACCENT_BORDER = "#c0cab4"

VIOLET = "#526d58"
VIOLET_SOFT = "#e6ece0"
VIOLET_BORDER = "#c5d0bc"

TEAL = "#4c7065"
TEAL_SOFT = "#e2ece8"
TEAL_BORDER = "#bfd1ca"

AMBER = "#9a6b35"
AMBER_SOFT = "#f4ead6"
AMBER_BORDER = "#e0cca6"

STYLESHEET = f"""
QWidget {{
    color: #2b342c;
    background: #f3efe4;
}}
QMainWindow, QDialog {{ background: #f3efe4; }}

QLabel {{ background: transparent; }}
QLabel#h1 {{ color: #1f2b22; }}
QLabel#h2 {{ color: #1f2b22; }}
QLabel#hint {{ color: #667062; }}
QLabel#muted {{ color: #757f70; }}
QLabel#section {{
    color: #1f2b22;
    font-weight: 700;
    padding-top: 2px;
}}
QLabel#fieldLabel {{ color: #465045; }}

/* Input Group: поле и его кнопка - один визуальный компонент */
QFrame#inputGroup {{
    background: #fcfaf3;
    border: 1px solid #cfd4c2;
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
    color: #25382a;
    border: none;
    border-left: 1px solid {ACCENT_BORDER};
    border-radius: 0 8px 8px 0;
    padding: 4px 14px;
    min-height: 34px;
    font-weight: 600;
}}
QFrame#inputGroup QPushButton:hover {{ background: #d4ddc9; }}
QFrame#inputGroup QPushButton:disabled {{ color: #9ea799; background: #edeae0; }}
QFrame#inputGroup:focus-within {{ border: 1px solid {ACCENT}; }}

/* ---------- спокойные бейджи ---------- */
QLabel#chip {{
    background: {ACCENT_SOFT};
    color: #2b4232;
    border: 1px solid {ACCENT_BORDER};
    border-radius: 12px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#chipTeal {{
    background: {TEAL_SOFT};
    color: #355249;
    border: 1px solid {TEAL_BORDER};
    border-radius: 12px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#chipAmber {{
    background: {AMBER_SOFT};
    color: #745026;
    border: 1px solid {AMBER_BORDER};
    border-radius: 12px;
    padding: 5px 14px;
    font-weight: 600;
}}
QLabel#pill {{
    background: {VIOLET_SOFT};
    color: #354c3b;
    border: 1px solid {VIOLET_BORDER};
    border-radius: 12px;
    padding: 5px 14px;
    font-weight: 600;
}}

/* ---------- карточки ---------- */
QFrame#card {{
    background: #fcfaf3;
    border: 1px solid #d4d9c9;
    border-radius: 12px;
}}
QFrame#tintCard {{
    background: #e9ede2;
    border: 1px solid #cbd2bf;
    border-radius: 12px;
}}

QGroupBox {{
    background: #fcfaf3;
    border: 1px solid #d4d9c9;
    border-radius: 12px;
    margin-top: 12px;
    padding: 14px 12px 8px 12px;
    font-weight: 700;
    color: #1f2b22;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 8px;
    background: #fcfaf3;
    color: {ACCENT_DARK};
}}

/* ---------- кнопки ---------- */
QPushButton {{
    background: {ACCENT};
    color: #fcfaf3;
    border: 1px solid {ACCENT};
    border-radius: 8px;
    padding: 8px 18px;
    min-height: 20px;
    font-weight: 600;
}}
QPushButton:hover {{ background: {ACCENT_DARK}; border-color: {ACCENT_DARK}; }}
QPushButton:pressed {{ background: #25382a; border-color: #25382a; }}
QPushButton:focus {{ border: 1px solid #25382a; }}
QPushButton:disabled {{ background: #dedcd0; border-color: #dedcd0; color: #949a8e; }}

QPushButton#secondary {{
    background: {VIOLET_SOFT};
    color: #2b4232;
    border: 1px solid {VIOLET_BORDER};
}}
QPushButton#secondary:hover {{ background: #d6dfd0; }}
QPushButton#secondary:pressed {{ background: #c5d1bc; }}
QPushButton#secondary:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#secondary:disabled {{
    background: #eeebe2; color: #9da498; border-color: #dcd9cd;
}}

QPushButton#subtle {{
    background: transparent;
    color: #354c3b;
    border: 1px solid transparent;
    padding: 7px 12px;
}}
QPushButton#subtle:hover {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT_BORDER};
}}
QPushButton#subtle:pressed {{ background: #d4ddc9; }}
QPushButton#subtle:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#subtle:disabled {{ color: #9da498; background: transparent; }}

QPushButton#ghost {{
    background: #fcfaf3;
    color: {ACCENT_DARK};
    border: 1px solid {ACCENT_BORDER};
}}
QPushButton#ghost:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#ghost:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: #25382a;
}}
QPushButton#ghost:pressed {{ background: #d4ddc9; }}
QPushButton#ghost:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#ghost:disabled {{
    background: #fcfaf3; color: #9da498; border-color: #e0ddd2;
}}

QPushButton#neutral {{
    background: #fcfaf3;
    color: #2b342c;
    border: 1px solid #c5cab8;
}}
QPushButton#neutral:hover {{ background: #edeae0; border-color: #aeb5a0; }}
QPushButton#neutral:pressed {{ background: #e3dfd2; }}
QPushButton#neutral:focus {{ border: 1px solid {ACCENT}; }}
QPushButton#neutral:disabled {{
    background: #fcfaf3; color: #9da498; border-color: #e0ddd2;
}}

QPushButton#danger {{
    background: #f7e8e3;
    color: #8f4230;
    border: 1px solid #dfc0b6;
}}
QPushButton#danger:hover {{ background: #f0d7cf; border-color: #cda395; }}
QPushButton#danger:pressed {{ background: #e6c5ba; }}
QPushButton#danger:focus {{ border: 1px solid #8f4230; }}
QPushButton#danger:disabled {{
    background: #fcfaf3; color: #cbb5ae; border-color: #e8deda;
}}

QToolButton {{
    background: #fcfaf3;
    color: #2b342c;
    border: 1px solid #c5cab8;
    border-radius: 8px;
    padding: 6px 10px;
    font-weight: 600;
}}
QToolButton:hover {{ background: #edeae0; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}

QPushButton#step {{
    background: #fcfaf3;
    color: {ACCENT_DARK};
    border: 1px solid {ACCENT_BORDER};
    border-radius: 13px;
    padding: 0;
    font-size: 15px;
    font-weight: 700;
}}
QPushButton#step:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#step:disabled {{ background: #f1eee5; color: #babfb1; border-color: #e0ddd2; }}

QPushButton#nav {{
    background: {ACCENT};
    color: #fcfaf3;
    font-size: 13px;
    border-radius: 10px;
}}
QPushButton#nav:hover {{ background: {ACCENT_DARK}; }}

/* ---------- поля ввода ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {{
    background: #fffdf8;
    border: 1px solid #c9ceb9;
    border-radius: 8px;
    padding: 6px 9px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #1f2b22;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QTextEdit:focus, QPlainTextEdit:focus {{
    border: 1px solid {ACCENT};
}}
QTextEdit, QPlainTextEdit {{ padding: 8px; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{
    background: #fcfaf3;
    border: 1px solid #c9ceb9;
    border-radius: 8px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #1f2b22;
    outline: none;
}}

/* ---------- таблицы ---------- */
QTableWidget {{
    background: #fcfaf3;
    border: 1px solid #d4d9c9;
    border-radius: 10px;
    gridline-color: #e8e5d9;
    selection-background-color: {ACCENT_SOFT};
    selection-color: #1f2b22;
    alternate-background-color: #f6f3ea;
}}
QHeaderView::section {{
    background: #e6eade;
    color: #2c4232;
    border: none;
    border-bottom: 1px solid #c8d0be;
    padding: 7px 9px;
    font-weight: 600;
}}
QTableCornerButton::section {{ background: #e6eade; border: none; }}

/* ---------- вкладки ---------- */
QTabWidget::pane {{
    border: 1px solid #d4d9c9;
    border-radius: 10px;
    background: #fcfaf3;
    margin-top: -1px;
}}
QTabBar::tab {{
    background: #e8e4d6;
    color: #556154;
    padding: 9px 20px;
    margin-right: 4px;
    border: 1px solid #d4d9c9;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}}
QTabBar::tab:selected {{
    color: #1f2b22;
    background: #fcfaf3;
    border: 1px solid #b8c1ac;
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{
    background: #f0ede2;
    color: {ACCENT_DARK};
}}

/* ---------- слайдер ---------- */
QSlider::groove:horizontal {{ height: 5px; background: #d8dccb; border-radius: 3px; }}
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
    border: 1px solid #c9ceb9;
    border-radius: 8px;
    text-align: center;
    background: #fcfaf3;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 7px; }}

/* ---------- прокрутка ---------- */
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #b8c0ab; border-radius: 5px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: #98a389; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #b8c0ab; border-radius: 5px; min-width: 32px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: #d4d9c9; }}

QStatusBar {{ color: #667062; }}
QMessageBox {{ background: #fcfaf3; }}
QToolTip {{
    background-color: #fcfaf3;
    color: #2b342c;
    border: 1px solid #c5cab8;
    padding: 4px 6px;
}}
"""


def heading(label, size: int, bold: bool = True) -> None:
    font = label.font()
    font.setPointSize(size)
    font.setBold(bold)
    label.setFont(font)