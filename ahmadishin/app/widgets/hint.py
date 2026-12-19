from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QLabel


class HintLabel(QLabel):

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setTextFormat(Qt.RichText)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.NoTextInteraction)
        self.setStyleSheet(
            "QLabel { background: #ffffff; color: #1a2433;"
            " border: 1px solid #cbd5e1; border-radius: 4px;"
            " padding: 6px 8px; }")
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.Window, QColor("#ffffff"))
        palette.setColor(QPalette.WindowText, QColor("#1a2433"))
        palette.setColor(QPalette.Base, QColor("#ffffff"))
        palette.setColor(QPalette.Text, QColor("#1a2433"))
        self.setPalette(palette)


def show_html_hint(owner, anchor, pos, html: str, max_width: int = 520) -> None:
    old = getattr(owner, "_html_hint", None)
    if old is not None:
        old.hide()
        old.deleteLater()
    label = HintLabel(html)
    label.setParent(owner, Qt.ToolTip)
    label.setAttribute(Qt.WA_ShowWithoutActivating, True)
    label.setMaximumWidth(max_width)
    label.adjustSize()
    x, y = pos.x() + 16, pos.y() + 18
    screen = QApplication.screenAt(pos)
    if screen is not None:
        geo = screen.availableGeometry()
        if x + label.width() > geo.right():
            x = max(geo.left(), pos.x() - label.width() - 12)
        if y + label.height() > geo.bottom():
            y = max(geo.top(), pos.y() - label.height() - 12)
    label.move(x, y)
    label.show()
    label.raise_()
    owner._html_hint = label


def hide_html_hint(owner) -> None:
    old = getattr(owner, "_html_hint", None)
    if old is not None:
        old.hide()
        old.deleteLater()
        owner._html_hint = None
