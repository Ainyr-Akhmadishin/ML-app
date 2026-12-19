

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ahmadishin.app.qt_bootstrap import configure_qt, ensure_platform

configure_qt()
ensure_platform()

from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import QApplication

from ahmadishin.app.main_window import MainWindow
from ahmadishin.app.theme import STYLESHEET


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Универсальное МО-приложение")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 9))



    app.setStyleSheet(STYLESHEET)

    palette = app.palette()
    palette.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipText, QColor("#1a2433"))
    palette.setColor(QPalette.Window, QColor("#f3f6fc"))
    palette.setColor(QPalette.WindowText, QColor("#1a2433"))
    palette.setColor(QPalette.Base, QColor("#ffffff"))
    palette.setColor(QPalette.Text, QColor("#1a2433"))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())