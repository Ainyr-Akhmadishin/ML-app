from __future__ import annotations

from pathlib import Path

from PyQt5 import uic
from PyQt5.QtWidgets import QWidget

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def load_ui(name: str, base: QWidget) -> QWidget:
    uic.loadUi(str(UI_DIR / f"{name}.ui"), base)
    return base