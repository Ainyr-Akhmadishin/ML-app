from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import QMainWindow, QMessageBox, QStackedWidget

from .db import Database
from .home_page import HomePage
from .model_test_page import ModelTestPage
from .partner_page import PartnerPage
from .state import AppState
from .theme import STYLESHEET
from .work_page import WorkPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Универсальный анализ данных и машинное обучение")
        self.resize(1440, 900)

        root = Path(__file__).resolve().parent.parent.parent
        self.state = AppState(db=Database(root / "data" / "app_old.db"))
        self._saved = None

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.home = HomePage(self)
        self.work = WorkPage(self.state, self._go_home)
        self.partner = PartnerPage(self._go_home, self.state)
        self.model_test = ModelTestPage(self.state, self._go_home)

        self.stack.addWidget(self.home)
        self.stack.addWidget(self.work)
        self.stack.addWidget(self.partner)
        self.stack.addWidget(self.model_test)

        self.home.setStyleSheet(STYLESHEET)
        self.work.setStyleSheet(STYLESHEET)
        self.model_test.setStyleSheet(STYLESHEET)

    def go_work(self) -> None:
        if not self.state.has_data:
            QMessageBox.information(self, "Нет данных",
                                    "Сначала загрузите CSV-файл на общей форме.")
            return
        if not self.home.save():
            return
        self.work.refresh()
        self.stack.setCurrentWidget(self.work)

    def go_partner(self) -> None:
        self.partner.open_form()
        self.stack.setCurrentWidget(self.partner)

    def go_model_test(self) -> None:
        self.model_test.refresh()
        self.stack.setCurrentWidget(self.model_test)

    def _go_home(self) -> None:
        self.stack.setCurrentWidget(self.home)