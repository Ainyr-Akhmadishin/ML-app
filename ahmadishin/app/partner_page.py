from __future__ import annotations

from pathlib import Path

import matplotlib
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QComboBox, QFrame, QGroupBox, QLabel,
                             QLineEdit, QPushButton, QStackedWidget, QWidget)

from .ui_loader import load_ui

ROOT = Path(__file__).resolve().parent.parent.parent
PARTNER_DB = ROOT / "data" / "partner.db"

TITLE_MAIN = "Решение задачи регрессии"
HINT_MAIN = "Датасет и две задачи регрессии"


class PartnerPage(QWidget):
    def __init__(self, on_home, state=None):
        super().__init__()
        load_ui("partner_page", self)
        self.state = state
        self.on_home = on_home
        self._partner_main = None
        self._window = None
        self._hooked = False

        self.stack = QStackedWidget()
        self.partnerLayout.addWidget(self.stack)

        self.btn_back.setObjectName("ghost")
        self.btn_back.setStyleSheet(
            "QPushButton { background: #ffffff; color: #1d4ed8;"
            " border: 1px solid #bfdbfe; border-radius: 8px;"
            " padding: 6px 14px; font-weight: 600; }"
            "QPushButton:hover { background: #dbeafe; }"
        )
        self.btn_back.clicked.connect(self._go_back)

        self.lbl_title.setStyleSheet("color: #12203c; font-weight: 700; font-size: 15px;")
        self.lbl_hint.setStyleSheet("color: #64748b;")
        self.partnerHost.setStyleSheet(
            "QFrame#partnerHost { background: transparent; border: none; }"
        )

        font = self.lbl_title.font()
        font.setPointSize(12)
        font.setBold(True)
        self.lbl_title.setFont(font)

        self.setStyleSheet("QWidget { background: #f3f6fc; }")

        self.lbl_title.setText(TITLE_MAIN)
        self.lbl_hint.setText(HINT_MAIN)

    def open_form(self) -> None:
        """Открывает форму: создаётся один раз, дальше переиспользуется."""
        if self.stack.count() == 0:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            try:
                self._build_main_form()
            finally:
                QApplication.restoreOverrideCursor()
        self.stack.setCurrentIndex(0)
        self._window.refresh_main_view()
        self._update_header()

    def _build_main_form(self) -> None:
        from musina import main as partner_main

        # её модуль переключает backend matplotlib — возвращаем Agg
        try:
            matplotlib.use("Agg", force=True)
        except Exception:
            pass

        self._partner_main = partner_main
        self._prepare_db(partner_main)
        self._install_hooks()

        window = partner_main.MainWindow(db_path=str(PARTNER_DB))
        self._window = window
        window.setWindowFlags(Qt.Widget)
        window.setMinimumSize(0, 0)
        self._relax_sizes(window.centralwidget)
        self.stack.addWidget(window)
        self.stack.setCurrentIndex(0)

    @staticmethod
    def _relax_sizes(root: QWidget) -> None:
        """Снимает жёсткие минимальные размеры её формы."""
        root.setMinimumSize(0, 0)
        for label in root.findChildren(QLabel):
            if label.minimumSizeHint().width() > 380:
                label.setWordWrap(True)
            label.setMinimumWidth(0)
        for cls in (QGroupBox, QFrame, QComboBox, QPushButton):
            for widget in root.findChildren(cls):
                widget.setMinimumWidth(0)
        for name in ("t1UserEdit", "t2UserEdit"):
            field = root.findChild(QLineEdit, name)
            if field is not None:
                field.setMinimumWidth(170)

    def _prepare_db(self, partner_main) -> None:
        """Импортирует датасет общей формы в её базу, если он изменился."""
        PARTNER_DB.parent.mkdir(parents=True, exist_ok=True)
        db = partner_main.DatabaseManager(str(PARTNER_DB))

        df = getattr(self.state, "df", None) if self.state is not None else None
        source = Path(getattr(self.state, "source_path", "") or "").name

        if df is None or getattr(df, "empty", True):
            db.has_dataset()
            return

        info = db.get_dataset_info() or {}
        same = (info.get("source_file") == source
                and int(info.get("raw_row_count") or 0) == len(df))
        if same:
            return

        from musina import ml_engine

        try:
            specs = ml_engine.infer_feature_specs(df)
            targets = ml_engine.pick_default_targets(specs)
            db.save_new_dataset(
                name=Path(source).stem,
                description_topic="Исследование факторов и прогнозирование "
                                  f"регрессионных показателей по набору «{Path(source).stem}»",
                source_file=source,
                delimiter=getattr(self.state, "separator", ",") or ",",
                df=df,
                feature_specs=specs,
                default_targets=targets,
            )
        except Exception:
            pass

    def _install_hooks(self) -> None:
        if self._hooked:
            return
        page = self
        partner_main = self._partner_main

        def embed(win, *args, **kwargs):
            if win.parent() is None:
                win.setParent(page)
            page._push(win)

        partner_main.TaskWindow.show = embed
        partner_main.DBViewerWindow.show = embed

        # набор задаёт общая форма, слепой поиск CSV отключаем
        partner_main.ml_engine.find_local_csv = lambda: None
        self._hooked = True

    def _push(self, widget) -> None:
        self.stack.addWidget(widget)
        self.stack.setCurrentWidget(widget)
        self._update_header()

    def _go_back(self) -> None:
        if self.stack.count() > 1:
            current = self.stack.currentWidget()
            try:
                current.close()
            except Exception:
                pass
            self.stack.removeWidget(current)
            current.setParent(None)
            current.deleteLater()
            self.stack.setCurrentIndex(0)
            if self._window is not None:
                self._window.refresh_main_view()
            self._update_header()
        else:
            self.on_home()

    def _update_header(self) -> None:
        nested = self.stack.count() > 1
        self.btn_back.setText("Назад" if nested else "На главную")
        if nested:
            current = self.stack.currentWidget()
            title = (current.windowTitle() or "").strip()
            if not title:
                parent = current.parent()
                while parent is not None and not title:
                    title = (parent.windowTitle() or "").strip()
                    parent = parent.parent()
            self.lbl_title.setText(title or TITLE_MAIN)
            self.lbl_hint.setText("")
        else:
            self.lbl_title.setText(TITLE_MAIN)
            self.lbl_hint.setText(HINT_MAIN)