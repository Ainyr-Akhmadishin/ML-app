from __future__ import annotations

from pathlib import Path

import pandas as pd
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QWidget

from .ui_loader import load_ui
from .core.ml import split_columns, target_columns

ENCODINGS = ("auto", "utf-8", "utf-8-sig", "cp1251")
SEPARATORS = ("авто", ";", ",", "\t", "|")
TASK_TYPES = ("Регрессия", "Классификация")

LEAK_KEYWORDS = ("value_price_usd", "sale_price_usd", "child_min_price",
                 "child_max_price", "child_count")
PREFERRED_TARGETS = ("price_usd", "loves_count", "price", "target", "y")


def read_csv_smart(path: str, separator: str, encoding: str) -> tuple[pd.DataFrame, str, str]:
    """Читает CSV, при «авто» перебирает разделители и кодировки."""
    enc = None if encoding == "auto" else encoding
    candidates = [enc] if enc else ["utf-8-sig", "cp1251", "utf-8"]

    if separator != "авто":
        last_error: Exception | None = None
        for enc_try in candidates:
            try:
                return pd.read_csv(path, sep=separator, encoding=enc_try), separator, enc_try
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError(f"Не удалось прочитать файл: {last_error}")

    fallback: tuple[pd.DataFrame, str, str] | None = None
    for enc_try in candidates:
        for sep in (";", ",", "\t", "|"):
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc_try)
            except Exception:
                continue
            if df.shape[1] > 1:
                return df, sep, enc_try
            if fallback is None:
                fallback = (df, sep, enc_try)
    if fallback is None:
        raise ValueError("Не удалось определить формат файла.")
    return fallback


def guess_target(columns: list[str], df: pd.DataFrame) -> str:
    lowered = {c.lower(): c for c in columns}
    for name in PREFERRED_TARGETS:
        if name in lowered:
            return lowered[name]
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    clean = [c for c in numeric if not any(k in c.lower() for k in LEAK_KEYWORDS)]
    pool = clean or numeric or columns
    return pool[-1] if pool else ""


def guess_second_target(columns: list[str], df: pd.DataFrame, first: str) -> str:
    """Вторая цель: колонка без суффикса _id и без утечек."""
    if not columns:
        return first

    def is_id(name: str) -> bool:
        low = name.lower()
        return low == "id" or low.endswith("_id") or low.startswith("id_")

    pool = [c for c in columns
            if c != first and not is_id(c)
            and not any(k in c.lower() for k in LEAK_KEYWORDS)]
    if not pool:
        pool = [c for c in columns if c != first] or [first]
    pool.sort(key=lambda c: df[c].nunique(), reverse=True)
    return pool[0] if pool else first


class HomePage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.state = window.state
        load_ui("home_page", self)

        for widget in (self.headerCard, self.themeCard, self.navCard):
            widget.setObjectName("card")
            widget.style().unpolish(widget)
            widget.style().polish(widget)

        for label in (self.lbl_theme, self.lbl_tasks):
            label.setObjectName("h1")
            self._make_heading(label, 12)

        self.lbl_status.setObjectName("hint")
        self.btn_work.setObjectName("nav")
        self.btn_partner.setObjectName("nav")

        self.cmb_sep.addItems(SEPARATORS)
        self.cmb_enc.addItems(ENCODINGS)
        self.cmb_sep.setFixedWidth(90)
        self.cmb_enc.setFixedWidth(120)

        self.btn_load.clicked.connect(self._load_dialog)
        self.btn_work.clicked.connect(self.window.go_work)
        self.btn_partner.clicked.connect(self.window.go_partner)
        self.btn_test.clicked.connect(self.window.go_model_test)
        self.cmb_target1.currentTextChanged.connect(self._on_target_changed)
        self.cmb_type1.currentTextChanged.connect(
            lambda _t: self._on_task_type_changed(self.cmb_type1, self.cmb_target1))
        self.cmb_type2.currentTextChanged.connect(
            lambda _t: self._on_task_type_changed(self.cmb_type2, self.cmb_target2))

    @staticmethod
    def _make_heading(label, size: int) -> None:
        font = label.font()
        font.setPointSize(size)
        font.setBold(True)
        label.setFont(font)

    def _load_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите CSV-файл", str(Path.home()),
            "CSV файлы (*.csv);;Все файлы (*.*)",
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str) -> None:
        try:
            df, sep, enc = read_csv_smart(path, self.cmb_sep.currentText(),
                                          self.cmb_enc.currentText())
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка чтения файла", str(exc))
            return
        if df.empty:
            QMessageBox.warning(self, "Пустой файл", "В файле нет строк с данными.")
            return

        self.state.reset(df, path, sep, enc)
        self.window._saved = None

        columns = [str(c) for c in df.columns]
        self.numeric_columns, self.categorical_columns = split_columns(df)
        for combo, primary in ((self.cmb_type1, True), (self.cmb_type2, False)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(TASK_TYPES)
            numeric, categorical = self.numeric_columns, self.categorical_columns
            idx = combo.findText("Регрессия") if len(numeric) >= len(categorical) \
                else combo.findText("Классификация")
            if idx < 0:
                idx = 0
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        self._refill_targets(self.cmb_target1, self.cmb_type1, df, primary=True)
        self._refill_targets(self.cmb_target2, self.cmb_type2, df, primary=False)

        target = self.cmb_target1.currentText()
        self.state.target = target
        self.state.task_type = self.cmb_type1.currentText()

        t2 = self.cmb_target2.currentText()
        self.ed_task1.setText("Прогнозирование цены товара (price_usd)" if target == "price_usd" else (
            f"Прогнозирование {target}" if target else "Задача 1"))
        self.ed_task2.setText("Прогнозирование покупательского спроса (loves_count)" if t2 == "loves_count" else (
            f"Прогнозирование {t2}" if t2 else "Задача 2"))

        if not self.txt_description.toPlainText().strip():
            self.txt_description.setPlainText(
                f"Датасет {Path(path).name} ({len(df)} строк, {df.shape[1]} признаков). "
                f"Числовых факторов: {len(self.numeric_columns)}, "
                f"категориальных: {len(self.categorical_columns)}."
            )

        self.lbl_status.setText(
            f"Загружено {len(df)} строк · {df.shape[1]} колонок · "
            f"числовых: {len(self.numeric_columns)} · "
            f"категориальных: {len(self.categorical_columns)}")
        self.lbl_status.setStyleSheet("color: #4a7c59; font-weight: 600;")

    def _refill_targets(self, target_combo, type_combo, df: pd.DataFrame,
                        primary: bool) -> None:
        """Заполняет цели по типу задачи.

        Классификация - категориальные столбцы и числовые с малым числом
        уникальных значений (бинарные 0/1 в том числе).
        """
        task = type_combo.currentText() or "Регрессия"
        candidates = target_columns(df, task)
        current = target_combo.currentText()
        target_combo.blockSignals(True)
        target_combo.clear()
        target_combo.addItems(candidates)
        target_combo.blockSignals(False)
        if current in candidates:
            target_combo.setCurrentText(current)
        elif candidates:
            guessed = (guess_target(candidates, df) if primary
                       else candidates[0])
            target_combo.setCurrentText(guessed)

    def _on_task_type_changed(self, combo_type, combo_target) -> None:
        df = self.state.df
        if df is not None:
            self._refill_targets(combo_target, combo_type, df,
                                 primary=combo_target is self.cmb_target1)
        if combo_target is self.cmb_target1:
            self.state.task_type = combo_type.currentText()
            self.state.target = combo_target.currentText()

    def _on_target_changed(self, text: str) -> None:
        self.state.target = text

    def save(self) -> bool:
        state = self.state
        if not state.has_data:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите CSV-файл.")
            return False

        description = self.txt_description.toPlainText().strip()
        name = self.ed_task1.text().strip() or "Задача 1"
        target = self.cmb_target1.currentText() or state.target
        state.task_type = self.cmb_type1.currentText() or state.task_type

        signature = (state.source_path, description, name, target,
                     self.ed_task2.text().strip(), self.cmb_target2.currentText())
        if state.dataset_id is not None and self.window._saved == signature:
            return True

        state.description = description
        state.dataset_id = state.db.save_dataset(
            state.df, state.source_path, description, state.separator, state.encoding,
        )
        state.task_name = name
        state.target = target or state.target
        state.task_id = state.db.save_task(state.dataset_id, name, state.target, description)

        name2 = self.ed_task2.text().strip()
        target2 = self.cmb_target2.currentText()
        if name2 and target2:
            state.db.save_task(state.dataset_id, name2, target2, description)

        self.window._saved = signature
        return True