"""Вкладка «Интерпретация»: сохранённая модель, важность признаков, выводы."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtWidgets import QHeaderView, QMessageBox, QTableWidgetItem

from ..core import plots
from ..core.ml import (
    CLASS_BINARY_METRICS, CLASS_MULTI_METRICS, CLASS_COUNT_METRICS,
    factor_importance
)



class InterpretTabMixin:
    def show_saved_model(self) -> None:
        model_id = self.cmb_interp_model.currentData()
        if model_id is None:
            self.tbl_interp_weights.setRowCount(0)
            self._fill_interp_metrics(None)
            return
        record = self.state.db.load_model(model_id)
        if not record:
            self.tbl_interp_weights.setRowCount(0)
            self._fill_interp_metrics(None)
            return

        coefs = record["coefs"]
        importance = self._importance_for(record)
        is_tree = self._is_tree_type(record.get("model_type"))

        table = self.tbl_interp_weights
        if table.columnCount() != 4:
            table.setColumnCount(4)
            table.setHorizontalHeaderLabels(
                ["Фактор", "Коэффициент", "Вклад, %", "Направление"])
        table.setHorizontalHeaderItem(
            1, QTableWidgetItem("Важность" if is_tree else "Коэффициент"))
        table.setRowCount(len(importance))
        for r, row in importance.iterrows():
            factor = str(row["Фактор"])
            item = QTableWidgetItem(factor)
            item.setToolTip(factor)
            table.setItem(r, 0, item)
            table.setItem(r, 1, QTableWidgetItem(f"{float(row['Коэффициент']):.4f}"))
            table.setItem(r, 2, QTableWidgetItem(f"{float(row['Вклад, %']):.2f}"))
            hint = str(row["Направление"])
            cell = QTableWidgetItem(hint)
            if hint == "по-разному":
                cell.setToolTip("Разные категории повышают и снижают прогноз "
                                "относительно базовой категории (One-Hot)")
            elif hint == "-":
                cell.setToolTip("Для дерева направление связи не определяется")
            table.setItem(r, 3, cell)

        self._fill_interp_metrics(record)

    def _fill_interp_metrics(self, record: dict | None) -> None:
        """Все метрики выбранной модели: Train / Валидация / Test / 95 % ДИ.

        Показываются целиком без переключателя, чтобы их было видно при
        проверке гипотез. Колонки зависят от типа модели: у классификации
        берутся все метрики (binary/multi), у регрессии - R²/MAE/MSE.
        """
        table = self.tbl_interp_metrics
        if not record:
            table.setRowCount(0)
            table.setColumnCount(0)
            return
        classification = self._is_classification(record)
        if classification:
            names = (CLASS_BINARY_METRICS
                     if bool(record.get("binary", True))
                     else CLASS_MULTI_METRICS)
        else:
            names = ("R²", "MAE", "MSE")
        headers = ["Метрика", "Train", "Валидация", "Test", "95 % ДИ (test)"]
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(names))
        ci = record.get("ci") or {}
        for r, metric in enumerate(names):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c, part in enumerate(("train", "val", "test"), start=1):
                value = self._part_metrics(record, part).get(metric)
                if value is None:
                    text = "-"
                elif metric in CLASS_COUNT_METRICS:
                    text = f"{int(round(float(value)))}"
                elif metric == "Coverage":
                    text = f"{float(value) * 100:.1f} %"
                else:
                    text = f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
            bounds = ci.get(metric)
            if metric in CLASS_COUNT_METRICS or metric == "Coverage":
                bounds = None
            table.setItem(r, 4, QTableWidgetItem(
                "-" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))
            if metric == "Accuracy" and record.get("imbalanced"):
                cell = table.item(r, 0)
                if cell is not None:
                    cell.setToolTip("При дисбалансе классов accuracy вводит "
                                    "в заблуждение - используйте F1/Recall.")
        header = table.horizontalHeader()
        for column in range(table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)

    def build_group_chart(self) -> None:
        """Среднее цели по категориям выбранного признака."""
        state = self.state
        if state.df is None or state.df.empty:
            QMessageBox.warning(self, "График", "Сначала загрузите данные.")
            return
        feature = self.cmb_group_feature.currentText()
        target = state.target
        if not feature:
            QMessageBox.warning(self, "График",
                                "Нет факторов, по которым можно построить график.")
            return
        if not target:
            QMessageBox.warning(self, "График", "Сначала задайте цель.")
            return
        if feature == target:
            QMessageBox.warning(self, "График",
                                "Выберите признак, отличный от цели.")
            return
        parts = self._feature_groups(state.df[feature])
        try:
            data = plots.group_means(state.df.assign(**{feature: parts}),
                                     feature, target)
        except Exception as exc:
            QMessageBox.warning(self, "График", str(exc))
            return
        self.interp_gallery.show_single(
            data, f"Среднее «{target}» по категориям «{feature}»")

    @staticmethod
    def _feature_groups(series: pd.Series) -> pd.Series:
        """Числа -> интервалы, текст остаётся категориями.

        Доля числовых значений считается по непустым: pandas из текстовой
        колонки возвращает одни NaN, из-за чего она ошибочно выглядела бы
        числовой. Встречающийся среди чисел текст («Unknown») сохраняется
        отдельной категорией, а не растворяется в интервалах.
        """
        filled = int(series.notna().sum())
        if not filled:
            return series
        numeric = pd.to_numeric(series, errors="coerce")
        unique = int(numeric.nunique())
        if unique < 15:
            return series
        try:
            bins = pd.qcut(numeric, q=min(8, max(2, unique)), duplicates="drop")
        except (ValueError, TypeError):
            return series
        labels = bins.astype(object)
        labels[numeric.isna() & series.isna()] = None
        text = numeric.isna() & series.notna()
        labels[text] = series[text].astype(str)
        return labels

    @staticmethod
    def _is_tree_type(model_type: str) -> bool:
        return "Дерево" in str(model_type)

    def _importance_for(self, record: dict) -> pd.DataFrame:
        """Сводит веса модели к исходным факторам (для таблицы и вывода)."""
        columns = ([str(c) for c in self.state.df.columns]
                   if self.state.df is not None else [])
        signed = not self._is_tree_type(record.get("model_type"))
        return factor_importance(pd.DataFrame(record.get("coefs") or []),
                                 columns, signed=signed)
