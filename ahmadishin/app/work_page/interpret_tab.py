"""Вкладка «Интерпретация»: сохранённая модель, важность признаков, выводы."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtWidgets import QMessageBox, QTableWidgetItem

from ..core import plots
from ..core.ml import factor_importance

from .constants import STRONG_SHARE, WEAK_SHARE


class InterpretTabMixin:
    def show_saved_model(self) -> None:
        model_id = self.cmb_interp_model.currentData()
        if model_id is None:
            self.tbl_interp_weights.setRowCount(0)
            self.txt_conclusion.clear()
            return
        record = self.state.db.load_model(model_id)
        if not record:
            self.tbl_interp_weights.setRowCount(0)
            self.txt_conclusion.clear()
            return

        coefs = record["coefs"]
        importance = self._importance_for(record)
        is_tree = self._is_tree_type(record.get("model_type"))

        table = self.tbl_interp_weights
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

        self.txt_conclusion.setPlainText(
            self._saved_conclusion(record, importance))

    def build_group_chart(self) -> None:
        """Среднее цели по категориям выбранного признака."""
        state = self.state
        if state.df is None or state.df.empty:
            QMessageBox.warning(self, "График", "Сначала загрузите данные.")
            return
        feature = self.cmb_group_feature.currentText()
        target = state.target
        if not feature:
            QMessageBox.warning(self, "График", "Выберите признак.")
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

    def _saved_conclusion(self, record: dict, importance: pd.DataFrame) -> str:
        test = self._part_metrics(record, "test")
        lines = []
        details = []
        if record.get("encoder"):
            details.append(f"кодирование {record['encoder']}")
        if record.get("scaler"):
            details.append(f"масштабирование {record['scaler']}")
        if details:
            lines.append("Подготовка: " + "; ".join(details))

        classification = self._is_classification(record)
        if test and classification:
            block = (f"Тест: Accuracy {float(test.get('Accuracy', 0)):.4f} · "
                     f"Precision {float(test.get('Precision', 0)):.4f} · "
                     f"Recall {float(test.get('Recall', 0)):.4f} · "
                     f"F1 {float(test.get('F1', 0)):.4f}")
            if record.get("imbalanced"):
                block += " · дисбаланс классов: accuracy не применять"
            lines.append(block)
        elif test:
            explained = ""
            if test.get("R²") is not None:
                explained = f" ({float(test['R²']) * 100:.0f} % разброса)"

            def num(key: str) -> str:
                value = float(test.get(key, float("nan")))
                return f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"

            lines.append(
                f"Тест: R² = {float(test.get('R²', float('nan'))):.4f}{explained} · "
                f"MAE = {num('MAE')} · MSE = {num('MSE')}")

        if importance is None or len(importance) == 0:
            return "\n".join(lines)

        def names(frame: pd.DataFrame, limit: int = 3,
                  with_dir: bool = False) -> str:
            if 0 < len(frame) - limit <= 1:
                limit += 1
            items = []
            for _, row in frame.head(limit).iterrows():
                text = f"{row['Фактор']} - {float(row['Вклад, %']):.1f} %"
                direction = str(row["Направление"])
                if with_dir and direction not in ("по-разному", "-"):
                    text += f", {direction}"
                items.append(text)
            rest = len(frame) - len(items)
            if rest > 0:
                items.append(f"и ещё {rest}")
            return "; ".join(items)

        share = importance["Вклад, %"]
        strong = importance[share >= STRONG_SHARE]
        moderate = importance[(share >= WEAK_SHARE) & (share < STRONG_SHARE)]
        weak = importance[share < WEAK_SHARE]
        mixed = importance[importance["Направление"] == "по-разному"]

        lines.append("")
        lines.append("Влияние факторов:")
        if len(strong):
            lines.append(f"  Сильнее всего: {names(strong, 3, True)}")
        if len(moderate):
            lines.append(f"  Заметно: {names(moderate, 3, True)}")
        if len(weak):
            lines.append(f"  Почти не влияют (в сумме "
                         f"{float(share[share < WEAK_SHARE].sum()):.1f} %, "
                         f"факторов: {len(weak)}): {names(weak, 3)}")
        if len(mixed):
            lines.append("  Категориальные факторы влияют по-разному: одни "
                         "категории повышают прогноз, другие снижают.")
        lines.append("  Это связь внутри модели, а не доказанная причина.")
        if (not self._is_tree_type(record.get("model_type"))
                and record.get("scaler") == "Без масштабирования"):
            lines.append("  Без масштабирования коэффициенты признаков разного "
                         "масштаба несопоставимы.")
        return "\n".join(lines)
