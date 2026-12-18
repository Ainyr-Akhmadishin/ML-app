"""Вкладки «Данные» и «ИАД»: таблицы датасета, графики, дисбаланс классов."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox

from ..core import plots
from ..core.plots import ANALYSIS_CHARTS
from ..core.ml import (
    correlations, describe, detect_kind, quality_report, class_balance
)

from .helpers import _clean_factors, _fill_table


class DatasetTabMixin:
    def _reset_task_state(self) -> None:
        """Полностью очищает состояние этапов «Факторы/Модель/Оценка»."""
        self._factors_loaded = False
        self._auto_chosen = []
        self._base_df = None
        self._base_factors = []
        self._encoded_groups = {}
        self._encoded_label = ""
        self._expanded_groups = set()
        self._cv_results = []
        self._session_models = []
        self._prep_history = []
        self._prep_log = []
        self._fill_selected = None
        self._model_result = None
        self._coef_result = None
        self._eval_threshold_value = None
        self._eval_locked = False
        # Исходные данные: подготовка (удалённые столбцы/строки, пропуски)
        # отменяется, чтобы факторы новой цели были в полном наборе.
        if self.state.raw_df is not None:
            self.state.df = self.state.raw_df.copy()
        self.state.factors = []
        self.ed_model_name.clear()
        self._reset_table(self.tbl_metrics)
        self._reset_table(self.tbl_confusion)
        self._reset_table(self.tbl_predictions)
        # У таблицы вкладов факторов сохраняем заголовки и ширины колонок:
        # очищаем только строки, иначе после сброса она остаётся без колонок
        # и выглядит пустым прямоугольником.
        self.tbl_interp_weights.setRowCount(0)
        self._reset_table(self.tbl_interp_metrics)
        # У чек-листа гипотез сохраняем заголовки и ширины колонок.
        self.tbl_interp_hypotheses.setRowCount(0)
        self._reset_table(self.tbl_split_coverage)
        self._reset_table(self.tbl_compare)
        if hasattr(self, "lbl_result_threshold"):
            self.lbl_result_threshold.setText("")
        if hasattr(self, "interp_gallery"):
            self.interp_gallery.clear()
        if hasattr(self, "model_gallery"):
            self.model_gallery.show_message(
                "График коэффициентов появится после обучения модели")
        if hasattr(self, "eval_gallery"):
            self.eval_gallery.clear()
        if hasattr(self, "lbl_eval_formula"):
            self.lbl_eval_formula.setText("")
            self._eval_formula_tooltips = {}
        if hasattr(self, "evalStackOuter") and hasattr(self, "_sync_eval_stack"):
            self._sync_eval_stack()
        self._fill_candidates_table()
        self._fill_candidates_chart()
        self.modelStack.setCurrentWidget(self.page_train)

    def refresh(self) -> None:
        key = (self.state.dataset_id, self.state.task_id, self.state.target,
               getattr(self.state, "task_type", ""))
        if key != getattr(self, "_factors_dataset", None):
            self._factors_dataset = key
            self._reset_task_state()
        self.lbl_target.setText(f"Цель: {self.state.target or '-'}")
        self._sync_task_type()
        self._refresh_dataset()
        self._refresh_prep()
        self._refresh_eda()
        self._refresh_lists()
        self._refresh_encoded_label()
        self._refresh_models()
        self._fit_name_column()

    def _refresh_dataset(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        self.chip_rows.setText(f"Строк: {len(df)}")
        self.chip_cols.setText(f"Колонок: {df.shape[1]}")
        self.chip_missing.setText(f"Пропусков: {int(df.isna().sum().sum())}")

        _fill_table(self.tbl_dataset, df.head(200))
        _fill_table(self.tbl_stats, describe(df))

    def _refresh_prep(self, redraw: bool = True) -> None:
        """Заполняет диагностическую таблицу подготовки данных."""
        df = self.state.df
        if df is None or df.empty:
            self.tbl_quality.setRowCount(0)
            return

        report = quality_report(df, self._prep_threshold(), self.state.target,
                                var_threshold=self._var_threshold())
        report = report.drop(columns=["Уник"])
        if self.state.target and self.state.target in df.columns:
            factors = _clean_factors(df.columns, self.state.target)
            corr = correlations(df, self.state.target, factors)
            mapping = dict(zip(corr["Признак"],
                               corr["Корреляция с целью"]))
            values = pd.to_numeric(report["Признак"].map(mapping),
                                   errors="coerce")
            report.insert(3, "r с целью",
                          ["-" if pd.isna(v) else f"{float(v):.3f}"
                           for v in values])
            report = (report.assign(_order=values.abs().fillna(-1.0))
                            .sort_values("_order", ascending=False)
                            .drop(columns="_order")
                            .reset_index(drop=True))
        else:
            report.insert(3, "r с целью", "-")
        self._fill_quality_table(report)

        if redraw and len(df.columns) > 1:
            try:
                self.gallery.show_single(plots.missing_map(df),
                                         "Матрица пропусков")
            except Exception:
                pass

        self.btn_prep_undo.setEnabled(bool(self._prep_history))
        problem_cols = int((report["Проблема"] != "-").sum()) if len(report) else 0
        summary = (f"Проблемных столбцов: {problem_cols} из {len(report)}. "
                   f"Пропусков всего: {int(df.isna().sum().sum())}.")
        last = self._prep_text()
        if last:
            one_line = " ".join(last.split())
            if len(one_line) > 180:
                one_line = one_line[:177] + "…"
            summary = f"{one_line}\n{summary}"
        self.lbl_prep_log.setText(summary)

    def _feature_chart(self, df: pd.DataFrame, col: str) -> tuple[bytes, str]:
        """Распределение признака: гистограмма или частоты категорий."""
        if detect_kind(df[col]) == "Категориальный":
            return plots.count(df, col), f"Частоты категорий - {col}"
        return plots.hist(df, col), f"Распределение - {col}"

    def _corr_chart(self, df: pd.DataFrame, col: str) -> tuple[bytes, str]:
        """Связь признака с целью: рассеяние или средние по категориям."""
        target = self.state.target
        if target and target in df.columns:
            if detect_kind(df[col]) == "Категориальный":
                return (plots.group_means(df, col, target),
                        f"Среднее цели по категориям - {col}")
            return (plots.scatter(df, col, target),
                    f"Связь с целью - {col}")
        return self._feature_chart(df, col)

    def _refresh_eda(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return

        self.cmb_feature.blockSignals(True)
        current = self.cmb_feature.currentText()
        self.cmb_feature.clear()
        self.cmb_feature.addItems([str(c) for c in df.columns])
        if current:
            idx = self.cmb_feature.findText(current)
            if idx >= 0:
                self.cmb_feature.setCurrentIndex(idx)
        self.cmb_feature.blockSignals(False)

    def build_chart(self) -> None:
        col = self.cmb_feature.currentText()
        if self.state.df is None or not col:
            return
        try:
            data, title = self._render(self.cmb_chart.currentData(), col, self.state.target)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка построения графика", str(exc))
            return
        self.gallery.show_single(data, title)

    def build_all_for_feature(self) -> None:
        col = self.cmb_feature.currentText()
        if self.state.df is None or not col:
            return
        made, errors = [], []
        for key, label, needs_target in ANALYSIS_CHARTS:
            if needs_target and not self.state.target:
                continue
            try:
                data, title = self._render(key, col, self.state.target)
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                continue
            made.append((data, title))
        if made:
            self.gallery.show_batch(made)
        if errors and not made:
            QMessageBox.warning(self, "Графики",
                                "Не удалось построить графики:\n" + "\n".join(errors))

    def open_eda_balance(self) -> None:
        """Подвкладка «Дисбаланс классов» - только для классификации."""
        if getattr(self.state, "task_type", "") != "Классификация":
            QMessageBox.information(
                self, "Дисбаланс классов",
                "Проверка дисбаланса доступна только для задачи "
                "классификации.")
            return
        self.edaStack.setCurrentWidget(self.page_eda_balance)
        self._build_eda_balance_chart()

    def close_eda_balance(self) -> None:
        self.edaStack.setCurrentWidget(self.page_eda_main)

    def _build_eda_balance_chart(self) -> None:
        """График и текстовая сводка о дисбалансе классов цели."""
        target = self.state.target
        df = self.state.df
        if not target or target not in (df.columns if df is not None else []):
            self._eda_balance_gallery.show_message(
                "Сначала выберите целевую переменную.")
            self.lbl_eda_balance_summary.setText("")
            self.lbl_eda_balance_target.setText("Цель: -")
            return

        self.lbl_eda_balance_target.setText(f"Цель: {target}")
        try:
            data = plots.class_balance(df, target,
                                       self._eda_balance_gallery.fit_inches())
        except Exception as exc:
            self._eda_balance_gallery.show_message(str(exc))
            self.lbl_eda_balance_summary.setText("")
            return
        self._eda_balance_gallery.show_single(data)

        balance = class_balance(df[target])
        counts = balance.get("counts") or {}
        if not counts:
            self.lbl_eda_balance_summary.setText(
                "В целевой переменной нет значений.")
            return
        total = sum(int(v) for v in counts.values())
        big_name, big = max(counts.items(), key=lambda kv: kv[1])
        small_name, small = min(counts.items(), key=lambda kv: kv[1])
        ratio = float(balance.get("ratio", 1.0))
        imbalanced = bool(balance.get("imbalanced"))

        text = (f"<b>Классов:</b> {len(counts)}, объектов: {total}<br>"
                f"<b>Крупнейший</b> «{big_name}»: {big} "
                f"({big / max(1, total) * 100:.1f} %)<br>"
                f"<b>Мельчайший</b> «{small_name}»: {small} "
                f"({small / max(1, total) * 100:.2f} %)<br>"
                f"<b>Отношение:</b> {ratio:.1f}:1<br><br>")
        if imbalanced:
            text += ("<b>Дисбаланс присутствует.</b><br>"
                     "• Accuracy не информативна.<br>"
                     "• Смотрите macro-F1 и recall по каждому классу.<br>"
                     "• Классы с единицами объектов на тесте не оцениваются "
                     "устойчиво: их стоит объединить или добрать данные.<br>"
                     "• Отметьте «Учитывать дисбаланс классов» здесь или на "
                     "вкладке «Модели».")
        else:
            text += "Заметного дисбаланса нет (порог 2:1)."
        self.lbl_eda_balance_summary.setText(text)
        self.lbl_eda_balance_summary.setTextFormat(Qt.RichText)
        self.lbl_eda_balance_summary.setStyleSheet("color: #1a2433;")
        # Пропорции графика пересчитываются, когда сплиттер меняет размер.
        self._balance_target = target

    def _refresh_lists(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        columns = [str(c) for c in df.columns]

        target = self.state.target
        objects = ([target] if target else []) + [
            c for c in columns if c != target]
        group_features = self._group_features(df, target)
        for combo, items in ((self.cmb_group_feature, group_features),
                             (self.cmb_h_object, objects)):
            combo.blockSignals(True)
            current = combo.currentText()
            combo.clear()
            combo.addItems(items)
            if current:
                idx = combo.findText(current)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        self._fill_factors_table(df)
        self._refresh_encoded_label()
        self._fill_metrics_table()
        self._refresh_hypotheses()

    def _group_features(self, df: pd.DataFrame, target: str | None) -> list[str]:
        """Факторы, по которым group_means реально строит «средние по группам»."""
        features: list[str] = []
        y = (pd.to_numeric(df[target], errors="coerce")
             if target and target in df.columns else None)
        for col in df.columns:
            name = str(col)
            if target and name == str(target):
                continue
            try:
                series = df[col]
                if int(series.dropna().nunique()) < 2:
                    continue
                parts = self._feature_groups(series)
                if int(parts.dropna().nunique()) < 2:
                    continue
                if y is not None:
                    # Как в group_means: только строки с числовой целью и
                    # непустым фактором должны дать >= 2 групп.
                    mask = y.notna() & parts.notna()
                    if int(parts[mask].astype(str).nunique()) < 2:
                        continue
            except Exception:
                continue
            features.append(name)
        return features

    def _render(self, key: str, col: str, target: str) -> tuple[bytes, str]:
        df = self.state.df
        if key == "hist":
            return plots.hist(df, col), f"Гистограмма распределения - {col}"
        if key == "box":
            return plots.box(df, col), f"Диаграмма размаха - {col}"
        if key == "scatter":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            return plots.scatter(df, col, target), f"Диаграмма рассеяния - {col} / {target}"
        if key == "missing":
            return plots.missing_map(df), "Матрица пропусков"
        if key == "corr_target":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            corr = correlations(df, target, _clean_factors(df.columns, target))
            return plots.corr_bar(corr, target), f"Корреляции с целью - {target}"
        if key == "heatmap":
            return plots.heatmap(df), "Тепловая карта корреляций"
        if key == "count":
            return plots.count(df, col), f"Распределение частот - {col}"
        raise ValueError(f"Неизвестный тип графика: {key}")
