from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import (
    QComboBox, QHeaderView, QSizePolicy, QTableWidget, QTableWidgetItem
)

from ..core.ml import (
    auto_factors, split_parts, class_coverage, class_balance,
    CLASS_MULTI_METRICS, CLASS_BINARY_METRICS, default_positive_class,
    split_limits, split_limits_text
)

from .helpers import _clean_factors, _set_headers
from .constants import ALGOS_SELECTABLE, CLS_ALGOS_SELECTABLE, METRICS


class TaskSyncMixin:
    def _threshold_value(self) -> float:
        try:
            return float(self.cmb_prep_threshold.currentText())
        except ValueError:
            return 0.9

    def _sync_encoder_labels(self) -> None:
        self.lbl_m_encoder_hint.setText(
            f"«{self.cmb_f_encoder.currentText()}» - на вкладке «Факторы»")

    def _sync_cv_balanced_check(self) -> None:
        if self.chk_eda_balanced.isChecked() and not self.chk_cv_balanced.isChecked():
            self.chk_cv_balanced.blockSignals(True)
            self.chk_cv_balanced.setChecked(True)
            self.chk_cv_balanced.blockSignals(False)

    def _fill_positive_classes(self) -> None:
        df = self.state.df
        target = self.state.target
        classification = getattr(self.state, "task_type", "") == "Классификация"
        labels: list[str] = []
        if classification and df is not None and target and target in df.columns:
            labels = sorted(df[target].dropna().astype(str).unique())
        for combo in (self.cmb_pos_class, self.cmb_cv_pos_class):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(labels)
            if current and combo.findText(current) >= 0:
                combo.setCurrentText(current)
            elif labels:
                want = default_positive_class(labels)
                if combo.findText(want) >= 0:
                    combo.setCurrentText(want)
            combo.blockSignals(False)
        visible = bool(classification and len(labels) == 2)
        self.lbl_pos_class.setVisible(visible)
        self.cmb_pos_class.setVisible(visible)
        self.lbl_cv_pos_class.setVisible(visible)
        self.cmb_cv_pos_class.setVisible(visible)

    def positive_class(self) -> str | None:
        if self.cmb_pos_class.count() != 2:
            return None
        return self.cmb_pos_class.currentText() or None

    def cv_positive_class(self) -> str | None:
        if self.cmb_cv_pos_class.count() != 2:
            return None
        return self.cmb_cv_pos_class.currentText() or None

    def split_mode(self) -> str:
        return self.cmb_split_mode.currentText() or "Стратификация"

    def _apply_split_limits(self) -> None:
        df = self.state.df
        rows = 0 if df is None else int(len(df))
        if rows <= 0:
            for widget in (self.lbl_m_train, self.spn_train,
                           self.lbl_m_val, self.spn_val):
                widget.setToolTip("")
            return
        limits = split_limits(rows)
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")
        min_test = limits["min_test"] / rows



        def floor2(x: float) -> float:
            return max(0.0, int(x * 100 + 1e-9) / 100)

        def ceil2(x: float) -> float:
            return min(1.0, -int(-x * 100 - 1e-9) / 100)

        val_hi = floor2(min(limits["max_val"],
                            max(0.0, 1.0 - min_test - 0.2)))
        val_min = ceil2(limits["min_val"] / rows) if limits["min_val"] else 0.0
        for spin in (self.spn_val, self.spn_cv_val):
            spin.blockSignals(True)
            spin.setMaximum(val_hi)
            if spin.value() > val_hi + 1e-9:
                spin.setValue(val_hi)


            if 0 < spin.value() < val_min - 1e-9:
                spin.setValue(val_min if val_min <= val_hi else 0.0)
            spin.blockSignals(False)
        val = float(self.spn_val.value()) if classification else 0.0


        train_lo = max(0.05, ceil2(1.0 - limits["max_test"] - val))
        train_hi = max(0.05, floor2(min(0.98, 1.0 - min_test - val)))
        if train_lo > train_hi:
            train_lo = train_hi
        for spin in (self.spn_train, self.spn_cv_train):
            spin.blockSignals(True)
            spin.setMinimum(train_lo)
            spin.setMaximum(train_hi)
            if spin.value() < train_lo - 1e-9:
                spin.setValue(train_lo)
            elif spin.value() > train_hi + 1e-9:
                spin.setValue(train_hi)
            spin.blockSignals(False)
        hint = split_limits_text(rows) + (
            "" if classification else " В регрессии валидация не используется.")
        for widget in (self.lbl_m_train, self.spn_train,
                       self.lbl_m_val, self.spn_val):
            widget.setToolTip(hint)
        for widget in (self.lbl_cv_train, self.spn_cv_train,
                       self.lbl_cv_val, self.spn_cv_val):
            widget.setToolTip(hint)
        self._sync_cv_positive_visibility(classification)


        if hasattr(self, "tbl_split_coverage"):
            self._refresh_split_preview()

    @staticmethod
    def _sync_tree_controls(algo: str, widgets: list) -> None:
        show = "Дерево" in str(algo)
        for widget in widgets:
            widget.setVisible(show)

    def _on_task_choice_changed(self, task: str) -> None:
        previous = getattr(self, "_task_type_seen", None)
        self._task_type_seen = task
        if previous is not None and previous != task:

            self._model_result = None

            self._session_models = []
            self._eval_threshold_value = None
            self._eval_locked = False


            self.ed_model_name.clear()
            for widget in (self.tbl_confusion, self.tbl_predictions):
                self._reset_table(widget)
        self.state.task_type = task
        self._sync_task_visibility()
        self._sync_task_algo()
        self._refresh_task_tables()

    def _sync_task_visibility(self) -> None:
        classification = getattr(self.state, "task_type", "Регрессия") == "Классификация"
        self.lbl_title.setText("Решение задачи классификации" if classification
                               else "Решение задачи регрессии")


        self.cmb_eval_metric.setVisible(True)
        self.lbl_eval_metric.setVisible(True)
        if not classification:

            self.cmb_confusion_class.blockSignals(True)
            self.cmb_confusion_class.clear()
            self.cmb_confusion_class.blockSignals(False)
            current = self.cmb_eval_metric.currentText()
            self.cmb_eval_metric.blockSignals(True)
            self.cmb_eval_metric.clear()
            self.cmb_eval_metric.addItems(METRICS)
            idx = self.cmb_eval_metric.findText(current)
            self.cmb_eval_metric.setCurrentIndex(max(0, idx))
            self.cmb_eval_metric.blockSignals(False)
        for widget in (self.lbl_eval_threshold, self.cmb_eval_threshold):
            widget.setVisible(classification and not self._eval_locked)

        self._sync_eval_stage()

        for widget in (self.lbl_m_val, self.spn_val):
            widget.setVisible(classification)

        for widget in (self.lbl_split_coverage, self.tbl_split_coverage):
            widget.setVisible(classification)
        if not classification:
            self.tbl_split_coverage.setRowCount(0)
            self.lbl_split_warning.setText("")
            self.lbl_split_warning.setVisible(False)
        self.lbl_metrics.setVisible(True)
        self.tbl_metrics.setVisible(True)

        for combo, length in ((self.cmb_eval_metric, 22),
                              (self.cmb_eval_model, 26),
                              (self.cmb_eval_threshold, 8)):
            combo.setSizeAdjustPolicy(
                QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(length)

        self.lbl_metrics.setWordWrap(False)
        self.lbl_metrics.setMinimumWidth(0)
        self.lbl_metrics.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_metrics.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_result_threshold.setWordWrap(True)
        self.lbl_result_threshold.setSizePolicy(QSizePolicy.Ignored,
                                                QSizePolicy.Preferred)

        if not classification:


            self._reset_table(self.tbl_confusion)
            self._reset_table(self.tbl_predictions)
            self._set_classification_blocks_visible(False)
            self.lbl_result_threshold.setText("")
        self._sync_confusion_class_visibility()
        self._apply_split_limits()
        self._refresh_split_preview()
        self._sync_eda_balance_visibility(classification)



        for widget in (self.chk_balanced, self.chk_eda_balanced,
                       self.chk_cv_balanced):
            widget.setVisible(classification)
        if not classification:
            self.chk_balanced.setChecked(False)
            self.chk_eda_balanced.setChecked(False)
            self.chk_cv_balanced.setChecked(False)
        self._fill_positive_classes()

    def _sync_eda_balance_visibility(self, classification: bool) -> None:
        self.btn_eda_balance.setVisible(classification)

        self.chk_eda_balanced.setVisible(classification)
        if not classification:
            self.chk_eda_balanced.setChecked(False)
        if not classification:
            self.edaStack.setCurrentWidget(self.page_eda_main)
            self.lbl_eda_balance_summary.setText("")
            self.lbl_eda_balance_target.setText("Цель: -")
            self._balance_target = None

    def _sync_confusion_class_visibility(self) -> None:
        source = self._eval_source()
        multi = (getattr(self.state, "task_type", "") == "Классификация"
                 and source and not bool(source.get("binary", True)))
        for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                       self.lbl_class_metric, self.cmb_class_metric,
                       self.lbl_class_metric_value):
            widget.setVisible(bool(multi))

    def _rebuild_class_choices(self, classes: list | None) -> None:
        current = self.cmb_confusion_class.currentText()
        self.cmb_confusion_class.blockSignals(True)
        self.cmb_confusion_class.clear()
        self.cmb_confusion_class.addItems([str(c) for c in (classes or [])])
        idx = self.cmb_confusion_class.findText(current)
        self.cmb_confusion_class.setCurrentIndex(max(0, idx))
        self.cmb_confusion_class.blockSignals(False)

    def _rebuild_metric_choices(self, binary: bool | None = None) -> None:
        current = self.cmb_eval_metric.currentText()
        if binary is None:
            source = self._eval_source() if hasattr(self, "_eval_source") else {}
            if not source:
                source = self._model_result or {}
            binary = bool(source.get("binary", True))
        names = CLASS_BINARY_METRICS if binary else CLASS_MULTI_METRICS
        if self.chk_eda_balanced.isChecked():

            names = tuple(name for name in names if name != "Accuracy")
        self.cmb_eval_metric.blockSignals(True)
        self.cmb_eval_metric.clear()
        self.cmb_eval_metric.addItems(names)
        idx = self.cmb_eval_metric.findText(current)
        if idx < 0 and current == "F1" and not binary:

            idx = self.cmb_eval_metric.findText("F1 (macro)")
        if idx < 0:
            idx = self.cmb_eval_metric.findText("F1")
        self.cmb_eval_metric.setCurrentIndex(max(0, idx))
        self.cmb_eval_metric.blockSignals(False)

    def _on_eda_balanced_toggled(self, checked: bool) -> None:
        if getattr(self.state, "task_type", "") == "Классификация":
            self._rebuild_metric_choices()
        self._sync_balanced_hint()

    def _sync_task_algo(self) -> None:
        if not hasattr(self, "_tree_widgets"):
            return
        task = getattr(self.state, "task_type", "Регрессия")
        algos = (CLS_ALGOS_SELECTABLE if task == "Классификация"
                 else ALGOS_SELECTABLE)
        for combo in (self.cmb_algo, self.cmb_cv_algo):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(algos)
            idx = combo.findText(current)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)
        self._sync_tree_controls(self.cmb_algo.currentText(), self._tree_widgets)
        self._sync_tree_controls(self.cmb_cv_algo.currentText(),
                                 self._cv_tree_widgets)

        self._fill_positive_classes()

    def _refresh_split_preview(self, *_args) -> None:
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")


        self.box_split_preview.setVisible(True)
        for widget in (self.lbl_split_coverage, self.tbl_split_coverage,
                       self.lbl_split_warning):
            widget.setVisible(classification)
        if not classification:
            self.tbl_split_coverage.setRowCount(0)
            self.lbl_split_warning.setText("")
            self._sync_balanced_hint()
            return
        df = self.state.df
        target = self.state.target
        if df is None or df.empty or not target or target not in df.columns:
            self._fill_coverage_table(None)
            self.lbl_split_warning.setVisible(False)
            self._sync_balanced_hint()
            return
        factors = self._selected_factors()
        if not factors and self.chk_auto_factors.isChecked():
            factors = list(self._auto_chosen)
            if not factors:
                factors = auto_factors(df, target,
                                       _clean_factors(df.columns, target),
                                       self._threshold_value())
        if not factors:
            self._fill_coverage_table(None)
            self.lbl_split_warning.setText(
                "Отметьте факторы, чтобы увидеть распределение классов.")
            self.lbl_split_warning.setVisible(True)
            return
        try:
            parts = split_parts(
                df, target, factors,
                train_share=self.spn_train.value(),
                val_share=self.spn_val.value(),
                seed=self.spn_seed.value(),
                task="Классификация",
                split_mode=self.split_mode())
        except Exception as exc:
            self._fill_coverage_table(None)
            self.lbl_split_warning.setText(str(exc))
            self.lbl_split_warning.setVisible(True)
            return
        coverage = class_coverage(parts)
        self._fill_coverage_table(coverage)
        missing = coverage.get("missing") or []
        if missing:
            item = missing[0]
            text = f"Класс «{item['class']}» отсутствует в {item['part']}"
            if len(missing) > 1:
                text += f" (и ещё {len(missing) - 1})"
            self.lbl_split_warning.setText(text)
            self.lbl_split_warning.setVisible(True)
        else:
            self.lbl_split_warning.setText("")
            self.lbl_split_warning.setVisible(False)
        self._sync_balanced_hint()

    def _sync_balanced_hint(self) -> None:
        base = ("Редким классам назначается больший вес: n / (число классов × "
                "частота). Модель перестаёт игнорировать малочисленные классы. "
                "Accuracy может снизиться, зато растут macro-F1 и recall по "
                "редким классам. Работает для логистической регрессии и дерева "
                "решений; учитывается и при кросс-валидации.")
        self.chk_balanced.setToolTip(base)
        self.chk_cv_balanced.setToolTip(base)
        self.chk_eda_balanced.setToolTip(
            base + "\n\nПри включённой галочке модель обучается со "
            "взвешиванием классов.")
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")
        df = self.state.df
        target = self.state.target
        if (not classification or df is None or df.empty or not target
                or target not in df.columns):
            self.chk_balanced.setToolTip(base)
            self.chk_cv_balanced.setToolTip(base)
            return
        balance = class_balance(df[target])
        ratio = float(balance.get("ratio", 1.0))
        if balance.get("imbalanced"):
            text = (f"Дисбаланс {ratio:.1f}:1 - включите взвешивание, "
                    "если не хотите, чтобы модель игнорировала редкие классы.")
        else:
            text = (f"Дисбаланса нет (отношение {ratio:.1f}:1) - "
                    "взвешивание обычно не требуется.")
        self.chk_balanced.setToolTip(base + "\n\n" + text)
        self.chk_cv_balanced.setToolTip(base + "\n\n" + text)
        self.chk_eda_balanced.setToolTip(
            base + "\n\n" + text + "\n\nПри включённой галочке модель "
            "обучается со взвешиванием классов.")

    def _fill_coverage_table(self, coverage: dict | None,
                             table: QTableWidget | None = None) -> None:
        table = table if table is not None else self.tbl_split_coverage
        names = ["train", "val", "test"]
        titles = {"train": "Train", "val": "Val", "test": "Test"}
        available = (coverage or {}).get("parts") or []
        headers = ["Класс"] + [titles[name] for name in names
                               if name in available]
        _set_headers(table, headers)
        labels = (coverage or {}).get("labels") or []
        counts = (coverage or {}).get("counts") or {}
        table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            table.setItem(row, 0, QTableWidgetItem(str(label)))
            for col, name in enumerate([n for n in names if n in available],
                                       start=1):
                value = int(counts.get(label, {}).get(name, 0))
                item = QTableWidgetItem(str(value))
                if value == 0:
                    item.setForeground(QBrush(QColor("#b91c1c")))
                    item.setBackground(QBrush(QColor("#fee2e2")))
                table.setItem(row, col, item)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)


        header.setSectionResizeMode(0, QHeaderView.Stretch)
        table.setColumnWidth(0, 140)
        for col in range(1, table.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
            table.setColumnWidth(col, 70)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)



        row_h = table.verticalHeader().defaultSectionSize() or 26
        header_h = table.horizontalHeader().height() or 26
        content = header_h + row_h * max(1, table.rowCount()) + 6
        height = min(content, 240)
        table.setMinimumHeight(height)
        table.setMaximumHeight(height)
        table.setVerticalScrollBarPolicy(
            Qt.ScrollBarAsNeeded if content > height else Qt.ScrollBarAlwaysOff)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _refresh_task_tables(self) -> None:
        if not hasattr(self, "tbl_metrics"):
            return
        self._fill_metrics_table()
        self.show_eval_model()
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        self._fill_eval_compare(models)
        self._build_eval_charts()

    def _sync_task_type(self) -> None:
        task = getattr(self.state, "task_type", "Регрессия")
        self._on_task_choice_changed(task)

    def _sync_cv_strategy(self, strategy: str) -> None:
        hold = strategy == "hold-out"
        self.lbl_cv_folds.setVisible(not hold)
        self.spn_cv_folds.setVisible(not hold)

        self.lbl_cv_val.setVisible(True)
        self.spn_cv_val.setVisible(True)
        if hasattr(self, "lbl_cv_hint"):
            self._sync_candidates_hint()

    def _apply_cv_split_limits(self) -> None:
        self._apply_split_limits()

    def _sync_cv_positive_visibility(self, classification: bool) -> None:
        rows = 0 if self.state.df is None else int(len(self.state.df))
        df = self.state.df
        target = self.state.target
        labels: list[str] = []
        if (classification and df is not None and target
                and target in df.columns):
            labels = sorted(df[target].dropna().astype(str).unique())
        visible = bool(classification and len(labels) == 2)
        self.lbl_cv_pos_class.setVisible(visible)
        self.cmb_cv_pos_class.setVisible(visible)
