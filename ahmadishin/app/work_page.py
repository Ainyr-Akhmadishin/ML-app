from __future__ import annotations

import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .core import plots
from .core.ml import (check_factor, correlations, describe, detect_kind, significant_factors,
                      suggest_criterion, train_model, validate_pair)
from .core.plots import ANALYSIS_CHARTS
from .theme import heading
from .ui_loader import load_ui
from .widgets.gallery import PlotGallery

ALGOS = ("Линейная регрессия", "Ridge", "Lasso")
SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler", "Без масштабирования")
ENCODERS = ("One-Hot (drop='first')", "Ordinal", "Target")
DEP_KINDS = ("Положительная", "Отрицательная", "Не определена")
CRITERIA = ("Корреляция Пирсона", "Критерий Стьюдента", "Критерий Фишера")
ALPHA = 0.05
METRICS = ("R²", "MAE", "RMSE")


def _is_leak(name: str) -> bool:
    return any(k in name.lower() for k in plots.LEAK_KEYWORDS)


def _clean_factors(columns, target: str) -> list[str]:
    return [str(c) for c in columns if str(c) != target and not _is_leak(str(c))]


def _fill_table(table: QTableWidget, data: pd.DataFrame) -> None:
    table.clear()
    if data is None or data.empty:
        table.setRowCount(0)
        table.setColumnCount(0)
        return
    table.setColumnCount(len(data.columns))
    table.setRowCount(len(data))
    table.setHorizontalHeaderLabels([str(c) for c in data.columns])
    for r in range(len(data)):
        for c in range(len(data.columns)):
            value = data.iat[r, c]
            table.setItem(r, c, QTableWidgetItem("" if pd.isna(value) else str(value)))
    table.resizeColumnsToContents()


def _set_headers(table: QTableWidget, headers: list[str]) -> None:
    table.setColumnCount(len(headers))
    table.setRowCount(0)
    table.setHorizontalHeaderLabels(headers)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.Stretch)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.verticalHeader().setVisible(False)


def _fit_columns(table: QTableWidget) -> None:
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.verticalHeader().setVisible(False)


class WorkPage(QWidget):
    def __init__(self, state, on_back):
        super().__init__()
        self.state = state
        self.on_back = on_back
        self._hypotheses: list[dict] = []
        self._model_result: dict | None = None

        load_ui("work_page", self)

        heading(self.lbl_title, 16)
        self.lbl_target.setObjectName("pill")

        for chip, style in ((self.chip_rows, "chip"), (self.chip_cols, "chipTeal"),
                            (self.chip_missing, "chipAmber")):
            chip.setObjectName(style)

        for label in (self.lbl_dataset_table, self.lbl_dataset_stats, self.lbl_corr,
                      self.lbl_factors_table, self.lbl_hypothesis_new,
                      self.lbl_hypothesis_list, self.lbl_hypothesis_conclusion,
                      self.lbl_equation, self.lbl_weights,
                      self.lbl_model_params, self.lbl_metrics, self.lbl_compare,
                      self.lbl_interp_weights, self.lbl_conclusion):
            label.setObjectName("section")
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        for card in (self.box_model_params, self.box_metrics, self.box_compare):
            card.setObjectName("card")
        self.box_model_params.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        self.btn_back.setObjectName("ghost")
        self.btn_build_all.setObjectName("secondary")
        self.btn_numeric.setObjectName("secondary")
        self.btn_categorical.setObjectName("secondary")
        self.btn_clear_factors.setObjectName("ghost")
        self.btn_check_hypothesis.setObjectName("secondary")
        self.btn_model_charts.setObjectName("secondary")
        self.btn_eval_charts.setObjectName("secondary")

        self.gallery = self._attach_gallery(self.galleryHost)
        self.model_gallery = self._attach_gallery(self.modelGalleryHost)
        self.eval_gallery = self._attach_gallery(self.evalGalleryHost)
        self.interp_gallery = self._attach_gallery(self.interpGalleryHost)

        self.edaSplitter.setStretchFactor(0, 2)
        self.edaSplitter.setStretchFactor(1, 3)
        self.edaSplitter.setSizes([420, 860])
        self.factorsSplitter.setSizes([660, 640])
        self.modelSplitter.setSizes([480, 800])
        self.interpSplitter.setSizes([500, 780])

        self.datasetLayout.setStretch(2, 3)
        self.datasetLayout.setStretch(4, 2)
        self.evalLayout.setStretch(3, 1)

        for key, label, _needs_target in ANALYSIS_CHARTS:
            self.cmb_chart.addItem(label, key)

        self._prepare_interface()

        self.btn_back.clicked.connect(self.on_back)
        self.btn_build.clicked.connect(self.build_chart)
        self.btn_build_all.clicked.connect(self.build_all_for_feature)

        self.btn_numeric.clicked.connect(lambda: self._check_by_kind("Числовой"))
        self.btn_categorical.clicked.connect(lambda: self._check_by_kind("Категориальный"))
        self.btn_clear_factors.clicked.connect(self._clear_factors)
        self.btn_save_factors.clicked.connect(self.save_factors)
        self.btn_add_hypothesis.clicked.connect(self.add_hypothesis)
        self.btn_check_hypothesis.clicked.connect(self.check_hypothesis)
        self.btn_delete_hypothesis.clicked.connect(self.delete_hypothesis)
        self.btn_train.clicked.connect(self.train_model)
        self.btn_model_charts.clicked.connect(self.show_model_charts)
        self.tbl_hypotheses.itemSelectionChanged.connect(self._on_hypothesis_selected)
        self.cmb_h_factor.currentTextChanged.connect(self._on_factor_changed)
        self.cmb_h_target.currentTextChanged.connect(self._on_form_context_changed)

    @staticmethod
    def _attach_gallery(host) -> PlotGallery:
        gallery = PlotGallery()
        layout = host.layout()
        if layout is None:
            layout = QVBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(gallery)
        return gallery

    def _prepare_interface(self) -> None:
        self.cmb_algo.addItems(ALGOS)
        self.cmb_scaler.addItems(SCALERS)
        self.cmb_encoder.addItems(ENCODERS)

        self.cmb_h_kind.addItems(DEP_KINDS)
        self.cmb_h_criterion.addItems(CRITERIA)

        _set_headers(self.tbl_factors, ["Признак", "Тип", "Проп., %", "Кодир.", "Вкл."])
        _set_headers(self.tbl_hypotheses,
                     ["Фактор", "Вид зависимости", "Критерий", "Статистика", "p-value", "Вывод"])
        _set_headers(self.tbl_weights, ["Фактор", "Коэффициент", "Вклад, %", "Ранг"])
        _set_headers(self.tbl_metrics, ["Метрика", "Train", "Валидация", "Test"])
        _set_headers(self.tbl_compare, ["Модель", "R²", "RMSE", "MAE"])
        _set_headers(self.tbl_interp_weights,
                     ["Фактор", "Коэффициент", "Направление", "Ранг"])

        for table in (self.tbl_factors, self.tbl_hypotheses):
            header = table.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeToContents)
            header.setSectionResizeMode(0, QHeaderView.Stretch)
            table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    def refresh(self) -> None:
        self.lbl_target.setText(f"Цель: {self.state.target or '—'}")
        self._refresh_dataset()
        self._refresh_eda()
        self._refresh_lists()

    def _refresh_dataset(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        self.chip_rows.setText(f"Строк: {len(df)}")
        self.chip_cols.setText(f"Колонок: {df.shape[1]}")
        self.chip_missing.setText(f"Пропусков: {int(df.isna().sum().sum())}")

        _fill_table(self.tbl_dataset, df.head(200))
        _fill_table(self.tbl_stats, describe(df))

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

        if self.state.target:
            factors = _clean_factors(df.columns, self.state.target)
            _fill_table(self.tbl_corr, correlations(df, self.state.target, factors))
            self.tbl_corr.setHorizontalHeaderLabels(["Признак", "r"])
            _fit_columns(self.tbl_corr)
            self.lbl_corr.setToolTip("Коэффициент корреляции Пирсона с целевой переменной")
        else:
            _fill_table(self.tbl_corr, pd.DataFrame())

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

    def _refresh_lists(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        columns = [str(c) for c in df.columns]

        factor_pool = _clean_factors(df.columns, self.state.target)

        for combo, items in ((self.cmb_h_factor, factor_pool),
                             (self.cmb_h_target, columns),
                             (self.cmb_group_feature, columns)):
            combo.blockSignals(True)
            current = combo.currentText()
            combo.clear()
            combo.addItems(items)
            if current:
                idx = combo.findText(current)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        target = self.state.target
        if target:
            idx = self.cmb_h_target.findText(target)
            if idx >= 0:
                self.cmb_h_target.setCurrentIndex(idx)
            idx = self.cmb_group_feature.findText(target)
            if idx >= 0:
                self.cmb_group_feature.setCurrentIndex(idx)

        self._fill_factors_table(df)
        self._fill_metrics_table()
        self._refresh_hypotheses()

    def _fill_factors_table(self, df: pd.DataFrame) -> None:
        rows = [c for c in df.columns
                if str(c) != self.state.target and not _is_leak(str(c))]
        if self.state.dataset_id is not None:
            saved = self.state.db.load_factors(self.state.dataset_id)
            self.state.factors = [c for c in rows if c in saved]
        table = self.tbl_factors
        table.setRowCount(len(rows))
        for r, col in enumerate(rows):
            series = df[col]
            kind = detect_kind(series)
            table.setItem(r, 0, QTableWidgetItem(str(col)))
            table.setItem(r, 1, QTableWidgetItem(kind))
            table.setItem(r, 2, QTableWidgetItem(f"{series.isna().mean() * 100:.1f}"))
            table.setItem(r, 3, QTableWidgetItem("—" if kind == "Числовой" else "One-Hot"))

            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Checked if str(col) in self.state.factors
                                else Qt.Unchecked)
            table.setItem(r, 4, check)

    def _selected_factors(self) -> list[str]:
        rows = []
        for r in range(self.tbl_factors.rowCount()):
            item = self.tbl_factors.item(r, 4)
            if item is not None and item.checkState() == Qt.Checked:
                name = self.tbl_factors.item(r, 0)
                if name is not None:
                    rows.append(name.text())
        return rows

    def _check_by_kind(self, kind: str) -> None:
        for r in range(self.tbl_factors.rowCount()):
            type_item = self.tbl_factors.item(r, 1)
            check = self.tbl_factors.item(r, 4)
            if type_item is None or check is None:
                continue
            if type_item.text() == kind:
                check.setCheckState(Qt.Checked)

    def _clear_factors(self) -> None:
        for r in range(self.tbl_factors.rowCount()):
            check = self.tbl_factors.item(r, 4)
            if check is not None:
                check.setCheckState(Qt.Unchecked)

    def save_factors(self) -> None:
        state = self.state
        if state.dataset_id is None:
            QMessageBox.warning(self, "Факторы", "Сначала сохраните задачу на общей форме.")
            return
        chosen = self._selected_factors()
        if not chosen:
            QMessageBox.warning(self, "Факторы", "Отметьте хотя бы один признак.")
            return

        df = state.df
        encoders = {}
        for col in chosen:
            encoders[col] = "One-Hot" if detect_kind(df[col]) == "Категориальный" else "—"
        state.db.save_factors(state.dataset_id, encoders)
        state.factors = chosen
        QMessageBox.information(self, "Факторы",
                                f"Сохранено признаков: {len(chosen)}")

    def _on_factor_changed(self, factor: str) -> None:
        df = self.state.df
        if df is None or not factor or factor not in df.columns:
            return
        self.cmb_h_criterion.blockSignals(True)
        self.cmb_h_criterion.setCurrentText(suggest_criterion(df[factor]))
        self.cmb_h_criterion.blockSignals(False)
        self._on_form_context_changed()

    def _on_form_context_changed(self, *_args) -> None:
        self.ed_h_text.clear()
        self.txt_hypothesis_conclusion.clear()

    def add_hypothesis(self) -> None:
        record = self._add_from_form()
        if record is None:
            return
        self._select_hypothesis(record)
        self.txt_hypothesis_conclusion.setPlainText(record.get("conclusion") or "")

    def _add_from_form(self) -> dict | None:
        state = self.state
        if not state.has_data:
            return None
        if state.task_id is None:
            QMessageBox.warning(self, "Гипотезы", "Сначала сохраните задачу на общей форме.")
            return None

        factor = self.cmb_h_factor.currentText()
        target = self.cmb_h_target.currentText() or state.target
        if not factor or not target:
            QMessageBox.warning(self, "Гипотезы", "Выберите фактор и цель.")
            return None

        dep_kind = self.cmb_h_kind.currentText()
        criterion = self.cmb_h_criterion.currentText()
        try:
            validate_pair(state.df, factor, criterion)
        except ValueError as exc:
            QMessageBox.warning(self, "Гипотезы", str(exc))
            return None

        formulation = self.ed_h_text.text().strip() or self._default_formulation(
            factor, target, dep_kind)

        for record in self._hypotheses:
            same = (record["factor"] == factor and record["target"] == target
                    and record["criterion"] == criterion
                    and record["formulation"] == formulation)
            if same:
                return record

        new_id = state.db.save_hypothesis(state.task_id, factor, target, dep_kind,
                                          criterion, formulation)
        self._refresh_hypotheses()
        for record in self._hypotheses:
            if record["id"] == new_id:
                return record
        return None

    @staticmethod
    def _default_formulation(factor: str, target: str, dep_kind: str) -> str:
        if dep_kind == "Положительная":
            return f"Чем выше «{factor}», тем выше «{target}»"
        if dep_kind == "Отрицательная":
            return f"Чем выше «{factor}», тем ниже «{target}»"
        return f"Признак «{factor}» связан с «{target}»"

    def _current_hypothesis(self) -> dict | None:
        row = self.tbl_hypotheses.currentRow()
        if row < 0:
            return None
        item = self.tbl_hypotheses.item(row, 0)
        if item is None:
            return None
        hid = item.data(Qt.UserRole)
        for record in self._hypotheses:
            if record["id"] == hid:
                return record
        return None

    def _on_hypothesis_selected(self) -> None:
        record = self._current_hypothesis()
        if record is None:
            return
        self._form_synced = True
        self.cmb_h_factor.blockSignals(True)
        self.cmb_h_target.blockSignals(True)
        self.cmb_h_kind.blockSignals(True)
        self.cmb_h_criterion.blockSignals(True)
        self.cmb_h_factor.setCurrentText(record["factor"])
        self.cmb_h_target.setCurrentText(record["target"])
        self.cmb_h_kind.setCurrentText(record["dep_kind"] or DEP_KINDS[-1])
        self.cmb_h_criterion.setCurrentText(record["criterion"] or CRITERIA[0])
        for combo in (self.cmb_h_factor, self.cmb_h_target,
                      self.cmb_h_kind, self.cmb_h_criterion):
            combo.blockSignals(False)
        self.ed_h_text.setText(record["formulation"] or "")
        self.txt_hypothesis_conclusion.setPlainText(record.get("conclusion") or "")

    def _select_hypothesis(self, record: dict) -> None:
        for r, item in enumerate(self._hypotheses):
            if item["id"] == record["id"]:
                self.tbl_hypotheses.selectRow(r)

    def _form_differs(self, record: dict) -> bool:
        factor = self.cmb_h_factor.currentText()
        target = self.cmb_h_target.currentText() or self.state.target
        kind = self.cmb_h_kind.currentText()
        criterion = self.cmb_h_criterion.currentText()
        if (factor, target, kind, criterion) != (record["factor"], record["target"],
                                                 record["dep_kind"], record["criterion"]):
            return True
        text = self.ed_h_text.text().strip()
        return bool(text) and text != (record["formulation"] or "")

    def _form_valid(self, record: dict) -> bool:
        factor = self.cmb_h_factor.currentText()
        criterion = self.cmb_h_criterion.currentText()
        try:
            validate_pair(self.state.df, factor, criterion)
        except Exception:
            return False
        return True

    def _apply_form(self, record: dict) -> None:
        factor = self.cmb_h_factor.currentText()
        target = self.cmb_h_target.currentText() or self.state.target
        dep_kind = self.cmb_h_kind.currentText()
        criterion = self.cmb_h_criterion.currentText()
        text = self.ed_h_text.text().strip()
        if not text or text == (record["formulation"] or ""):
            text = self._default_formulation(factor, target, dep_kind)
        self.state.db.update_hypothesis(record["id"], factor, target, dep_kind,
                                        criterion, text)
        self._refresh_hypotheses()
        self._select_hypothesis(record)

    def check_hypothesis(self) -> None:
        record = self._current_hypothesis()
        if record is not None and self._form_differs(record) and self._form_valid(record):
            self._apply_form(record)
            record = self._current_hypothesis()
        if record is None:
            record = self._add_from_form()
        if record is None:
            QMessageBox.information(self, "Гипотезы", "Выберите гипотезу в списке.")
            return

        try:
            result = check_factor(self.state.df, record["factor"], record["target"],
                                  record["criterion"])
        except Exception as exc:
            QMessageBox.warning(self, "Проверка гипотезы", str(exc))
            return

        significant = int(result["p_value"] < ALPHA)
        conclusion = self._build_conclusion(record, result, significant)
        self.state.db.set_hypothesis_result(record["id"], round(result["stat"], 4),
                                            round(result["p_value"], 6),
                                            significant, conclusion)
        self._refresh_hypotheses()
        self._select_hypothesis(record)
        self.txt_hypothesis_conclusion.setPlainText(conclusion)

    def _build_conclusion(self, record: dict, result: dict, significant: int) -> str:
        p = result["p_value"]
        parts = [f"{record['formulation']}."]
        parts.append(f"Критерий: {record['criterion']}, статистика = {result['stat']:.4f}, "
                     f"p-value = {p:.4f}.")

        if significant:
            parts.append(f"При α = {ALPHA} нулевую гипотезу отвергаем — связь значима.")
        else:
            parts.append(f"При α = {ALPHA} нулевую гипотезу не отвергаем — "
                         "связь не значима.")

        if record["criterion"] == "Корреляция Пирсона":
            r = result["stat"]
            strength = ("слабая" if abs(r) < 0.3 else
                        "умеренная" if abs(r) < 0.7 else "сильная")
            direction = "положительная" if r >= 0 else "отрицательная"
            parts.append(f"Связь {direction}, по силе {strength} (|r| = {abs(r):.4f}).")

            declared = record["dep_kind"]
            if declared == "Положительная" and r < 0:
                parts.append("Гипотеза о положительном направлении не подтвердилась.")
            elif declared == "Отрицательная" and r > 0:
                parts.append("Гипотеза об отрицательном направлении не подтвердилась.")
        elif record["dep_kind"] != "Не определена" and significant:
            parts.append(f"Заявленная зависимость ({record['dep_kind'].lower()}) "
                         "подтверждается различием средних по категориям.")
        return " ".join(parts)

    def delete_hypothesis(self) -> None:
        record = self._current_hypothesis()
        if record is None:
            return
        self.state.db.delete_hypothesis(record["id"])
        self._refresh_hypotheses()
        self.txt_hypothesis_conclusion.clear()

    def _refresh_hypotheses(self) -> None:
        task_id = self.state.task_id
        self._hypotheses = self.state.db.list_hypotheses(task_id) if task_id else []

        table = self.tbl_hypotheses
        table.setRowCount(len(self._hypotheses))
        for r, record in enumerate(self._hypotheses):
            factor = QTableWidgetItem(record["factor"])
            factor.setData(Qt.UserRole, record["id"])
            table.setItem(r, 0, factor)
            table.setItem(r, 1, QTableWidgetItem(record["dep_kind"] or ""))
            table.setItem(r, 2, QTableWidgetItem(record["criterion"] or ""))
            stat = record.get("corr")
            p_value = record.get("p_value")
            table.setItem(r, 3, QTableWidgetItem("—" if stat is None else f"{stat:.4f}"))
            table.setItem(r, 4, QTableWidgetItem("—" if p_value is None else f"{p_value:.4f}"))
            table.setItem(r, 5, QTableWidgetItem(record.get("conclusion") or "не проверена"))

    def _fill_metrics_table(self) -> None:
        table = self.tbl_metrics
        table.setRowCount(len(METRICS))
        for r, metric in enumerate(METRICS):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c in (1, 2, 3):
                table.setItem(r, c, QTableWidgetItem("—"))

    def train_model(self) -> None:
        state = self.state
        if not state.has_data or not state.target:
            QMessageBox.warning(self, "Модель", "Сначала загрузите данные и задайте цель.")
            return

        factors = self._selected_factors() or list(state.factors)
        if not factors:
            factors = significant_factors(state.df, state.target,
                                          _clean_factors(state.df.columns, state.target))
        if not factors:
            QMessageBox.warning(self, "Модель",
                                "Отметьте факторы на вкладке «Факторы и гипотезы».")
            return

        try:
            result = train_model(
                state.df, state.target, factors,
                algo=self.cmb_algo.currentText(),
                scaler_name=self.cmb_scaler.currentText(),
                encoder=self.cmb_encoder.currentText(),
                train_share=self.spn_train.value(),
                val_share=self.spn_val.value(),
                seed=self.spn_seed.value(),
                alpha=self.spn_alpha.value(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Модель", str(exc))
            return

        self._model_result = result
        self._show_model(result)

    def _show_model(self, result: dict) -> None:
        self.txt_equation.setPlainText(self._equation(result))

        table = self.tbl_weights
        coefs = result["coefs"]
        table.setRowCount(len(coefs))
        for r, row in coefs.iterrows():
            table.setItem(r, 0, QTableWidgetItem(str(row["Фактор"])))
            table.setItem(r, 1, QTableWidgetItem(f"{row['Коэффициент']:.4f}"))
            table.setItem(r, 2, QTableWidgetItem(f"{row['Вклад, %']:.1f}"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Ранг"])))

        metrics = self.tbl_metrics
        metrics.setRowCount(len(METRICS))
        for r, name in enumerate(METRICS):
            metrics.setItem(r, 0, QTableWidgetItem(name))
            for c, part in enumerate(("train", "val", "test"), start=1):
                values = result["metrics"].get(part)
                text = "—" if not values else f"{values[name]:.4f}"
                metrics.setItem(r, c, QTableWidgetItem(text))

    def show_model_charts(self) -> None:
        if not self._model_result:
            QMessageBox.information(self, "Модель", "Сначала обучите модель.")
            return
        data = plots.coef_bar(self._model_result["coefs"])
        self.model_gallery.show_single(data, "Коэффициенты модели")

    @staticmethod
    def _equation(result: dict) -> str:
        terms = [f"{row['Коэффициент']:+.4f}·{row['Фактор']}"
                 for _, row in result["coefs"].head(12).iterrows()]
        tail = " + …" if len(result["coefs"]) > 12 else ""
        body = " ".join(terms).replace("+ -", "- ")

        lines = [f"y = {result['intercept']:.4f} {body}{tail}",
                 f"Алгоритм: {result['algo']} · масштабирование: {result['scaler']} · "
                 f"кодирование: {result['encoder']}",
                 f"Объектов: train {result['split'][0]}, валидация {result['split'][1]}, "
                 f"test {result['split'][2]} · признаков после кодирования: "
                 f"{result['n_factors']}"]

        parts = (("train", "обучение"), ("val", "валидация"), ("test", "тест"))
        values = []
        for key, label in parts:
            metric = result["metrics"].get(key)
            if metric:
                values.append(f"{label}: R²={metric['R²']:.4f}, MAE={metric['MAE']:.2f}, "
                              f"RMSE={metric['RMSE']:.2f}")
        if values:
            lines.append(" · ".join(values))
        return "\n".join(lines)

    def _render(self, key: str, col: str, target: str) -> tuple[bytes, str]:
        df = self.state.df
        if key == "hist":
            return plots.hist(df, col), f"Гистограмма — {col}"
        if key == "box":
            return plots.box(df, col), f"Ящик с усами — {col}"
        if key == "scatter":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            return plots.scatter(df, col, target), f"Рассеяние — {col} / {target}"
        if key == "missing":
            return plots.missing_map(df), "Карта пропусков"
        if key == "corr_target":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            corr = correlations(df, target, _clean_factors(df.columns, target))
            return plots.corr_bar(corr, target), f"Корреляции с целью — {target}"
        if key == "heatmap":
            return plots.heatmap(df), "Тепловая карта корреляций"
        if key == "count":
            return plots.count(df, col), f"Частоты категорий — {col}"
        raise ValueError(f"Неизвестный тип графика: {key}")