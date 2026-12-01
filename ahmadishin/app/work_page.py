from __future__ import annotations

import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QTreeWidgetItem,
                             QVBoxLayout, QWidget)

from .core import plots
from .core.ml import (auto_factors, check_factor, correlations, describe, detect_kind,
                      encode_factors, factor_profile, suggest_criterion, train_model,
                      validate_pair)
from .core.plots import ANALYSIS_CHARTS
from .theme import heading
from .ui_loader import load_ui
from .widgets.gallery import PlotGallery

ALGOS = ("Линейная регрессия", "Ridge", "Lasso")
SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler", "Без масштабирования")
ENCODERS = ("One-Hot", "Ordinal", "Target", "Бинарное")
CORR_THRESHOLDS = ("0.7", "0.8", "0.9", "0.95")
DEP_KINDS = ("Положительная", "Отрицательная", "Не определена")
CRITERIA = ("Корреляция Пирсона", "Критерий Стьюдента", "Критерий Фишера")
ALPHA = 0.05
METRICS = ("R²", "MAE", "RMSE")
STATUS_COL = 5
FACTOR_CHECKS = 6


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
        self._loading_factors = False
        self._factors_loaded = False
        self._factors_dataset: int | None = None
        self._auto_chosen: list[str] = []
        self._base_df: pd.DataFrame | None = None
        self._encoded_groups: dict[str, list[str]] = {}
        self._encoded_label = ""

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
        self.btn_save_model.setObjectName("secondary")
        self.btn_eval_charts.setObjectName("secondary")

        self.gallery = self._attach_gallery(self.galleryHost)
        self.model_gallery = self._attach_gallery(self.modelGalleryHost)
        self.eval_gallery = self._attach_gallery(self.evalGalleryHost)
        self.interp_gallery = self._attach_gallery(self.interpGalleryHost)

        self.edaSplitter.setStretchFactor(0, 2)
        self.edaSplitter.setStretchFactor(1, 3)
        self.edaSplitter.setSizes([420, 860])
        self.factorsSplitter.setSizes([900, 520])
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
        self.btn_clean_factors.clicked.connect(self._clean_flagged)
        self.btn_clear_factors.clicked.connect(self._clear_factors)
        self.btn_encode.clicked.connect(self.encode_selected)
        self.btn_undo_encode.clicked.connect(self.undo_encoding)
        self.btn_save_factors.clicked.connect(self.save_factors)
        self.chk_auto_factors.toggled.connect(self._on_auto_toggled)
        self.cmb_f_corr.currentTextChanged.connect(self._on_threshold_changed)
        self.tbl_factors.itemChanged.connect(self._on_factor_toggled)
        self.btn_add_hypothesis.clicked.connect(self.add_hypothesis)
        self.btn_check_hypothesis.clicked.connect(self.check_hypothesis)
        self.btn_delete_hypothesis.clicked.connect(self.delete_hypothesis)
        self.btn_train.clicked.connect(self.train_model)
        self.btn_save_model.clicked.connect(self.save_model)
        self.btn_load_model.clicked.connect(self.show_saved_model)
        self.cmb_interp_model.currentIndexChanged.connect(self.show_saved_model)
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
        self.cmb_f_encoder.addItems(ENCODERS)
        self.cmb_f_corr.addItems(CORR_THRESHOLDS)
        self.cmb_f_corr.setCurrentText("0.9")

        self.cmb_h_kind.addItems(DEP_KINDS)
        self.cmb_h_criterion.addItems(CRITERIA)

        _set_headers(self.tbl_factors, ["Признак", "Тип", "Проп., %", "Уникальных",
                                        "r с целью", "Статус", "Вкл."])
        factor_header = self.tbl_factors.horizontalHeader()
        factor_header.setSectionResizeMode(QHeaderView.ResizeToContents)
        factor_header.setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_factors.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        _set_headers(self.tbl_hypotheses,
                     ["Фактор", "Вид зависимости", "Критерий", "Статистика",
                      "p-value", "Вывод"])
        _set_headers(self.tbl_weights, ["Фактор", "Коэффициент", "Вклад, %", "Ранг"])
        _set_headers(self.tbl_metrics, ["Метрика", "Train", "Валидация", "Test"])
        _set_headers(self.tbl_compare, ["Модель", "R²", "RMSE", "MAE"])
        _set_headers(self.tbl_interp_weights,
                     ["Фактор", "Коэффициент", "Направление", "Ранг"])
        _set_headers(self.tbl_model_compare,
                     ["Модель", "Алгоритм", "Кодирование", "R² test", "RMSE test"])

    def refresh(self) -> None:
        if self.state.dataset_id != self._factors_dataset:
            self._factors_dataset = self.state.dataset_id
            self._factors_loaded = False
            self._auto_chosen = []
            self._base_df = None
            self._encoded_groups = {}
            self._encoded_label = ""
        self.lbl_target.setText(f"Цель: {self.state.target or '—'}")
        self._refresh_dataset()
        self._refresh_eda()
        self._refresh_lists()
        self._refresh_encoded_tree()
        self._refresh_models()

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
        self._load_saved_factors(rows)

        profile = factor_profile(df, self.state.target, rows, self._threshold_value())
        auto = self.chk_auto_factors.isChecked()
        self._auto_chosen = auto_factors(df, self.state.target, rows,
                                         self._threshold_value()) if auto else []
        chosen = self._auto_chosen if auto else self.state.factors

        self._loading_factors = True
        table = self.tbl_factors
        table.setRowCount(len(profile))
        for r in range(len(profile)):
            row = profile.iloc[r]
            name = str(row["Признак"])
            value = row["r с целью"]
            status = row["Статус"]

            table.setItem(r, 0, QTableWidgetItem(name))
            table.setItem(r, 1, QTableWidgetItem(str(row["Тип"])))
            table.setItem(r, 2, QTableWidgetItem(f"{row['Проп., %']:.1f}"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Уникальных"])))
            table.setItem(r, 4, QTableWidgetItem("" if value is None else f"{value:.3f}"))
            text = str(status)
            status_item = QTableWidgetItem(text)
            if row["Дубль"]:
                status_item.setToolTip(f"дублирует «{row['Дубль']}», "
                                       f"r = {float(row['r дубля']):.3f}")
            table.setItem(r, STATUS_COL, status_item)

            if auto:
                mark = QTableWidgetItem("✓" if name in chosen else "")
                mark.setFlags(Qt.ItemIsEnabled)
                table.setItem(r, FACTOR_CHECKS, mark)
                continue

            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Checked if name in chosen else Qt.Unchecked)
            table.setItem(r, FACTOR_CHECKS, check)
        self._loading_factors = False

    def _threshold_value(self) -> float:
        try:
            return float(self.cmb_f_corr.currentText())
        except ValueError:
            return 0.9

    def _load_saved_factors(self, rows: list[str]) -> None:
        if self._factors_loaded or self.state.dataset_id is None:
            return
        saved = self.state.db.load_factors(self.state.dataset_id)
        self.state.factors = [c for c in rows if c in saved]
        self._factors_loaded = True

    def _on_auto_toggled(self, checked: bool) -> None:
        self.lbl_factors_table.setText("Доступные признаки — отбор автоматический"
                                       if checked else "Доступные признаки")
        if self.state.df is not None:
            self._fill_factors_table(self.state.df)

    def _on_threshold_changed(self, *_args) -> None:
        if self.state.df is not None:
            self._fill_factors_table(self.state.df)

    def _on_factor_toggled(self, item: QTableWidgetItem) -> None:
        if self._loading_factors or item.column() != FACTOR_CHECKS:
            return
        self.state.factors = self._selected_factors()

    def _selected_factors(self) -> list[str]:
        if self.chk_auto_factors.isChecked():
            return list(self._auto_chosen)
        rows = []
        for r in range(self.tbl_factors.rowCount()):
            item = self.tbl_factors.item(r, FACTOR_CHECKS)
            if item is not None and item.checkState() == Qt.Checked:
                name = self.tbl_factors.item(r, 0)
                if name is not None:
                    rows.append(name.text())
        return rows

    def _check_by_kind(self, kind: str) -> None:
        if self.chk_auto_factors.isChecked():
            return
        for r in range(self.tbl_factors.rowCount()):
            type_item = self.tbl_factors.item(r, 1)
            check = self.tbl_factors.item(r, FACTOR_CHECKS)
            if type_item is None or check is None:
                continue
            if type_item.text() == kind:
                check.setCheckState(Qt.Checked)

    def _clean_flagged(self) -> None:
        if self.chk_auto_factors.isChecked():
            self.chk_auto_factors.setChecked(False)
        for r in range(self.tbl_factors.rowCount()):
            status = self.tbl_factors.item(r, STATUS_COL)
            check = self.tbl_factors.item(r, FACTOR_CHECKS)
            if status is not None and status.text() and check is not None:
                check.setCheckState(Qt.Unchecked)

    def _clear_factors(self) -> None:
        if self.chk_auto_factors.isChecked():
            self.chk_auto_factors.setChecked(False)
        for r in range(self.tbl_factors.rowCount()):
            check = self.tbl_factors.item(r, FACTOR_CHECKS)
            if check is not None:
                check.setCheckState(Qt.Unchecked)

    def encode_selected(self) -> None:
        state = self.state
        if not state.has_data:
            QMessageBox.warning(self, "Кодирование", "Сначала загрузите данные.")
            return
        chosen = [c for c in self._selected_factors() if c in state.df.columns]
        if not chosen:
            QMessageBox.warning(self, "Кодирование", "Отметьте признаки для кодирования.")
            return

        encoder = self.cmb_f_encoder.currentText()
        encoded, groups = encode_factors(state.df, chosen, encoder, state.target)
        if encoded.empty:
            QMessageBox.warning(self, "Кодирование", "Не удалось закодировать признаки.")
            return

        if self._base_df is None:
            self._base_df = state.df.copy()

        keep = [c for c in state.df.columns if c not in chosen]
        state.df = pd.concat([state.df[keep], encoded], axis=1)
        self._encoded_groups = groups
        self._encoded_label = f"Кодирование: {encoder} · признаков {len(encoded.columns)}"
        state.factors = list(encoded.columns)
        self.refresh()

    def undo_encoding(self) -> None:
        if self._base_df is None:
            return
        self.state.df = self._base_df
        self._base_df = None
        self._encoded_groups = {}
        self._encoded_label = ""
        self.state.factors = []
        self._factors_loaded = False
        self.refresh()

    def _refresh_encoded_tree(self) -> None:
        tree = self.tree_encoded
        tree.clear()
        tree.setHeaderHidden(True)
        self.lbl_encoded.setText(self._encoded_label)
        self.btn_undo_encode.setEnabled(bool(self._encoded_groups))

        for source, columns in self._encoded_groups.items():
            root = QTreeWidgetItem([f"{source} → {len(columns)}"])
            tree.addTopLevelItem(root)
            for name in columns:
                QTreeWidgetItem(root, [name])
            root.setExpanded(len(self._encoded_groups) == 1)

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
        encoder = self.cmb_f_encoder.currentText()
        encoders = {}
        for col in chosen:
            encoders[col] = (encoder if detect_kind(df[col]) == "Категориальный"
                             else "—")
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

        factors = self._selected_factors()
        if not factors and self.chk_auto_factors.isChecked():
            factors = auto_factors(state.df, state.target,
                                   _clean_factors(state.df.columns, state.target),
                                   self._threshold_value())
        if not factors:
            QMessageBox.warning(self, "Модель",
                                "Отметьте факторы на вкладке «Факторы и гипотезы» "
                                "или включите «Авто».")
            return

        try:
            result = train_model(
                state.df, state.target, factors,
                algo=self.cmb_algo.currentText(),
                scaler_name=self.cmb_scaler.currentText(),
                encoder=self.cmb_f_encoder.currentText(),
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

    def save_model(self) -> None:
        state = self.state
        if not self._model_result:
            QMessageBox.information(self, "Модель", "Сначала обучите модель.")
            return
        if state.task_id is None:
            QMessageBox.warning(self, "Модель", "Сначала сохраните задачу на общей форме.")
            return

        result = self._model_result
        name = self.ed_model_name.text().strip()
        if not name:
            name = (f"{result['algo']} · {result['encoder']} · "
                    f"{result['scaler']}")
        train_share = float(self.spn_train.value())
        val_share = float(self.spn_val.value())
        test_share = round(max(0.0, 1 - train_share - val_share), 4)

        model_id = state.db.save_model(
            state.task_id, result["algo"], result["encoder"], result["scaler"],
            train_share, val_share, test_share, int(self.spn_seed.value()),
            result["intercept"], result["n_factors"], name,
        )
        state.db.save_weights(model_id, result["coefs"])
        state.db.save_metrics(model_id, result["metrics"], result["split"])
        self._refresh_models()
        QMessageBox.information(self, "Модель", f"Модель сохранена: {name}")

    def _refresh_models(self) -> None:
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        self.cmb_interp_model.blockSignals(True)
        self.cmb_interp_model.clear()
        for record in models:
            self.cmb_interp_model.addItem(record["name"], record["id"])
        self.cmb_interp_model.blockSignals(False)

        table = self.tbl_model_compare
        table.setRowCount(len(models))
        for r, record in enumerate(models):
            table.setItem(r, 0, QTableWidgetItem(record["name"] or ""))
            table.setItem(r, 1, QTableWidgetItem(record["model_type"] or ""))
            table.setItem(r, 2, QTableWidgetItem(record["encoder"] or ""))
            metrics = self.state.db.load_model(record["id"]).get("metrics", {})
            test = metrics.get("test") or {}
            table.setItem(r, 3, QTableWidgetItem(f"{test.get('R²', float('nan')):.4f}"))
            table.setItem(r, 4, QTableWidgetItem(f"{test.get('RMSE', float('nan')):.2f}"))

    def show_saved_model(self) -> None:
        model_id = self.cmb_interp_model.currentData()
        if model_id is None:
            return
        record = self.state.db.load_model(model_id)
        if not record:
            return

        table = self.tbl_interp_weights
        coefs = record["coefs"]
        table.setRowCount(len(coefs))
        for r, row in enumerate(coefs):
            value = float(row["Коэффициент"])
            table.setItem(r, 0, QTableWidgetItem(str(row["Фактор"])))
            table.setItem(r, 1, QTableWidgetItem(f"{value:.4f}"))
            table.setItem(r, 2, QTableWidgetItem("рост" if value >= 0 else "снижение"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Ранг"])))

        self.txt_conclusion.setPlainText(self._saved_conclusion(record))

    @staticmethod
    def _saved_conclusion(record: dict) -> str:
        test = (record.get("metrics") or {}).get("test") or {}
        top = (record.get("coefs") or [])[:3]
        parts = [f"Модель «{record.get('name')}»: {record.get('model_type')}, "
                 f"кодирование {record.get('encoder')}, масштабирование "
                 f"{record.get('scaler')}."]
        if test:
            parts.append(f"R² на тесте = {test.get('R²', float('nan')):.4f}, "
                         f"MAE = {test.get('MAE', float('nan')):.2f}, "
                         f"RMSE = {test.get('RMSE', float('nan')):.2f}.")
        if top:
            strongest = ", ".join(f"{row['Фактор']} ({float(row['Коэффициент']):+.3f})"
                                  for row in top)
            parts.append(f"Наибольший вклад: {strongest}.")
        return " ".join(parts)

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

        self.model_gallery.show_single(plots.coef_bar(result["coefs"]),
                                       "Коэффициенты модели")

    @staticmethod
    def _equation(result: dict) -> str:
        coefs = result["coefs"]
        terms = [f"{row['Коэффициент']:+.4f}·{row['Фактор']}"
                 for _, row in coefs.head(12).iterrows()]
        terms = [t.replace("+ -", "- ") for t in terms]
        tail = " + …" if len(coefs) > 12 else ""
        body = " ".join(terms) + tail

        lines = [f"y = {result['intercept']:.4f} {body}",
                 f"Алгоритм: {result['algo']} · масштабирование: {result['scaler']} · "
                 f"кодирование: {result['encoder']}",
                 f"Объектов: train {result['split'][0]}, валидация {result['split'][1]}, "
                 f"test {result['split'][2]} · факторов {result['n_source']}, "
                 f"признаков после кодирования {result['n_factors']}"]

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
            return plots.hist(df, col), f"Гистограмма распределения — {col}"
        if key == "box":
            return plots.box(df, col), f"Диаграмма размаха — {col}"
        if key == "scatter":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            return plots.scatter(df, col, target), f"Диаграмма рассеяния — {col} / {target}"
        if key == "missing":
            return plots.missing_map(df), "Матрица пропусков"
        if key == "corr_target":
            if not target:
                raise ValueError("Не задана целевая переменная.")
            corr = correlations(df, target, _clean_factors(df.columns, target))
            return plots.corr_bar(corr, target), f"Корреляции с целью — {target}"
        if key == "heatmap":
            return plots.heatmap(df), "Тепловая карта корреляций"
        if key == "count":
            return plots.count(df, col), f"Распределение частот — {col}"
        raise ValueError(f"Неизвестный тип графика: {key}")