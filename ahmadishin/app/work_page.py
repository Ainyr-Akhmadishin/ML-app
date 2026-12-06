from __future__ import annotations

import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics
from PyQt5.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox, QSizePolicy,
                             QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .core import plots
from .core.ml import (auto_factors, check_factor, compare_candidates,
                      correlations, describe, detect_kind, encode_factors,
                      factor_importance, factor_profile, suggest_criterion,
                      train_model, validate_pair)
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
METRICS = ("MAE", "MSE", "R²")
STRONG_SHARE = 10.0
WEAK_SHARE = 1.0
STATUS_COL = 5
FACTOR_CHECKS = 6
TYPE_SHORT = {"Числовой": "Числ.", "Категориальный": "Кат."}
STATUS_SHORT = {"постоянный": "пост."}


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


def _balance_columns(table: QTableWidget) -> None:
    """Ширины по содержимому, остаток делится пропорционально: без пустот и растянутой колонки."""
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.Interactive)
    metrics = header.fontMetrics()
    widths = []
    for column in range(table.columnCount()):
        item = table.horizontalHeaderItem(column)
        head = metrics.horizontalAdvance(item.text() if item else "") + 24
        widths.append(max(table.sizeHintForColumn(column) + 12, head))
    total = sum(widths) or 1
    free = table.viewport().width() - total
    if free > 0:
        widths = [w + free * w / total for w in widths]
    for column, width in enumerate(widths):
        header.resizeSection(column, int(width))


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
        self._base_factors: list[str] = []
        self._encoded_groups: dict[str, list[str]] = {}
        self._encoded_label = ""
        self._row_kinds: dict[int, tuple[str, str | None]] = {}
        self._expanded_groups: set[str] = set()
        self._cv_results: list[dict] = []
        self._cv_width = 0
        self._factors_width = 0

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
                      self.lbl_cv_title, self.lbl_cv_params, self.lbl_cv_hint,
                      self.lbl_interp_weights, self.lbl_conclusion):
            label.setObjectName("section")
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.lbl_cv_hint.setObjectName("hint")

        for card in (self.box_model_params, self.box_metrics, self.box_compare,
                     self.box_cv_params):
            card.setObjectName("card")
        self.box_model_params.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.box_cv_params.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        self.btn_back.setObjectName("ghost")
        self.btn_build_all.setObjectName("secondary")
        self.btn_numeric.setObjectName("secondary")
        self.btn_categorical.setObjectName("secondary")
        self.btn_clear_factors.setObjectName("ghost")
        self.btn_check_hypothesis.setObjectName("secondary")
        self.btn_save_model.setObjectName("secondary")
        self.btn_cv_mode.setObjectName("secondary")
        self.btn_cv_add.setObjectName("secondary")
        self.btn_cv_use.setObjectName("secondary")
        self.btn_cv_remove.setObjectName("ghost")
        self.btn_cv_clear.setObjectName("ghost")
        self.btn_cv_exit.setObjectName("ghost")

        self.gallery = self._attach_gallery(self.galleryHost)
        self.model_gallery = self._attach_gallery(self.modelGalleryHost)
        self.cv_gallery = self._attach_gallery(self.cvGalleryHost)
        self.eval_gallery = self._attach_gallery(self.evalGalleryHost)
        self.interp_gallery = self._attach_gallery(self.interpGalleryHost)

        self.edaSplitter.setStretchFactor(0, 2)
        self.edaSplitter.setStretchFactor(1, 3)
        self.edaSplitter.setSizes([420, 860])
        self.factorsSplitter.setSizes([900, 520])
        self.modelSplitter.setSizes([480, 800])
        self.cvSplitter.setSizes([220, 520])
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
        self.btn_cv_mode.clicked.connect(self.open_cv_mode)
        self.btn_cv_exit.clicked.connect(self.close_cv_mode)
        self.btn_cv_add.clicked.connect(self.add_candidate)
        self.btn_cv_use.clicked.connect(self.apply_candidate)
        self.btn_cv_remove.clicked.connect(self.remove_candidate)
        self.btn_cv_clear.clicked.connect(self.clear_candidates)
        self.tbl_candidates.itemSelectionChanged.connect(self._on_candidate_selected)
        self.btn_load_model.clicked.connect(self.show_saved_model)
        self.cmb_interp_model.currentIndexChanged.connect(self.show_saved_model)
        self.cmb_eval_model.currentIndexChanged.connect(self.show_eval_model)
        self.tbl_hypotheses.itemSelectionChanged.connect(self._on_hypothesis_selected)
        self.cmb_h_factor.currentTextChanged.connect(self._on_factor_changed)
        self.cmb_h_target.currentTextChanged.connect(self._on_form_context_changed)
        self.cmb_f_encoder.currentTextChanged.connect(self._sync_encoder_labels)
        for combo, spin in ((self.cmb_algo, self.spn_alpha),
                            (self.cmb_cv_algo, self.spn_cv_alpha)):
            combo.currentTextChanged.connect(
                lambda text, s=spin: s.setEnabled(text in ("Ridge", "Lasso")))

    @staticmethod
    def _attach_gallery(host) -> PlotGallery:
        gallery = PlotGallery()
        layout = host.layout()
        if layout is None:
            layout = QVBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(gallery)
        return gallery

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_factors_dataset", None) is not None \
                and self.tbl_factors.rowCount():
            width = self.tbl_factors.viewport().width()
            if width != getattr(self, "_factors_width", None):
                self._factors_width = width
                self._fit_name_column()
        if not getattr(self, "_cv_results", None):
            return
        width = self.tbl_candidates.viewport().width()
        if width != self._cv_width:
            self._cv_width = width
            _balance_columns(self.tbl_candidates)

    def _prepare_interface(self) -> None:
        self.cmb_algo.addItems(ALGOS)
        self.cmb_scaler.addItems(SCALERS)
        self.cmb_f_encoder.addItems(ENCODERS)
        self.cmb_cv_algo.addItems(ALGOS)
        self.cmb_cv_scaler.addItems(SCALERS)
        self.cmb_cv_encoder.addItems(ENCODERS)
        self.cmb_f_corr.addItems(CORR_THRESHOLDS)
        self.cmb_f_corr.setCurrentText("0.9")
        self._sync_encoder_labels()
        self.spn_alpha.setEnabled(False)
        self.spn_cv_alpha.setEnabled(False)

        self.cmb_h_kind.addItems(DEP_KINDS)
        self.cmb_h_criterion.addItems(CRITERIA)

        _set_headers(self.tbl_factors, ["Признак", "Тип", "Проп., %", "Уник.",
                                        "Связь", "Статус", "Вкл."])
        self.tbl_factors.horizontalHeaderItem(3).setToolTip("Уникальных значений")
        self.tbl_factors.horizontalHeaderItem(4).setToolTip(
            "r Пирсона для числовых, корреляционное отношение η для категориальных")
        factor_header = self.tbl_factors.horizontalHeader()
        factor_header.setSectionResizeMode(QHeaderView.Interactive)
        factor_header.setMinimumSectionSize(40)
        self.tbl_factors.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tbl_factors.cellClicked.connect(self._on_factor_row_clicked)

        self.lbl_encoded.setObjectName("chip")
        self.lbl_encoded.setVisible(False)
        self.btn_undo_encode.setEnabled(False)

        _set_headers(self.tbl_hypotheses,
                     ["Фактор", "Вид зависимости", "Критерий", "Статистика",
                      "p-value", "Вывод"])
        _set_headers(self.tbl_weights, ["Фактор", "Коэффициент", "Вклад, %", "Ранг"])
        _set_headers(self.tbl_metrics, ["Метрика", "Train", "Валидация", "Test",
                                        "95 % ДИ (test)"])
        _set_headers(self.tbl_compare, ["Модель", "MAE", "MSE", "R²"])
        _set_headers(self.tbl_candidates,
                     ["Название", "Алгоритм", "alpha", "Масштаб", "Кодирование",
                      "train/val · k", "seed", "MAE", "MSE", "R²"])
        cand_header = self.tbl_candidates.horizontalHeader()
        cand_header.setSectionResizeMode(QHeaderView.Interactive)
        cand_header.setMinimumSectionSize(46)
        cand_header.setFixedHeight(36)
        self.tbl_candidates.verticalHeader().setDefaultSectionSize(30)
        self.tbl_candidates.setWordWrap(False)
        _set_headers(self.tbl_interp_weights,
                     ["Фактор", "Коэффициент", "Вклад, %", "Направление"])
        _set_headers(self.tbl_model_compare,
                     ["Модель", "Алгоритм", "Кодирование", "MAE", "MSE", "R²"])

    def refresh(self) -> None:
        if self.state.dataset_id != self._factors_dataset:
            self._factors_dataset = self.state.dataset_id
            self._factors_loaded = False
            self._auto_chosen = []
            self._base_df = None
            self._base_factors = []
            self._encoded_groups = {}
            self._encoded_label = ""
            self._expanded_groups = set()
            self._cv_results = []
            self._fill_candidates_table()
            self._fill_candidates_chart()
            self.modelStack.setCurrentWidget(self.page_train)
        self.lbl_target.setText(f"Цель: {self.state.target or '—'}")
        self._refresh_dataset()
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
        self._refresh_encoded_label()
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
        chosen = set(self._auto_chosen if auto else self.state.factors)

        by_name = {str(row["Признак"]): row for _, row in profile.iterrows()}
        child_source: dict[str, str] = {}
        for source, columns in self._encoded_groups.items():
            if len(columns) > 1:
                for column in columns:
                    child_source[column] = source

        entries: list[tuple[str, str, str | None, object]] = []
        blocks: list[list[tuple[str, str, str | None, object]]] = []
        seen: set[str] = set()
        for name in [str(r["Признак"]) for _, r in profile.iterrows()]:
            source = child_source.get(name)
            if source is None:
                blocks.append([("factor", name, None, by_name[name])])
                continue
            if source in seen:
                continue
            seen.add(source)
            block = [("group", source, source, None)]
            if source in self._expanded_groups:
                for column in self._encoded_groups[source]:
                    if column in by_name:
                        block.append(("child", column, source, by_name[column]))
            blocks.append(block)

        entries = [entry for block in blocks for entry in block]

        self._loading_factors = True
        self._row_kinds = {}
        table = self.tbl_factors
        table.setRowCount(len(entries))
        group_tint = QBrush(QColor("#e8efff"))
        child_tint = QBrush(QColor("#f7faff"))

        for r, (kind, name, source, row) in enumerate(entries):
            self._row_kinds[r] = (kind, source)
            if kind == "group":
                columns = self._encoded_groups[name]
                arrow = "▼" if name in self._expanded_groups else "▶"
                head = QTableWidgetItem(f"{arrow} {name}")
                head.setData(Qt.UserRole, name)
                font = QFont(head.font())
                font.setBold(True)
                head.setFont(font)
                head.setForeground(QBrush(QColor("#3730a3")))
                head.setToolTip(f"{len(columns)} столбцов · нажмите, "
                                f"чтобы развернуть или свернуть")
                table.setItem(r, 0, head)
                for column, text in ((1, "гр."), (2, ""), (3, str(len(columns))),
                                     (4, ""), (STATUS_COL, "")):
                    item = QTableWidgetItem(text)
                    item.setBackground(group_tint)
                    table.setItem(r, column, item)
                table.item(r, 1).setToolTip(f"группа из {len(columns)} столбцов")
                head.setBackground(group_tint)

                count = sum(1 for c in columns if c in chosen)
                if auto:
                    mark = QTableWidgetItem("✓" if count == len(columns) else "")
                    mark.setFlags(Qt.ItemIsEnabled)
                else:
                    mark = QTableWidgetItem()
                    mark.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                    mark.setCheckState(Qt.Checked if count == len(columns)
                                       else Qt.PartiallyChecked if count else Qt.Unchecked)
                mark.setBackground(group_tint)
                table.setItem(r, FACTOR_CHECKS, mark)
                continue

            value = row["r с целью"]
            status = row["Статус"]
            shown = f"    {name}" if kind == "child" else name
            name_item = QTableWidgetItem(shown)
            name_item.setData(Qt.UserRole, name)
            name_item.setToolTip(str(name))
            table.setItem(r, 0, name_item)
            type_item = QTableWidgetItem(TYPE_SHORT.get(str(row["Тип"]), str(row["Тип"])))
            type_item.setData(Qt.UserRole, str(row["Тип"]))
            type_item.setToolTip(str(row["Тип"]))
            table.setItem(r, 1, type_item)
            table.setItem(r, 2, QTableWidgetItem(f"{row['Проп., %']:.1f}"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Уникальных"])))
            link = QTableWidgetItem("" if value is None else f"{value:.3f}")
            if value is not None and str(row["Тип"]) != "Числовой":
                omega2 = row["ω²"]
                link.setToolTip(
                    f"η = {float(value):.3f}" + (
                        f", ω² = {float(omega2):.3f}" if omega2 is not None else ""))
            table.setItem(r, 4, link)
            status_item = QTableWidgetItem(STATUS_SHORT.get(str(status), str(status)))
            status_item.setToolTip(str(status))
            if row["Дубль"]:
                status_item.setToolTip(f"дублирует «{row['Дубль']}», "
                                       f"r = {float(row['r дубля']):.3f}")
            table.setItem(r, STATUS_COL, status_item)

            if kind == "child":
                for column in (0, 1, 2, 3, 4, STATUS_COL):
                    table.item(r, column).setBackground(child_tint)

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
        self._fit_name_column()

    def _fit_name_column(self) -> None:
        table = self.tbl_factors
        header = table.horizontalHeader()
        body = table.fontMetrics()
        bold = QFont(table.font())
        bold.setBold(True)
        head = QFontMetrics(bold)
        for column in range(1, table.columnCount()):
            title = table.horizontalHeaderItem(column)
            need = head.horizontalAdvance(title.text() if title else "")
            if column == STATUS_COL:
                for r in range(table.rowCount()):
                    item = table.item(r, column)
                    if item is not None:
                        need = max(need, body.horizontalAdvance(item.text()))
            width = need + 24
            header.setSectionResizeMode(column, QHeaderView.Interactive)
            header.resizeSection(column, width)
        # Название тянется на остаток ширины: при любой ширине окна
        # горизонтальная прокрутка не появляется.
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def _threshold_value(self) -> float:
        try:
            return float(self.cmb_f_corr.currentText())
        except ValueError:
            return 0.9

    def _sync_encoder_labels(self) -> None:
        """Показывает, какое кодирование сейчас выбрано на вкладке «Факторы»."""
        self.lbl_m_encoder_hint.setText(
            f"«{self.cmb_f_encoder.currentText()}» — на вкладке «Факторы»")

    def _load_saved_factors(self, rows: list[str]) -> None:
        if self._factors_loaded or self.state.dataset_id is None:
            return
        if self._encoded_groups:
            self._factors_loaded = True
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
        kind, source = self._row_kinds.get(item.row(), (None, None))
        if kind == "group" and source:
            self._apply_group_toggle(source, item.checkState())
        self.state.factors = self._selected_factors()
        if kind == "child" and source:
            self._sync_group_mark(source)

    def _sync_group_mark(self, source: str) -> None:
        columns = self._encoded_groups.get(source, [])
        chosen = set(self._selected_factors())
        count = sum(1 for c in columns if c in chosen)
        for r in range(self.tbl_factors.rowCount()):
            if self._row_kinds.get(r) != ("group", source):
                continue
            mark = self.tbl_factors.item(r, FACTOR_CHECKS)
            if mark is None or not (mark.flags() & Qt.ItemIsUserCheckable):
                return
            self._loading_factors = True
            mark.setCheckState(Qt.Checked if count == len(columns)
                               else Qt.PartiallyChecked if count else Qt.Unchecked)
            self._loading_factors = False
            return

    def _apply_group_toggle(self, source: str, state) -> None:
        columns = self._encoded_groups.get(source, [])
        checked = state == Qt.Checked
        self._loading_factors = True
        for r in range(self.tbl_factors.rowCount()):
            kind, name = self._row_kinds.get(r, (None, None))
            if kind != "child" or name not in columns:
                continue
            child = self.tbl_factors.item(r, FACTOR_CHECKS)
            if child is not None:
                child.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self._loading_factors = False

    def _on_factor_row_clicked(self, row: int, column: int) -> None:
        kind, source = self._row_kinds.get(row, (None, None))
        if kind != "group" or not source or column == FACTOR_CHECKS:
            return
        if source in self._expanded_groups:
            self._expanded_groups.discard(source)
        else:
            self._expanded_groups.add(source)
        self._fill_factors_table(self.state.df)

    def _selected_factors(self) -> list[str]:
        if self.chk_auto_factors.isChecked():
            return list(self._auto_chosen)
        table = self.tbl_factors
        plain: list[str] = []
        group_state: dict[str, object] = {}
        child_checked: dict[str, list[str]] = {}
        for r in range(table.rowCount()):
            item = table.item(r, FACTOR_CHECKS)
            if item is None:
                continue
            kind, source = self._row_kinds.get(r, (None, None))
            if kind == "group" and source:
                group_state[source] = item.checkState()
                child_checked.setdefault(source, [])
                continue
            name_item = table.item(r, 0)
            value = name_item.data(Qt.UserRole) if name_item is not None else None
            if kind == "child" and source:
                if item.checkState() == Qt.Checked and value:
                    child_checked[source].append(str(value))
                continue
            if item.checkState() == Qt.Checked:
                plain.append(str(value) if value else name_item.text().strip())

        for source, columns in self._encoded_groups.items():
            if source not in group_state:
                continue
            if source in self._expanded_groups:
                plain.extend(child_checked.get(source, []))
            elif group_state[source] == Qt.Checked:
                plain.extend(columns)
            elif group_state[source] == Qt.PartiallyChecked:
                plain.extend(c for c in columns if c in self.state.factors)
        return list(dict.fromkeys(plain))

    def _check_by_kind(self, kind: str) -> None:
        if self.chk_auto_factors.isChecked():
            return
        for r in range(self.tbl_factors.rowCount()):
            type_item = self.tbl_factors.item(r, 1)
            check = self.tbl_factors.item(r, FACTOR_CHECKS)
            if type_item is None or check is None:
                continue
            if (type_item.data(Qt.UserRole) or type_item.text()) == kind:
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
            self._base_factors = self._selected_factors()

        encoded.index = state.df.index
        parts = []
        used: set[str] = set()
        for column in state.df.columns:
            if column not in chosen:
                parts.append(state.df[column])
                continue
            produced = [c for c in groups.get(column, []) if c in encoded.columns]
            if not produced and column in encoded.columns:
                produced = [column]
            parts.extend(encoded[c] for c in produced)
            used.update(produced)
        for column in encoded.columns:
            if column not in used:
                parts.append(encoded[column])
        state.df = pd.concat(parts, axis=1)
        self._encoded_groups = groups
        produced = sum(len(cols) for cols in groups.values())
        self._encoded_label = (f"Кодирование: {encoder} · {len(chosen)} → {produced} · "
                               f"▸ разверните группу")
        self._expanded_groups = set()
        state.factors = list(encoded.columns)
        # После кодирования автоподбор по исходным столбцам уже не применим:
        # снимаем «Авто», чтобы отметились все полученные столбцы и их можно
        # было снимать вручную.
        if self.chk_auto_factors.isChecked():
            self.chk_auto_factors.setChecked(False)
        self.refresh()

    def undo_encoding(self) -> None:
        if self._base_df is None:
            return
        self.state.df = self._base_df
        self.state.factors = self._base_factors
        self._base_df = None
        self._base_factors = []
        self._encoded_groups = {}
        self._encoded_label = ""
        self._expanded_groups = set()
        self._factors_loaded = True
        self.refresh()

    def _refresh_encoded_label(self) -> None:
        active = bool(self._encoded_groups)
        self.lbl_encoded.setText(self._encoded_label)
        self.lbl_encoded.setVisible(active)
        self.btn_undo_encode.setEnabled(active)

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
        self.lbl_metrics.setText("Метрики качества")
        table = self.tbl_metrics
        table.setRowCount(len(METRICS))
        for r, metric in enumerate(METRICS):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c in (1, 2, 3, 4):
                table.setItem(r, c, QTableWidgetItem("—"))

    def _current_factors(self) -> list[str] | None:
        """Факторы для обучения: выбранные вручную или подобранные «Авто»."""
        state = self.state
        factors = self._selected_factors()
        if not factors and self.chk_auto_factors.isChecked():
            factors = auto_factors(state.df, state.target,
                                   _clean_factors(state.df.columns, state.target),
                                   self._threshold_value())
        if not factors:
            QMessageBox.warning(self, "Модель",
                                "Отметьте факторы на вкладке «Факторы и гипотезы» "
                                "или включите «Авто».")
            return None
        return factors

    def train_model(self) -> None:
        state = self.state
        if not state.has_data or not state.target:
            QMessageBox.warning(self, "Модель", "Сначала загрузите данные и задайте цель.")
            return

        factors = self._current_factors()
        if factors is None:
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

    def open_cv_mode(self) -> None:
        """Открывает подбор: нижняя панель заменяется рабочим столом кросс-валидации."""
        if not self._cv_results:
            self.cmb_cv_algo.setCurrentText(self.cmb_algo.currentText())
            self.cmb_cv_scaler.setCurrentText(self.cmb_scaler.currentText())
            self.cmb_cv_encoder.setCurrentText(self.cmb_f_encoder.currentText())
            self.spn_cv_alpha.setValue(self.spn_alpha.value())
            self.spn_cv_train.setValue(self.spn_train.value())
            self.spn_cv_val.setValue(self.spn_val.value())
            self.spn_cv_seed.setValue(self.spn_seed.value())
        self.ed_cv_name.clear()
        self.modelStack.setCurrentWidget(self.page_cv)
        self._sync_cv_controls()

    def close_cv_mode(self) -> None:
        self.modelStack.setCurrentWidget(self.page_train)

    def _candidate_config(self) -> dict:
        return {
            "name": self.ed_cv_name.text().strip(),
            "algo": self.cmb_cv_algo.currentText(),
            "alpha": self.spn_cv_alpha.value(),
            "scaler": self.cmb_cv_scaler.currentText(),
            "encoder": self.cmb_cv_encoder.currentText(),
            "train_share": self.spn_cv_train.value(),
            "val_share": self.spn_cv_val.value(),
            "seed": self.spn_cv_seed.value(),
        }

    def add_candidate(self) -> None:
        state = self.state
        if not state.has_data or not state.target:
            QMessageBox.warning(self, "Модель", "Сначала загрузите данные и задайте цель.")
            return

        factors = self._current_factors()
        if factors is None:
            return

        config = self._candidate_config()
        if not config["name"]:
            config["name"] = self._short_label(config)

        try:
            result = compare_candidates(
                state.df, state.target, factors, [config],
                folds=self.spn_cv_folds.value(),
            )[0]
        except Exception as exc:
            QMessageBox.warning(self, "Модель", str(exc))
            return

        result["name"] = config["name"]
        self._cv_results.append(result)
        self._fill_candidates_table()
        self._fill_candidates_chart()
        self.ed_cv_name.clear()

    @staticmethod
    def _short_label(item: dict) -> str:
        """Короткая подпись кандидата: алгоритм, alpha, масштаб, кодирование."""
        scaler = {"StandardScaler": "Std", "MinMaxScaler": "MinMax",
                  "RobustScaler": "Robust", "Без масштабирования": "без масшт."}.get(
                      item["scaler"], item["scaler"])
        parts = [item["algo"]]
        if item["algo"] in ("Ridge", "Lasso"):
            parts.append(f"α={item['alpha']:g}")
        parts.extend((scaler, item["encoder"]))
        return " · ".join(parts)

    def remove_candidate(self) -> None:
        row = self.tbl_candidates.currentRow()
        if not 0 <= row < len(self._cv_results):
            return
        self._cv_results.pop(row)
        self._fill_candidates_table()
        self._fill_candidates_chart()

    def clear_candidates(self) -> None:
        self._cv_results = []
        self._fill_candidates_table()
        self._fill_candidates_chart()

    @staticmethod
    def _candidate_alpha(item: dict) -> str:
        return "—" if item["algo"] == "Линейная регрессия" else f"{item['alpha']:g}"

    def _fill_candidates_table(self) -> None:
        table = self.tbl_candidates
        results = self._cv_results
        table.blockSignals(True)
        table.setRowCount(len(results))
        best = (min(range(len(results)),
                    key=lambda i: results[i]["metrics"]["MAE"][0])
                if results else -1)
        for r, item in enumerate(results):
            cells = [
                item.get("name", ""),
                item["algo"],
                self._candidate_alpha(item),
                item["scaler"],
                item["encoder"],
                f"{item['train_share']:.2f}/{item['val_share']:.2f} · {item['folds']}",
                str(item["seed"]),
                *(f"{item['metrics'][m][0]:.4f}" for m in METRICS),
            ]
            for c, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if r == best:
                    cell.setBackground(QBrush(QColor("#dcfce7")))
                    font = cell.font()
                    font.setBold(True)
                    cell.setFont(font)
                table.setItem(r, c, cell)
        table.blockSignals(False)
        table.setWordWrap(False)
        for r in range(table.rowCount()):
            table.setRowHeight(r, 30)
        if results:
            table.selectRow(best)
        self._cv_width = table.viewport().width()
        _balance_columns(table)
        row_h = 30
        head = table.horizontalHeader().height() + 2 * table.frameWidth() + 10
        max_rows = max(2, (250 - head) // row_h)
        height = head + min(len(results), max_rows) * row_h
        table.setFixedHeight(height)
        table.verticalScrollBar().setValue(0)
        rest = max(240, self.cvSplitter.height() - height - 52)
        self.cvSplitter.setSizes([height + 52, rest])
        self.lbl_cv_count.setText(f"Кандидатов: {len(results)}")
        self._sync_cv_controls()

    def _sync_cv_controls(self) -> None:
        row = self.tbl_candidates.currentRow()
        has_rows = bool(self._cv_results)
        valid = 0 <= row < len(self._cv_results)
        self.btn_cv_use.setEnabled(valid)
        self.btn_cv_remove.setEnabled(valid)
        self.btn_cv_clear.setEnabled(has_rows)

    def _fill_candidates_chart(self) -> None:
        results = self._cv_results
        if not results:
            self.cv_gallery.clear()
            return
        names = [item.get("name") or item["algo"] for item in results]
        values = {metric: [item["metrics"][metric][0] for item in results]
                  for metric in METRICS}
        intervals = {metric: [(item["metrics"][metric][0] - item["metrics"][metric][1],
                               item["metrics"][metric][0] + item["metrics"][metric][1])
                              for item in results]
                     for metric in METRICS}
        self.cv_gallery.show_single(
            plots.metrics_bar(names, values, intervals,
                              f"Кандидаты ({results[0]['folds']}-fold, train+val)",
                              figsize=(14.0, max(3.4, 0.30 * len(results) + 1.2))),
            f"Сравнение кандидатов: {results[0]['folds']}-fold на train+val")

    def _on_candidate_selected(self) -> None:
        self._sync_cv_controls()

    def apply_candidate(self) -> None:
        """Переносит настройки выбранного кандидата в обучение и закрывает подбор."""
        row = self.tbl_candidates.currentRow()
        if not 0 <= row < len(self._cv_results):
            return
        item = self._cv_results[row]
        self.cmb_algo.setCurrentText(item["algo"])
        self.cmb_scaler.setCurrentText(item["scaler"])
        self.cmb_f_encoder.setCurrentText(item["encoder"])
        self.spn_alpha.setValue(item["alpha"])
        self.spn_train.setValue(item["train_share"])
        self.spn_val.setValue(item["val_share"])
        self.spn_seed.setValue(item["seed"])
        self.ed_model_name.setText(item.get("name", ""))
        self.close_cv_mode()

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
        state.db.save_metrics(model_id, result["metrics"], result["split"],
                              ci=result.get("ci"), n_boot=result.get("n_boot", 0),
                              conf=result.get("conf", 0.95))
        self._refresh_models(select_id=model_id)
        QMessageBox.information(self, "Модель", f"Модель сохранена: {name}")

    def _refresh_models(self, select_id: int | None = None) -> None:
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        for combo in (self.cmb_interp_model, self.cmb_eval_model):
            combo.blockSignals(True)
            combo.clear()
            for record in models:
                combo.addItem(record["name"] or f"Модель {record['id']}", record["id"])
            if select_id is not None:
                index = combo.findData(select_id)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self._fill_eval_compare(models)
        self._fill_interp_compare(models)
        self.show_eval_model()
        self.show_saved_model()
        self._build_eval_charts()

    def _part_metrics(self, record: dict, part: str) -> dict:
        values = dict(((record.get("metrics") or {}).get(part)) or {})
        if "MSE" not in values and "RMSE" in values:
            values["MSE"] = float(values["RMSE"]) ** 2
        return values

    def _fill_eval_compare(self, models: list[dict]) -> None:
        table = self.tbl_compare
        table.setRowCount(len(models))
        for r, record in enumerate(models):
            table.setItem(r, 0, QTableWidgetItem(record["name"] or ""))
            loaded = self.state.db.load_model(record["id"])
            test = self._part_metrics(loaded, "test")
            for c, metric in enumerate(METRICS, start=1):
                value = test.get(metric)
                text = "—" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))

    def _fill_interp_compare(self, models: list[dict]) -> None:
        """Таблица сравнения сохранённых моделей на вкладке «Интерпретация»."""
        table = self.tbl_model_compare
        table.setRowCount(len(models))
        for r, record in enumerate(models):
            table.setItem(r, 0, QTableWidgetItem(record["name"] or ""))
            table.setItem(r, 1, QTableWidgetItem(record["model_type"] or ""))
            table.setItem(r, 2, QTableWidgetItem(record["encoder"] or ""))
            test = self._part_metrics(self.state.db.load_model(record["id"]), "test")
            for c, metric in enumerate(METRICS, start=3):
                value = test.get(metric)
                text = "—" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
        # Панель узкая: название тянется и обрезается многоточием, служебные
        # колонки фиксированы по содержимому — горизонтальной прокрутки нет.
        header = table.horizontalHeader()
        caps = (None, 118, 142, 64, 64, 64)
        bold = QFont(header.font())
        bold.setBold(True)
        bold_metrics = QFontMetrics(bold)
        for column, cap in enumerate(caps[1:], start=1):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
            hint = table.sizeHintForColumn(column) + 12
            head = bold_metrics.horizontalAdvance(
                table.horizontalHeaderItem(column).text()) + 20
            header.resizeSection(column, min(max(hint, head), cap))
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for r in range(table.rowCount()):
            for c in range(table.columnCount()):
                item = table.item(r, c)
                if item is not None:
                    item.setToolTip(item.text())

    def show_eval_model(self) -> None:
        model_id = self.cmb_eval_model.currentData()
        if model_id is None:
            self._fill_metrics_table()
            return
        record = self.state.db.load_model(model_id)
        if not record:
            self._fill_metrics_table()
            return

        self.lbl_metrics.setText(f"Метрики качества — {record.get('name') or 'модель'}")
        metrics = self.tbl_metrics
        metrics.setRowCount(len(METRICS))
        ci = record.get("ci") or {}
        for r, name in enumerate(METRICS):
            metrics.setItem(r, 0, QTableWidgetItem(name))
            for c, part in enumerate(("train", "val", "test"), start=1):
                values = self._part_metrics(record, part)
                value = values.get(name)
                text = "—" if value is None else f"{float(value):.4f}"
                metrics.setItem(r, c, QTableWidgetItem(text))
            bounds = ci.get(name)
            metrics.setItem(r, 4, QTableWidgetItem(
                "—" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))

    def _build_eval_charts(self) -> None:
        models = self.state.db.list_models(self.state.task_id) if self.state.task_id else []
        names: list[str] = []
        values: dict[str, list[float]] = {metric: [] for metric in METRICS}
        intervals: dict[str, list[tuple[float, float] | None]] = {
            metric: [] for metric in METRICS}
        for record in models:
            loaded = self.state.db.load_model(record["id"])
            test = self._part_metrics(loaded, "test")
            if not test:
                continue
            names.append(record["name"] or f"Модель {record['id']}")
            ci = loaded.get("ci") or {}
            for metric in METRICS:
                values[metric].append(float(test.get(metric, 0.0)))
                bounds = ci.get(metric)
                intervals[metric].append(None if not bounds
                                         else (float(bounds[0]), float(bounds[1])))
        if not names:
            self.eval_gallery.clear()
            return
        self.eval_gallery.show_single(
            plots.metrics_bar(names, values, intervals),
            "Метрики сохранённых моделей на тесте")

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

        table = self.tbl_interp_weights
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
            table.setItem(r, 3, cell)

        self.txt_conclusion.setPlainText(
            self._saved_conclusion(record, importance))

    def _importance_for(self, record: dict) -> pd.DataFrame:
        """Сводит веса модели к исходным факторам (для таблицы и вывода)."""
        columns = ([str(c) for c in self.state.df.columns]
                   if self.state.df is not None else [])
        return factor_importance(pd.DataFrame(record.get("coefs") or []), columns)

    def _saved_conclusion(self, record: dict, importance: pd.DataFrame) -> str:
        test = self._part_metrics(record, "test")
        parts = []
        details = []
        if record.get("encoder"):
            details.append(f"кодирование {record['encoder']}")
        if record.get("scaler"):
            details.append(f"масштабирование {record['scaler']}")
        if details:
            joined = "; ".join(details)
            parts.append(joined[:1].upper() + joined[1:] + ".")
        if test:
            explained = ""
            if test.get("R²") is not None:
                explained = f" (объясняет {float(test['R²']) * 100:.0f} % разброса)"

            def num(key: str) -> str:
                value = float(test.get(key, float("nan")))
                # Для долей нужны знаки после запятой, для крупных величин
                # (например, цены) они только мешают.
                return f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"

            parts.append(f"Тест: R² = {float(test.get('R²', float('nan'))):.4f}"
                         f"{explained}, MAE = {num('MAE')}, MSE = {num('MSE')}.")

        if importance is None or len(importance) == 0:
            return " ".join(parts)

        def names(frame: pd.DataFrame, limit: int = 3,
                  with_dir: bool = False) -> str:
            # «и ещё 1» читается хуже самого названия — добираем последний фактор.
            if 0 < len(frame) - limit <= 1:
                limit += 1
            items = []
            for _, row in frame.head(limit).iterrows():
                text = f"{row['Фактор']} ({float(row['Вклад, %']):.1f} %"
                direction = str(row["Направление"])
                if with_dir and direction != "по-разному":
                    text += f", {direction}"
                items.append(text + ")")
            rest = len(frame) - len(items)
            if rest > 0:
                items.append(f"и ещё {rest}")
            return ", ".join(items)

        share = importance["Вклад, %"]
        strong = importance[share >= STRONG_SHARE]
        moderate = importance[(share >= WEAK_SHARE) & (share < STRONG_SHARE)]
        weak = importance[share < WEAK_SHARE]
        mixed = importance[importance["Направление"] == "по-разному"]

        if len(strong):
            parts.append(f"Сильнее всего влияют: {names(strong, 3, True)}.")
        if len(moderate):
            parts.append(f"Заметно влияют: {names(moderate, 3, True)}.")
        if len(weak):
            parts.append(f"Почти не влияют (в сумме "
                         f"{float(share[share < WEAK_SHARE].sum()):.1f} %, "
                         f"факторов: {len(weak)}): {names(weak, 3)}.")
        if len(mixed):
            parts.append("Категориальные факторы влияют по-разному: одни "
                         "категории повышают прогноз, другие снижают.")

        parts.append("Это связь внутри модели, а не доказанная причина.")
        if record.get("scaler") == "Без масштабирования":
            parts.append("Без масштабирования величины коэффициентов между "
                         "признаками разного масштаба несопоставимы.")
        return " ".join(parts)

    def _show_model(self, result: dict) -> None:
        """Результат обучения на вкладке «Модель»: уравнение, веса и график коэффициентов.

        Таблицу метрик на вкладке «Оценка» не трогаем — она привязана к сохранённой
        модели из выпадающего списка, а метрики обучения показаны в уравнении.
        """
        self.txt_equation.setPlainText(self._equation(result))

        table = self.tbl_weights
        coefs = result["coefs"]
        table.setRowCount(len(coefs))
        for r, row in coefs.iterrows():
            table.setItem(r, 0, QTableWidgetItem(str(row["Фактор"])))
            table.setItem(r, 1, QTableWidgetItem(f"{row['Коэффициент']:.4f}"))
            table.setItem(r, 2, QTableWidgetItem(f"{row['Вклад, %']:.1f}"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Ранг"])))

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
                values.append(f"{label}: MAE={metric['MAE']:.4f}, MSE={metric['MSE']:.4f}, "
                              f"R²={metric['R²']:.4f}")
        if values:
            lines.append(" · ".join(values))

        ci = result.get("ci") or {}
        if ci:
            lines.append("95 % ДИ на тесте: " + " · ".join(
                f"{m} [{ci[m][0]:.4f}; {ci[m][1]:.4f}]" for m in ("MAE", "MSE", "R²")
                if m in ci))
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