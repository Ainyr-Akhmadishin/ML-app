from __future__ import annotations

import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics
from PyQt5.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox,
                             QSizePolicy, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .core import plots
from .core.ml import (auto_factors, compare_candidates,
                      correlations, describe, detect_kind,
                      drop_high_corr, drop_low_variability, drop_empty_columns,
                      encode_factors,
                      factor_importance, factor_profile, fill_missing,
                      high_corr_pairs, low_variability, quality_report,
                      train_model, VARIANCE_THRESHOLDS,
                      MISSING_SHARE_THRESHOLDS)
from .core.plots import ANALYSIS_CHARTS
from .theme import heading
from .ui_loader import load_ui
from .widgets.gallery import PlotGallery

ALGOS = ("Линейная регрессия", "Дерево решений")
CV_STRATEGIES = ("k-fold", "hold-out")
SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler", "Без масштабирования")
ENCODERS = ("One-Hot", "Ordinal", "Target", "Бинарное")
CORR_THRESHOLDS = ("0.7", "0.8", "0.9", "0.95")
FILL_STRATEGIES = ("Авто (медиана / мода)", "Среднее", "Медиана", "Ноль",
                   "Мода", "Отдельная категория",
                   "Удалить строки с пропусками")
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
        self._loading_hypotheses = False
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
        self._prep_history: list[pd.DataFrame] = []
        self._prep_log: list[str] = []
        self._fill_selected: set[str] | None = None
        self._loading_quality = False

        load_ui("work_page", self)

        heading(self.lbl_title, 16)
        self.lbl_target.setObjectName("pill")

        for chip, style in ((self.chip_rows, "chip"), (self.chip_cols, "chipTeal"),
                            (self.chip_missing, "chipAmber")):
            chip.setObjectName(style)

        for label in (self.lbl_dataset_table, self.lbl_dataset_stats,
                      self.lbl_quality,
                      self.lbl_factors_table, self.lbl_hypothesis_new,
                      self.lbl_hypothesis_list,
                      self.lbl_equation, self.lbl_weights,
                      self.lbl_model_params, self.lbl_metrics, self.lbl_compare,
                      self.lbl_cv_title, self.lbl_cv_params, self.lbl_cv_hint,
                      self.lbl_interp_weights, self.lbl_conclusion):
            label.setObjectName("section")
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.lbl_cv_hint.setObjectName("hint")
        self.lbl_prep_log.setObjectName("hint")
        self.lbl_prep_log.setMinimumHeight(30)

        for card in (self.box_model_params, self.box_metrics, self.box_compare,
                     self.box_cv_params):
            card.setObjectName("card")
        self.box_model_params.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.box_cv_params.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        for card in (self.box_metrics, self.box_compare):
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
            card.setMaximumHeight(240)

        self.btn_back.setObjectName("ghost")
        self.btn_build_all.setObjectName("secondary")
        self.btn_numeric.setObjectName("neutral")
        self.btn_categorical.setObjectName("neutral")
        self.btn_clear_factors.setObjectName("ghost")
        self.btn_clean_factors.setObjectName("danger")
        self.btn_undo_encode.setObjectName("ghost")
        self.btn_save_factors.setObjectName("secondary")
        self.btn_delete_hypothesis.setObjectName("danger")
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

        self.cmb_fill.addItems(FILL_STRATEGIES)
        self.cmb_prep_threshold.addItems(CORR_THRESHOLDS)
        self.cmb_prep_threshold.setCurrentText("0.9")
        self.cmb_var_threshold.addItems(VARIANCE_THRESHOLDS)
        self.cmb_var_threshold.setCurrentText("0.01")
        self.cmb_empty_threshold.addItems(MISSING_SHARE_THRESHOLDS)
        self.cmb_empty_threshold.setCurrentText("50")
        self.btn_fill.setObjectName("secondary")
        self.btn_drop_corr.setObjectName("neutral")
        self.btn_drop_var.setObjectName("neutral")
        self.btn_drop_empty.setObjectName("neutral")
        self.btn_prep_undo.setObjectName("ghost")
        self.btn_prep_undo.setEnabled(False)
        self.edaSplitter.setStretchFactor(0, 1)
        self.edaSplitter.setStretchFactor(1, 1)
        self.edaSplitter.setSizes([650, 570])
        self.edaLeft.setMaximumWidth(660)
        self.edaLayout.setStretch(3, 1)
        self.factorsSplitter.setSizes([900, 520])
        self.modelSplitter.setSizes([560, 720])
        self.cvSplitter.setSizes([220, 520])
        self.interpSplitter.setSizes([640, 620])
        self.evalSplitter.setStretchFactor(0, 1)
        self.evalSplitter.setStretchFactor(1, 1)
        self.evalSplitter.setSizes([620, 620])

        self.datasetLayout.setStretch(2, 3)
        self.datasetLayout.setStretch(4, 2)
        self.evalLayout.setStretch(2, 1)

        for key, label, _needs_target in ANALYSIS_CHARTS:
            self.cmb_chart.addItem(label, key)

        self._prepare_interface()

        self.btn_back.clicked.connect(self.on_back)
        self.btn_build.clicked.connect(self.build_chart)
        self.btn_build_all.clicked.connect(self.build_all_for_feature)
        self.btn_fill.clicked.connect(self.apply_fill)
        self.btn_drop_corr.clicked.connect(self.apply_drop_corr)
        self.btn_drop_var.clicked.connect(self.apply_drop_var)
        self.btn_drop_empty.clicked.connect(self.apply_drop_empty)
        self.btn_prep_undo.clicked.connect(self.undo_prep)

        self.btn_numeric.clicked.connect(lambda: self._check_by_kind("Числовой"))
        self.btn_categorical.clicked.connect(lambda: self._check_by_kind("Категориальный"))
        self.btn_clean_factors.clicked.connect(self._clean_flagged)
        self.btn_clear_factors.clicked.connect(self._clear_factors)
        self.btn_encode.clicked.connect(self.encode_selected)
        self.btn_undo_encode.clicked.connect(self.undo_encoding)
        self.btn_save_factors.clicked.connect(self.save_factors)
        self.chk_auto_factors.toggled.connect(self._on_auto_toggled)
        self.cmb_f_corr.currentTextChanged.connect(self._on_threshold_changed)
        self.cmb_prep_threshold.currentTextChanged.connect(
            self._on_prep_options_changed)
        self.cmb_var_threshold.currentTextChanged.connect(
            self._on_prep_options_changed)
        self.tbl_factors.itemChanged.connect(self._on_factor_toggled)
        self.btn_add_hypothesis.clicked.connect(self.add_hypothesis)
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
        self.btn_group_chart.clicked.connect(self.build_group_chart)
        self.cmb_eval_model.currentIndexChanged.connect(self.show_eval_model)
        self.tbl_hypotheses.itemSelectionChanged.connect(self._on_hypothesis_selected)
        self.cmb_f_encoder.currentTextChanged.connect(self._sync_encoder_labels)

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
        self.cmb_cv_strategy.addItems(CV_STRATEGIES)
        self.cmb_f_corr.addItems(CORR_THRESHOLDS)
        self.cmb_f_corr.setCurrentText("0.9")
        self._sync_encoder_labels()

        self._tree_widgets = [
            self.lbl_tree_depth, self.spn_tree_depth,
            self.lbl_tree_split, self.spn_tree_split,
            self.lbl_tree_leaf, self.spn_tree_leaf,
            self.lbl_tree_leaves, self.spn_tree_leaves,
        ]
        self._cv_tree_widgets = [
            self.lbl_cv_tree_depth, self.spn_cv_tree_depth,
            self.lbl_cv_tree_split, self.spn_cv_tree_split,
            self.lbl_cv_tree_leaf, self.spn_cv_tree_leaf,
            self.lbl_cv_tree_leaves, self.spn_cv_tree_leaves,
        ]
        self.cmb_algo.currentTextChanged.connect(
            lambda text: self._sync_tree_controls(text, self._tree_widgets))
        self.cmb_cv_algo.currentTextChanged.connect(
            lambda text: self._sync_tree_controls(text, self._cv_tree_widgets))
        self.cmb_cv_strategy.currentTextChanged.connect(
            self._sync_cv_strategy)
        self._sync_tree_controls(self.cmb_algo.currentText(), self._tree_widgets)
        self._sync_tree_controls(self.cmb_cv_algo.currentText(),
                                 self._cv_tree_widgets)
        self._sync_cv_strategy(self.cmb_cv_strategy.currentText())

        self.lbl_h_object.setObjectName("section")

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
                     ["Гипотеза", "Фактор / цель", "Статус"])
        self.tbl_hypotheses.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        _set_headers(self.tbl_eval_hypotheses,
                     ["Гипотеза", "Фактор / цель", "Да", "Нет"])
        eval_head = self.tbl_eval_hypotheses.horizontalHeader()
        eval_head.setSectionResizeMode(QHeaderView.Interactive)
        eval_head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_eval_hypotheses.setColumnWidth(1, 150)
        self.tbl_eval_hypotheses.setColumnWidth(2, 46)
        self.tbl_eval_hypotheses.setColumnWidth(3, 46)
        self.tbl_eval_hypotheses.horizontalHeaderItem(2).setToolTip(
            "Гипотеза подтвердилась")
        self.tbl_eval_hypotheses.horizontalHeaderItem(3).setToolTip(
            "Гипотеза не подтвердилась")
        self.tbl_eval_hypotheses.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff)
        self.tbl_eval_hypotheses.itemChanged.connect(
            self._on_eval_hypothesis_changed)
        _set_headers(self.tbl_quality,
                     ["✓", "Признак", "Тип", "Проп.", "r",
                      "Изменчивость", "Проблема"])
        self.tbl_quality.horizontalHeaderItem(0).setToolTip(
            "Отметьте факторы для обработки пропусков; клик по заголовку — выбрать/снять все")
        self.tbl_quality.horizontalHeaderItem(3).setToolTip(
            "Пропусков: штук и %. Клик — матрица пропусков")
        self.tbl_quality.horizontalHeaderItem(4).setToolTip(
            "Корреляция Пирсона с целевой переменной. Клик — график связи")
        self.tbl_quality.horizontalHeaderItem(5).setToolTip(
            "0 — постоянный, 1 — максимальный разброс")
        self.tbl_quality.horizontalHeaderItem(6).setToolTip(
            "Найденные проблемы. Клик — график по проблеме")
        quality_header = self.tbl_quality.horizontalHeader()
        quality_header.setSectionResizeMode(QHeaderView.Interactive)
        quality_header.setSectionResizeMode(6, QHeaderView.Stretch)
        quality_header.setMinimumSectionSize(34)
        quality_header.setStretchLastSection(False)
        quality_header.sectionClicked.connect(self._on_quality_header_clicked)
        self.tbl_quality.setColumnWidth(0, 34)
        self.tbl_quality.setColumnWidth(1, 126)
        self.tbl_quality.setColumnWidth(2, 50)
        self.tbl_quality.setColumnWidth(3, 96)
        self.tbl_quality.setColumnWidth(4, 66)
        self.tbl_quality.setColumnWidth(5, 136)
        self.tbl_quality.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tbl_quality.setMaximumWidth(680)
        self.tbl_quality.verticalHeader().setDefaultSectionSize(28)
        self.tbl_quality.cellClicked.connect(self._on_quality_row_clicked)
        self.tbl_quality.itemChanged.connect(self._on_quality_check_changed)
        _set_headers(self.tbl_weights, ["Фактор", "Коэффициент", "Вклад, %", "Ранг"])
        weights_head = self.tbl_weights.horizontalHeader()
        weights_head.setSectionResizeMode(QHeaderView.Interactive)
        weights_head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_weights.setColumnWidth(1, 135)
        self.tbl_weights.setColumnWidth(2, 100)
        self.tbl_weights.setColumnWidth(3, 65)
        _set_headers(self.tbl_metrics, ["Метрика", "Train", "Валидация", "Test",
                                        "95 % ДИ (test)"])
        _set_headers(self.tbl_compare, ["Модель", "MAE", "MSE", "R²"])
        _set_headers(self.tbl_candidates,
                     ["Название", "Алгоритм", "Масштаб", "Кодирование",
                      "train/val · схема", "seed", "MAE", "MSE", "R²"])
        cand_header = self.tbl_candidates.horizontalHeader()
        cand_header.setSectionResizeMode(QHeaderView.Interactive)
        cand_header.setMinimumSectionSize(46)
        cand_header.setFixedHeight(36)
        self.tbl_candidates.verticalHeader().setDefaultSectionSize(30)
        self.tbl_candidates.setWordWrap(False)
        _set_headers(self.tbl_interp_weights,
                     ["Фактор", "Коэффициент", "Вклад, %", "Направление"])
        interp_head = self.tbl_interp_weights.horizontalHeader()
        interp_head.setSectionResizeMode(QHeaderView.Interactive)
        interp_head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_interp_weights.setColumnWidth(1, 145)
        self.tbl_interp_weights.setColumnWidth(2, 100)
        self.tbl_interp_weights.setColumnWidth(3, 145)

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
            self._prep_history = []
            self._prep_log = []
            self._fill_selected = None
            self._fill_candidates_table()
            self._fill_candidates_chart()
            self.modelStack.setCurrentWidget(self.page_train)
        self.lbl_target.setText(f"Цель: {self.state.target or '—'}")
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
                          ["—" if pd.isna(v) else f"{float(v):.3f}"
                           for v in values])
            report = (report.assign(_order=values.abs().fillna(-1.0))
                            .sort_values("_order", ascending=False)
                            .drop(columns="_order")
                            .reset_index(drop=True))
        else:
            report.insert(3, "r с целью", "—")
        self._fill_quality_table(report)

        if redraw and len(df.columns) > 1:
            try:
                self.gallery.show_single(plots.missing_map(df),
                                         "Матрица пропусков")
            except Exception:
                pass

        self.btn_prep_undo.setEnabled(bool(self._prep_history))
        problem_cols = int((report["Проблема"] != "—").sum()) if len(report) else 0
        summary = (f"Проблемных столбцов: {problem_cols} из {len(report)}. "
                   f"Пропусков всего: {int(df.isna().sum().sum())}.")
        last = self._prep_text()
        if last:
            one_line = " ".join(last.split())
            if len(one_line) > 180:
                one_line = one_line[:177] + "…"
            summary = f"{one_line}\n{summary}"
        self.lbl_prep_log.setText(summary)

    def _fill_quality_table(self, report: pd.DataFrame) -> None:
        table = self.tbl_quality
        self._loading_quality = True
        table.setRowCount(len(report))
        for r in range(len(report)):
            name = str(report.iat[r, 0])
            check = QTableWidgetItem("")
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
                           | Qt.ItemIsSelectable)
            checked = (self._fill_selected is None
                       or name in self._fill_selected)
            check.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            table.setItem(r, 0, check)
            for c in range(len(report.columns)):
                value = report.iat[r, c]
                text = TYPE_SHORT.get(str(value), str(value)) if c == 1 else str(value)
                item = QTableWidgetItem(text)
                if c == 5 and str(value) != "—":
                    item.setForeground(QBrush(QColor("#b45309")))
                elif c == 4 and "удалить" in str(value):
                    item.setForeground(QBrush(QColor("#b45309")))
                item.setToolTip(str(value))
                table.setItem(r, c + 1, item)
        self._loading_quality = False

    def _on_quality_header_clicked(self, section: int) -> None:
        """Клик по заголовку «✓» отмечает или снимает все факторы."""
        if section != 0:
            return
        total = self.tbl_quality.rowCount()
        if not total:
            return
        target = False
        for r in range(total):
            item = self.tbl_quality.item(r, 0)
            if item is not None and item.checkState() != Qt.Checked:
                target = True
                break
        state = Qt.Checked if target else Qt.Unchecked
        self._loading_quality = True
        try:
            for r in range(total):
                item = self.tbl_quality.item(r, 0)
                if item is not None:
                    item.setCheckState(state)
        finally:
            self._loading_quality = False
        self._fill_selected = None
        if not target:
            self._fill_selected = set()

    def _on_quality_check_changed(self, item: QTableWidgetItem) -> None:
        if self._loading_quality or item.column() != 0:
            return
        checked = [self.tbl_quality.item(r, 1).text()
                   for r in range(self.tbl_quality.rowCount())
                   if self.tbl_quality.item(r, 0).checkState() == Qt.Checked]
        total = self.tbl_quality.rowCount()
        self._fill_selected = None if len(checked) == total else set(checked)

    def _quality_selected_columns(self) -> list[str] | None:
        """None — все факторы, иначе отмеченные в таблице качества."""
        total = self.tbl_quality.rowCount()
        if not total:
            return None
        checked = [self.tbl_quality.item(r, 1).text()
                   for r in range(total)
                   if self.tbl_quality.item(r, 0).checkState() == Qt.Checked]
        return None if len(checked) == total else checked

    def _prep_threshold(self) -> float:
        try:
            return float(self.cmb_prep_threshold.currentText())
        except ValueError:
            return 0.9

    def _var_threshold(self) -> float:
        try:
            return float(self.cmb_var_threshold.currentText())
        except ValueError:
            return 0.0

    def _prep_text(self) -> str:
        """Последнее действие — целиком, оно многострочное."""
        return self._prep_log[-1] if self._prep_log else ""

    def _on_prep_options_changed(self, *_args) -> None:
        """Пороги меняют пометки «будет удалён» в отчёте."""
        self._sync_threshold(self.cmb_prep_threshold)
        if self.state.df is not None and not self.state.df.empty:
            self._refresh_prep(redraw=False)

    def _feature_chart(self, df: pd.DataFrame, col: str) -> tuple[bytes, str]:
        """Распределение признака: гистограмма или частоты категорий."""
        if detect_kind(df[col]) == "Категориальный":
            return plots.count(df, col), f"Частоты категорий — {col}"
        return plots.hist(df, col), f"Распределение — {col}"

    def _corr_chart(self, df: pd.DataFrame, col: str) -> tuple[bytes, str]:
        """Связь признака с целью: рассеяние или средние по категориям."""
        target = self.state.target
        if target and target in df.columns:
            if detect_kind(df[col]) == "Категориальный":
                return (plots.group_means(df, col, target),
                        f"Среднее цели по категориям — {col}")
            return (plots.scatter(df, col, target),
                    f"Связь с целью — {col}")
        return self._feature_chart(df, col)

    def _on_quality_row_clicked(self, row: int, column: int) -> None:
        """Клик по ячейке показывает подходящий к ней график справа.

        «Проп.» — матрица пропусков, «r» — связь с целью,
        «Проблема» — график по типу найденной проблемы.
        """
        if self.state.df is None or not 0 <= row < self.tbl_quality.rowCount():
            return
        if column == 0:
            return
        name_item = self.tbl_quality.item(row, 1)
        if name_item is None:
            return
        col = name_item.text()
        if col not in self.state.df.columns:
            return
        df = self.state.df
        try:
            if column == 3:
                data, title = plots.missing_map(df), "Матрица пропусков"
            elif column == 4:
                data, title = self._corr_chart(df, col)
            elif column == 6:
                problem = self.tbl_quality.item(row, 6)
                text = problem.text() if problem is not None else ""
                checks = []
                if "пропуски" in text:
                    checks.append((plots.missing_map(df), "Матрица пропусков"))
                if "дублирует" in text:
                    checks.append((plots.heatmap(df),
                                   "Тепловая карта корреляций"))
                if not checks:
                    checks.append(self._feature_chart(df, col))
                self.gallery.show_batch(checks)
                return
            else:
                data, title = self._feature_chart(df, col)
        except Exception as exc:
            QMessageBox.warning(self, "График", str(exc))
            return
        self.gallery.show_single(data, title)

    def _push_prep_state(self) -> None:
        """Запоминает данные и состояние кодирования до действия."""
        df = self.state.df
        if df is None:
            return
        self._prep_history.append({
            "df": df.copy(),
            "groups": dict(self._encoded_groups),
            "label": self._encoded_label,
            "base_df": None if self._base_df is None else self._base_df.copy(),
            "base_factors": list(self._base_factors),
            "expanded": set(self._expanded_groups),
            "factors": list(self.state.factors),
        })
        if len(self._prep_history) > 20:
            self._prep_history.pop(0)

    def _apply_prep_result(self, df: pd.DataFrame, message: str) -> None:
        if self.state.target and self.state.target not in df.columns:
            self._prep_history.pop()
            QMessageBox.warning(self, "Подготовка данных",
                                "Действие удалило целевую переменную — отменено.")
            return
        self.state.df = df.reset_index(drop=True)
        self._prep_log.append(message)
        # Факторы, которых больше нет, убираем из выбора.
        columns = {str(c) for c in self.state.df.columns}
        self.state.factors = [f for f in self.state.factors if f in columns]
        self._factors_loaded = True
        # Если данные уже были закодированы, сохраняем только те группы,
        # столбцы которых остались. Откат кодирования возможен, лишь когда
        # очистка не меняла строки и не трогала закодированные столбцы.
        if self._encoded_groups:
            groups = {src: [c for c in cols if c in columns]
                      for src, cols in self._encoded_groups.items()}
            self._encoded_groups = {src: cols for src, cols in groups.items() if cols}
            base_ok = (self._base_df is not None
                       and len(self._base_df) == len(self.state.df)
                       and self._base_df.columns.isin(self.state.df.columns).all())
            if not base_ok:
                self._base_df = None
                self._base_factors = []
            self._expanded_groups = {g for g in self._expanded_groups
                                     if g in self._encoded_groups}
        else:
            self._base_df = None
            self._base_factors = []
            self._encoded_groups = {}
            self._encoded_label = ""
            self._expanded_groups = set()
        self.refresh()
        QMessageBox.information(self, "Подготовка данных", message)

    def apply_fill(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            QMessageBox.warning(self, "Пропуски", "Сначала загрузите данные.")
            return
        how = self.cmb_fill.currentText()
        columns = self._quality_selected_columns()
        if columns == []:
            QMessageBox.warning(self, "Пропуски",
                                "Выберите хотя бы один фактор.")
            return
        if how.startswith("Удалить строки"):
            message = self._confirm_row_drop(columns)
            if message is None:
                return
        self._push_prep_state()
        filled, log = fill_missing(df, how, columns=columns,
                                   skip=[self.state.target])
        if not log:
            self._prep_history.pop()
            QMessageBox.information(self, "Пропуски", "Пропусков нет — "
                                                      "обрабатывать нечего.")
            return
        if len(filled) == 0:
            self._prep_history.pop()
            QMessageBox.warning(self, "Пропуски",
                                "Все строки содержат пропуски — действие отменено.")
            return
        self._prep_log = []
        self._apply_prep_result(
            filled, f"Пропуски обработаны ({how}):\n" + "\n".join(log[:12]))

    def _confirm_row_drop(self, columns: list[str] | None) -> str | None:
        """Подтверждение удаления строк: describes отмеченные признаки.

        Возвращает текст для журнала или None, если пользователь отказался.
        """
        df = self.state.df
        if df is None or df.empty:
            return None
        scope = columns is not None
        used = [c for c in (columns if scope else _clean_factors(
            df.columns, self.state.target)) if c in df.columns]
        if not used:
            return None
        rows = len(df)
        dropped = int(df[used].isna().any(axis=1).sum())
        names = ", ".join(used[:6]) + (" …" if len(used) > 6 else "")
        scope_text = ("только по отмеченным признакам" if scope
                      else "по всем признакам (ничего не отмечено)")
        text = (f"Удалить строки с пропусками {scope_text}?\n\n"
                f"Признаков: {len(used)} ({names}).\n"
                f"Будет удалено строк: {dropped} из {rows} "
                f"(останется {rows - dropped}).")
        if not dropped:
            return (f"Удаления не будет: в выбранных признаках нет пропусков "
                    f"({len(used)} шт.).")
        if rows - dropped == 0:
            QMessageBox.warning(self, "Пропуски",
                                "Все строки содержат пропуски в выбранных "
                                "признаках — действие отменено.")
            return None
        answer = QMessageBox.question(self, "Удаление строк", text,
                                      QMessageBox.Yes | QMessageBox.No,
                                      QMessageBox.No)
        return text if answer == QMessageBox.Yes else None

    def apply_drop_corr(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        threshold = self._prep_threshold()
        pairs = high_corr_pairs(df, threshold)
        if pairs.empty:
            QMessageBox.information(self, "Дубли",
                                    f"Пар с корреляцией ≥ {threshold:g} не найдено.")
            return
        self._push_prep_state()
        cleaned, dropped = drop_high_corr(df, threshold, self.state.target)
        self._prep_log = []
        self._apply_prep_result(
            cleaned, f"Удалено столбцов: {len(dropped)} (порог |r| ≥ "
                     f"{threshold:g}):\n" + ", ".join(dropped))

    def apply_drop_var(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        threshold = self._var_threshold()
        weak = low_variability(df, threshold, [self.state.target])
        if not weak:
            QMessageBox.information(
                self, "Изменчивость",
                f"Столбцов с изменчивостью ниже {threshold:g} нет.")
            return
        self._push_prep_state()
        cleaned, dropped = drop_low_variability(df, threshold, [self.state.target])
        self._prep_log = []
        self._apply_prep_result(
            cleaned, f"Удалено мало меняющихся столбцов: {len(dropped)} "
                     f"(изменчивость < {threshold:g}):\n"
                     + ", ".join(dropped[:15])
                     + (" …" if len(dropped) > 15 else ""))

    def apply_drop_empty(self) -> None:
        """Удаляет столбцы, доля пропусков в которых не ниже порога.

        Галочки в таблице качества ограничивают набор признаков; цель
        и ничего не отмеченное (все галочки) сегментируют как «все».
        """
        df = self.state.df
        if df is None or df.empty:
            QMessageBox.warning(self, "Пустые признаки", "Сначала загрузите данные.")
            return
        try:
            threshold = float(self.cmb_empty_threshold.currentText())
        except ValueError:
            threshold = 50.0
        columns = self._quality_selected_columns()
        if columns == []:
            QMessageBox.warning(self, "Пустые признаки",
                                "Выберите хотя бы один фактор.")
            return
        # Независимо от галочек, столбец, полностью состоящий из пропусков,
        # удаляем всегда — он бесполезен.
        target = self.state.target
        cleaned, dropped = drop_empty_columns(
            df, threshold, columns=columns, skip=[target] if target else [])
        if not dropped:
            QMessageBox.information(
                self, "Пустые признаки",
                f"Столбцов с пропусками ≥ {threshold:g} % нет.")
            return
        self._push_prep_state()
        self._prep_log = []
        names = ", ".join(f"{name} ({share:.0f} %)" for name, share in dropped[:15])
        if len(dropped) > 15:
            names += " …"
        self._apply_prep_result(
            cleaned, f"Удалено пустых столбцов: {len(dropped)} "
                     f"(пропусков ≥ {threshold:g} %):\n{names}")

    def undo_prep(self) -> None:
        if not self._prep_history:
            return
        snapshot = self._prep_history.pop()
        self.state.df = snapshot["df"]
        self._prep_log = self._prep_log[:-1]
        self.state.factors = [f for f in snapshot["factors"]
                              if f in self.state.df.columns]
        self._factors_loaded = True
        self._encoded_groups = dict(snapshot["groups"])
        self._encoded_label = snapshot["label"]
        self._base_df = snapshot["base_df"]
        self._base_factors = list(snapshot["base_factors"])
        self._expanded_groups = set(snapshot["expanded"])
        self.refresh()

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

    def _refresh_lists(self) -> None:
        df = self.state.df
        if df is None or df.empty:
            return
        columns = [str(c) for c in df.columns]

        target = self.state.target
        objects = ([target] if target else []) + [
            c for c in columns if c != target]
        for combo, items in ((self.cmb_group_feature, columns),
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

        if target:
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
        group_tint = QBrush(QColor("#f1ecfe"))
        child_tint = QBrush(QColor("#faf7ff"))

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
                head.setForeground(QBrush(QColor("#5b21b6")))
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

    def _sync_threshold(self, source) -> None:
        """Порог дублей общий для вкладок «Подготовка» и «Факторы»."""
        value = source.currentText()
        for combo in (self.cmb_f_corr, self.cmb_prep_threshold):
            if combo is source or combo.currentText() == value:
                continue
            combo.blockSignals(True)
            combo.setCurrentText(value)
            combo.blockSignals(False)

    def _sync_encoder_labels(self) -> None:
        """Показывает, какое кодирование сейчас выбрано на вкладке «Факторы»."""
        self.lbl_m_encoder_hint.setText(
            f"«{self.cmb_f_encoder.currentText()}» — на вкладке «Факторы»")

    @staticmethod
    def _sync_tree_controls(algo: str, widgets: list) -> None:
        """Параметры дерева видны только для дерева решений."""
        show = algo == "Дерево решений"
        for widget in widgets:
            widget.setVisible(show)

    def _sync_cv_strategy(self, strategy: str) -> None:
        """Для hold-out число фолдов не используется."""
        hold = strategy == "hold-out"
        self.lbl_cv_folds.setVisible(not hold)
        self.spn_cv_folds.setVisible(not hold)

    @staticmethod
    def _tree_params(depth, split, leaf, leaves) -> dict:
        return {
            "max_depth": int(depth.value()),
            "min_samples_split": int(split.value()),
            "min_samples_leaf": int(leaf.value()),
            "max_leaf_nodes": int(leaves.value()),
        }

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
        self._sync_threshold(self.cmb_f_corr)
        if self.state.df is not None:
            self._fill_factors_table(self.state.df)
            if not self.state.df.empty:
                self._refresh_prep(redraw=False)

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
        """Удаляет факторы, отмеченные галочкой «Вкл.».

        Действие обратимо через «Отменить» на вкладке ИАД.
        """
        df = self.state.df
        if df is None or df.empty:
            QMessageBox.warning(self, "Удалить выбранные",
                                "Сначала загрузите данные.")
            return
        if self.chk_auto_factors.isChecked():
            self.chk_auto_factors.setChecked(False)
        target = self.state.target
        chosen = [c for c in self._selected_factors()
                  if c in df.columns and c != target]
        if not chosen:
            QMessageBox.information(self, "Удалить выбранные",
                                    "Ни один фактор не отмечен — удалять нечего.")
            return
        names = ", ".join(chosen[:20]) + (" …" if len(chosen) > 20 else "")
        answer = QMessageBox.question(
            self, "Удалить выбранные",
            f"Удалить из данных отмеченных столбцов: {len(chosen)}?\n\n{names}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self._push_prep_state()
        cleaned = df.drop(columns=chosen, errors="ignore")
        self._prep_log = []
        self._apply_prep_result(
            cleaned, f"Удалено отмеченных столбцов: {len(chosen)}:\n{names}")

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

    def add_hypothesis(self) -> None:
        state = self.state
        if not state.has_data:
            return
        if state.task_id is None:
            QMessageBox.warning(self, "Гипотезы",
                                "Сначала сохраните задачу на общей форме.")
            return

        obj = self.cmb_h_object.currentText().strip()
        text = self.ed_h_text.text().strip()
        if not obj or not text:
            QMessageBox.warning(self, "Гипотезы",
                                "Выберите фактор или цель и напишите гипотезу.")
            return

        for record in self._hypotheses:
            if (record["change_to"] == obj
                    and record["formulation"] == text):
                self._select_hypothesis(record)
                return

        new_id = state.db.save_hypothesis(state.task_id, obj, text)
        self._refresh_hypotheses()
        for record in self._hypotheses:
            if record["id"] == new_id:
                self._select_hypothesis(record)
                return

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
        self.cmb_h_object.blockSignals(True)
        self.cmb_h_object.setCurrentText(record["change_to"] or "")
        self.cmb_h_object.blockSignals(False)
        self.ed_h_text.setText(record["formulation"] or "")
        self.ed_h_text.setCursorPosition(0)

    def _select_hypothesis(self, record: dict) -> None:
        for r, item in enumerate(self._hypotheses):
            if item["id"] == record["id"]:
                self.tbl_hypotheses.selectRow(r)

    def delete_hypothesis(self) -> None:
        record = self._current_hypothesis()
        if record is None:
            return
        self.state.db.delete_hypothesis(record["id"])
        self._refresh_hypotheses()
        self.ed_h_text.clear()

    def _refresh_hypotheses(self) -> None:
        task_id = self.state.task_id
        self._hypotheses = self.state.db.list_hypotheses(task_id) if task_id else []

        self._loading_hypotheses = True
        table = self.tbl_hypotheses
        table.setRowCount(len(self._hypotheses))
        for r, record in enumerate(self._hypotheses):
            title = QTableWidgetItem(record.get("formulation") or "")
            title.setData(Qt.UserRole, record["id"])
            title.setToolTip(record.get("formulation") or "")
            table.setItem(r, 0, title)
            table.setItem(r, 1, QTableWidgetItem(record.get("change_to") or ""))
            table.setItem(r, 2,
                          QTableWidgetItem(record.get("verdict") or "не проверена"))
        self._fill_eval_hypotheses()
        self._loading_hypotheses = False

    def _fill_eval_hypotheses(self) -> None:
        """Чек-лист гипотез на вкладке «Оценка»."""
        table = self.tbl_eval_hypotheses
        table.setRowCount(len(self._hypotheses))
        for r, record in enumerate(self._hypotheses):
            title = QTableWidgetItem(record.get("formulation") or "")
            title.setData(Qt.UserRole, record["id"])
            title.setToolTip(record.get("formulation") or "")
            table.setItem(r, 0, title)
            table.setItem(r, 1, QTableWidgetItem(record.get("change_to") or ""))
            verdict = record.get("verdict") or ""
            for column, value in ((2, "подтвердилась"),
                                  (3, "не подтвердилась")):
                cell = QTableWidgetItem("")
                cell.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
                              | Qt.ItemIsSelectable)
                cell.setCheckState(Qt.Checked if verdict == value
                                   else Qt.Unchecked)
                table.setItem(r, column, cell)

    def _on_eval_hypothesis_changed(self, item: QTableWidgetItem) -> None:
        if self._loading_hypotheses or item.column() not in (2, 3):
            return
        row = item.row()
        if not 0 <= row < len(self._hypotheses):
            return
        record = self._hypotheses[row]
        checked = item.checkState() == Qt.Checked
        verdict = ""
        if checked:
            verdict = ("подтвердилась" if item.column() == 2
                       else "не подтвердилась")
            other = 3 if item.column() == 2 else 2
            self._loading_hypotheses = True
            other_item = self.tbl_eval_hypotheses.item(row, other)
            if other_item is not None:
                other_item.setCheckState(Qt.Unchecked)
            self._loading_hypotheses = False
        record["verdict"] = verdict
        self.state.db.set_hypothesis_verdict(record["id"], verdict)
        status = self.tbl_hypotheses.item(row, 2)
        if status is not None:
            status.setText(verdict or "не проверена")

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
                tree_params=self._tree_params(
                    self.spn_tree_depth, self.spn_tree_split,
                    self.spn_tree_leaf, self.spn_tree_leaves),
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
            tree = self._tree_params(
                self.spn_tree_depth, self.spn_tree_split,
                self.spn_tree_leaf, self.spn_tree_leaves)
            self.spn_cv_tree_depth.setValue(tree["max_depth"])
            self.spn_cv_tree_split.setValue(tree["min_samples_split"])
            self.spn_cv_tree_leaf.setValue(tree["min_samples_leaf"])
            self.spn_cv_tree_leaves.setValue(tree["max_leaf_nodes"])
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
            "scaler": self.cmb_cv_scaler.currentText(),
            "encoder": self.cmb_cv_encoder.currentText(),
            "train_share": self.spn_cv_train.value(),
            "val_share": self.spn_cv_val.value(),
            "seed": self.spn_cv_seed.value(),
            "tree": self._tree_params(
                self.spn_cv_tree_depth, self.spn_cv_tree_split,
                self.spn_cv_tree_leaf, self.spn_cv_tree_leaves),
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
                strategy=self.cmb_cv_strategy.currentText(),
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
        """Короткая подпись кандидата: алгоритм, масштаб, кодирование."""
        scaler = {"StandardScaler": "Std", "MinMaxScaler": "MinMax",
                  "RobustScaler": "Robust", "Без масштабирования": "без масшт."}.get(
                      item["scaler"], item["scaler"])
        parts = [item["algo"]]
        if item["algo"] == "Дерево решений":
            tree = item.get("tree") or {}
            depth = int(tree.get("max_depth", 0) or 0)
            leaves = int(tree.get("max_leaf_nodes", 0) or 0)
            if depth:
                parts.append(f"глубина {depth}")
            if leaves:
                parts.append(f"листьев {leaves}")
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
                item["scaler"],
                item["encoder"],
                (f"{item['train_share']:.2f}/{item['val_share']:.2f} · "
                 + ("hold-out" if item.get("strategy") == "hold-out"
                    else f"{item['folds']}-fold")),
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
                              "Кандидаты (train+val)",
                              figsize=(14.0, max(3.4, 0.30 * len(results) + 1.2))),
            "Сравнение кандидатов на train+val")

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
        tree = item.get("tree") or {}
        self.spn_tree_depth.setValue(int(tree.get("max_depth", 0) or 0))
        self.spn_tree_split.setValue(int(tree.get("min_samples_split", 2) or 2))
        self.spn_tree_leaf.setValue(int(tree.get("min_samples_leaf", 1) or 1))
        self.spn_tree_leaves.setValue(int(tree.get("max_leaf_nodes", 0) or 0))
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
        is_tree = record.get("model_type") == "Дерево решений"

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
            elif hint == "—":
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
        """Числа → интервалы, текст остаётся категориями.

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
        # Мало уникальных чисел (например, пол 1/2) — это категории, а не
        # измерение: такие столбцы оставляем как есть. Остальное режем на
        # интервалы; текстовые значения вроде «Unknown» остаются отдельной
        # категорией, даже если их доля велика.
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

    def _importance_for(self, record: dict) -> pd.DataFrame:
        """Сводит веса модели к исходным факторам (для таблицы и вывода)."""
        columns = ([str(c) for c in self.state.df.columns]
                   if self.state.df is not None else [])
        signed = record.get("model_type") != "Дерево решений"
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

        if test:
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
                text = f"{row['Фактор']} — {float(row['Вклад, %']):.1f} %"
                direction = str(row["Направление"])
                if with_dir and direction not in ("по-разному", "—"):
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
        if (record.get("model_type") != "Дерево решений"
                and record.get("scaler") == "Без масштабирования"):
            lines.append("  Без масштабирования коэффициенты признаков разного "
                         "масштаба несопоставимы.")
        return "\n".join(lines)

    def _show_model(self, result: dict) -> None:
        """Результат обучения на вкладке «Модель»: уравнение/важность и график."""
        self.txt_equation.setPlainText(self._equation(result))
        is_tree = bool(result.get("is_tree"))
        self.lbl_equation.setText("Описание модели" if is_tree
                                  else "Уравнение регрессии")
        self.lbl_weights.setText("Важность признаков" if is_tree
                                 else "Веса модели")

        table = self.tbl_weights
        table.setHorizontalHeaderItem(
            1, QTableWidgetItem("Важность" if is_tree else "Коэффициент"))
        coefs = result["coefs"]
        table.setRowCount(len(coefs))
        for r, row in coefs.iterrows():
            table.setItem(r, 0, QTableWidgetItem(str(row["Фактор"])))
            table.setItem(r, 1, QTableWidgetItem(f"{row['Коэффициент']:.4f}"))
            table.setItem(r, 2, QTableWidgetItem(f"{row['Вклад, %']:.1f}"))
            table.setItem(r, 3, QTableWidgetItem(str(row["Ранг"])))

        self.model_gallery.show_single(
            plots.coef_bar(result["coefs"],
                           "Важность признаков" if is_tree
                           else "Коэффициенты модели"),
            "Важность признаков" if is_tree else "Коэффициенты модели")

    @staticmethod
    def _equation(result: dict) -> str:
        lines = []
        test = result["metrics"].get("test") or {}
        if test:
            lines.append(f"Итог (тест): MAE {test['MAE']:.4f} · "
                         f"MSE {test['MSE']:.4f} · R² {test['R²']:.4f}")
            lines.append("")
        if result.get("is_tree"):
            lines.append("Дерево решений")
            lines.append("Уравнение не строится — важность признаков показана ниже.")
        else:
            coefs = result["coefs"]
            shown = min(8, len(coefs))
            lines.append(f"Уравнение (топ-{shown} из {len(coefs)}):")
            lines.append(f"  y = {result['intercept']:.4f}")
            for _, row in coefs.head(shown).iterrows():
                value = float(row["Коэффициент"])
                sign = "+" if value >= 0 else "−"
                lines.append(f"      {sign} {abs(value):.4f} · {row['Фактор']}")
            if len(coefs) > shown:
                lines.append(f"      … ещё {len(coefs) - shown}")

        lines.extend([
            "",
            f"Модель: {result['algo']}",
            f"Подготовка: {result['scaler']} · {result['encoder']}",
            f"Данные: train {result['split'][0]} · val {result['split'][1]} · "
            f"test {result['split'][2]}",
            f"Признаки: {result['n_source']} факторов → "
            f"{result['n_factors']} после кодирования",
            "",
            "Метрики:",
        ])
        parts = (("train", "обучение"), ("val", "валидация"), ("test", "тест"))
        for key, label in parts:
            metric = result["metrics"].get(key)
            if metric:
                lines.append(
                    f"  {label:<10} MAE {metric['MAE']:.4f}   "
                    f"MSE {metric['MSE']:.4f}   R² {metric['R²']:.4f}")

        ci = result.get("ci") or {}
        if ci:
            lines.extend(["", "95 % ДИ (тест):"])
            for metric in ("MAE", "MSE", "R²"):
                if metric in ci:
                    low, high = ci[metric]
                    lines.append(f"  {metric}: {low:.4f} … {high:.4f}")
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