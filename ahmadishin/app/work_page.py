from __future__ import annotations

import pandas as pd
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QHeaderView,
                             QLabel, QMessageBox,
                             QSizePolicy, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .core import plots
from .core.ml import (auto_factors, compare_candidates,
                      correlations, describe, detect_kind,
                      drop_high_corr, drop_low_variability, drop_empty_columns,
                      encode_factors,
                      factor_importance, factor_profile, fill_missing,
                      high_corr_pairs, low_variability, quality_report,
                      split_parts, class_coverage,
                      class_balance,
                      train_model, VARIANCE_THRESHOLDS,
                      MISSING_SHARE_THRESHOLDS,
                      CLASS_SUMMARY_METRICS, CLASS_COUNT_METRICS,
                      CLASS_MULTI_METRICS, CLASS_BINARY_METRICS,
                      CLASS_RATE_METRICS, ovr_confusion,
                      class_ovr_metrics,
                      build_thresholds, recompute_at_threshold)
from .core.plots import ANALYSIS_CHARTS
from .theme import heading
from .ui_loader import load_ui
from .widgets.gallery import PlotGallery

ALGOS = ("Линейная регрессия", "Дерево решений")
CLS_ALGOS = ("Логистическая регрессия", "Дерево классификации")
# Для выбора в интерфейсе деревья скрыты: код обучения сохранён, старые
# сохранённые модели-деревья по-прежнему распознаются (по полным ALGOS).
ALGOS_SELECTABLE = tuple(a for a in ALGOS if "Дерево" not in a)
CLS_ALGOS_SELECTABLE = tuple(a for a in CLS_ALGOS if "Дерево" not in a)
CV_STRATEGIES = ("k-fold", "hold-out")
SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler", "Без масштабирования")
ENCODERS = ("One-Hot", "Ordinal", "Target", "Бинарное")
CORR_THRESHOLDS = ("0.7", "0.8", "0.9", "0.95")
FILL_STRATEGIES = ("Авто (медиана / мода)", "Среднее", "Медиана", "Ноль",
                   "Мода", "Отдельная категория",
                   "Удалить строки с пропусками")
METRICS = ("MAE", "MSE", "R²")
CLS_METRICS = CLASS_MULTI_METRICS
# Метрики, которые в многоклассе показываются по выбранному классу (OvR).
# Остальные (macro/weighted, Coverage) всегда глобальные.
PER_CLASS_METRICS = ("Accuracy", "Precision", "Recall", "F1",
                     "TP", "FP", "TN", "FN")
BINARY_METRICS = CLASS_BINARY_METRICS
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
        self._eval_threshold_value: float | None = None
        self._eval_locked = False
        self._task_type_seen: str | None = None

        load_ui("work_page", self)

        heading(self.lbl_title, 16)
        self.lbl_target.setObjectName("pill")

        for chip, style in ((self.chip_rows, "chip"), (self.chip_cols, "chipTeal"),
                            (self.chip_missing, "chipAmber")):
            chip.setObjectName(style)

        sections = {self.lbl_dataset_table, self.lbl_dataset_stats,
                    self.lbl_quality, self.lbl_chart_params,
                    self.lbl_factors_table, self.lbl_hypothesis_new,
                    self.lbl_hypothesis_list,
                    self.lbl_weights,
                    self.lbl_model_params, self.lbl_metrics,
                    self.lbl_compare, self.lbl_eval_hypotheses,
                    self.lbl_cv_title, self.lbl_cv_params,
                    self.lbl_interp_weights, self.lbl_conclusion,
                    self.lbl_confusion, self.lbl_predictions,
                    self.lbl_split_coverage, self.lbl_eda_balance_title}
        for label in sections:
            label.setObjectName("section")
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        # Карточка выбора графика и панель подготовки — как остальные карточки.
        for card in (self.box_chart_params,):
            card.setObjectName("card")
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        # Подписи полей в одну типографику и один цвет: всё, что стоит слева
        # от поля ввода, независимо от вкладки.
        field_prefixes = ("lbl_m_", "lbl_cv_", "lbl_tree_", "lbl_h_",
                          "lbl_f_", "lbl_eval_", "lbl_group_", "lbl_interp_")
        field_labels = {self.lbl_feature, self.lbl_chart, self.lbl_fill,
                        self.lbl_prep_threshold, self.lbl_var_threshold,
                        self.lbl_empty_threshold}
        for widget in self.findChildren(QLabel):
            name = widget.objectName()
            if widget in sections or name in ("lbl_title", "lbl_target"):
                continue
            if name.startswith("chip") or name.endswith("_hint"):
                continue
            if name.startswith(field_prefixes):
                field_labels.add(widget)
        for label in field_labels:
            label.setObjectName("fieldLabel")
        for hint in (self.lbl_fill_hint, self.lbl_clean_hint,
                     self.lbl_prep_log, self.lbl_m_encoder_hint,
                     self.lbl_balanced_hint, self.lbl_split_warning,
                     self.lbl_eda_balance_summary, self.lbl_cv_hint,
                     self.lbl_result_threshold, self.lbl_cv_count):
            hint.setObjectName("hint")
        self.lbl_eda_balance_target.setObjectName("pill")
        # Input Group: рамка группы рисуется вокруг поля и его кнопки.
        for group in (self.grp_fill, self.grp_drop_corr, self.grp_drop_var,
                      self.grp_drop_empty, self.grp_interp_model,
                      self.grp_group_feature):
            group.setObjectName("inputGroup")
        # Очистка признаков: лейбл слева, поле с кнопкой — в средней
        # колонке, остаток ширины забирает подсказка снизу. Лейблы не
        # должны разъезжаться по ширине, поэтому первая колонка — по
        # содержимому, поле — растягивается.
        self.edaCleanControls.setColumnStretch(0, 0)
        self.edaCleanControls.setColumnStretch(1, 1)
        self.edaCleanControls.setColumnMinimumWidth(0, 150)
        self.lbl_quality.setToolTip("Клик по строке строит график справа")

        for card in (self.box_model_params, self.box_cv_params,
                     self.box_split_preview):
            card.setObjectName("card")
            # Карточки формы держат высоту по контенту и не оставляют
            # пустоты под собой: остаток высоты забирает таблица весов.
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        # Форма шире предпросмотра, но предпросмотру хватает места,
        # чтобы названия классов не обрезались.
        self.modelParamsRow.setStretch(0, 3)
        self.modelParamsRow.setStretch(1, 2)
        # В левой колонке всё свободное место забирает таблица весов:
        # без этого между кнопками и заголовком остаётся пустая полоса.
        self.modelLeftLayout.setStretch(0, 0)
        self.modelLeftLayout.setStretch(1, 0)
        self.modelLeftLayout.setStretch(2, 0)
        self.modelLeftLayout.setStretch(3, 1)
        self.tbl_weights.setMinimumHeight(120)
        # Ряд кнопок обучения: три равные доли без фиксированной ширины.
        for index in range(self.modelButtons.count()):
            self.modelButtons.setStretch(index, 1)
        self.box_metrics.setObjectName("card")
        self.box_metrics.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.tbl_metrics.setMinimumHeight(0)
        self.tbl_metrics.setMaximumHeight(16777215)
        self.box_compare.setObjectName("card")
        self.box_compare.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        # Матрица ошибок и предсказания занимают всю карточку: высоту задаёт
        # сплиттер, а не фиксированный максимум.
        self.tbl_confusion.setMinimumHeight(160)
        self.tbl_confusion.setMaximumHeight(16777215)
        self.tbl_confusion.setSizePolicy(QSizePolicy.Expanding,
                                         QSizePolicy.Expanding)
        self.tbl_predictions.setMinimumHeight(160)
        self.tbl_predictions.setMaximumHeight(16777215)
        self.tbl_predictions.setSizePolicy(QSizePolicy.Expanding,
                                           QSizePolicy.Expanding)
        self.tbl_predictions.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tbl_predictions.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        # Заголовок матрицы и выбор класса — компактно, без растягивания.
        for label in (self.lbl_confusion, self.lbl_confusion_class):
            label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            label.setMinimumWidth(0)
        self.cmb_confusion_class.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        for card in (self.box_confusion, self.box_predictions):
            card.setObjectName("card")
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Матрица ошибок уже, предсказания шире: таблица предсказаний
        # содержит больше колонок.
        self.metricsDetails.setStretch(0, 2)
        self.metricsDetails.setStretch(1, 3)

        self.btn_back.setObjectName("ghost")
        # Главное действие — «Построить» (primary). Остальные действия в
        # карточке графика тише, чтобы не спорить с ним.
        self.btn_build_all.setObjectName("secondary")
        # «Дисбаланс классов» — вторичное действие: рамка и фон, а не текст.
        self.btn_eda_balance.setObjectName("secondary")
        self.btn_numeric.setObjectName("neutral")
        self.btn_categorical.setObjectName("neutral")
        self.btn_clear_factors.setObjectName("ghost")
        self.btn_clean_factors.setObjectName("danger")
        self.btn_encode.setObjectName("neutral")
        self.btn_undo_encode.setObjectName("ghost")
        # На каждой вкладке одно главное действие: «Сохранить набор»,
        # «Обучить модель», «Проверить на тесте». Они остаются primary.
        self.btn_delete_hypothesis.setObjectName("danger")
        # Второстепенные действия рядом с главным «Сохранить набор факторов».
        self.btn_add_hypothesis.setObjectName("secondary")
        self.btn_prep_undo.setObjectName("ghost")
        self.btn_save_model.setObjectName("secondary")
        self.btn_cv_mode.setObjectName("secondary")
        self.btn_eda_balance_back.setObjectName("ghost")
        self.btn_eval_back.setObjectName("ghost")
        # «Показать» и «Средние по группам» живут внутри Input Group:
        # их вид задаёт группа, отдельная роль только запутала бы стили.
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
        # Изменение размера холста (в т.ч. перетаскивание сплиттера) —
        # повод перерисовать график под новые пропорции.
        for gallery in (self.gallery, self.model_gallery, self.cv_gallery,
                        self.eval_gallery, self.interp_gallery):
            gallery.view.resized.connect(self._schedule_chart_refit)

        self.cmb_fill.addItems(FILL_STRATEGIES)
        self.cmb_prep_threshold.addItems(CORR_THRESHOLDS)
        self.cmb_prep_threshold.setCurrentText("0.9")
        self.cmb_var_threshold.addItems(VARIANCE_THRESHOLDS)
        self.cmb_var_threshold.setCurrentText("0.01")
        self.cmb_empty_threshold.addItems(MISSING_SHARE_THRESHOLDS)
        self.cmb_empty_threshold.setCurrentText("50")
        # Кнопки внутри Input Group стилизуются как часть группы, поэтому
        # отдельные роли (secondary/neutral) им не назначаем.
        # Подготовка по умолчанию свёрнута: первый экран не перегружен.
        self.btn_prep_toggle.setObjectName("ghost")
        self.btn_prep_toggle.setChecked(False)
        self.edaPrepBox.setVisible(False)
        self.btn_prep_toggle.toggled.connect(self._toggle_prep_panel)
        self.btn_prep_undo.setEnabled(False)
        self.edaSplitter.setStretchFactor(0, 1)
        self.edaSplitter.setStretchFactor(1, 1)
        self.edaSplitter.setSizes([560, 660])
        self.edaLeft.setMaximumWidth(620)
        self.edaMainLayout.setStretch(2, 1)
        self.factorsSplitter.setSizes([900, 520])
        # Модель: слева кнопки и веса, справа график коэффициентов.
        self.modelSplitter.setStretchFactor(0, 3)
        self.modelSplitter.setStretchFactor(1, 4)
        self.modelSplitter.setSizes([560, 720])
        self.cvSplitter.setSizes([220, 520])
        self.interpSplitter.setSizes([640, 620])
        # Дисбаланс: текст выводов ~30%, график ~70%.
        self.edaBalanceSplitter.setStretchFactor(0, 3)
        self.edaBalanceSplitter.setStretchFactor(1, 7)
        self.edaBalanceSplitter.setSizes([360, 840])

        self.datasetLayout.setStretch(2, 3)
        self.datasetLayout.setStretch(4, 2)
        # Оценка: модель, карточки метрик/сравнения, порог, матрица, гипотезы.
        self.evalSplitter.setStretchFactor(0, 1)
        self.evalSplitter.setStretchFactor(1, 1)
        self.evalSplitter.setSizes([620, 620])
        # Верхние карточки держат высоту по контенту, остаток делят
        # блок матрицы/предсказаний и нижний сплиттер с графиком.
        self.evalLayout.setStretch(2, 3)
        self.evalLayout.setStretch(3, 4)

        for key, label, _needs_target in ANALYSIS_CHARTS:
            self.cmb_chart.addItem(label, key)

        self._eda_balance_gallery = self._attach_gallery(
            self.edaBalanceGalleryHost)
        self._eda_balance_gallery.view.resized.connect(
            self._schedule_chart_refit)
        self.box_balance_summary.setObjectName("card")
        self.lbl_balance_heading.setObjectName("h2")
        self.lbl_eda_balance_summary.setObjectName("hint")
        self.lbl_eda_balance_summary.setWordWrap(True)
        self.lbl_eda_balance_summary.setAlignment(
            Qt.AlignLeft | Qt.AlignTop)
        self.lbl_eda_balance_summary.setTextInteractionFlags(
            Qt.TextSelectableByMouse)
        self.lbl_eda_balance_summary.setSizePolicy(QSizePolicy.Preferred,
                                                   QSizePolicy.Preferred)
        self.edaStack.setCurrentWidget(self.page_eda_main)

        self._prepare_interface()

        self.btn_back.clicked.connect(self.on_back)
        self.btn_build.clicked.connect(self.build_chart)
        self.btn_build_all.clicked.connect(self.build_all_for_feature)
        self.btn_eda_balance.clicked.connect(self.open_eda_balance)
        self.btn_eda_balance_back.clicked.connect(self.close_eda_balance)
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
        self.cmb_eval_model.currentIndexChanged.connect(
            self._on_eval_model_changed)
        self.cmb_eval_metric.currentTextChanged.connect(self._on_eval_metric_changed)
        self.cmb_eval_threshold.currentTextChanged.connect(
            self._on_eval_threshold_changed)
        self.cmb_confusion_class.currentTextChanged.connect(
            self._on_confusion_class_changed)
        self.cmb_class_metric.currentTextChanged.connect(
            self._on_class_metric_changed)
        self.btn_eval_test.clicked.connect(self._show_eval_result)
        self.btn_eval_back.clicked.connect(self._back_to_pick)
        self.tbl_hypotheses.itemSelectionChanged.connect(self._on_hypothesis_selected)
        self.cmb_f_encoder.currentTextChanged.connect(self._sync_encoder_labels)
        # Предпросмотр классов по выборкам пересчитывается без обучения.
        for spin in (self.spn_train, self.spn_val, self.spn_seed):
            spin.valueChanged.connect(self._refresh_split_preview)
        self.tbl_split_coverage.setSizePolicy(QSizePolicy.Expanding,
                                              QSizePolicy.Preferred)
        self.tbl_split_coverage.setMinimumWidth(240)
        # Классов около десяти: показываем их без обрезки по ширине,
        # а по высоте ограничиваем — лишнее уходит в прокрутку и не
        # раздувает карточку предпросмотра.
        self.tbl_split_coverage.setMinimumHeight(120)
        self.tbl_split_coverage.setMaximumHeight(240)
        self.tbl_split_coverage.verticalHeader().setDefaultSectionSize(26)
        self.lbl_split_warning.setStyleSheet("color: #b45309;")
        self.lbl_split_warning.setSizePolicy(QSizePolicy.Preferred,
                                             QSizePolicy.Fixed)
        # Таблица покрытия по классам не должна занимать карточку целиком.
        self.box_split_preview.setMinimumWidth(300)

    def _toggle_prep_panel(self, expanded: bool) -> None:
        """Панель подготовки показывается только по запросу."""
        self.edaPrepBox.setVisible(bool(expanded))
        self.btn_prep_toggle.setText(
            "Скрыть подготовку" if expanded else "Подготовка данных")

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
        self._schedule_chart_refit()
        if not getattr(self, "_cv_results", None):
            return
        width = self.tbl_candidates.viewport().width()
        if width != self._cv_width:
            self._cv_width = width
            _balance_columns(self.tbl_candidates)

    def _schedule_chart_refit(self, *_args) -> None:
        """Перерисовать графики под новый размер контейнера (с задержкой)."""
        timer = getattr(self, "_refit_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(280)
            timer.timeout.connect(self._refit_charts)
            self._refit_timer = timer
        timer.start()

    def _refit_charts(self) -> None:
        """Пересобирает PNG одиночных графиков под текущий размер холста.

        Сравнение с последним отрисованным размером защищает от зацикливания:
        после перерисовки картинка совпадает с контейнером и новых сигналов
        resize не возникает.
        """
        sizes = getattr(self, "_chart_sizes", None)
        if sizes is None:
            sizes = {}
            self._chart_sizes = sizes

        def stale(gallery, key):
            size = gallery.view.fill_size()
            if sizes.get(key) == size:
                return False
            sizes[key] = size
            return True

        result = getattr(self, "_coef_result", None)
        if result and stale(self.model_gallery, "model"):
            is_tree = bool(result.get("is_tree"))
            gallery = self.model_gallery
            gallery.show_single(
                plots.coef_bar(result["coefs"],
                               "Важность признаков" if is_tree
                               else "Коэффициенты модели",
                               gallery.fit_inches()),
                "Важность признаков" if is_tree
                else "Коэффициенты модели")
        if getattr(self, "_cv_results", None) \
                and stale(self.cv_gallery, "cv"):
            self._fill_candidates_chart()
        # Заглушка «появится после…» перерисовке не подлежит, поэтому
        # обновляем график метрик только когда он реально показан.
        if self.eval_gallery.isVisible() and stale(self.eval_gallery, "eval"):
            self._build_eval_charts()
        target = getattr(self, "_balance_target", None)
        df = self.state.df
        if target and df is not None and target in df.columns \
                and stale(self._eda_balance_gallery, "balance"):
            gallery = self._eda_balance_gallery
            try:
                data = plots.class_balance(df, target, gallery.fit_inches())
            except Exception:
                return
            gallery.show_single(data)

    def _prepare_interface(self) -> None:
        self.cmb_eval_metric.addItems(CLASS_BINARY_METRICS)
        # «Авто» отбор факторов скрыт: код оставлен, но вызвать нельзя.
        self.chk_auto_factors.setVisible(False)
        self.cmb_class_metric.addItems(PER_CLASS_METRICS)
        self.cmb_class_metric.setCurrentText("F1")
        self.cmb_eval_threshold.addItems(["0.5000"])
        self.cmb_scaler.addItems(SCALERS)
        self.cmb_f_encoder.addItems(ENCODERS)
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
        self._sync_cv_strategy(self.cmb_cv_strategy.currentText())
        self._sync_task_algo()
        self._sync_task_visibility()
        self._sync_tree_controls(self.cmb_algo.currentText(), self._tree_widgets)
        self._sync_tree_controls(self.cmb_cv_algo.currentText(),
                                 self._cv_tree_widgets)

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
        _set_headers(self.tbl_compare, ["Модель", *METRICS])
        self.tbl_compare.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        _set_headers(self.tbl_confusion, ["Факт \\ Прогноз"])
        _set_headers(self.tbl_predictions, ["Факт", "Прогноз", "Вероятность класса"])
        for table in (self.tbl_confusion, self.tbl_predictions):
            table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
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
        columns = {str(c) for c in self.state.df.columns}
        self.state.factors = [f for f in self.state.factors if f in columns]
        self._factors_loaded = True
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

    def open_eda_balance(self) -> None:
        """Подвкладка «Дисбаланс классов» — только для классификации."""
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
            self.lbl_eda_balance_target.setText("Цель: —")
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

        text = (f"Классов: {len(counts)}, объектов: {total}. "
                f"Крупнейший «{big_name}» — {big} "
                f"({big / max(1, total) * 100:.1f} %), "
                f"мельчайший «{small_name}» — {small} "
                f"({small / max(1, total) * 100:.2f} %). "
                f"Отношение {ratio:.1f}:1.")
        if imbalanced:
            text += (" Дисбаланс присутствует: accuracy не информативна, "
                     "смотрите macro-F1 и recall по каждому классу. "
                     "Классы с единицами объектов на тесте не оцениваются "
                     "устойчиво — их стоит объединить или добрать данные. "
                     "При обучении можно включить «Учитывать дисбаланс "
                     "классов» на вкладке «Модели».")
        else:
            text += " Заметного дисбаланса нет (порог 2:1)."
        self.lbl_eda_balance_summary.setText(text)
        self.lbl_eda_balance_summary.setStyleSheet(
            "color: #b45309;" if imbalanced else "color: #2f6f4e;")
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
                arrow = "v" if name in self._expanded_groups else ">"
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
        self._refresh_split_preview()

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
        show = "Дерево" in str(algo)
        for widget in widgets:
            widget.setVisible(show)

    def _on_task_choice_changed(self, task: str) -> None:
        """Тип задачи приходит с начальной страницы: видимость и алгоритмы."""
        previous = getattr(self, "_task_type_seen", None)
        self._task_type_seen = task
        if previous is not None and previous != task:
            # Модель обучалась под другой тип задачи — она не применима.
            self._model_result = None
            self._eval_threshold_value = None
            self._eval_locked = False
            for widget in (self.tbl_confusion, self.tbl_predictions):
                self._reset_table(widget)
        self.state.task_type = task
        self._sync_task_visibility()
        self._sync_task_algo()
        self._refresh_task_tables()

    def _sync_task_visibility(self) -> None:
        """Порог/метрика и валидация зависят от типа задачи с начальной страницы."""
        classification = getattr(self.state, "task_type", "Регрессия") == "Классификация"
        self.lbl_title.setText("Решение задачи классификации" if classification
                               else "Решение задачи регрессии")
        self.cmb_eval_metric.setVisible(classification)
        self.lbl_eval_metric.setVisible(classification)
        if not classification:
            # В регрессии классификационных метрик в списке быть не должно.
            for combo in (self.cmb_eval_metric, self.cmb_confusion_class):
                combo.blockSignals(True)
                combo.clear()
                combo.blockSignals(False)
        for widget in (self.lbl_eval_threshold, self.cmb_eval_threshold):
            widget.setVisible(classification)
        self.btn_eval_test.setVisible(classification and not self._eval_locked)
        self.btn_eval_back.setVisible(classification and self._eval_locked)
        # Стадия «Оценки»: до теста — матрица/вероятности, после — гипотезы/график.
        self._sync_eval_stage()
        # В регрессии валидационная выборка не используется.
        for widget in (self.lbl_m_val, self.spn_val):
            widget.setVisible(classification)
        # Предпросмотр классов по выборкам — только для классификации.
        for widget in (self.lbl_split_coverage, self.tbl_split_coverage):
            widget.setVisible(classification)
        if not classification:
            self.tbl_split_coverage.setRowCount(0)
            self.lbl_split_warning.setText("")
            self.lbl_split_warning.setVisible(False)
        self.lbl_metrics.setVisible(True)
        self.tbl_metrics.setVisible(True)
        # Комбобоксы не должны раздвигать вкладку длинными названиями метрик.
        for combo, length in ((self.cmb_eval_metric, 22),
                              (self.cmb_eval_model, 26),
                              (self.cmb_eval_threshold, 8)):
            combo.setSizeAdjustPolicy(
                QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(length)
        # Длинная строка «метрика · порог · …» не должна раздвигать вкладку.
        self.lbl_metrics.setWordWrap(False)
        self.lbl_metrics.setMinimumWidth(0)
        self.lbl_metrics.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_metrics.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_result_threshold.setWordWrap(True)
        self.lbl_result_threshold.setSizePolicy(QSizePolicy.Ignored,
                                                QSizePolicy.Preferred)
        # Таблица по классам убрана; селектор класса нужен только многоклассу.
        if not classification:
            # В регрессии нет матрицы ошибок и вероятностей классов — убираем
            # остатки классификационного вида после переключения задачи.
            self._reset_table(self.tbl_confusion)
            self._reset_table(self.tbl_predictions)
            self._set_classification_blocks_visible(False)
            self.lbl_result_threshold.setText("")
        self._sync_confusion_class_visibility()
        self._refresh_split_preview()
        self._sync_eda_balance_visibility(classification)

        # Взвешивание классов: только классификация.
        # Подсказка с фактическим дисбалансом ставится в _sync_balanced_hint.
        for widget in (self.chk_balanced, self.lbl_balanced_hint):
            widget.setVisible(classification)
        if not classification:
            self.chk_balanced.setChecked(False)

    def _sync_eda_balance_visibility(self, classification: bool) -> None:
        """Проверка дисбаланса — только для классификации."""
        self.btn_eda_balance.setVisible(classification)
        if not classification:
            self.edaStack.setCurrentWidget(self.page_eda_main)
            self.lbl_eda_balance_summary.setText("")
            self.lbl_eda_balance_target.setText("Цель: —")
            self._balance_target = None

    def _sync_confusion_class_visibility(self) -> None:
        """Селектор класса и метрики класса видны только для многокласса."""
        source = self._eval_source()
        multi = (getattr(self.state, "task_type", "") == "Классификация"
                 and source and not bool(source.get("binary", True)))
        for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                       self.lbl_class_metric, self.cmb_class_metric,
                       self.lbl_class_metric_value):
            widget.setVisible(bool(multi))

    def _rebuild_class_choices(self, classes: list | None) -> None:
        """Список классов для поочерёдного просмотра матриц ошибок."""
        current = self.cmb_confusion_class.currentText()
        self.cmb_confusion_class.blockSignals(True)
        self.cmb_confusion_class.clear()
        self.cmb_confusion_class.addItems([str(c) for c in (classes or [])])
        idx = self.cmb_confusion_class.findText(current)
        self.cmb_confusion_class.setCurrentIndex(max(0, idx))
        self.cmb_confusion_class.blockSignals(False)

    def _rebuild_metric_choices(self, binary: bool | None = None) -> None:
        """Список метрик зависит от бинарной/многоклассовой задачи."""
        current = self.cmb_eval_metric.currentText()
        if binary is None:
            source = self._model_result or {}
            binary = bool(source.get("binary", True))
        names = CLASS_BINARY_METRICS if binary else CLASS_MULTI_METRICS
        self.cmb_eval_metric.blockSignals(True)
        self.cmb_eval_metric.clear()
        self.cmb_eval_metric.addItems(names)
        idx = self.cmb_eval_metric.findText(current)
        if idx < 0 and current == "F1" and not binary:
            # «F1» в многоклассе заменён на «F1 (macro)» и «F1 (weighted)».
            idx = self.cmb_eval_metric.findText("F1 (macro)")
        if idx < 0:
            idx = self.cmb_eval_metric.findText("F1")
        self.cmb_eval_metric.setCurrentIndex(max(0, idx))
        self.cmb_eval_metric.blockSignals(False)

    def _sync_task_algo(self) -> None:
        """Алгоритмы обучения соответствуют типу задачи.

        Деревья из списка выбора убраны: остаются только линейная и
        логистическая регрессии. Обучение деревьев в ml.py сохранено.
        """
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

    def _refresh_split_preview(self, *_args) -> None:
        """Предпросмотр «класс × выборка» по текущим долям и seed.

        Считается тем же split_parts, что и обучение, поэтому предпросмотр
        совпадает с фактическим делением. Для регрессии блок скрыт.
        """
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")
        # В регрессии карточка покрытия классов не нужна целиком.
        self.box_split_preview.setVisible(classification)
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
                task="Классификация")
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
        """Подсказка у галочки взвешивания: есть ли дисбаланс и насколько."""
        base = ("Редким классам назначается больший вес: n / (число классов × "
                "частота). Модель перестаёт игнорировать малочисленные классы. "
                "Accuracy может снизиться, зато растут macro-F1 и recall по "
                "редким классам. Работает для логистической регрессии и дерева "
                "решений; учитывается и при кросс-валидации.")
        self.chk_balanced.setToolTip(base)
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")
        df = self.state.df
        target = self.state.target
        if (not classification or df is None or df.empty or not target
                or target not in df.columns):
            self.lbl_balanced_hint.setText("веса: n / (классы × частота)")
            self.lbl_balanced_hint.setStyleSheet("")
            self.lbl_balanced_hint.setToolTip(base)
            return
        balance = class_balance(df[target])
        ratio = float(balance.get("ratio", 1.0))
        if balance.get("imbalanced"):
            text = (f"Дисбаланс {ratio:.1f}:1 — включите взвешивание, "
                    "если не хотите, чтобы модель игнорировала редкие классы.")
            self.lbl_balanced_hint.setText(f"дисбаланс {ratio:.1f}:1")
            self.lbl_balanced_hint.setStyleSheet("color: #b45309;")
        else:
            text = (f"Дисбаланса нет (отношение {ratio:.1f}:1) — "
                    "взвешивание обычно не требуется.")
            self.lbl_balanced_hint.setText(f"баланс {ratio:.1f}:1")
            self.lbl_balanced_hint.setStyleSheet("color: #2f6f4e;")
        self.lbl_balanced_hint.setToolTip(base + "\n\n" + text)

    def _fill_coverage_table(self, coverage: dict | None,
                             table: QTableWidget | None = None) -> None:
        """Таблица «класс × выборка»; нули красным."""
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
        # Название класса — самая длинная колонка: она забирает остаток
        # ширины, числа Train/Val/Test остаются компактными.
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        table.setColumnWidth(0, 140)
        for col in range(1, table.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
            table.setColumnWidth(col, 70)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Высота ровно по числу классов (без обрезки), но не выше 240 px:
        # если классов очень много, лишние уходят в прокрутку и не
        # раздувают карточку предпросмотра.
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
        """Обновляет таблицы метрик и сравнения под выбранный тип задачи."""
        if not hasattr(self, "tbl_metrics"):
            return
        self._fill_metrics_table()
        self.show_eval_model()
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        self._fill_eval_compare(models)
        self._build_eval_charts()

    def _sync_task_type(self) -> None:
        """Приводит панель модели к типу задачи, выбранному на начальной странице."""
        task = getattr(self.state, "task_type", "Регрессия")
        self._on_task_choice_changed(task)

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
        self._refresh_split_preview()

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
        self._encoded_label = (f"Кодирование: {encoder} · {len(chosen)} -> {produced} · "
                               f"▸ разверните группу")
        self._expanded_groups = set()
        state.factors = list(encoded.columns)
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

    def _metric_names(self) -> tuple[str, ...]:
        task = getattr(self.state, "task_type", "Регрессия")
        return CLASS_SUMMARY_METRICS if task == "Классификация" else METRICS

    def _fill_thresholds(self, values, current: float | None = None) -> None:
        """Список порогов из вероятностей объектов на тесте."""
        combo = self.cmb_eval_threshold
        wanted = (f"{float(current):.4f}" if current is not None
                  else combo.currentText())
        combo.blockSignals(True)
        combo.clear()
        combo.addItems([f"{float(v):.4f}" for v in (values or [0.5])])
        idx = combo.findText(wanted)
        if idx < 0:
            idx = combo.findText("0.5000")
        combo.setCurrentIndex(max(0, idx))
        combo.blockSignals(False)

    def _eval_threshold(self) -> float | None:
        """Выбранный в «Оценке» порог; None — порог модели по умолчанию."""
        if getattr(self.state, "task_type", "Регрессия") != "Классификация":
            return None
        text = self.cmb_eval_threshold.currentText().strip()
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return None

    def _on_eval_threshold_changed(self, *_args) -> None:
        """Смена порога пересчитывает оценки по сохранённым вероятностям."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        self._eval_threshold_value = self._eval_threshold()
        self._refresh_eval_view()

    def _on_eval_metric_changed(self, *_args) -> None:
        """Смена метрики просто перерисовывает оценки."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        self._refresh_eval_view()

    def _on_confusion_class_changed(self, *_args) -> None:
        """Смена класса перерисовывает матрицу ошибок без пересчёта порога."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        source = self._eval_source()
        if not source:
            return
        self._show_eval_classification(source)

    def _on_class_metric_changed(self, *_args) -> None:
        """Смена метрики класса перерисовывает значение без пересчёта порога."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        source = self._eval_source()
        if not source:
            return
        self._show_eval_classification(source)

    def _refresh_eval_view(self) -> None:
        """Показывает либо подбор (валидация), либо итог (тест)."""
        source = self._eval_source()
        if not source:
            self._fill_metrics_table()
            self._build_eval_charts()
            return
        self._show_eval_classification(source)
        if self._eval_locked:
            self._build_eval_charts()

    def _eval_source(self) -> dict:
        """Источник для «Оценки»: сохранённая модель или только что обученная."""
        model_id = self.cmb_eval_model.currentData()
        if model_id is None and self._model_result:
            return self._model_result
        if model_id is not None:
            record = self.state.db.load_model(model_id)
            if record:
                return record
        return self._model_result or {}

    def _show_eval_result(self) -> None:
        """Кнопка «Проверить на тесте»: фиксируем порог и показываем тест."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        if not self._eval_source():
            return
        self._eval_threshold_value = self._eval_threshold()
        self._eval_locked = True
        self.btn_eval_test.setVisible(False)
        self.btn_eval_back.setVisible(True)
        threshold = self._eval_threshold_value
        self.lbl_result_threshold.setText(
            "" if threshold is None else f"Итог на тесте при пороге {threshold:.4f}")
        self._sync_eval_stage()
        self._build_eval_charts()
        self._refresh_eval_view()

    def _back_to_pick(self) -> None:
        """Возврат к подбору порога (тест снова скрыт)."""
        self._eval_locked = False
        self.btn_eval_test.setVisible(True)
        self.btn_eval_back.setVisible(False)
        self.lbl_result_threshold.setText("")
        self._sync_eval_stage()
        self._refresh_eval_view()

    def _sync_eval_stage(self) -> None:
        """Подбор порога показывает матрицу/вероятности, тест — гипотезы/график."""
        classification = getattr(self.state, "task_type", "") == "Классификация"
        # Сравнение моделей и гипотезы/график — только для итога на тесте.
        show_test = classification and self._eval_locked
        self.box_compare.setVisible(not classification or show_test)
        self.evalSplitter.setVisible(not classification or show_test)
        details = classification and not self._eval_locked
        for widget in (self.lbl_confusion, self.tbl_confusion,
                       self.lbl_predictions, self.tbl_predictions):
            widget.setVisible(details)
        if not details:
            for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                           self.lbl_class_metric, self.cmb_class_metric,
                           self.lbl_class_metric_value):
                widget.setVisible(False)
        else:
            self._sync_confusion_class_visibility()

    def _eval_rows(self, source: dict) -> tuple[list[dict], str]:
        """Строки вероятностей и подпись выборки.

        Подбор использует ТОЛЬКО валидацию, итог — только тест. Если
        валидационной выборки нет, подбор не подменяется тестом: возвращается
        пустой список и метка «val», а интерфейс показывает «валидация не задана».
        """
        if self._eval_locked:
            return source.get("predictions") or [], "test"
        return source.get("val_predictions") or [], "val"

    @staticmethod
    def _format_metric(table: QTableWidget, row: int, col: int, value,
                       metric: str) -> None:
        if value is None:
            text = "—"
        elif metric in CLASS_COUNT_METRICS:
            text = f"{int(round(float(value)))}"
        else:
            text = f"{float(value):.4f}"
        table.setItem(row, col, QTableWidgetItem(text))

    @staticmethod
    def _fit_table_height(table: QTableWidget) -> None:
        """Высота таблицы — по числу строк: без пустого места и без обрезки."""
        row_h = table.verticalHeader().defaultSectionSize() or 28
        header_h = table.horizontalHeader().height() or 26
        table.setFixedHeight(header_h + row_h * max(1, table.rowCount()) + 6)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _fill_metrics_table(self) -> None:
        task = getattr(self.state, "task_type", "Регрессия")
        table = self.tbl_metrics
        self.lbl_metrics.setText("Метрики качества")
        if task == "Классификация":
            header = ["Метрика", "Test"] if self._eval_locked else ["Метрика", "Валидация"]
            _set_headers(table, header)
            for c in range(table.columnCount()):
                table.setColumnWidth(c, 160)
            table.setRowCount(0)
            self._fit_metrics_table(table)
            self.tbl_confusion.setRowCount(0)
            self.tbl_confusion.setColumnCount(0)
            self.tbl_predictions.setRowCount(0)
            self.tbl_predictions.setColumnCount(0)
            self.lbl_class_metric_value.setText("")
            return
        _set_headers(table, ["Метрика", "Train", "Валидация", "Test",
                             "95 % ДИ (test)"])
        names = self._metric_names()
        table.setRowCount(len(names))
        for r, metric in enumerate(names):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c in (1, 2, 3, 4):
                table.setItem(r, c, QTableWidgetItem("—"))
        self._fit_table_height(table)
        self.tbl_confusion.setRowCount(0)
        self.tbl_confusion.setColumnCount(0)
        self.tbl_predictions.setRowCount(0)
        self.tbl_predictions.setColumnCount(0)
        self._set_classification_blocks_visible(False)

    def _current_factors(self) -> list[str] | None:
        """Факторы для обучения: только выбранные вручную.

        Ветка автоподбора сохранена на случай возврата галочки «Авто», но
        сама галочка скрыта и вызвать её из интерфейса нельзя.
        """
        state = self.state
        factors = self._selected_factors()
        auto = getattr(self, "chk_auto_factors", None)
        if not factors and auto is not None and auto.isChecked():
            factors = auto_factors(state.df, state.target,
                                   _clean_factors(state.df.columns, state.target),
                                   self._threshold_value())
        if not factors:
            QMessageBox.warning(self, "Модель",
                                "Отметьте факторы на вкладке «Факторы и гипотезы».")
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
                task=getattr(state, "task_type", "Регрессия"),
                balanced=self.chk_balanced.isChecked(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Модель", str(exc))
            return

        self._model_result = result
        # Пропорции графика зависят от размера контейнера.
        self._coef_result = result
        if getattr(state, "task_type", "") == "Классификация":
            self._eval_locked = False
            self.btn_eval_test.setVisible(True)
            self.btn_eval_back.setVisible(False)
            self.lbl_result_threshold.setText("")
            self._select_current_model()
            self._rebuild_metric_choices(binary=bool(result.get("binary", True)))
            self._prepare_thresholds_from(result)
            self._eval_threshold_value = self._eval_threshold()
            self.show_eval_model()
        else:
            self._fill_regression_metrics(result)
        self._show_model(result)

    def _prepare_thresholds_from(self, result: dict) -> None:
        """Список порогов из вероятностей валидации; без неё — из теста."""
        rows = result.get("val_predictions") or []
        if not rows:
            rows = result.get("predictions") or []
        threshold = result.get("threshold")
        threshold = 0.5 if threshold is None else float(threshold)
        proba = [row.get("proba") for row in rows if row.get("proba") is not None]
        binary = bool(result.get("binary", True))
        if proba:
            values = build_thresholds(np.asarray(proba, dtype=float), binary=binary)
        else:
            values = list(result.get("thresholds") or [])
        values = sorted({*(float(v) for v in values), round(threshold, 4)})
        if not values:
            values = [0.5]
        self._fill_thresholds(values, threshold)

    def _select_current_model(self) -> None:
        """Помечает в списке только что обученную модель как источник «Оценки»."""
        combo = self.cmb_eval_model
        combo.blockSignals(True)
        if combo.findData(None) < 0:
            combo.insertItem(0, "Текущая модель (не сохранена)", None)
        combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _on_eval_model_changed(self, *_args) -> None:
        """Выбрана модель — перестраиваем список порогов и метрик."""
        self._eval_locked = False
        self.btn_eval_test.setVisible(True)
        self.btn_eval_back.setVisible(False)
        self.lbl_result_threshold.setText("")
        if getattr(self.state, "task_type", "") != "Классификация":
            self.show_eval_model()
            return
        record = self._eval_source()
        if record and self._is_classification(record):
            self._rebuild_metric_choices(binary=bool(record.get("binary", True)))
            self._prepare_thresholds_from(record)
        self._eval_threshold_value = self._eval_threshold()
        self.show_eval_model()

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
                task=getattr(state, "task_type", "Регрессия"),
                balanced=self.chk_balanced.isChecked(),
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
        names = self._metric_names()
        _set_headers(table, ["Название", "Алгоритм", "Масштаб", "Кодирование",
                             "train/val · схема", "seed", *names])
        table.blockSignals(True)
        table.setRowCount(len(results))
        main = "F1" if "F1" in names else ("Accuracy" if "Accuracy" in names
                                           else "MAE")
        if main in ("MAE", "MSE"):
            best = (min(range(len(results)),
                        key=lambda i: results[i]["metrics"][main][0])
                    if results else -1)
        else:
            best = (max(range(len(results)),
                        key=lambda i: results[i]["metrics"][main][0])
                    if results else -1)
        for r, item in enumerate(results):
            cells = [
                item.get("name", ""),
                item["algo"],
                item["scaler"],
                item["encoder"],
                (f"{item['train_share']:.2f}/{item['val_share']:.2f} · "
                 + ("hold-out" if item.get("strategy") == "hold-out"
                    else f"{item['folds']}-fold")
                 + (" · взвеш." if item.get("balanced") else "")),
                str(item["seed"]),
                *(f"{item['metrics'][m][0]:.4f}" for m in names),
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
        available = set(results[0]["metrics"].keys())
        classification = "Accuracy" in available and "F1" in available
        multi = classification and any(
            bool(item.get("multi_class")) for item in results)
        metric_list = (CLASS_SUMMARY_METRICS
                       if classification else METRICS)
        # В многоклассе «F1» и «Precision/Recall» — macro-усреднения.
        titles = ({m: (f"{m} (macro)" if multi else m)
                   for m in metric_list} if classification else None)
        values = {metric: [item["metrics"][metric][0] for item in results]
                  for metric in metric_list}
        intervals = {metric: [(item["metrics"][metric][0] - item["metrics"][metric][1],
                               item["metrics"][metric][0] + item["metrics"][metric][1])
                              for item in results]
                     for metric in metric_list}
        self.cv_gallery.show_single(
            plots.metrics_bar(names, values, intervals,
                              "Кандидаты (train+val)",
                              figsize=self.cv_gallery.fit_inches(),
                              metrics=metric_list, titles=titles),
            "Сравнение кандидатов на train+val")

    def _on_candidate_selected(self) -> None:
        self._sync_cv_controls()

    def apply_candidate(self) -> None:
        """Переносит настройки выбранного кандидата в обучение и закрывает подбор."""
        row = self.tbl_candidates.currentRow()
        if not 0 <= row < len(self._cv_results):
            return
        item = self._cv_results[row]
        # Кандидат мог быть добавлен до скрытия деревьев: если алгоритма нет
        # в списке выбора, оставляем текущий, а не сбрасываем комбо в -1.
        if self.cmb_algo.findText(item["algo"]) >= 0:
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
        self.chk_balanced.setChecked(bool(item.get("balanced", False)))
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
        if getattr(state, "task_type", "") == "Классификация":
            val_share = float(self.spn_val.value())
        else:
            val_share = 0.0
        test_share = round(max(0.0, 1 - train_share - val_share), 4)

        model_id = state.db.save_model(
            state.task_id, result["algo"], result["encoder"], result["scaler"],
            train_share, val_share, test_share, int(self.spn_seed.value()),
            result["intercept"], result["n_factors"], name,
        )
        state.db.save_weights(model_id, result["coefs"])
        if getattr(state, "task_type", "") == "Классификация":
            # Порог фиксируется тот, что выбран в «Оценке»; метрики и матрица
            # пересчитываются на тесте именно при этом пороге.
            classes = result.get("classes", [])
            binary = bool(result.get("binary", True))
            threshold = self._eval_threshold()
            if threshold is None:
                threshold = float(result.get("threshold", 0.5))
            test_rows = result.get("predictions", [])
            test_metrics = (result.get("metrics") or {}).get("test")
            confusion = result.get("confusion")
            if test_rows:
                recomp = recompute_at_threshold(test_rows, classes, binary, threshold)
                test_metrics = recomp["metrics"]
                confusion = recomp["confusion"]
            result["threshold"] = threshold
            result["predictions"] = test_rows
            result["confusion"] = confusion
            if test_metrics:
                result.setdefault("metrics", {})["test"] = test_metrics
            state.db.save_model_params(model_id, {
                "classes": classes,
                "class_mode": result.get("class_mode", ""),
                "binary": binary,
                "imbalanced": result.get("imbalanced", False),
                "balance": result.get("balance", {}),
                "balanced": bool(result.get("balanced", False)),
                "threshold": threshold,
                "thresholds": result.get("thresholds", [0.5]),
                "threshold_source": result.get("threshold_source", "val"),
                "predictions": test_rows,
                "val_predictions": result.get("val_predictions", []),
                "confusion": confusion,
                "class_coverage": result.get("class_coverage"),
            })
        state.db.save_metrics(model_id, result["metrics"], result["split"],
                              ci=result.get("ci"), n_boot=result.get("n_boot", 0),
                              conf=result.get("conf", 0.95))
        state.db.save_split_classes(model_id, result.get("class_coverage"))
        self._refresh_models(select_id=model_id)
        QMessageBox.information(self, "Модель", f"Модель сохранена: {name}")

    def _refresh_models(self, select_id: int | None = None) -> None:
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        classification = (getattr(self.state, "task_type", "Регрессия")
                          == "Классификация")
        eval_models = [record for record in models
                       if self._is_classification_model(record, classification)]
        for combo, items in ((self.cmb_interp_model, models),
                             (self.cmb_eval_model, eval_models)):
            combo.blockSignals(True)
            combo.clear()
            for record in items:
                combo.addItem(record["name"] or f"Модель {record['id']}", record["id"])
            if combo is self.cmb_eval_model and self._model_result:
                # Свежеобученная модель по умолчанию: сохранённые — по выбору.
                combo.insertItem(0, "Текущая модель (не сохранена)", None)
            if select_id is not None:
                index = combo.findData(select_id)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)
        # Для сохранённой модели порог и метрики тоже должны быть заполнены.
        if getattr(self.state, "task_type", "") == "Классификация":
            record = self._eval_source()
            if record and self._is_classification(record):
                self._rebuild_metric_choices(
                    binary=bool(record.get("binary", True)))
                self._prepare_thresholds_from(record)
                self._eval_threshold_value = self._eval_threshold()
        self.show_eval_model()
        self.show_saved_model()
        self._fill_eval_compare(models)
        self._build_eval_charts()

    def _part_metrics(self, record: dict, part: str) -> dict:
        values = dict(((record.get("metrics") or {}).get(part)) or {})
        if "MSE" not in values and "RMSE" in values:
            values["MSE"] = float(values["RMSE"]) ** 2
        return values

    @staticmethod
    def _is_classification(record: dict) -> bool:
        return str(record.get("model_type", "")) in CLS_ALGOS or bool(
            record.get("classes"))

    def show_eval_model(self) -> None:
        """Оценка: подбор порога на валидации либо итог на тесте."""
        task = getattr(self.state, "task_type", "Регрессия")
        if task == "Классификация":
            model_id = self.cmb_eval_model.currentData()
            record = self.state.db.load_model(model_id) if model_id else None
            binary = None
            if record and self._is_classification(record):
                binary = bool(record.get("binary", True))
            elif self._model_result:
                binary = bool(self._model_result.get("binary", True))
            self._rebuild_metric_choices(binary=binary)
            source = self._eval_source()
            if source and self._is_classification(
                    {"model_type": source.get("algo", ""),
                     "classes": source.get("classes")}):
                self._rebuild_class_choices(source.get("classes"))
                self._show_eval_classification(source)
            else:
                self._fill_metrics_table()
            return

        model_id = self.cmb_eval_model.currentData()
        record = self.state.db.load_model(model_id) if model_id else None
        if not record:
            # Для только что обученной модели метрики ещё не в БД.
            record = self._model_result or {}
        if not record or self._is_classification(record):
            # В регрессии классификационная модель неприменима (например,
            # осталась в списке после переключения типа задачи).
            self._fill_metrics_table()
            return

        self._fill_regression_metrics(record)

    def _fill_regression_metrics(self, record: dict) -> None:
        """Метрики регрессии: train/val/test и ДИ на тесте."""
        name = record.get("name")
        self.lbl_metrics.setText("Метрики качества" if not name
                                 else f"Метрики качества — {name}")
        table = self.tbl_metrics
        names = METRICS
        _set_headers(table, ["Метрика", "Train", "Валидация", "Test",
                             "95 % ДИ (test)"])
        table.setRowCount(len(names))
        ci = record.get("ci") or {}
        for r, metric in enumerate(names):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c, part in enumerate(("train", "val", "test"), start=1):
                value = self._part_metrics(record, part).get(metric)
                text = "—" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
            bounds = ci.get(metric)
            table.setItem(r, 4, QTableWidgetItem(
                "—" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))
        self._fit_metrics_table(table)
        for widget in (self.tbl_confusion, self.tbl_predictions):
            widget.setRowCount(0)
            widget.setColumnCount(0)
        self._set_classification_blocks_visible(False)

    def _set_classification_blocks_visible(self, visible: bool) -> None:
        """Матрица ошибок и вероятности относятся только к классификации."""
        classification = getattr(self.state, "task_type", "") == "Классификация"
        # На стадии «тест» матрица/вероятности не нужны — они были в подборе.
        if visible and classification and self._eval_locked:
            visible = False
        for widget in (self.lbl_confusion, self.tbl_confusion,
                       self.lbl_predictions, self.tbl_predictions):
            widget.setVisible(visible)
        # Карточки матрицы и предсказаний скрываются вместе с обёрткой:
        # иначе строка лэйаута оставляет пустоту на пол-экрана.
        self.metricsDetailsBox.setVisible(visible)
        self.box_confusion.setVisible(visible)
        self.box_predictions.setVisible(visible)
        # Пустое состояние: карточки сверху, остаток отдаём нижнему блоку.
        self.evalLayout.setStretch(2, 3 if visible else 0)
        self.evalLayout.setStretch(3, 4 if visible else 1)
        self.metricsDetailsBox.setSizePolicy(
            QSizePolicy.Preferred,
            QSizePolicy.Expanding if visible else QSizePolicy.Ignored)
        if not visible:
            for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                           self.lbl_class_metric, self.cmb_class_metric,
                           self.lbl_class_metric_value):
                widget.setVisible(False)

    def _fill_eval_compare(self, models: list[dict]) -> None:
        """Таблица «Сравнение моделей» на тесте для текущего типа задачи."""
        table = self.tbl_compare
        task = getattr(self.state, "task_type", "Регрессия")
        records = [record for record in models
                   if self._is_classification_model(
                       record, task == "Классификация")]
        if not records:
            _set_headers(table, ["Модель"])
            table.setRowCount(1)
            item = QTableWidgetItem("Сохранённых моделей пока нет")
            item.setToolTip("Обучите и сохраните модель, чтобы сравнить её с другими")
            table.setItem(0, 0, item)
            self._fit_table_height(table)
            return
        loaded_records = [(record, self.state.db.load_model(record["id"]))
                          for record in records]
        columns = self._summary_columns(loaded_records[0][1] if loaded_records
                                        else {}, task)
        _set_headers(table, ["Модель", *[title for _, title in columns]])
        table.setRowCount(len(loaded_records))
        for r, (record, loaded) in enumerate(loaded_records):
            table.setItem(r, 0, QTableWidgetItem(record.get("name") or ""))
            test = self._enrich_test_metrics(loaded)
            for c, (key, _title) in enumerate(columns, start=1):
                value = test.get(key)
                if key == "Coverage" and value is not None:
                    text = f"{float(value) * 100:.1f} %"
                else:
                    text = "—" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
        self._fit_table_height(table)

    def _is_classification_model(self, record: dict, want: bool) -> bool:
        """Совпадает ли модель с текущим типом задачи."""
        row = self.state.db.load_model(record["id"])
        return self._is_classification(row) == want

    def _enrich_test_metrics(self, source: dict) -> dict:
        """Дополняет метрики теста новыми агрегатами (F1 weighted, Coverage).

        Старые сохранённые модели писались до появления этих ключей. Если в
        записи есть вероятности объектов, метрики пересчитываются без
        переобучения — иначе возвращаем то, что есть.
        """
        test = dict(self._part_metrics(source, "test") or {})
        missing = [key for key in ("F1 (macro)", "F1 (weighted)", "Coverage")
                   if key not in test]
        if not missing:
            return test
        rows = source.get("predictions") or []
        classes = [str(c) for c in (source.get("classes") or [])]
        if not rows or not classes:
            return test
        threshold = float(source.get("threshold", 0.5))
        try:
            recomp = recompute_at_threshold(rows, classes,
                                            bool(source.get("binary", True)),
                                            threshold)
        except Exception:
            return test
        for key in missing:
            value = (recomp.get("metrics") or {}).get(key)
            if value is not None:
                test[key] = value
        return test

    @staticmethod
    def _summary_columns(source: dict, task: str) -> list[tuple[str, str]]:
        """Пары «ключ метрики -> подпись» для сводных таблиц и графика.

        В многоклассе «F1» — это macro, поэтому подписываем честно и
        добавляем weighted и покрытие, чтобы не путать с F1 одного класса.
        """
        if task != "Классификация":
            return [(m, m) for m in METRICS]
        if bool(source.get("binary", True)):
            return [(m, m) for m in CLASS_SUMMARY_METRICS]
        columns = [("Accuracy", "Accuracy"),
                   ("Precision", "Precision (macro)"),
                   ("Recall", "Recall (macro)"),
                   ("F1", "F1 (macro)"),
                   ("F1 (weighted)", "F1 (weighted)"),
                   ("Coverage", "Coverage")]
        return columns

    def _build_eval_charts(self) -> None:
        """График метрик сохранённых моделей на тесте."""
        task = getattr(self.state, "task_type", "Регрессия")
        models = self.state.db.list_models(self.state.task_id) \
            if self.state.task_id else []
        models = [record for record in models
                  if self._is_classification_model(
                      record, task == "Классификация")]
        sources = [self.state.db.load_model(record["id"]) for record in models]
        current = self._model_result or {}
        if task == "Классификация" and self._is_classification(current):
            sources.append(current)
        sample = next((src for src in sources if src), {})
        columns = self._summary_columns(sample, task)
        metrics = [key for key, _title in columns]
        titles = {key: title for key, title in columns}
        names: list[str] = []
        values: dict[str, list[float]] = {metric: [] for metric in metrics}
        intervals: dict[str, list[tuple[float, float] | None]] = {
            metric: [] for metric in metrics}
        for record, loaded in zip(models, sources[:len(models)]):
            test = self._enrich_test_metrics(loaded)
            if not test:
                continue
            names.append(record["name"] or f"Модель {record['id']}")
            ci = loaded.get("ci") or {}
            for metric in metrics:
                values[metric].append(float(test.get(metric, 0.0)))
                bounds = ci.get(metric)
                intervals[metric].append(None if not bounds
                                         else (float(bounds[0]), float(bounds[1])))
        # Только что обученная модель ещё не в БД — тоже показываем её.
        if len(sources) > len(models):
            test = self._part_metrics(current, "test")
            if test:
                names.append("Текущая модель")
                for metric in metrics:
                    values[metric].append(float(test.get(metric, 0.0)))
                    intervals[metric].append(None)
        if not names:
            self.eval_gallery.show_message(
                "График появится после сохранения модели на тесте")
            return
        self.eval_gallery.show_single(
            plots.metrics_bar(names, values, intervals,
                              metrics=tuple(metrics), titles=titles,
                              figsize=self.eval_gallery.fit_inches()),
            "Метрики сохранённых моделей на тесте")

    def _show_eval_classification(self, source: dict) -> None:
        """Оценка классификации: подбор порога (валидация) или итог (тест).

        source — результат обучения (dict из train_model) либо запись из БД.
        Подбор работает только по валидации, итог — только по тесту; шаги не
        подменяют друг друга.
        """
        metric = self.cmb_eval_metric.currentText()
        classes = [str(c) for c in (source.get("classes") or [])]
        binary = bool(source.get("binary", True))
        imbalanced = bool(source.get("imbalanced"))

        threshold = float(source.get("threshold", 0.5))
        if self._eval_threshold_value is not None:
            chosen = float(self._eval_threshold_value)
        else:
            chosen = self._eval_threshold()
        if chosen is None:
            chosen = threshold

        self._sync_confusion_class_visibility()
        rows, part = self._eval_rows(source)
        if not rows:
            self._show_eval_empty(part, source)
            return

        recomputed = recompute_at_threshold(rows, classes, binary, chosen)
        metrics = recomputed["metrics"]
        predictions = recomputed["predictions"]
        self._set_classification_blocks_visible(True)

        # Верхний блок — только глобальные метрики. Метрики отдельного класса
        # живут в нижнем блоке (рядом с матрицей ошибок) и не подменяют их.

        name = source.get("name") or "модель (до сохранения)"
        stage = "Итог на тесте" if part == "test" else "Подбор порога · валидация"
        details = [stage, f"{len(rows)} объектов"]
        if binary:
            details.append(f"порог {chosen:.4f}")
        else:
            details.append(f"порог уверенности {chosen:.4f}")
        coverage = metrics.get("Coverage")
        if coverage is not None and not binary:
            details.append(f"покрытие {float(coverage) * 100:.1f}%")
        if imbalanced:
            balance = source.get("balance") or {}
            ratio = balance.get("ratio")
            if ratio is not None:
                details.append(f"дисбаланс {float(ratio):.2f}")
        if bool(source.get("balanced")):
            details.append("взвешивание классов")
        self.lbl_metrics.setText(" · ".join(details))
        mode = source.get("class_mode")
        tip = [f"модель: {name}"]
        if mode:
            tip.append(mode.lower())
        if imbalanced:
            tip.append("accuracy при дисбалансе не применяется")
        self.lbl_metrics.setToolTip(" · ".join(tip))

        table = self.tbl_metrics
        part_title = "Test" if part == "test" else "Валидация"
        show_ci = part == "test"
        # ДИ считается только для порога модели; на других порогах он неверен.
        same_threshold = abs(chosen - threshold) < 1e-9
        ci = dict(source.get("ci") or {}) \
            if show_ci and same_threshold else {}
        # На подборе ДИ не показываем: он считается только для теста.
        headers = ["Метрика", part_title, "95 % ДИ"] if show_ci \
            else ["Метрика", part_title]
        # Только выбранная метрика, посчитанная глобально: никаких сводок и
        # подмен классами — метрики класса смотрим рядом с матрицей ошибок.
        _set_headers(table, headers)
        table.setRowCount(1)
        table.setItem(0, 0, QTableWidgetItem(metric))
        value = metrics.get(metric)
        if metric == "Coverage" and value is not None:
            table.setItem(0, 1, QTableWidgetItem(f"{float(value) * 100:.1f} %"))
        else:
            self._format_metric(table, 0, 1, value, metric)
        if show_ci:
            bounds = ci.get(metric) if metric not in CLASS_COUNT_METRICS \
                and metric != "Coverage" else None
            table.setItem(0, 2, QTableWidgetItem(
                "—" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))
        if imbalanced and metric == "Accuracy":
            cell = table.item(0, 0)
            if cell is not None:
                cell.setToolTip("При дисбалансе классов accuracy вводит "
                                "в заблуждение — используйте F1/Recall.")
        self._fit_metrics_table(table)

        self._fill_confusion(predictions, classes, binary)
        self._fill_class_metric_value(predictions, classes, binary, part)
        self._fill_predictions({"predictions": predictions}, classes, binary)

    def _show_eval_empty(self, part: str, source: dict) -> None:
        """Нет валидационной выборки: показываем явное состояние, а не тест."""
        name = source.get("name") or "модель (до сохранения)"
        if part == "test":
            self.lbl_metrics.setText(
                f"Итог на тесте · модель: {name} · тестовая выборка не задана")
        else:
            self.lbl_metrics.setText(
                f"Подбор порога · модель: {name} · валидационная выборка "
                "не задана — подбор порога недоступен")
        table = self.tbl_metrics
        _set_headers(table, ["Метрика", "Валидация"])
        table.setRowCount(0)
        self._fit_metrics_table(table)
        for widget, label in ((self.tbl_confusion, self.lbl_confusion),
                              (self.tbl_predictions, self.lbl_predictions)):
            self._reset_table(widget)
            label.setVisible(False)
        self.lbl_class_metric_value.setText("")
        self._set_classification_blocks_visible(False)
        # Вместо пустого белого блока — явная подсказка в галерее.
        self.eval_gallery.show_message(
            "Проверьте модель на тесте, чтобы увидеть матрицу ошибок "
            "и предсказания.")

    def _fit_metrics_table(self, table: QTableWidget) -> None:
        """Компактная таблица метрик: высота по содержимому, ширина по карточке."""
        header = table.horizontalHeader()
        for column in range(table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        row_h = table.verticalHeader().defaultSectionSize() or 28
        header_h = header.height() or 26
        rows = max(1, table.rowCount())
        table.setFixedHeight(header_h + row_h * rows + 6)
        table.setMinimumWidth(0)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _fill_confusion(self, predictions: list[dict], classes: list[str],
                        binary: bool) -> None:
        """Матрица ошибок: полная для бинаря, OvR по классу для многокласса."""
        table = self.tbl_confusion
        labels = [str(c) for c in (classes or [])]
        if not labels:
            self._reset_table(table)
            self.lbl_confusion.setVisible(False)
            return
        if binary:
            labels2 = labels if len(labels) == 2 else ["0", "1"]
            matrix = [[0, 0], [0, 0]]
            for row in predictions:
                fact = str(row.get("y_true", ""))
                pred = str(row.get("predicted", ""))
                if pred not in labels2 or fact not in labels2:
                    continue
                matrix[labels2.index(fact)][labels2.index(pred)] += 1
            self.lbl_confusion.setText("Матрица ошибок")
            self.lbl_confusion.setToolTip("")
            headers = ["Факт \\\nПрогноз", *[f"→ {c}" for c in labels2]]
            rows_labels = labels2
            body = matrix
        else:
            selected = self.cmb_confusion_class.currentText()
            index = labels.index(selected) if selected in labels else 0
            matrix = ovr_confusion(predictions, labels, index)
            if not matrix:
                self._reset_table(table)
                self.lbl_confusion.setVisible(False)
                return
            target = labels[index]
            self.lbl_confusion.setText("Матрица ошибок")
            self.lbl_confusion.setToolTip(f"Класс «{target}», остальные — «прочее»")
            headers = ["Факт \\\nПрогноз", f"→ {target}", "→ прочее"]
            rows_labels = [target, "прочее"]
            body = matrix
        self.lbl_confusion.setVisible(True)
        _set_headers(table, headers)
        table.setRowCount(len(body))
        for r, row in enumerate(body):
            label = QTableWidgetItem(rows_labels[r])
            label.setTextAlignment(Qt.AlignCenter)
            table.setItem(r, 0, label)
            for c, value in enumerate(row, start=1):
                cell = QTableWidgetItem(str(int(value)))
                cell.setTextAlignment(Qt.AlignCenter)
                table.setItem(r, c, cell)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._size_confusion(table)

    @staticmethod
    def _reset_table(table: QTableWidget) -> None:
        """Сбрасывает таблицу в пустое состояние и возвращает свободный размер."""
        table.setRowCount(0)
        table.setColumnCount(0)
        table.setMinimumWidth(0)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(0)
        table.setMaximumHeight(16777215)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    @staticmethod
    def _size_confusion(table: QTableWidget) -> None:
        """Крупная матрица на всю карточку, числа по центру.

        Минимальная ширина секции считается по тексту ячеек и заголовков
        через метрики шрифта, чтобы «Истина \\ Предсказание» не давило на
        числа; сама таблица тянется по Expanding-политике.
        """
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        metrics = table.fontMetrics()
        pad = 44
        widest = 0
        for c in range(table.columnCount()):
            texts = []
            item = table.horizontalHeaderItem(c)
            if item is not None:
                texts.append(item.text())
            for r in range(table.rowCount()):
                cell = table.item(r, c)
                if cell is not None:
                    texts.append(cell.text())
            text_w = max((max((metrics.horizontalAdvance(line)
                               for line in str(t).split("\n")), default=0)
                          for t in texts), default=0)
            widest = max(widest, text_w)
        header.setMinimumSectionSize(max(widest + pad, 120))
        table.verticalHeader().setDefaultSectionSize(46)
        table.setMinimumWidth(0)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(240)
        table.setMaximumHeight(16777215)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _fill_class_metric_value(self, predictions: list[dict],
                                 classes: list[str], binary: bool,
                                 part: str) -> None:
        """Значение выбранной метрики для выбранного класса (2×2 «класс/прочее»)."""
        label = self.lbl_class_metric_value
        metric = self.cmb_class_metric.currentText()
        labels = [str(c) for c in (classes or [])]
        if binary or not labels:
            label.setText("")
            label.setToolTip("")
            return
        selected = self.cmb_confusion_class.currentText()
        index = labels.index(selected) if selected in labels else 0
        own = class_ovr_metrics(predictions, labels, index)
        value = own.get(metric)
        if value is None:
            text = f"{metric} = —"
        elif metric in CLASS_COUNT_METRICS:
            text = f"{metric} = {int(round(float(value)))}"
        else:
            text = f"{metric} = {float(value):.4f}"
        label.setText(text)
        stage = "тест" if part == "test" else "валидация"
        label.setToolTip(f"Класс «{labels[index]}», выборка: {stage}")

    def _fill_predictions(self, record: dict, classes: list[str],
                          binary: bool) -> None:
        """Вероятности по объектам: одна колонка для бинаря, все классы для мульти."""
        table = self.tbl_predictions
        rows = record.get("predictions") or []
        if not rows:
            self._reset_table(table)
            self.lbl_predictions.setVisible(False)
            return
        self.lbl_predictions.setVisible(True)
        labels = [str(c) for c in (classes or [])]
        if binary or not labels:
            _set_headers(table, ["Факт", "Прогноз", "Вероятность"])
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                table.setItem(r, 0, QTableWidgetItem(str(row.get("y_true", ""))))
                table.setItem(r, 1, QTableWidgetItem(str(row.get("predicted", ""))))
                prob = row.get("probability")
                text = "—" if prob is None else f"{float(prob):.4f}"
                table.setItem(r, 2, QTableWidgetItem(text))
        else:
            _set_headers(table, ["Факт", "Прогноз",
                                 *[f"P({label})" for label in labels]])
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                table.setItem(r, 0, QTableWidgetItem(str(row.get("y_true", ""))))
                table.setItem(r, 1, QTableWidgetItem(str(row.get("predicted", ""))))
                proba = row.get("proba") or []
                for c, label in enumerate(labels, start=2):
                    value = (float(proba[c - 2])
                             if c - 2 < len(proba) else None)
                    table.setItem(r, c, QTableWidgetItem(
                        "—" if value is None else f"{value:.4f}"))
        table.resizeColumnsToContents()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(table.columnCount() - 1, QHeaderView.Stretch)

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
        if (not self._is_tree_type(record.get("model_type"))
                and record.get("scaler") == "Без масштабирования"):
            lines.append("  Без масштабирования коэффициенты признаков разного "
                         "масштаба несопоставимы.")
        return "\n".join(lines)

    def _show_model(self, result: dict) -> None:
        """Результат обучения на вкладке «Модель»: важность и график."""
        is_tree = bool(result.get("is_tree"))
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
                           else "Коэффициенты модели",
                           self.model_gallery.fit_inches()),
            "Важность признаков" if is_tree else "Коэффициенты модели")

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