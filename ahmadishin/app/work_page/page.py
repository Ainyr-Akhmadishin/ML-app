"""Рабочая страница: общий каркас и сборка mixin-модулей.

Логика разложена по вкладкам: dataset_tab, prep_tab, factors_tab,
model_tab, eval_tab, interpret_tab; переключение режима задачи -
task_sync. Здесь остаются инициализация, раскладка и перерисовка
графиков."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QFrame, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget
)

from ..core import plots
from ..core.plots import ANALYSIS_CHARTS
from ..theme import heading
from ..ui_loader import load_ui
from ..widgets.gallery import PlotGallery
from ..core.ml import (
    VARIANCE_THRESHOLDS, MISSING_SHARE_THRESHOLDS, CLASS_BINARY_METRICS,
    SPLIT_MODES
)

from .helpers import _set_headers, _balance_columns
from .constants import (
    CORR_THRESHOLDS, CV_STRATEGIES, ENCODERS, FILL_STRATEGIES, METRICS,
    PER_CLASS_METRICS, SCALERS
)

from .dataset_tab import DatasetTabMixin
from .eval_tab import EvalTabMixin
from .factors_tab import FactorsTabMixin
from .interpret_tab import InterpretTabMixin
from .model_tab import ModelTabMixin
from .prep_tab import PrepTabMixin
from .task_sync import TaskSyncMixin


class WorkPage(DatasetTabMixin,
                 PrepTabMixin,
                 FactorsTabMixin,
                 ModelTabMixin,
                 EvalTabMixin,
                 InterpretTabMixin,
                 TaskSyncMixin,
                 QWidget):
    def __init__(self, state, on_back):
        super().__init__()
        self.state = state
        self.on_back = on_back
        self._hypotheses: list[dict] = []
        self._loading_hypotheses = False
        self._model_result: dict | None = None
        # Модели, отложенные в «оперативную память» для сравнения, но ещё не
        # сохранённые в базу. Живут только до конца сессии.
        self._session_models: list[dict] = []
        self._loading_factors = False
        self._factors_loaded = False
        # Ключ задачи, для которого загружено состояние: (датасет, задача,
        # цель, тип задачи). Смена любого поля полностью сбрасывает этапы.
        self._factors_dataset: tuple | None = None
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
        self._prep_history: list[dict] = []
        self._prep_log: list[str] = []
        self._fill_selected: set[str] | None = None
        self._loading_quality = False
        self._eval_threshold_value: float | None = None
        self._eval_locked = False
        self._task_type_seen: str | None = None
        # Кнопки «← Назад» по вкладкам-этапам: откатывают действие этапа
        # (если оно было) и возвращают на предыдущую вкладку.
        self._stage_buttons: dict[int, QPushButton] = {}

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
                    self.lbl_model_params, self.lbl_metrics,
                    self.lbl_compare,
                    self.lbl_cv_title, self.lbl_cv_params,
                    self.lbl_interp_weights, self.lbl_interp_metrics,
                    self.lbl_interp_hypotheses,
                    self.lbl_confusion, self.lbl_predictions,
                    self.lbl_eval_formula_title,
                    self.lbl_split_coverage, self.lbl_eda_balance_title,
                    self.lbl_prep_fill, self.lbl_prep_clean}
        for label in sections:
            label.setObjectName("section")
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        # Карточка выбора графика и панель подготовки - как остальные карточки.
        for card in (self.box_chart_params,):
            card.setObjectName("card")
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        # Два блока подготовки стоят рядом и должны быть одной высоты.
        for card in (self.box_prep_fill, self.box_prep_clean):
            card.setObjectName("card")
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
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
                     self.lbl_split_warning,
                     self.lbl_eda_balance_summary, self.lbl_cv_hint,
                     self.lbl_result_threshold, self.lbl_cv_count):
            hint.setObjectName("hint")
        self.lbl_eda_balance_target.setObjectName("pill")
        # Input Group: рамка группы рисуется вокруг поля и его кнопки.
        for group in (self.grp_fill, self.grp_drop_corr, self.grp_drop_var,
                      self.grp_drop_empty, self.grp_interp_model,
                      self.grp_group_feature):
            group.setObjectName("inputGroup")
        # Очистка признаков: лейбл слева, поле с кнопкой - в средней
        # колонке, остаток ширины забирает подсказка снизу. Лейблы не
        # должны разъезжаться по ширине, поэтому первая колонка - по
        # содержимому, поле - растягивается.
        self.edaCleanControls.setColumnStretch(0, 0)
        self.edaCleanControls.setColumnStretch(1, 1)
        self.edaCleanControls.setColumnMinimumWidth(0, 150)
        self.lbl_quality.setToolTip(
            "Клик по строке строит график справа. Галочки в таблице качества "
            "ограничивают набор признаков для очистки; каждое действие можно "
            "отменить.")
        self.btn_cv_add.setToolTip(
            "Кандидат обучается на train и оценивается на валидации: "
            "ищите баланс между метриками и сложностью")

        for card in (self.box_model_params, self.box_cv_params,
                     self.box_split_preview):
            card.setObjectName("card")
            # Карточки формы держат высоту по контенту и не оставляют
            # пустоты под собой: остаток высоты забирает график.
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        # Форма шире предпросмотра, но предпросмотру хватает места,
        # чтобы названия классов не обрезались.
        self.modelParamsRow.setStretch(0, 3)
        self.modelParamsRow.setStretch(1, 2)
        # Вкладка «Модель»: сверху форма и кнопки, снизу график на всю ширину.
        # Свободную высоту забирает график, а форма держит высоту по контенту.
        self.trainLayout.setStretch(0, 0)
        self.trainLayout.setStretch(1, 0)
        self.trainLayout.setStretch(2, 1)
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
        # Заголовок матрицы и выбор класса - компактно, без растягивания.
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
        # Главное действие - «Построить» (primary). Остальные действия в
        # карточке графика тише, чтобы не спорить с ним.
        self.btn_build_all.setObjectName("secondary")
        # «Дисбаланс классов» - вторичное действие: рамка и фон, а не текст.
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
        # Сохранение после оценки - второстепенное действие рядом с
        # «Проверить на тесте».
        self.btn_eval_save.setObjectName("secondary")
        self.btn_cv_add.setObjectName("secondary")
        self.btn_cv_use.setObjectName("secondary")
        self.btn_cv_remove.setObjectName("ghost")
        self.btn_cv_clear.setObjectName("ghost")
        self.btn_cv_exit.setObjectName("ghost")

        self.gallery = self._attach_gallery(self.galleryHost)
        self.model_gallery = self._attach_gallery(self.modelGalleryHost)
        # До обучения на месте графика показываем подсказку, а не пустое поле.
        self.model_gallery.show_message(
            "График коэффициентов появится после обучения модели")
        self.cv_gallery = self._attach_gallery(self.cvGalleryHost)
        self.eval_gallery = self._attach_gallery(self.evalGalleryHost)
        # До фиксации порога на «Оценке» показывается уравнение модели.
        self._eval_formula_tooltips = {}
        formula = self.lbl_eval_formula
        formula.setTextFormat(Qt.RichText)
        formula.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        formula.setStyleSheet(
            "color: #12203c; font-family: Consolas, 'Courier New', monospace;"
            " background: transparent;")
        formula.linkHovered.connect(self._on_eval_formula_link_hovered)
        self.evalFormulaScroll.setFrameShape(QFrame.NoFrame)
        self.evalFormulaHost.setStyleSheet("background: transparent;")
        self.evalFormulaScroll.setStyleSheet("background: transparent;")
        self.evalStackOuter.setCurrentWidget(self.evalGalleryHost)
        self.eval_gallery.show_message(
            "Проверьте модель на тесте, чтобы увидеть уравнение модели.")
        self.interp_gallery = self._attach_gallery(self.interpGalleryHost)
        # Изменение размера холста (в т.ч. перетаскивание сплиттера) -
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
        self.edaPrepRow.setStretch(0, 2)
        self.edaPrepRow.setStretch(1, 3)
        self.factorsSplitter.setSizes([900, 520])
        self.cvSplitter.setSizes([220, 520])
        self.interpSplitter.setSizes([640, 620])
        # Дисбаланс: текст выводов ~30%, график ~70%.
        self.edaBalanceSplitter.setStretchFactor(0, 3)
        self.edaBalanceSplitter.setStretchFactor(1, 7)
        self.edaBalanceSplitter.setSizes([360, 840])

        self.datasetLayout.setStretch(2, 3)
        self.datasetLayout.setStretch(4, 2)
        # Оценка: модель, карточки метрик/сравнения, порог, матрица, график.
        # Верхние карточки держат высоту по контенту, остаток высоты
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

        # Панели «← Назад» по этапам (кроме первого: «Данные») вставляются в
        # верхний ряд каждой вкладки. Кнопка не только переключает вкладку, но
        # и откатывает последнее действие этапа (удаление/подготовку/кодирование,
        # обучение модели, фиксацию порога), если оно было.
        self._build_stage_buttons()
        self.tabs.currentChanged.connect(self._on_stage_changed)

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
        self.cmb_prep_threshold.currentTextChanged.connect(
            self._on_prep_options_changed)
        self.cmb_var_threshold.currentTextChanged.connect(
            self._on_prep_options_changed)
        self.tbl_factors.itemChanged.connect(self._on_factor_toggled)
        self.btn_add_hypothesis.clicked.connect(self.add_hypothesis)
        self.btn_delete_hypothesis.clicked.connect(self.delete_hypothesis)
        self.btn_train.clicked.connect(self.train_model)
        # На вкладке «Модель» - отложить в память для сравнения; окончательное
        # сохранение в базу - кнопкой на вкладке «Оценка».
        self.btn_save_model.clicked.connect(self.remember_model)
        self.btn_cv_mode.clicked.connect(self.open_cv_mode)
        self.btn_cv_exit.clicked.connect(self.close_cv_mode)
        self.btn_cv_add.clicked.connect(self.add_candidate)
        self.btn_cv_use.clicked.connect(self.apply_candidate)
        self.btn_cv_remove.clicked.connect(self.remove_candidate)
        self.btn_cv_clear.clicked.connect(self.clear_candidates)
        self.tbl_candidates.itemSelectionChanged.connect(self._on_candidate_selected)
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
        self.btn_eval_save.clicked.connect(self.save_model)
        self.btn_eval_back.clicked.connect(self._back_to_pick)
        self.chk_eda_balanced.toggled.connect(self._on_eda_balanced_toggled)
        self._sync_balanced_hint()
        self.tbl_hypotheses.itemSelectionChanged.connect(self._on_hypothesis_selected)
        self.cmb_f_encoder.currentTextChanged.connect(self._sync_encoder_labels)
        # Предпросмотр классов по выборкам пересчитывается без обучения.
        # Границы долей зависят от размера датасета: при смене train/val они
        # пересчитываются, а _apply_split_limits сам обновляет предпросмотр.
        for spin in (self.spn_train, self.spn_val,
                     self.spn_cv_train, self.spn_cv_val):
            spin.valueChanged.connect(self._apply_split_limits)
        self.spn_seed.valueChanged.connect(self._refresh_split_preview)
        self.cmb_split_mode.currentTextChanged.connect(self._refresh_split_preview)
        self.tbl_split_coverage.setSizePolicy(QSizePolicy.Expanding,
                                              QSizePolicy.Preferred)
        self.tbl_split_coverage.setMinimumWidth(240)
        # Классов около десяти: показываем их без обрезки по ширине,
        # а по высоте ограничиваем - лишнее уходит в прокрутку и не
        # раздувает карточку предпросмотра.
        self.tbl_split_coverage.setMinimumHeight(120)
        self.tbl_split_coverage.setMaximumHeight(240)
        self.tbl_split_coverage.verticalHeader().setDefaultSectionSize(26)
        self.lbl_split_warning.setStyleSheet("color: #b45309;")
        self.lbl_split_warning.setSizePolicy(QSizePolicy.Preferred,
                                             QSizePolicy.Fixed)
        # Таблица покрытия по классам не должна занимать карточку целиком.
        self.box_split_preview.setMinimumWidth(300)

    def _build_stage_buttons(self) -> None:
        """Добавляет кнопку «← Назад» в начало каждой вкладки, кроме первой.

        Один клик = отменить последнее действие этапа (если оно было) и
        вернуться на предыдущую вкладку. Кнопка «Вперёд» не нужна: вкладки
        и так доступны, а лишняя кнопка занимала место.
        """
        tabs = self.tabs
        for index in range(1, tabs.count()):
            page = tabs.widget(index)
            layout = page.layout()
            if layout is None:
                continue
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            back = QPushButton("← Назад")
            back.setObjectName("ghost")
            back.setMinimumHeight(32)
            back.clicked.connect(self.go_stage_back)
            row.addWidget(back)
            row.addStretch(1)
            layout.insertLayout(0, row)
            self._stage_buttons[index] = back
        self._on_stage_changed(tabs.currentIndex())

    def _on_stage_changed(self, index: int) -> None:
        """Подсказка «← Назад» зависит от того, что сейчас можно откатить."""
        self._refresh_stage_hints()

    def _refresh_stage_hints(self) -> None:
        """Обновляет подсказку «← Назад» на текущей вкладке."""
        index = self.tabs.currentIndex()
        back = getattr(self, "_stage_buttons", {}).get(index)
        if back is None:
            return
        page = self.tabs.widget(index)
        action = self._stage_rollback_label(page)
        back.setEnabled(index > 0)
        back.setToolTip(
            f"Отменить: {action} и вернуться на предыдущий этап"
            if action else "Вернуться на предыдущий этап")

    def _stage_rollback_label(self, page) -> str:
        """Краткое описание отменяемого действия этапа для подсказки."""
        if page is self.tab_eda:
            return ("подготовку данных"
                    if self._last_action_on("eda", ("prep",)) else "")
        if page is self.tab_factors:
            action = self._last_action_on("factors",
                                          ("encoding", "delete", "prep"))
            if action is None:
                return ""
            return {"encoding": "кодирование",
                    "delete": "удаление факторов"}.get(
                        action.get("kind"), "действие с факторами")
        if page is self.tab_model:
            if self.modelStack.currentWidget() is self.page_cv:
                return "подбор модели"
            if self._model_result is not None \
                    and not self._model_result.get("session_id") \
                    and not self._model_result.get("saved_model_id"):
                return "обучение модели"
            return ""
        if page is self.tab_eval:
            return "фиксацию порога" if self._eval_locked else ""
        return ""

    def go_stage_back(self) -> None:
        """Возврат на предыдущий этап с откатом последнего действия этапа."""
        index = self.tabs.currentIndex()
        if index <= 0:
            return
        self._rollback_stage(index)
        self.tabs.setCurrentIndex(index - 1)

    def _reset_model_result(self) -> None:
        """Убирает обученную, но не отложенную в память модель."""
        self._model_result = None
        self._coef_result = None
        self._eval_threshold_value = None
        self._eval_locked = False
        self.lbl_result_threshold.setText("")
        self.ed_model_name.clear()
        for widget in (self.tbl_metrics, self.tbl_confusion,
                       self.tbl_predictions, self.tbl_compare):
            self._reset_table(widget)
        self.model_gallery.show_message(
            "График коэффициентов появится после обучения модели")
        self._refresh_models()

    def _rollback_stage(self, index: int) -> None:
        """Откатывает последнее действие этапа ``index`` перед возвратом.

        - с «ИАД»: отменяет последнее действие подготовки (пропуски/удаление
          столбцов), если оно было;
        - с «Факторов»: отменяет кодирование; если его не было - отменяет
          последнее удаление/подготовку, сделанную на этом этапе;
        - с «Модели»: закрывает подбор CV и убирает только что обученную,
          но не отложенную в память модель;
        - с «Оценки»: снимает фиксацию порога - снова доступен подбор.
        """
        page = self.tabs.widget(index)
        if page is self.tab_eda:
            if self._last_action_on("eda", ("prep",)) is not None:
                self.undo_last_action("eda", ("prep",))
        elif page is self.tab_factors:
            self.undo_last_action("factors", ("encoding", "delete", "prep"))
        elif page is self.tab_model:
            if self.modelStack.currentWidget() is self.page_cv:
                self.close_cv_mode()
            if self._model_result is not None \
                    and not self._model_result.get("session_id") \
                    and not self._model_result.get("saved_model_id"):
                self._reset_model_result()
        elif page is self.tab_eval:
            if self._eval_locked:
                self._back_to_pick()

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
        # График метрик больше не строится: в области «Оценки» формула/заглушка.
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
        self.cmb_split_mode.addItems(SPLIT_MODES)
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
        _set_headers(self.tbl_interp_hypotheses,
                     ["Гипотеза", "Фактор / цель", "Да", "Нет"])
        interp_hyp_head = self.tbl_interp_hypotheses.horizontalHeader()
        interp_hyp_head.setSectionResizeMode(QHeaderView.Interactive)
        interp_hyp_head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_interp_hypotheses.setColumnWidth(1, 150)
        self.tbl_interp_hypotheses.setColumnWidth(2, 46)
        self.tbl_interp_hypotheses.setColumnWidth(3, 46)
        self.tbl_interp_hypotheses.horizontalHeaderItem(2).setToolTip(
            "Гипотеза подтвердилась")
        self.tbl_interp_hypotheses.horizontalHeaderItem(3).setToolTip(
            "Гипотеза не подтвердилась")
        self.tbl_interp_hypotheses.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff)
        self.tbl_interp_hypotheses.itemChanged.connect(
            self._on_eval_hypothesis_changed)
        _set_headers(self.tbl_compare, ["Модель", *METRICS])
        self.tbl_compare.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        _set_headers(self.tbl_quality,
                     ["✓", "Признак", "Тип", "Проп.", "r",
                      "Изменчивость", "Проблема"])
        self.tbl_quality.horizontalHeaderItem(0).setToolTip(
            "Отметьте факторы для обработки пропусков; клик по заголовку - выбрать/снять все")
        self.tbl_quality.horizontalHeaderItem(3).setToolTip(
            "Пропусков: штук и %. Клик - матрица пропусков")
        self.tbl_quality.horizontalHeaderItem(4).setToolTip(
            "Корреляция Пирсона с целевой переменной. Клик - график связи")
        self.tbl_quality.horizontalHeaderItem(5).setToolTip(
            "0 - постоянный, 1 - максимальный разброс")
        self.tbl_quality.horizontalHeaderItem(6).setToolTip(
            "Найденные проблемы. Клик - график по проблеме")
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
        _set_headers(self.tbl_metrics, ["Метрика", "Train", "Валидация", "Test",
                                        "95 % ДИ (test)"])
        _set_headers(self.tbl_confusion, ["Факт \\ Прогноз"])
        _set_headers(self.tbl_predictions, ["Факт", "Прогноз", "Вероятность класса"])
        for table in (self.tbl_confusion, self.tbl_predictions):
            table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        _set_headers(self.tbl_candidates,
                     ["Название", "Алгоритм", "Масштаб", "Кодирование",
                      "train/val · схема", "MAE", "MSE", "R²"])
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
        _set_headers(self.tbl_interp_metrics,
                     ["Метрика", "Train", "Валидация", "Test",
                      "95 % ДИ (test)"])
