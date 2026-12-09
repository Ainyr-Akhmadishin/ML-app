import inspect
import os
import sys
import traceback
import warnings

import joblib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns
from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QAbstractItemView, QLabel, QLineEdit, QMessageBox, QTableWidgetItem

try:
    from .db_manager import DatabaseManager
    from . import ml_engine
except ImportError:
    from db_manager import DatabaseManager
    import ml_engine


PALETTE = {
    "accent": "#2563eb",
    "accent_dark": "#1d4ed8",
    "accent_soft": "#dbeafe",
    "accent_border": "#bfdbfe",
    "teal": "#0d9488",
    "violet": "#7c3aed",
    "slate": "#64748b",
    "text": "#1a2433",
    "heading": "#12203c",
    "bg": "#f3f6fc",
    "card": "#ffffff",
    "border": "#e3eaf6",
    "tint": "#eef4ff",
}

MUSINA_STYLESHEET = f"""
QWidget {{
    background: {PALETTE["bg"]};
    color: {PALETTE["text"]};
    font-family: "Segoe UI", Arial, sans-serif;
}}
QMainWindow, QScrollArea, QWidget#scrollEdaContent, QWidget#scrollHypContent,
QWidget#scrollModLeftContent, QWidget#scrollEvalContent, QWidget#scrollInterpContent {{
    background: {PALETTE["bg"]};
}}
QLabel {{
    background: transparent;
    color: {PALETTE["text"]};
}}
QLabel#titleLabel {{
    color: {PALETTE["heading"]};
}}
QLabel#stageProgressLabel, QLabel#edaInfoLabel, QLabel#splitDimLabel,
QLabel#lblKpi1T, QLabel#lblKpi2T, QLabel#lblKpi3T, QLabel#lblKpi4T {{
    color: {PALETTE["slate"]};
}}
QFrame#headerCard, QFrame#modSummaryCard,
QFrame#kpiCard1, QFrame#kpiCard2, QFrame#kpiCard3, QFrame#kpiCard4 {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
}}
QLabel#kpiR2Val, QLabel#kpiRmseVal, QLabel#kpiMaeVal, QLabel#kpiCiVal, QLabel#whatifResLabel {{
    color: {PALETTE["accent_dark"]};
}}
QLabel#chipRows {{
    background: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipCols {{
    background: #ccfbf1; color: #0f766e; border: 1px solid #99f6e4;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipMissing {{
    background: #fef3c7; color: #b45309; border: 1px solid #fde68a;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipTarget {{
    background: #ede9fe; color: #5b21b6; border: 1px solid #ddd6fe;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QGroupBox {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    margin-top: 12px;
    padding: 14px 10px 8px 10px;
    font-weight: 700;
    color: {PALETTE["heading"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background: {PALETTE["card"]};
    color: {PALETTE["accent_dark"]};
}}
QPushButton {{
    background: {PALETTE["accent"]};
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {PALETTE["accent_dark"]};
}}
QPushButton#btnViewDb, QPushButton#btnApplyFilter, QPushButton#btnPlotEda,
QPushButton#btnSaveHyp, QPushButton#btnToggleFactor, QPushButton#btnSelectGood,
QPushButton#btnRefreshFeats, QPushButton#btnCompareAll, QPushButton#btnActivateRun,
QPushButton#btnRefreshEval, QPushButton#btnShowMetricsDict, QPushButton#btnLoadTemplate {{
    background: {PALETTE["tint"]};
    color: {PALETTE["accent_dark"]};
    border: 1px solid {PALETTE["accent_border"]};
}}
QPushButton#btnViewDb:hover, QPushButton#btnApplyFilter:hover, QPushButton#btnPlotEda:hover,
QPushButton#btnSaveHyp:hover, QPushButton#btnToggleFactor:hover, QPushButton#btnSelectGood:hover,
QPushButton#btnRefreshFeats:hover, QPushButton#btnCompareAll:hover, QPushButton#btnActivateRun:hover,
QPushButton#btnRefreshEval:hover, QPushButton#btnShowMetricsDict:hover, QPushButton#btnLoadTemplate:hover {{
    background: {PALETTE["accent_soft"]};
}}
QLineEdit, QComboBox, QPlainTextEdit {{
    background: #ffffff;
    border: 1px solid #d3def2;
    border-radius: 8px;
    padding: 5px 8px;
    color: {PALETTE["text"]};
}}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border: 1px solid {PALETTE["accent"]};
}}
QCheckBox {{
    spacing: 8px;
    background: transparent;
    color: {PALETTE["text"]};
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1.5px solid #64748b;
    border-radius: 4px;
    background: #ffffff;
}}
QCheckBox::indicator:checked {{
    background: {PALETTE["accent"]};
    border: 1.5px solid {PALETTE["accent_dark"]};
}}
QTableWidget {{
    background: #ffffff;
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    gridline-color: #eef3fb;
    alternate-background-color: #f7faff;
    selection-background-color: {PALETTE["accent_soft"]};
    selection-color: {PALETTE["heading"]};
}}
QHeaderView::section {{
    background: #e8efff;
    color: #3730a3;
    border: none;
    border-bottom: 1px solid #d8e3f8;
    padding: 6px 8px;
    font-weight: 600;
}}
QTabWidget::pane {{
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    background: {PALETTE["card"]};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {PALETTE["slate"]};
    padding: 10px 22px;
    margin-right: 4px;
    border-bottom: 3px solid transparent;
    border-radius: 8px 8px 0 0;
}}
QTabBar::tab:selected {{
    background: {PALETTE["tint"]};
    color: {PALETTE["accent_dark"]};
    border-bottom: 3px solid {PALETTE["accent"]};
}}
QTabBar::tab:hover:!selected {{
    background: #f8faff;
    color: {PALETTE["heading"]};
}}
"""

sns.set_theme(style="whitegrid")
CHART_PALETTE = [PALETTE["accent"], PALETTE["teal"], PALETTE["violet"], PALETTE["slate"], "#d97706"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _excepthook(exc_type, exc_value, exc_tb):
    err_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    print(err_msg, file=sys.stderr)
    try:
        QMessageBox.critical(None, "Ошибка выполнения", err_msg[-1500:])
    except Exception:
        pass


sys.excepthook = _excepthook


def ui_path(filename: str) -> str:
    return os.path.join(BASE_DIR, "ui", filename)


def setup_table(table: QtWidgets.QTableWidget, headers: list, stretch_last: bool = False):
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setStretchLastSection(stretch_last)
    table.horizontalHeader().setMinimumSectionSize(60)
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, table.columnWidth(c) + 18)


def fill_table_rows(table: QtWidgets.QTableWidget, rows: list):
    table.setRowCount(len(rows))
    for r_i, row_vals in enumerate(rows):
        for c_i, val in enumerate(row_vals):
            table.setItem(r_i, c_i, QTableWidgetItem("" if val is None else str(val)))
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, min(table.columnWidth(c) + 18, 360))


def embed_figure(container: QtWidgets.QWidget, fig: Figure):
    layout = container.layout()
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
    canvas = FigureCanvasQTAgg(fig)
    toolbar = NavigationToolbar2QT(canvas, container)
    layout.addWidget(toolbar)
    layout.addWidget(canvas)
    canvas.draw()


def _safe_swarmplot(sub: pd.DataFrame, x_col: str, y_col: str, ax):
    params = inspect.signature(sns.swarmplot).parameters
    cats = sub[x_col].unique()
    pal = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(cats))]
    kwargs = {"data": sub, "x": x_col, "y": y_col, "hue": x_col, "palette": pal, "size": 3, "ax": ax}
    if "legend" in params:
        kwargs["legend"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sns.swarmplot(**kwargs)
    if "legend" not in params and ax.get_legend() is not None:
        ax.get_legend().remove()


class DBViewerWindow(QtWidgets.QWidget):
    def __init__(self, db: DatabaseManager):
        super().__init__()
        uic.loadUi(ui_path("db_viewer.ui"), self)
        self.setStyleSheet(MUSINA_STYLESHEET)
        self.db = db
        setup_table(self.tablesListTable, ["Таблица", "Записей"], stretch_last=True)
        setup_table(self.tablePreviewWidget, [], stretch_last=False)
        self.btnRefresh.clicked.connect(self.refresh_tables)
        self.tablesListTable.itemSelectionChanged.connect(self.on_select_table)
        self.refresh_tables()

    def refresh_tables(self):
        fill_table_rows(self.tablesListTable, [(name, cnt) for name, cnt in self.db.get_all_table_counts()])

    def on_select_table(self):
        items = self.tablesListTable.selectedItems()
        if not items:
            return
        cell = self.tablesListTable.item(items[0].row(), 0)
        if cell is None:
            return
        cols, rows = self.db.query_table_preview(cell.text(), limit=100)
        setup_table(self.tablePreviewWidget, cols, stretch_last=False)
        fill_table_rows(self.tablePreviewWidget, rows)


class TaskWindow(QtWidgets.QWidget):
    pass


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, db_path: str | None = None):
        super().__init__()
        uic.loadUi(ui_path("main_window.ui"), self)
        self.setStyleSheet(MUSINA_STYLESHEET)

        self.db = DatabaseManager(db_path or os.path.join(BASE_DIR, "ml_app.db"))
        self.task_id = 2  # Автоматически задача Мусиной (loves_count)
        self.df_raw = None
        self.feature_specs = []
        self.dt_by_col = {}
        self.target_col = ""
        self._loaded_signature = None

        self.last_top_effects = []
        self.last_cv_scores = {}
        self.wf_edits = {}
        self.child_windows = []

        self._init_static_ui()
        self._connect_signals()
        self._auto_init_data()

    def _init_static_ui(self):
        setup_table(self.edaTable, ["Признак", "Тип", "Заполн.", "Проп.%", "Уник.", "Мин / Мода", "Макс / N", "Среднее", "Мед. / Std", "Выбр.%"])

        self.edaPlotTypeCombo.addItems([
            "Гистограмма и KDE",
            "Boxplot",
            "Countplot",
            "Scatterplot (против цели)",
            "Swarmplot (против цели)",
            "Матрица корреляций (Heatmap)",
        ])

        self.hypKindCombo.addItems([
            "влияет прямо линейно",
            "влияет обратно линейно",
            "влияет нелинейно",
            "влияет по группам категорий",
            "не влияет (H0)",
        ])
        setup_table(self.hypTable, ["Вкл", "Фактор", "Гипотеза (словами)", "Критерий", "Статистика", "p-value", "N", "Вид зависимости", "Значимость", "Вывод"])
        setup_table(self.aggTable, ["Группа / значение", "Кол-во", "Среднее", "Медиана"], stretch_last=True)

        self.valPctCombo.addItems(["0", "10", "15", "20"])
        self.valPctCombo.setCurrentText("15")
        self.testPctCombo.addItems(["10", "15", "20", "25"])
        self.testPctCombo.setCurrentText("15")
        self.cvFoldsCombo.addItems(["3", "5", "10"])
        self.cvFoldsCombo.setCurrentText("5")

        self.imputerCombo.addItems(self.db.get_reference_list("dict_imputer"))
        self.scalerCombo.addItems(self.db.get_reference_list("dict_scaler"))
        self.encoderCombo.addItems(self.db.get_reference_list("dict_encoder"))
        self.algoCombo.addItems(self.db.get_reference_list("dict_algorithm"))
        self.algoCombo.setCurrentText("RandomForestRegressor")

        setup_table(self.weightsTable, ["Признак / компонент", "Вид оценки", "Вес (коэффициент)", "Направление"], stretch_last=True)
        setup_table(self.cmpTable, ["ID", "Алгоритм", "Доли", "Размеры выборок", "log1p", "Test R²", "Test RMSE", "Test MAE", "Сек"])

        setup_table(self.evalRunsTable, ["Активна", "ID", "Алгоритм", "Предобработка", "Размеры выборок", "Test R²", "Test RMSE", "Test MAE"])
        setup_table(self.metricsTable, ["Метрика", "Выборка", "Значение", "ДИ нижн. / CV min", "ДИ верхн. / CV max", "Повт. бутстрапа"])
        setup_table(self.predsTable, ["ID объекта", "Строка CSV", "Выборка", "Факт Y", "Прогноз Y^", "Остаток"])

        setup_table(self.interpTable, ["#", "Признак", "Вид оценки", "Вес (коэф.)", "Perm. Imp.", "Направление"], stretch_last=True)

        self.edaSplitter.setSizes([540, 660])
        self.hypBottomSplitter.setSizes([660, 420])
        self.modelSplitter.setSizes([440, 750])
        self.evalMidSplitter.setSizes([580, 580])
        self.interpTopSplitter.setSizes([720, 380])

    def _connect_signals(self):
        self.targetCombo.currentTextChanged.connect(self._on_target_changed)
        self.btnViewDb.clicked.connect(self.open_db_viewer)

        self.chkCap99.stateChanged.connect(self._on_filter_change)
        self.btnApplyFilter.clicked.connect(self._on_filter_change)
        self.btnPlotEda.clicked.connect(self.plot_eda_feature)
        self.edaColCombo.currentTextChanged.connect(lambda _: self.plot_eda_feature())
        self.edaPlotTypeCombo.currentTextChanged.connect(lambda _: self.plot_eda_feature())
        self.edaTable.itemSelectionChanged.connect(self._on_eda_row_select)
        self.btnRunEda.clicked.connect(self.run_eda_and_save)

        self.hypColCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypKindCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypTargetCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.btnSaveHyp.clicked.connect(self.save_manual_hypothesis)
        self.btnRunHyp.clicked.connect(self.run_hypotheses_and_save)
        self.btnToggleFactor.clicked.connect(self.toggle_selected_factor)
        self.btnSelectGood.clicked.connect(self.select_significant_factors)
        self.hypTable.itemSelectionChanged.connect(self._on_hyp_row_select)
        self.hypTable.itemDoubleClicked.connect(lambda _: self.toggle_selected_factor())

        self.btnRefreshFeats.clicked.connect(self._sync_selected_features_to_model_tab)
        self.valPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.testPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.algoCombo.currentTextChanged.connect(self._on_algo_change)
        self.btnTrainSingle.clicked.connect(self.run_train_single)
        self.btnCompareAll.clicked.connect(self.run_compare_all)

        self.btnActivateRun.clicked.connect(self.activate_selected_run)
        self.btnRefreshEval.clicked.connect(lambda: self._refresh_eval_tab(save_plot=False))
        self.btnShowMetricsDict.clicked.connect(self.show_metrics_dictionary)

        self.btnLoadTemplate.clicked.connect(self.load_whatif_template)
        self.btnPredictWhatIf.clicked.connect(self.run_whatif_predict)
        self.btnSaveSummary.clicked.connect(self.save_edited_summary)

    def _auto_init_data(self):
        if self.db.has_dataset():
            self.refresh_main_view()
        else:
            local_csv = ml_engine.find_local_csv()
            if local_csv:
                try:
                    self._load_csv_into_db(local_csv)
                except Exception:
                    pass
            self.refresh_main_view()

    def _load_csv_into_db(self, path: str):
        df, sep, fname = ml_engine.read_csv_file(path)
        specs = ml_engine.infer_feature_specs(df)
        targets = ml_engine.pick_default_targets(specs)
        ds_name = os.path.splitext(fname)[0]
        topic = f"Исследование факторов и прогнозирование регрессионных показателей по набору «{ds_name}»"
        self.df_raw = self.db.save_new_dataset(
            name=ds_name, description_topic=topic, source_file=fname,
            delimiter=sep, df=df, feature_specs=specs, default_targets=targets
        )
        self._loaded_signature = None

    def open_db_viewer(self):
        w = DBViewerWindow(self.db)
        w.show()
        self.child_windows.append(w)

    def open_task_form(self, task_id: int = 2):
        self.task_id = task_id
        self._loaded_signature = None
        self.refresh_main_view()
        self.tabs.setCurrentIndex(0)

    def refresh_main_view(self):
        ds = self.db.get_dataset_info()
        if not ds or not self.db.has_dataset():
            self.chipRows.setText("Строк: —")
            self.chipCols.setText("Признаков: —")
            self.chipMissing.setText("Пропусков: —")
            self.chipTarget.setText("Цель: —")
            return

        sig = (ds.get("dataset_id"), ds.get("source_file"), ds.get("raw_row_count"))
        if sig != self._loaded_signature:
            self.df_raw = self.db.load_dataset_df()
            self.feature_specs = self.db.get_features_metadata()
            self.dt_by_col = {s["col_name"]: s["data_type"] for s in self.feature_specs}
            self._loaded_signature = sig

            tinfo = self.db.get_task_info(self.task_id)
            self.target_col = tinfo.get("target_col", "")
            if not self.target_col and self.feature_specs:
                self.target_col = ml_engine.pick_default_targets(self.feature_specs)[1]

            self._populate_dataset_widgets(ds)
            self._populate_feature_combos()
            self._load_task_state()
        else:
            self._refresh_stage_badges()

    def _populate_dataset_widgets(self, ds: dict):
        n_rows = len(self.df_raw) if self.df_raw is not None else 0
        n_cols = len(self.feature_specs)
        miss_cnt = int(self.df_raw.drop(columns=["_db_obj_id"], errors="ignore").isna().sum().sum()) if self.df_raw is not None else 0

        self.chipRows.setText(f"Строк: {n_rows}")
        self.chipCols.setText(f"Признаков: {n_cols}")
        self.chipMissing.setText(f"Пропусков: {miss_cnt}")
        self.chipTarget.setText(f"Цель: {self.target_col}")
        self.titleLabel.setText(f"Задача 2 (Мусина А.Р.): Прогнозирование {self.target_col}")

    def _populate_feature_combos(self):
        all_cols = [s["col_name"] for s in self.feature_specs]
        num_cols = [s["col_name"] for s in self.feature_specs if s["data_type"] in ("Числовой", "Бинарный")]

        self.targetCombo.blockSignals(True)
        self.targetCombo.clear()
        self.targetCombo.addItems(num_cols)
        if self.target_col in num_cols:
            self.targetCombo.setCurrentText(self.target_col)
        self.targetCombo.blockSignals(False)

        # По умолчанию фильтр не ограничивает выборку (все 8495 строк!)
        self.fltColCombo.blockSignals(True)
        self.fltColCombo.clear()
        self.fltColCombo.addItems([""] + num_cols)
        self.fltColCombo.setCurrentText("")
        self.fltValEdit.setText("")
        self.fltColCombo.blockSignals(False)

        self.edaColCombo.blockSignals(True)
        self.edaColCombo.clear()
        self.edaColCombo.addItems(all_cols)
        if self.target_col in all_cols:
            self.edaColCombo.setCurrentText(self.target_col)
        self.edaColCombo.blockSignals(False)

        factor_cols = [c for c in all_cols if c != self.target_col]
        default_fac = next((c for c in factor_cols if self.dt_by_col.get(c) != "Идентификатор"), factor_cols[0] if factor_cols else "")
        self.hypColCombo.blockSignals(True)
        self.hypColCombo.clear()
        self.hypColCombo.addItems(factor_cols)
        if default_fac:
            self.hypColCombo.setCurrentText(default_fac)
        self.hypColCombo.blockSignals(False)

        self.hypTargetCombo.blockSignals(True)
        self.hypTargetCombo.clear()
        self.hypTargetCombo.addItems(all_cols)
        if self.target_col in all_cols:
            self.hypTargetCombo.setCurrentText(self.target_col)
        self.hypTargetCombo.blockSignals(False)

    def _on_target_changed(self, new_target: str):
        if not new_target or new_target == self.target_col or self.df_raw is None:
            return
        self.target_col = new_target
        self.db.update_task_config(self.task_id, new_target, "Мусина А.Р.")
        self.chipTarget.setText(f"Цель: {new_target}")
        self.titleLabel.setText(f"Задача 2 (Мусина А.Р.): Прогнозирование {new_target}")
        self.last_top_effects = []
        self.last_cv_scores = {}
        self._populate_feature_combos()
        self._load_task_state()

    def _refresh_stage_badges(self):
        stages = self.db.get_task_stages(self.task_id)
        done_cnt = sum(1 for s in stages if s["status"] == "Выполнен")
        self.stageProgressLabel.setText(f"Этапы: {done_cnt} из 5 выполнено")

    def _get_working_df(self) -> pd.DataFrame:
        if self.df_raw is None:
            return pd.DataFrame()
        return ml_engine.apply_universal_filter(
            self.df_raw, target_col=self.target_col, cap_99_target=self.chkCap99.isChecked(),
            filter_col=self.fltColCombo.currentText(), filter_max_val=self.fltValEdit.text(),
        )

    def _get_filter_desc(self) -> str:
        parts = []
        if self.fltColCombo.currentText() and self.fltValEdit.text().strip():
            parts.append(f"{self.fltColCombo.currentText()}<={self.fltValEdit.text().strip()}")
        if self.chkCap99.isChecked():
            parts.append(f"{self.target_col}<=P99")
        return " & ".join(parts) if parts else "Без фильтрации"

    def _on_filter_change(self):
        df_f = self._get_working_df()
        self.edaInfoLabel.setText(f"Выборка ({self._get_filter_desc()}): {len(df_f)} строк")
        self._update_split_preview_labels()
        self.plot_eda_feature()

    def _load_task_state(self):
        self._refresh_stage_badges()
        fdesc = self._get_filter_desc()
        eda_saved = self.db.load_eda_stats(fdesc)
        df_f = self._get_working_df()
        if eda_saved:
            self._populate_eda_table(eda_saved, len(df_f), fdesc)
        else:
            self.edaInfoLabel.setText(f"Выборка ({fdesc}): {len(df_f)} строк")
        self.plot_eda_feature()

        hyps_saved = self.db.load_hypotheses(self.task_id)
        self._populate_hyp_table(hyps_saved)
        self._compose_hypothesis_text()
        self.plot_factor_dependency()

        self._sync_selected_features_to_model_tab()
        self._populate_cmp_tree()
        self._refresh_eval_tab(save_plot=False)
        self._refresh_interp_tab(save_plot=False)

    # ==================== ИАД ====================
    def run_eda_and_save(self):
        if self.df_raw is None:
            return
        df_f = self._get_working_df()
        stats_list = ml_engine.compute_eda_stats(df_f, self.feature_specs)
        fdesc = self._get_filter_desc()
        self.db.save_eda_stats(stats_list, fdesc, task_id=self.task_id)
        self._populate_eda_table(stats_list, len(df_f), fdesc)
        self.plot_eda_feature()
        self._refresh_stage_badges()

    def _populate_eda_table(self, stats_list: list, n_rows: int, fdesc: str):
        self.edaInfoLabel.setText(f"Выборка ({fdesc}): {n_rows} строк из {len(self.df_raw)}")
        rows = []
        for s in stats_list:
            med_std = s.get("median_std")
            if med_std is None:
                med_std = f"{s['median_val']:.2f} / {s['std_val']:.2f}" if s.get("median_val") is not None else "-"
            rows.append([
                s["col_name"], s["data_type"], s["non_null_count"], f"{s['missing_pct']:.1f}", s["unique_count"],
                s["min_or_mode"], s["max_val"], f"{s['mean_val']:.2f}" if s.get("mean_val") is not None else "-",
                med_std, f"{s['outlier_pct']:.1f}" if s.get("outlier_pct") is not None else "-",
            ])
        fill_table_rows(self.edaTable, rows)

    def _on_eda_row_select(self):
        items = self.edaTable.selectedItems()
        if items:
            cell = self.edaTable.item(items[0].row(), 0)
            if cell:
                self.edaColCombo.setCurrentText(cell.text())

    def plot_eda_feature(self):
        if self.df_raw is None or self.df_raw.empty:
            return None
        df_f = self._get_working_df()
        ptype = self.edaPlotTypeCombo.currentText()
        col = self.edaColCombo.currentText()
        fig = Figure(figsize=(5.8, 4.2), dpi=95)
        ax = fig.add_subplot(111)

        if "Heatmap" in ptype:
            corr = ml_engine.compute_corr_matrix(df_f, self.feature_specs)
            if corr.empty:
                ax.text(0.5, 0.5, "Недостаточно числовых столбцов", ha="center", va="center")
            else:
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
                ax.set_title("Матрица корреляций числовых признаков", fontsize=10, color=PALETTE["heading"])
                ax.tick_params(axis="x", rotation=35, labelsize=7)
                ax.tick_params(axis="y", labelsize=7)
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if col not in df_f.columns:
            return None
        ser = df_f[col].dropna()
        if len(ser) == 0:
            ax.text(0.5, 0.5, "Нет непустых значений", ha="center", va="center")
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if ptype == "Гистограмма и KDE":
            if pd.api.types.is_numeric_dtype(ser):
                vals = ser.astype(float)
                q99 = vals.quantile(0.99)
                plot_vals = vals[vals <= q99] if (len(vals) > 20 and q99 > 0 and vals.max() > q99 * 3) else vals
                sns.histplot(plot_vals, kde=True, bins=30, ax=ax, color=PALETTE["accent"], edgecolor="white")
                note = " (до P99)" if len(plot_vals) < len(vals) else ""
                ax.set_title(f"Распределение: {col}{note}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} не числовой — выберите Countplot или Swarmplot", ha="center", va="center")
        elif ptype == "Boxplot":
            if pd.api.types.is_numeric_dtype(ser):
                vals = ser.astype(float)
                q99 = vals.quantile(0.99)
                plot_vals = vals[vals <= q99] if (len(vals) > 20 and q99 > 0 and vals.max() > q99 * 3) else vals
                sns.boxplot(x=plot_vals, ax=ax, color=PALETTE["accent_soft"], linecolor=PALETTE["accent_dark"])
                ax.set_title(f"Boxplot (выбросы): {col}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} не числовой — Boxplot не применим", ha="center", va="center")
        elif ptype == "Countplot":
            top_cats = ser.astype(str).value_counts().nlargest(8).index
            sub_s = ser.astype(str)[ser.astype(str).isin(top_cats)]
            sns.countplot(x=sub_s, order=top_cats, ax=ax, color=PALETTE["accent"])
            ax.set_title(f"Частоты (топ-{len(top_cats)}): {col}", fontsize=10, color=PALETTE["heading"])
            ax.tick_params(axis="x", rotation=22, labelsize=8)
        elif ptype.startswith("Scatterplot"):
            sub = df_f[[col, self.target_col]].dropna().copy() if col != self.target_col else pd.DataFrame({col: ser, self.target_col: ser})
            if pd.api.types.is_numeric_dtype(sub[col]):
                if len(sub) > 2500:
                    sub = sub.sample(n=2500, random_state=42)
                sns.scatterplot(data=sub, x=col, y=self.target_col, alpha=0.45, ax=ax, color=PALETTE["accent"], s=20)
                ax.set_title(f"Scatterplot: {self.target_col} от {col}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} категориальный — выберите Swarmplot", ha="center", va="center")
        elif ptype.startswith("Swarmplot"):
            sub = df_f[[col, self.target_col]].dropna().copy() if col != self.target_col else pd.DataFrame()
            if sub.empty:
                ax.text(0.5, 0.5, "Выберите фактор, отличный от целевого", ha="center", va="center")
            else:
                top_vals = sub[col].astype(str).value_counts().nlargest(5).index
                sub[col] = sub[col].astype(str)
                sub = sub[sub[col].isin(top_vals)]
                if len(sub) > 300:
                    sub = sub.sample(n=300, random_state=42)
                _safe_swarmplot(sub, col, self.target_col, ax)
                ax.set_title(f"Swarmplot (топ-5, n<=300): {self.target_col} от {col}", fontsize=10, color=PALETTE["heading"])
                ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.edaPlotContainer, fig)
        return fig

    # ==================== ФАКТОРЫ И ГИПОТЕЗЫ ====================
    def _compose_hypothesis_text(self):
        f1 = self.hypColCombo.currentText()
        kind = self.hypKindCombo.currentText()
        f2 = self.hypTargetCombo.currentText()
        if f1 and kind and f2:
            self.hypManualEdit.setText(f"{f1} {kind} на {f2}")

    def _on_hyp_builder_change(self, _txt=None):
        self._compose_hypothesis_text()
        self.plot_factor_dependency()

    def save_manual_hypothesis(self):
        col = self.hypColCombo.currentText()
        htxt = self.hypManualEdit.text().strip()
        ctxt = self.hypConcEdit.text().strip()
        if not col or not htxt:
            QMessageBox.warning(self, "Пустая гипотеза", "Выберите фактор и впишите формулировку гипотезы.")
            return
        self.db.save_manual_hypothesis(self.task_id, col, htxt, ctxt)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))

    def run_hypotheses_and_save(self):
        if self.df_raw is None:
            return
        df_f = self._get_working_df()
        existing_rows = self.db.load_hypotheses(self.task_id)
        existing_map = {h["col_name"]: h for h in existing_rows} if existing_rows else None
        hyps = ml_engine.compute_hypotheses(df_f, self.target_col, self.feature_specs, existing_hyps=existing_map)
        self.db.save_hypotheses(self.task_id, hyps)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self.plot_factor_dependency()
        self._sync_selected_features_to_model_tab()
        self._refresh_stage_badges()

    def _populate_hyp_table(self, hyps: list):
        rows = []
        for h in hyps:
            inc = "Да" if h.get("included_in_model") else "Нет"
            pval = h.get("p_value")
            pval_str = f"{pval:.2e}" if (pval is not None and pval < 0.001) else (f"{pval:.4f}" if pval is not None else "-")
            st_v = h.get("stat_value")
            rows.append([
                inc, h["col_name"], h["hypothesis_text"], h.get("test_name") or "-",
                f"{st_v:.3f}" if st_v is not None else "-",
                pval_str, h.get("n_obs", 0), h.get("dep_kind") or "-", h.get("significance") or "-", h["conclusion"],
            ])
        fill_table_rows(self.hypTable, rows)

    def _on_hyp_row_select(self):
        items = self.hypTable.selectedItems()
        if items:
            r = items[0].row()
            c_col, c_hyp, c_conc = self.hypTable.item(r, 1), self.hypTable.item(r, 2), self.hypTable.item(r, 9)
            if c_col is not None:
                self.hypColCombo.blockSignals(True)
                self.hypColCombo.setCurrentText(c_col.text())
                self.hypColCombo.blockSignals(False)
            if c_hyp is not None:
                self.hypManualEdit.setText(c_hyp.text())
            if c_conc is not None:
                self.hypConcEdit.setText(c_conc.text())
            self.plot_factor_dependency()

    def toggle_selected_factor(self):
        items = self.hypTable.selectedItems()
        if not items:
            QMessageBox.information(self, "Выбор фактора", "Выберите строку фактора в таблице.")
            return
        r = items[0].row()
        c_state, c_col = self.hypTable.item(r, 0), self.hypTable.item(r, 1)
        if not c_state or not c_col:
            return
        cur_state, col_name = c_state.text(), c_col.text()
        if self.dt_by_col.get(col_name) == "Идентификатор" and cur_state != "Да":
            if QMessageBox.question(self, "Предупреждение", f"{col_name} — идентификатор. Точно включить?") != QMessageBox.Yes:
                return
        new_state = cur_state != "Да"
        self.db.set_factor_included(self.task_id, col_name, new_state)
        c_state.setText("Да" if new_state else "Нет")
        self._sync_selected_features_to_model_tab()

    def select_significant_factors(self):
        hyps = self.db.load_hypotheses(self.task_id)
        if not hyps:
            self.run_hypotheses_and_save()
            return
        for h in hyps:
            keep = (h.get("significance") in ("Высокая", "Средняя")) and (self.dt_by_col.get(h["col_name"]) != "Идентификатор")
            self.db.set_factor_included(self.task_id, h["col_name"], keep)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self._sync_selected_features_to_model_tab()

    def plot_factor_dependency(self):
        if self.df_raw is None or self.df_raw.empty:
            return None
        col = self.hypColCombo.currentText()
        y_col = self.hypTargetCombo.currentText() or self.target_col
        df_f = self._get_working_df()
        if col not in df_f.columns or y_col not in df_f.columns:
            return None

        if col == y_col:
            fill_table_rows(self.aggTable, [])
            fig = Figure(figsize=(5.5, 3.2), dpi=95)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Фактор 1 и Фактор 2 совпадают", ha="center", va="center")
            embed_figure(self.hypPlotContainer, fig)
            return fig

        agg = ml_engine.compute_group_aggregation(df_f, col, y_col, top_n=10)
        fill_table_rows(self.aggTable, [[str(row["Группа"]), int(row["Количество"]), row["Среднее"], row["Медиана"]] for _, row in agg.iterrows()])

        fig = Figure(figsize=(5.5, 3.2), dpi=95)
        ax = fig.add_subplot(111)
        sub = df_f[[col, y_col]].dropna().copy()
        if len(sub) == 0:
            ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            embed_figure(self.hypPlotContainer, fig)
            return fig

        dt = self.dt_by_col.get(col, "Категориальный")
        if dt == "Числовой" and pd.api.types.is_numeric_dtype(sub[col]) and pd.api.types.is_numeric_dtype(sub[y_col]):
            if len(sub) > 2500:
                sub = sub.sample(n=2500, random_state=42)
            q99_y = sub[y_col].quantile(0.99)
            if len(sub) > 50 and q99_y > 0 and sub[y_col].max() > q99_y * 3:
                sub = sub[sub[y_col] <= q99_y]
            sns.scatterplot(data=sub, x=col, y=y_col, alpha=0.45, ax=ax, color=PALETTE["accent"], s=22)
            ax.set_title(f"Зависимость {y_col} от {col}", fontsize=10, color=PALETTE["heading"])
        else:
            top_vals = sub[col].astype(str).value_counts().nlargest(5).index
            sub[col] = sub[col].astype(str)
            sub = sub[sub[col].isin(top_vals)]
            if len(sub) > 300:
                sub = sub.sample(n=300, random_state=42)
            if pd.api.types.is_numeric_dtype(sub[y_col]):
                q99_y = sub[y_col].quantile(0.99)
                if len(sub) > 30 and q99_y > 0 and sub[y_col].max() > q99_y * 3:
                    sub = sub[sub[y_col] <= q99_y]
                _safe_swarmplot(sub, col, y_col, ax)
                ax.set_title(f"Swarmplot (топ-5, n<=300): {y_col} от {col}", fontsize=10, color=PALETTE["heading"])
            else:
                sns.countplot(data=sub, x=col, ax=ax, color=PALETTE["accent"])
                ax.set_title(f"Частоты: {col}", fontsize=10, color=PALETTE["heading"])
            ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.hypPlotContainer, fig)
        return fig

    # ==================== МОДЕЛЬ ====================
    def _on_algo_change(self, algo: str):
        if algo == "GradientBoostingRegressor":
            self.hpNestEdit.setText("150")
            self.hpDepthEdit.setText("4")
            self.hpLrEdit.setText("0.08")
        elif algo == "RandomForestRegressor":
            self.hpNestEdit.setText("100")
            self.hpDepthEdit.setText("14")
            self.hpMslEdit.setText("2")
        elif algo == "DecisionTreeRegressor":
            self.hpDepthEdit.setText("10")
            self.hpMslEdit.setText("5")

    def _get_selected_features(self) -> list:
        feats = self.db.get_included_features(self.task_id)
        if not feats:
            feats = [
                s["col_name"] for s in self.feature_specs
                if s["col_name"] != self.target_col and s["data_type"] != "Идентификатор" and s["missing_pct"] < 92.0
            ]
        return [f for f in feats if f != self.target_col]

    def _sync_selected_features_to_model_tab(self):
        feats = self._get_selected_features()
        self.modFeatsLabel.setText(f"Выбрано ({len(feats)}): {', '.join(feats)}")
        self._update_split_preview_labels()

    def _update_split_preview_labels(self):
        df_f = self._get_working_df()
        feats = self._get_selected_features()
        n_tot = len(df_f)
        vp = float(self.valPctCombo.currentText() or 15)
        tp = float(self.testPctCombo.currentText() or 15)
        tr_p = max(0.0, 100.0 - vp - tp)
        n_val = int(round(n_tot * vp / 100.0))
        n_test = int(round(n_tot * tp / 100.0))
        n_train = max(0, n_tot - n_val - n_test)
        self.splitDimLabel.setText(
            f"Доли: {tr_p:.0f}% / {vp:.0f}% / {tp:.0f}%  |  Train: {n_train}x{len(feats)}, Val: {n_val}x{len(feats)}, Test: {n_test}x{len(feats)}"
        )

    def _collect_hyperparams(self) -> dict:
        return {
            "alpha": float(self.hpAlphaEdit.text() or 1.0),
            "n_estimators": int(self.hpNestEdit.text() or 100),
            "max_depth": int(self.hpDepthEdit.text() or 0),
            "learning_rate": float(self.hpLrEdit.text() or 0.08),
            "min_samples_leaf": int(self.hpMslEdit.text() or 2),
        }

    def run_train_single(self):
        if self.df_raw is None:
            return
        self.modSummaryLabel.setText("Идёт обучение модели...")
        QtWidgets.QApplication.processEvents()
        try:
            df_f = self._get_working_df()
            feats = self._get_selected_features()
            res = ml_engine.train_and_evaluate(
                df_clean=df_f, target_col=self.target_col, selected_features=feats, feature_specs=self.feature_specs,
                algo_name=self.algoCombo.currentText(), hyperparams=self._collect_hyperparams(),
                scaler_name=self.scalerCombo.currentText(), encoder_name=self.encoderCombo.currentText(),
                imputer_name=self.imputerCombo.currentText(),
                val_size_pct=float(self.valPctCombo.currentText()), test_size_pct=float(self.testPctCombo.currentText()),
                cv_folds=int(self.cvFoldsCombo.currentText()), use_log_target=self.chkLogTarget.isChecked(),
                random_state=int(self.rstateEdit.text() or 42), filter_rule=self._get_filter_desc(),
                models_dir=os.path.join(BASE_DIR, "models"),
            )
            run_id = self.db.save_model_run(self.task_id, res, set_active=True)
            self.db.save_interpretation(self.task_id, run_id, res["feature_interpretations"], res["summary_dict"])

            self.last_top_effects = res["top_feature_effects"]
            self.last_cv_scores = res["cv_fold_scores"]
            self._show_model_weights(run_id, res)
            self._refresh_all_views_after_train()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка обучения", str(e))

    def run_compare_all(self):
        if self.df_raw is None:
            return
        self.modSummaryLabel.setText("Сравнение 4 моделей (Ridge, DT, RF, GB)...")
        QtWidgets.QApplication.processEvents()
        try:
            df_f = self._get_working_df()
            feats = self._get_selected_features()
            results = ml_engine.compare_models(
                df_clean=df_f, target_col=self.target_col, selected_features=feats, feature_specs=self.feature_specs,
                scaler_name=self.scalerCombo.currentText(), encoder_name=self.encoderCombo.currentText(),
                imputer_name=self.imputerCombo.currentText(),
                val_size_pct=float(self.valPctCombo.currentText()), test_size_pct=float(self.testPctCombo.currentText()),
                cv_folds=int(self.cvFoldsCombo.currentText()), use_log_target=self.chkLogTarget.isChecked(),
                random_state=int(self.rstateEdit.text() or 42), filter_rule=self._get_filter_desc(),
                models_dir=os.path.join(BASE_DIR, "models"),
            )
            best_res = results[0]
            best_run_id = None
            for idx, res in enumerate(results):
                is_best = (idx == 0)
                rid = self.db.save_model_run(self.task_id, res, set_active=is_best)
                self.db.save_interpretation(self.task_id, rid, res["feature_interpretations"], res["summary_dict"])
                if is_best:
                    best_run_id = rid

            self.last_top_effects = best_res["top_feature_effects"]
            self.last_cv_scores = best_res["cv_fold_scores"]
            self._show_model_weights(best_run_id, best_res, note="По итогам сравнения выбрана лучшая модель по Test R².")
            self._refresh_all_views_after_train()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка сравнения", str(e))

    def _show_model_weights(self, run_id: int, res: dict, note: str = ""):
        ic = f"  |  Свободный член (intercept): {res['intercept_val']:.4f}" if res.get("intercept_val") is not None else ""
        summary_txt = (
            f"Активная модель #{run_id}: {res['algo_name']} ({res['train_time_sec']} сек){ic}\n"
            f"Выборки ({res['split_pct_desc']}): {res['split_sizes_desc']}\n"
            f"Предобработка: {res['scaler_name']}, {res['encoder_name']}, log1p={res['use_log_target']}"
        )
        if note:
            summary_txt += f"\n{note}"
        self.modSummaryLabel.setText(summary_txt)

        w_rows = []
        for fname, w in sorted(res.get("detailed_weights", []), key=lambda x: abs(x[1]), reverse=True)[:40]:
            direction = "Положительный (+)" if w > 0 else ("Отрицательный (-)" if w < 0 else "Нулевой")
            w_rows.append([fname, res["eval_kind"], f"{w:+.5f}", direction])
        fill_table_rows(self.weightsTable, w_rows)

    def _populate_cmp_tree(self):
        runs = self.db.load_model_runs(self.task_id)
        rows = [
            [
                run["run_id"], run["algo_name"], run["split_pct_desc"], run["split_sizes_desc"],
                "Да" if run["use_log_target"] else "Нет",
                f"{run['test_r2']:.4f}" if run["test_r2"] is not None else "-",
                f"{run['test_rmse']:.2f}" if run["test_rmse"] is not None else "-",
                f"{run['test_mae']:.2f}" if run["test_mae"] is not None else "-",
                f"{run['train_time_sec']:.2f}",
            ]
            for run in runs
        ]
        fill_table_rows(self.cmpTable, rows)

        active = self.db.get_active_model_run(self.task_id)
        if active and not self.weightsTable.rowCount():
            feats, _ = self.db.load_interpretation(active["run_id"])
            ic = f"  |  intercept: {active['intercept_val']:.4f}" if active.get("intercept_val") is not None else ""
            self.modSummaryLabel.setText(f"Активная модель #{active['run_id']}: {active['algo_name']}{ic}\nВыборки: {active['split_sizes_desc']}")
            fill_table_rows(
                self.weightsTable,
                [[f["col_name"], f["eval_kind"], f"{f['weight_val']:+.5f}", f["impact_direction"]] for f in feats],
            )

    # ==================== ОЦЕНКА ====================
    def show_metrics_dictionary(self):
        items = self.db.get_metrics_dictionary()
        text = "\n".join(f"{m['name']} — {m['opt_direction']}\n  Формула: {m['formula']}" for m in items)
        QMessageBox.information(self, "Справочник метрик (dict_metric)", text)

    def activate_selected_run(self):
        items = self.evalRunsTable.selectedItems()
        if not items:
            return
        cell = self.evalRunsTable.item(items[0].row(), 1)
        if not cell:
            return
        run_id = int(cell.text())
        self.db.set_active_model_run(self.task_id, run_id)
        self.last_cv_scores = {}
        self.last_top_effects = []
        self._refresh_eval_tab(save_plot=False)
        self._refresh_interp_tab(save_plot=False)

    def _refresh_eval_tab(self, save_plot: bool = False):
        runs = self.db.load_model_runs(self.task_id)
        run_rows = []
        for run in runs:
            prep = f"{run['scaler_name']} / {run['encoder_name']}" + (" / log1p" if run["use_log_target"] else "")
            run_rows.append([
                "Да" if run["is_active"] else "-", run["run_id"], run["algo_name"], prep,
                run["split_sizes_desc"],
                f"{run['test_r2']:.4f}" if run["test_r2"] is not None else "-",
                f"{run['test_rmse']:.2f}" if run["test_rmse"] is not None else "-",
                f"{run['test_mae']:.2f}" if run["test_mae"] is not None else "-",
            ])
        fill_table_rows(self.evalRunsTable, run_rows)

        active = self.db.get_active_model_run(self.task_id)
        if not active:
            self.kpiR2Val.setText("—")
            self.kpiRmseVal.setText("—")
            self.kpiMaeVal.setText("—")
            self.kpiCiVal.setText("—")
            fill_table_rows(self.metricsTable, [])
            fill_table_rows(self.predsTable, [])
            return

        run_id = active["run_id"]
        metrics = self.db.load_metric_values(run_id)
        m_rows = [
            [
                m["metric_name"], m["split_part"],
                f"{m['value']:.4f}" if m["value"] is not None else "-",
                f"{m['ci_low']:.4f}" if m["ci_low"] is not None else "-",
                f"{m['ci_high']:.4f}" if m["ci_high"] is not None else "-",
                m["boot_repeats"] if m.get("boot_repeats") else "-",
            ]
            for m in metrics
        ]
        fill_table_rows(self.metricsTable, m_rows)

        self.kpiR2Val.setText(f"{active['test_r2']:.4f}" if active["test_r2"] is not None else "—")
        self.kpiRmseVal.setText(f"{active['test_rmse']:,.2f}" if active["test_rmse"] is not None else "—")
        self.kpiMaeVal.setText(f"{active['test_mae']:,.2f}" if active["test_mae"] is not None else "—")
        r2_test = next((m for m in metrics if m["metric_name"] == "R2" and m["split_part"] == "Test"), None)
        if r2_test and r2_test.get("ci_low") is not None:
            self.kpiCiVal.setText(f"[{r2_test['ci_low']:.3f}; {r2_test['ci_high']:.3f}]")
        else:
            self.kpiCiVal.setText("—")

        test_preds = self.db.load_predictions(run_id, split_part="Test")
        p_rows = [[p["obj_id"], p["row_index"], p["split_part"], f"{p['y_actual']:.2f}", f"{p['y_pred']:.2f}", f"{p['residual']:.2f}"] for p in test_preds[:150]]
        fill_table_rows(self.predsTable, p_rows)

        if test_preds:
            self._plot_eval_diagnostics(active, test_preds)

    def _plot_eval_diagnostics(self, active_run: dict, test_preds: list):
        y_a = np.array([p["y_actual"] for p in test_preds], dtype=float)
        y_p = np.array([p["y_pred"] for p in test_preds], dtype=float)
        res = np.array([p["residual"] for p in test_preds], dtype=float)

        fig = Figure(figsize=(11.2, 3.2), dpi=95)
        ax1, ax2, ax3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)

        ax1.scatter(y_a, y_p, alpha=0.45, s=16, color=PALETTE["accent"])
        lo, hi = min(y_a.min(), y_p.min()), max(y_a.max(), y_p.max())
        ax1.plot([lo, hi], [lo, hi], "--", color="#dc2626", linewidth=1.3, label="Идеал y=x")
        ax1.set_title(f"Факт vs Прогноз (Test)\n{active_run['algo_name']} | R2={active_run['test_r2']:.3f}", fontsize=9, color=PALETTE["heading"])
        ax1.set_xlabel("Факт Y")
        ax1.set_ylabel("Прогноз Y^")
        ax1.legend(fontsize=8)

        ax2.scatter(y_p, res, alpha=0.45, s=16, color=PALETTE["teal"])
        ax2.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
        ax2.set_title("Остатки (Y - Y^) от прогноза", fontsize=9, color=PALETTE["heading"])
        ax2.set_xlabel("Прогноз Y^")
        ax2.set_ylabel("Остаток")

        if self.last_cv_scores and "R2" in self.last_cv_scores:
            folds = list(range(1, len(self.last_cv_scores["R2"]) + 1))
            vals = self.last_cv_scores["R2"]
            ax3.bar(folds, vals, color=PALETTE["violet"])
            ax3.axhline(np.mean(vals), color="#dc2626", linestyle="--", label=f"Среднее={np.mean(vals):.3f}")
            ax3.set_title("R2 по фолдам кросс-валидации", fontsize=9, color=PALETTE["heading"])
            ax3.set_xlabel("Номер фолда")
            ax3.set_ylabel("R2")
            ax3.legend(fontsize=8)
        else:
            sns.histplot(res, bins=30, kde=True, ax=ax3, color=PALETTE["violet"])
            ax3.set_title("Распределение остатков (Test)", fontsize=9, color=PALETTE["heading"])
            ax3.set_xlabel("Ошибка (Y - Y^)")

        fig.tight_layout(pad=1.5)
        embed_figure(self.evalPlotContainer, fig)
        return fig

    # ==================== ИНТЕРПРЕТАЦИЯ ====================
    def _rebuild_whatif_fields(self, top_feature_names: list):
        layout = self.wfFieldsContainer.layout()
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.wf_edits = {}
        df_f = self._get_working_df()
        show_feats = top_feature_names[:6] if top_feature_names else self._get_selected_features()[:6]
        sample_row = df_f.iloc[0] if len(df_f) > 0 else pd.Series(dtype=object)

        for col in show_feats:
            val = sample_row.get(col, "")
            ed = QLineEdit("" if pd.isna(val) else str(val))
            self.wf_edits[col] = ed
            layout.addRow(QLabel(f"{col}:"), ed)

    def load_whatif_template(self):
        df_f = self._get_working_df()
        if df_f.empty:
            return
        try:
            idx_pos = max(0, min(int(self.whatifIdxEdit.text()), len(df_f) - 1))
        except Exception:
            idx_pos = 0
        row = df_f.iloc[idx_pos]
        for k, ed in self.wf_edits.items():
            val = row.get(k)
            ed.setText("" if pd.isna(val) else str(val))
        self.whatifResLabel.setText(f"Строка #{idx_pos} | Факт {self.target_col}: {row.get(self.target_col):,.2f}")

    def run_whatif_predict(self):
        active = self.db.get_active_model_run(self.task_id)
        if not active or not os.path.isfile(active["model_path"]):
            QMessageBox.warning(self, "Модель не найдена", "Сначала обучите модель на вкладке «Модель».")
            return
        df_f = self._get_working_df()
        try:
            idx_pos = max(0, min(int(self.whatifIdxEdit.text()), len(df_f) - 1))
        except Exception:
            idx_pos = 0
        base_row = df_f.iloc[idx_pos].to_dict()
        for k, ed in self.wf_edits.items():
            txt = ed.text().strip()
            if txt == "":
                base_row[k] = np.nan
            elif self.dt_by_col.get(k) in ("Числовой", "Бинарный"):
                try:
                    base_row[k] = float(txt)
                except ValueError:
                    pass
            else:
                base_row[k] = txt
        pred_val = ml_engine.predict_single_row(active["model_path"], base_row)
        self.whatifResLabel.setText(f"Прогноз ({active['algo_name']}): {pred_val:,.2f}")

    def save_edited_summary(self):
        active = self.db.get_active_model_run(self.task_id)
        if not active:
            return
        txt = self.interpSummaryEdit.toPlainText().strip()
        feats, _ = self.db.load_interpretation(active["run_id"])
        self.db.save_interpretation(self.task_id, active["run_id"], feats, {"key_drivers": txt, "limitations": "", "final_summary": ""})
        self._refresh_stage_badges()
        QMessageBox.information(self, "Сохранено", "Вывод по интерпретации сохранён в БД.")

    def _refresh_interp_tab(self, save_plot: bool = False):
        active = self.db.get_active_model_run(self.task_id)
        self.interpSummaryEdit.clear()
        if not active:
            fill_table_rows(self.interpTable, [])
            self._rebuild_whatif_fields([])
            return

        feats, summary = self.db.load_interpretation(active["run_id"])
        rows = [[f["rank_order"], f["col_name"], f["eval_kind"], f"{f['weight_val']:.4f}", f"{f['perm_importance']:.4f}", f["impact_direction"]] for f in feats]
        fill_table_rows(self.interpTable, rows)
        self._rebuild_whatif_fields([f["col_name"] for f in feats])

        if summary:
            parts = [p for p in [summary.get("key_drivers"), summary.get("limitations"), summary.get("final_summary")] if p]
            self.interpSummaryEdit.setPlainText("\n\n".join(parts))

        if not self.last_top_effects and feats and os.path.isfile(active["model_path"]):
            try:
                bundle = joblib.load(active["model_path"])
                df_f = self._get_working_df()
                X, y = df_f[bundle["features"]].copy(), df_f[self.target_col].astype(float)
                self.last_top_effects = ml_engine.compute_top_feature_effects(bundle["pipeline"], X, y, [x["col_name"] for x in feats[:3]])
            except Exception:
                self.last_top_effects = []

        if feats:
            self._plot_interp_charts(feats, self.last_top_effects, active["algo_name"])

    def _plot_interp_charts(self, feats: list, effects: list, algo_name: str):
        # Сетка 2x2: подписи не наезжают друг на друга
        fig = Figure(figsize=(10.5, 5.2), dpi=95)
        ax_imp = fig.add_subplot(221)
        top_f = list(reversed(feats[:10]))
        ax_imp.barh([x["col_name"] for x in top_f], [max(0.0, float(x["perm_importance"])) for x in top_f], color=PALETTE["accent"])
        ax_imp.set_title(f"Топ-10 факторов ({algo_name})", fontsize=9, color=PALETTE["heading"])
        ax_imp.set_xlabel("Снижение R2")
        ax_imp.tick_params(axis="y", labelsize=8)

        positions = [222, 223, 224]
        for idx, eff in enumerate(effects[:3]):
            ax = fig.add_subplot(positions[idx])
            x_pos = np.arange(len(eff["labels"]))
            ax.plot(x_pos, eff["y_actual_mean"], marker="o", label="Факт ср.", color=PALETTE["slate"], linewidth=1.4)
            ax.plot(x_pos, eff["y_pred_mean"], marker="s", label="Прогноз ср.", color=PALETTE["accent"], linewidth=1.6)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([lbl[:12] for lbl in eff["labels"]], rotation=22, fontsize=7)
            ax.set_title(f"Влияние: {eff['col_name']}", fontsize=9, color=PALETTE["heading"])
            ax.legend(fontsize=7)

        fig.tight_layout(pad=1.8)
        embed_figure(self.interpPlotContainer, fig)
        return fig

    def _refresh_all_views_after_train(self):
        self._populate_cmp_tree()
        self._refresh_eval_tab(save_plot=False)
        self._refresh_interp_tab(save_plot=False)
        self._refresh_stage_badges()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())