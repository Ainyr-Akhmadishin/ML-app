import inspect
import json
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
from sklearn.metrics import confusion_matrix
from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QAbstractItemView, QLabel, QLineEdit, QMessageBox, QTableWidgetItem

try:
    from .db_manager import DatabaseManager
    from . import ml_engine
except ImportError:
    from db_manager import DatabaseManager
    import ml_engine


PALETTE = {
    "accent": "#3e5b46",
    "accent_dark": "#2f4736",
    "accent_soft": "#e2e8da",
    "accent_border": "#c0cab4",
    "teal": "#4c7065",
    "violet": "#7a6b52",
    "slate": "#667062",
    "text": "#2b342c",
    "heading": "#1f2b22",
    "bg": "#f3efe4",
    "card": "#fcfaf3",
    "border": "#d4d9c9",
    "tint": "#e8ece1",
    "pos_red": "#a4543e",
    "neg_blue": "#4d6d75",
    "boot_green": "#4b7352",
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
QLabel#hypCollinearInfo, QLabel#lblBaseCmp, QLabel#lblSyncStatus,
QLabel#lblKpi1T, QLabel#lblKpi2T, QLabel#lblKpi3T, QLabel#lblKpi4T {{
    color: {PALETTE["slate"]};
}}
QFrame#headerCard, QFrame#modSummaryCard,
QFrame#kpiCard1, QFrame#kpiCard2, QFrame#kpiCard3, QFrame#kpiCard4 {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
}}
QFrame#sigmoidBox {{
    background: #f5f2e8;
    border: 1px solid {PALETTE["accent_border"]};
    border-radius: 8px;
}}
QLabel#kpiR2Val, QLabel#kpiRmseVal, QLabel#kpiMaeVal, QLabel#kpiCiVal,
QLabel#whatifResLabel, QLabel#thrValLabel {{
    color: {PALETTE["accent_dark"]};
}}
QLabel#chipRows {{
    background: #e2e8da; color: #2b4232; border: 1px solid #c0cab4;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipCols {{
    background: #e2ece8; color: #355249; border: 1px solid #bfd1ca;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipMissing {{
    background: #f4ead6; color: #745026; border: 1px solid #e0cca6;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipCleanRows {{
    background: #dfe8d8; color: #2d4732; border: 1px solid #bfccb4;
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#chipTarget {{
    background: #ebe6d7; color: #4c4331; border: 1px solid #d1c9b4;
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
    color: #fcfaf3;
    border: 1px solid {PALETTE["accent"]};
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {PALETTE["accent_dark"]};
    border-color: {PALETTE["accent_dark"]};
}}
QPushButton#btnViewDb, QPushButton#btnApplyFilter, QPushButton#btnPlotEda,
QPushButton#btnSaveHyp, QPushButton#btnToggleFactor, QPushButton#btnSelectGood,
QPushButton#btnApplyEnc, QPushButton#btnCheckDiff, QPushButton#btnPruneCollinear,
QPushButton#btnRefreshFeats, QPushButton#btnCompareAll, QPushButton#btnActivateRun,
QPushButton#btnRefreshEval, QPushButton#btnShowMetricsDict, QPushButton#btnLoadTemplate,
QPushButton#btnAutoThr, QPushButton#btnSaveThr {{
    background: {PALETTE["tint"]};
    color: {PALETTE["accent_dark"]};
    border: 1px solid {PALETTE["accent_border"]};
}}
QPushButton#btnViewDb:hover, QPushButton#btnApplyFilter:hover, QPushButton#btnPlotEda:hover,
QPushButton#btnSaveHyp:hover, QPushButton#btnToggleFactor:hover, QPushButton#btnSelectGood:hover,
QPushButton#btnApplyEnc:hover, QPushButton#btnCheckDiff:hover, QPushButton#btnPruneCollinear:hover,
QPushButton#btnRefreshFeats:hover, QPushButton#btnCompareAll:hover, QPushButton#btnActivateRun:hover,
QPushButton#btnRefreshEval:hover, QPushButton#btnShowMetricsDict:hover, QPushButton#btnLoadTemplate:hover,
QPushButton#btnAutoThr:hover, QPushButton#btnSaveThr:hover {{
    background: {PALETTE["accent_soft"]};
}}
QLineEdit, QComboBox, QPlainTextEdit {{
    background: #fffdf8;
    border: 1px solid #c9ceb9;
    border-radius: 8px;
    padding: 5px 8px;
    color: {PALETTE["text"]};
}}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border: 1px solid {PALETTE["accent"]};
}}
QComboBox QAbstractItemView {{
    background: {PALETTE["card"]};
    border: 1px solid #c9ceb9;
    selection-background-color: {PALETTE["accent_soft"]};
    selection-color: {PALETTE["heading"]};
    outline: none;
}}
QComboBox QAbstractItemView::item {{
    min-height: 26px;
    padding: 3px 10px;
}}
QCheckBox {{
    spacing: 8px;
    background: transparent;
    color: {PALETTE["text"]};
}}
QTableWidget {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    gridline-color: #e8e5d9;
    alternate-background-color: #f6f3ea;
    selection-background-color: {PALETTE["accent_soft"]};
    selection-color: {PALETTE["heading"]};
}}
QHeaderView::section {{
    background: #e6eade;
    color: #2c4232;
    border: none;
    border-bottom: 1px solid #c8d0be;
    padding: 6px 8px;
    font-weight: 600;
}}
QTabWidget::pane {{
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    background: {PALETTE["card"]};
    margin-top: -1px;
}}
QTabBar::tab {{
    background: #e8e4d6;
    color: #556154;
    padding: 9px 22px;
    margin-right: 4px;
    border: 1px solid {PALETTE["border"]};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}}
QTabBar::tab:selected {{
    background: {PALETTE["card"]};
    color: {PALETTE["heading"]};
    border: 1px solid #b5bda8;
    border-bottom: 2px solid {PALETTE["accent"]};
}}
QTabBar::tab:hover:!selected {{
    background: #f0ede2;
    color: {PALETTE["accent_dark"]};
}}
QSlider::groove:horizontal {{ height: 5px; background: #d8dccb; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {PALETTE["accent"]}; border-radius: 3px; }}
QSlider::handle:horizontal {{
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: {PALETTE["accent"]};
}}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #b8c0ab; border-radius: 5px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: #98a389; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #b8c0ab; border-radius: 5px; min-width: 32px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
"""

sns.set_theme(style="whitegrid")
CHART_PALETTE = [PALETTE["accent"], PALETTE["teal"], PALETTE["violet"], PALETTE["pos_red"], "#9a6b35"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EDA_PLOTS_CLS = [
    "Доля класса 1 по бинам (ЛР3)",
    "Баланс классов (target)",
    "Pivot: доля класса 1 (Heatmap)",
    "Pivot: счётчик (коллинеарность)",
    "Матрица корреляций (Heatmap)",
    "Гистограмма и KDE",
    "Boxplot",
    "Countplot",
    "Scatterplot (сравнение с бинами)",
]
EDA_PLOTS_REG = [
    "Гистограмма и KDE",
    "Boxplot",
    "Countplot",
    "Scatterplot (против цели)",
    "Swarmplot (против цели)",
    "Pivot: среднее цели (Heatmap)",
    "Матрица корреляций (Heatmap)",
]
HYP_KINDS_CLS = [
    "повышает долю класса 1",
    "снижает долю класса 1",
    "различается по доле классов",
    "не влияет (H0)",
]
HYP_KINDS_REG = [
    "влияет прямо линейно",
    "влияет обратно линейно",
    "влияет нелинейно",
    "влияет по группам категорий",
    "не влияет (H0)",
]


def _fmt_num(val, decimals: int = 2) -> str:
    if val is None:
        return "-"
    v = float(val)
    if abs(v) >= 1e6:
        return f"{v:.2e}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.{decimals}f}"


def _short_prep(scaler_name: str, encoder_name: str, use_log: bool = False) -> str:
    s_low = str(scaler_name or "").lower()
    if "standard" in s_low:
        scl = "Std"
    elif "minmax" in s_low:
        scl = "MinMax"
    elif "robust" in s_low:
        scl = "Robust"
    else:
        scl = "без масшт."
    e_low = str(encoder_name or "").lower()
    if "auto" in e_low:
        enc = "Auto"
    elif "binary" in e_low:
        enc = "Bin"
    elif "target" in e_low:
        enc = "Target"
    elif "ordinal" in e_low:
        enc = "Ord"
    else:
        enc = "OH"
    return f"{scl} / {enc}" + (" / log1p" if use_log else "")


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
    table.horizontalHeader().setMinimumSectionSize(48)
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, table.columnWidth(c) + 16)


def fill_table_rows(table: QtWidgets.QTableWidget, rows: list, max_col_width: int = 360):
    table.setRowCount(len(rows))
    for r_i, row_vals in enumerate(rows):
        for c_i, val in enumerate(row_vals):
            table.setItem(r_i, c_i, QTableWidgetItem("" if val is None else str(val)))
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, min(table.columnWidth(c) + 16, max_col_width))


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        canvas.draw()


def _safe_swarmplot(sub: pd.DataFrame, x_col: str, y_col: str, ax):
    params = inspect.signature(sns.swarmplot).parameters
    cats = sub[x_col].unique()
    pal = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(cats))]
    kwargs = {"data": sub, "x": x_col, "y": y_col, "hue": x_col, "palette": pal, "size": 2, "ax": ax}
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
        self.task_id = 2
        self.task_type = "Регрессия"
        self.df_raw = None
        self.feature_specs = []
        self.dt_by_col = {}
        self.target_col = ""
        self._loaded_signature = None

        self.last_top_effects = []
        self.last_cv_scores = {}
        self.last_thr_info = {}
        self.last_boot_f1 = []
        self.wf_edits = {}
        self.child_windows = []

        self._init_static_ui()
        self._connect_signals()
        self._auto_init_data()

    def _is_cls(self) -> bool:
        return self.task_type == "Классификация"

    def _init_static_ui(self):
        # Фикс обрезания вкладок при масштабировании Windows 125%
        self.tabs.setDocumentMode(False)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setUsesScrollButtons(False)
        for idx, title in enumerate(("ИАД", "Факторы и гипотезы", "Модель", "Оценка", "Интерпретация")):
            self.tabs.setTabText(idx, title)

        self.taskTypeCombo.addItems(self.db.get_reference_list("dict_task_type"))
        self.taskTypeCombo.setMaxVisibleItems(10)
        self.targetCombo.setMaxVisibleItems(15)

        setup_table(
            self.edaTable,
            ["Признак", "Тип", "Заполн.", "NaN", "Unk", "Проп.%", "Уник.", "Мин / Мода", "Макс / N", "Ср. / Мед.(Std)", "Выбр.%"],
        )
        setup_table(self.pivotTable, [], stretch_last=False)
        setup_table(
            self.hypTable,
            ["Вкл", "Фактор", "Кодир.", "Гипотеза", "Критерий", "Стат.", "p-value", "N", "Зависимость", "Значим.", "Вывод"],
            stretch_last=True,
        )
        setup_table(self.aggTable, ["Группа / значение", "Кол-во", "Среднее", "Медиана"], stretch_last=True)

        self.hypEncCombo.addItems(self.db.get_reference_list("dict_encoder"))
        self.hypCorrThrCombo.addItems(["0.70", "0.75", "0.80", "0.90"])
        self.hypCorrThrCombo.setCurrentText("0.75")
        self.aggModeCombo.addItems([
            "Среднее / медиана по группам",
            "Pivot: счётчик комбинаций (Фактор 1 × Фактор 2)",
        ])

        self.valPctCombo.addItems(["0", "10", "15", "20"])
        self.valPctCombo.setCurrentText("15")
        self.testPctCombo.addItems(["10", "15", "20", "25"])
        self.testPctCombo.setCurrentText("25")
        self.cvFoldsCombo.addItems(["3", "5", "10"])
        self.cvFoldsCombo.setCurrentText("5")

        self.imputerCombo.addItems(self.db.get_reference_list("dict_imputer"))
        self.scalerCombo.addItems(self.db.get_reference_list("dict_scaler"))
        self.encoderCombo.addItems(self.db.get_reference_list("dict_encoder"))
        self.hpSolverCombo.addItems(["lbfgs", "liblinear"])
        self.chkSyncSharedDb.setText("Сохранять также в общую БД (data/app_old.db)")

        self.interpViewCombo.addItems([
            "Агрегированные по фактору (Perm. Imp.)",
            "Детальные веса (кодированные признаки coef_ / w)",
        ])

        setup_table(self.weightsTable, ["Признак / компонент", "Вид оценки", "Вес (коэффициент)", "Направление"], stretch_last=True)
        setup_table(self.cmpTable, [], stretch_last=True)
        setup_table(self.evalRunsTable, [], stretch_last=True)
        self.evalRunsTable.setMinimumHeight(135)
        self.evalRunsTable.setMaximumHeight(220)
        self.evalRunsTable.verticalHeader().setDefaultSectionSize(26)
        setup_table(self.metricsTable, ["Метрика", "Выб.", "Знач.", "ДИ/CV min", "ДИ/CV max", "Бут."], stretch_last=True)
        setup_table(self.predsTable, [], stretch_last=True)
        setup_table(self.interpTable, ["#", "Признак", "Вид оценки", "Вес (коэф.)", "Perm. Imp.", "Направление"], stretch_last=True)

        self.edaSplitter.setSizes([520, 700])
        self.edaRightSplitter.setSizes([360, 145])
        self.hypBottomSplitter.setSizes([660, 440])
        self.modelSplitter.setSizes([450, 760])
        self.evalMidSplitter.setSizes([580, 600])
        self.interpTopSplitter.setSizes([700, 420])

    def _connect_signals(self):
        self.taskTypeCombo.currentTextChanged.connect(self._on_task_type_changed)
        self.targetCombo.currentTextChanged.connect(self._on_target_changed)
        self.btnViewDb.clicked.connect(self.open_db_viewer)

        self.chkTrainOnly.stateChanged.connect(self._on_filter_change)
        self.chkCap99.stateChanged.connect(self._on_filter_change)
        self.btnApplyFilter.clicked.connect(self._on_filter_change)
        self.btnPlotEda.clicked.connect(self.plot_eda_feature)
        self.edaColCombo.currentTextChanged.connect(lambda _: self._on_eda_feature_changed())
        self.edaPivotCol2Combo.currentTextChanged.connect(lambda _: self._refresh_pivot_preview())
        self.edaPlotTypeCombo.currentTextChanged.connect(lambda _: self.plot_eda_feature())
        self.edaTable.itemSelectionChanged.connect(self._on_eda_row_select)
        self.btnRunEda.clicked.connect(self.run_eda_and_save)

        self.hypColCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypKindCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypTargetCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.aggModeCombo.currentTextChanged.connect(lambda _: self.plot_factor_dependency())
        self.btnSaveHyp.clicked.connect(self.save_manual_hypothesis)
        self.btnRunHyp.clicked.connect(self.run_hypotheses_and_save)
        self.btnToggleFactor.clicked.connect(self.toggle_selected_factor)
        self.btnSelectGood.clicked.connect(self.select_significant_factors)
        self.btnApplyEnc.clicked.connect(self.apply_encoder_to_selected_factor)
        self.btnCheckDiff.clicked.connect(self.apply_diff_filter)
        self.btnPruneCollinear.clicked.connect(self.apply_prune_collinear)
        self.hypTable.itemSelectionChanged.connect(self._on_hyp_row_select)
        self.hypTable.itemDoubleClicked.connect(lambda _: self.toggle_selected_factor())

        self.btnRefreshFeats.clicked.connect(self._sync_selected_features_to_model_tab)
        self.valPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.testPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.algoCombo.currentTextChanged.connect(self._on_algo_change)
        self.btnTrainSingle.clicked.connect(self.run_train_single)
        self.btnCompareAll.clicked.connect(self.run_compare_all)

        self.thrSlider.valueChanged.connect(self._on_thr_slider_changed)
        self.btnAutoThr.clicked.connect(self.auto_select_threshold)
        self.btnSaveThr.clicked.connect(self.save_selected_threshold)
        self.btnActivateRun.clicked.connect(self.activate_selected_run)
        self.btnRefreshEval.clicked.connect(lambda: self._refresh_eval_tab())
        self.btnShowMetricsDict.clicked.connect(self.show_metrics_dictionary)

        self.interpViewCombo.currentTextChanged.connect(lambda _: self._refresh_interp_table_only())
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
        topic = f"Исследование факторов и построение моделей МО по набору «{ds_name}»"
        self.df_raw = self.db.save_new_dataset(
            name=ds_name, description_topic=topic, source_file=fname,
            delimiter=sep, df=df, feature_specs=specs, default_targets=targets,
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
            self.chipCleanRows.setText("Чистых: —")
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
            self.task_type = tinfo.get("task_type_name") or ""
            if not self.target_col and self.feature_specs:
                self.target_col = ml_engine.pick_default_targets(self.feature_specs)[1]
            if self.task_type not in ("Регрессия", "Классификация"):
                self.task_type = ml_engine.infer_task_type(self.df_raw, self.target_col, self.feature_specs)

            self.taskTypeCombo.blockSignals(True)
            self.taskTypeCombo.setCurrentText(self.task_type)
            self.taskTypeCombo.blockSignals(False)

            self._sync_ui_for_task_type()
            self._populate_dataset_widgets(ds)
            self._populate_feature_combos()
            self._load_task_state()
        else:
            self._refresh_stage_badges()

    def _sync_ui_for_task_type(self):
        is_cls = self._is_cls()
        self.chkCap99.setVisible(not is_cls)
        self.chkLogTarget.setVisible(not is_cls)
        self.chkStratify.setVisible(is_cls)
        self.lblPosClass.setVisible(is_cls)
        self.posClassCombo.setVisible(is_cls)
        self.chkBalanced.setVisible(is_cls)
        self.thresholdGroup.setVisible(is_cls)
        self.btnCheckDiff.setVisible(is_cls)
        self.sigmoidBox.setVisible(is_cls)

        if is_cls:
            self.lblKpi1T.setText("Test F1-score")
            self.lblKpi2T.setText("Test Accuracy")
            self.lblKpi3T.setText("Precision / Recall")
            self.lblKpi4T.setText("95% ДИ F1 (бутстрэп 1000)")
        else:
            self.lblKpi1T.setText("Test R²")
            self.lblKpi2T.setText("Test RMSE")
            self.lblKpi3T.setText("Test MAE")
            self.lblKpi4T.setText("95% ДИ R² (бутстрэп)")

        self.edaPlotTypeCombo.blockSignals(True)
        self.edaPlotTypeCombo.clear()
        self.edaPlotTypeCombo.addItems(EDA_PLOTS_CLS if is_cls else EDA_PLOTS_REG)
        self.edaPlotTypeCombo.blockSignals(False)

        self.hypKindCombo.blockSignals(True)
        self.hypKindCombo.clear()
        self.hypKindCombo.addItems(HYP_KINDS_CLS if is_cls else HYP_KINDS_REG)
        self.hypKindCombo.blockSignals(False)

        self.algoCombo.blockSignals(True)
        self.algoCombo.clear()
        algos = self.db.get_reference_list("dict_algorithm", task_type=self.task_type)
        self.algoCombo.addItems(algos)
        default_algo = "LogisticRegression" if is_cls else "RandomForestRegressor"
        if default_algo in algos:
            self.algoCombo.setCurrentText(default_algo)
        self.algoCombo.blockSignals(False)
        self._on_algo_change(self.algoCombo.currentText())

        if is_cls:
            setup_table(self.cmpTable, ["ID", "Алгоритм", "Доли", "Порог", "Test F1", "Test Acc", "Test AUC", "Сек"], stretch_last=True)
            setup_table(self.evalRunsTable, ["Активна", "ID", "Алгоритм", "Предобработка", "Порог", "Test F1", "Test Acc", "Test AUC"], stretch_last=True)
            setup_table(self.predsTable, ["ID", "Стр.", "Выб.", "Факт", "Прогн.", "P(кл.1)", "Итог"], stretch_last=True)
        else:
            setup_table(self.cmpTable, ["ID", "Алгоритм", "Доли", "log1p", "Test R²", "Test RMSE", "Test MAE", "Сек"], stretch_last=True)
            setup_table(self.evalRunsTable, ["Активна", "ID", "Алгоритм", "Предобработка", "Доли", "Test R²", "Test RMSE", "Test MAE"], stretch_last=True)
            setup_table(self.predsTable, ["ID", "Стр.", "Выб.", "Факт Y", "Прогн. Y^", "Остаток"], stretch_last=True)

    def _populate_dataset_widgets(self, ds: dict):
        if self.df_raw is None:
            return
        n_rows = len(self.df_raw)
        n_cols = len(self.feature_specs)
        data_only = self.df_raw.drop(columns=["_db_obj_id"], errors="ignore")
        nan_cnt = int(data_only.isna().sum().sum())
        unk_cnt = int(sum(ml_engine._is_unknown_mask(data_only[c]).sum() for c in data_only.columns))
        clean_cnt = ml_engine.count_clean_rows(self.df_raw, exclude_cols=[self.target_col])

        self.chipRows.setText(f"Строк: {n_rows}")
        self.chipCols.setText(f"Признаков: {n_cols}")
        self.chipMissing.setText(f"NaN: {nan_cnt} | Unk: {unk_cnt}")
        self.chipCleanRows.setText(f"Чистых: {clean_cnt}")
        self.chipTarget.setText(f"Цель: {self.target_col}")
        self.titleLabel.setText(f"Задача 2 (Мусина А.Р.): {self.task_type} — {self.target_col}")

    def _populate_feature_combos(self):
        all_cols = [s["col_name"] for s in self.feature_specs]
        num_cols = [s["col_name"] for s in self.feature_specs if s["data_type"] in ("Числовой", "Бинарный")]
        if self._is_cls():
            target_cands = [
                s["col_name"] for s in self.feature_specs
                if 2 <= int(s.get("unique_count", 0)) <= 20 and s["data_type"] != "Идентификатор"
            ] or all_cols
        else:
            target_cands = num_cols or all_cols

        self.targetCombo.blockSignals(True)
        self.targetCombo.clear()
        self.targetCombo.addItems(target_cands)
        if self.target_col in target_cands:
            self.targetCombo.setCurrentText(self.target_col)
        elif target_cands:
            clean_t = [
                c for c in target_cands
                if not ml_engine.is_leak_column(c) and self.dt_by_col.get(c) != "Идентификатор"
            ]
            if not self._is_cls() and "loves_count" in clean_t:
                self.target_col = "loves_count"
            elif clean_t:
                self.target_col = clean_t[0]
            else:
                self.target_col = target_cands[-1]
            self.targetCombo.setCurrentText(self.target_col)
        self.targetCombo.blockSignals(False)

        self.fltColCombo.blockSignals(True)
        self.fltColCombo.clear()
        self.fltColCombo.addItems([""] + num_cols)
        self.fltColCombo.setCurrentText("")
        self.fltValEdit.setText("")
        self.fltColCombo.blockSignals(False)

        self.edaColCombo.blockSignals(True)
        self.edaColCombo.clear()
        self.edaColCombo.addItems(all_cols)
        clean_e = [
            s["col_name"] for s in self.feature_specs
            if s["col_name"] != self.target_col
            and s["data_type"] != "Идентификатор"
            and not ml_engine.is_leak_column(s["col_name"])
        ]
        default_e = (
            "subscribers_count" if "subscribers_count" in all_cols
            else "has_photo" if "has_photo" in all_cols
            else "price_usd" if "price_usd" in clean_e
            else (clean_e[0] if clean_e else self.target_col)
        )
        if default_e in all_cols:
            self.edaColCombo.setCurrentText(default_e)
        self.edaColCombo.blockSignals(False)

        self.edaPivotCol2Combo.blockSignals(True)
        self.edaPivotCol2Combo.clear()
        self.edaPivotCol2Combo.addItems(all_cols)
        default_p2 = "can_send_message" if "can_send_message" in all_cols else (
            all_cols[1] if len(all_cols) > 1 else all_cols[0]
        )
        if default_p2 in all_cols:
            self.edaPivotCol2Combo.setCurrentText(default_p2)
        self.edaPivotCol2Combo.blockSignals(False)

        factor_cols = [c for c in all_cols if c != self.target_col]
        default_fac = next(
            (c for c in ("has_photo", "subscribers_count", "has_occupation") if c in factor_cols),
            next((c for c in factor_cols if self.dt_by_col.get(c) != "Идентификатор"), factor_cols[0] if factor_cols else ""),
        )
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

        self._refresh_positive_class_combo()

    def _refresh_positive_class_combo(self):
        self.posClassCombo.blockSignals(True)
        self.posClassCombo.clear()
        if self._is_cls() and self.df_raw is not None and self.target_col in self.df_raw.columns:
            ser = self.df_raw[self.target_col].dropna()
            ser = ser[~ml_engine._is_unknown_mask(ser)].astype(str)
            conv = pd.to_numeric(ser, errors="coerce")
            if conv.notna().all() and (conv == conv.round()).all():
                ser = conv.astype(int).astype(str)
            labels = sorted(ser.unique().tolist())
            self.posClassCombo.addItems(labels)
            if "1" in labels:
                self.posClassCombo.setCurrentText("1")
            elif labels:
                self.posClassCombo.setCurrentText(labels[-1])
        self.posClassCombo.blockSignals(False)

    def _on_task_type_changed(self, new_type: str):
        if not new_type or new_type == self.task_type or self.df_raw is None:
            return
        self.task_type = new_type
        self.last_top_effects = []
        self.last_cv_scores = {}
        self.last_thr_info = {}
        self.last_boot_f1 = []
        self._sync_ui_for_task_type()
        self._populate_feature_combos()
        self.db.update_task_config(self.task_id, self.target_col, "Мусина А.Р.", task_type=self.task_type)
        self._populate_dataset_widgets(self.db.get_dataset_info())
        self._load_task_state()

    def _on_target_changed(self, new_target: str):
        if not new_target or new_target == self.target_col or self.df_raw is None:
            return
        self.target_col = new_target
        self.db.update_task_config(self.task_id, new_target, "Мусина А.Р.", task_type=self.task_type)
        self.chipTarget.setText(f"Цель: {new_target}")
        self.titleLabel.setText(f"Задача 2 (Мусина А.Р.): {self.task_type} — {new_target}")
        self.last_top_effects = []
        self.last_cv_scores = {}
        self.last_thr_info = {}
        self.last_boot_f1 = []
        self._populate_feature_combos()
        self._load_task_state()

    def _refresh_stage_badges(self):
        stages = self.db.get_task_stages(self.task_id)
        done_cnt = sum(1 for s in stages if s["status"] == "Выполнен")
        self.stageProgressLabel.setText(f"Этапы: {done_cnt} из 5 выполнено")

    def _get_working_df(self) -> pd.DataFrame:
        if self.df_raw is None:
            return pd.DataFrame()
        tp = float(self.testPctCombo.currentText() or 25)
        train_frac = max(0.5, min(0.9, 1.0 - tp / 100.0))
        return ml_engine.apply_universal_filter(
            self.df_raw,
            target_col=self.target_col,
            cap_99_target=self.chkCap99.isChecked() and not self._is_cls(),
            filter_col=self.fltColCombo.currentText(),
            filter_max_val=self.fltValEdit.text(),
            task_type=self.task_type,
            train_only=self.chkTrainOnly.isChecked(),
            train_frac=train_frac,
            random_state=int(self.rstateEdit.text() or 42),
        )

    def _get_filter_desc(self) -> str:
        parts = []
        if self.chkTrainOnly.isChecked():
            parts.append("Train-only")
        if self.fltColCombo.currentText() and self.fltValEdit.text().strip():
            parts.append(f"{self.fltColCombo.currentText()}<={self.fltValEdit.text().strip()}")
        if not self._is_cls() and self.chkCap99.isChecked():
            parts.append(f"{self.target_col}<=P99")
        return " & ".join(parts) if parts else "Вся выборка"

    def _on_filter_change(self):
        df_f = self._get_working_df()
        clean_n = ml_engine.count_clean_rows(df_f, exclude_cols=[self.target_col])
        self.edaInfoLabel.setText(f"Выборка ({self._get_filter_desc()}): {len(df_f)} стр. | чистых: {clean_n}")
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
            clean_n = ml_engine.count_clean_rows(df_f, exclude_cols=[self.target_col])
            self.edaInfoLabel.setText(f"Выборка ({fdesc}): {len(df_f)} стр. | чистых: {clean_n}")
        self._refresh_pivot_preview()
        self.plot_eda_feature()

        hyps_saved = self.db.load_hypotheses(self.task_id)
        self._populate_hyp_table(hyps_saved)
        self._compose_hypothesis_text()
        self.plot_factor_dependency()

        self._sync_selected_features_to_model_tab()
        self._populate_cmp_tree()
        self._refresh_eval_tab()
        self._refresh_interp_tab()

    # ------------------------------------------------------------------
    # Вкладка 1: ИАД
    # ------------------------------------------------------------------
    def run_eda_and_save(self):
        if self.df_raw is None:
            return
        df_f = self._get_working_df()
        stats_list = ml_engine.compute_eda_stats(df_f, self.feature_specs)
        fdesc = self._get_filter_desc()
        self.db.save_eda_stats(stats_list, fdesc, task_id=self.task_id)
        self._populate_eda_table(stats_list, len(df_f), fdesc)
        self._refresh_pivot_preview()
        self.plot_eda_feature()
        self._refresh_stage_badges()

    def _populate_eda_table(self, stats_list: list, n_rows: int, fdesc: str):
        bal_txt = ""
        if self._is_cls():
            bal = ml_engine.compute_class_balance(self._get_working_df(), self.target_col)
            if bal["counts"]:
                bal_txt = " | Классы: " + ", ".join(f"{k}:{v} ({bal['shares'][k]}%)" for k, v in bal["counts"].items())
        self.edaInfoLabel.setText(f"Выборка ({fdesc}): {n_rows}/{len(self.df_raw)}{bal_txt}")
        rows = []
        for s in stats_list:
            med_std = s.get("median_std")
            if med_std is None:
                med_std = f"{s['median_val']:.2f} / {s['std_val']:.2f}" if s.get("median_val") is not None else "-"
            mean_s = f"{s['mean_val']:.2f} | {med_std}" if s.get("mean_val") is not None else "-"
            rows.append([
                s["col_name"], s["data_type"], s["non_null_count"],
                s.get("nan_count", 0), s.get("unknown_count", 0),
                f"{s['missing_pct']:.1f}", s["unique_count"],
                s["min_or_mode"], s["max_val"], mean_s,
                f"{s['outlier_pct']:.1f}" if s.get("outlier_pct") is not None else "-",
            ])
        fill_table_rows(self.edaTable, rows)

    def _on_eda_row_select(self):
        items = self.edaTable.selectedItems()
        if items:
            cell = self.edaTable.item(items[0].row(), 0)
            if cell:
                self.edaColCombo.setCurrentText(cell.text())

    def _on_eda_feature_changed(self):
        self._refresh_pivot_preview()
        self.plot_eda_feature()

    def _refresh_pivot_preview(self):
        if self.df_raw is None or self.df_raw.empty:
            return
        df_f = self._get_working_df()
        c1 = self.edaColCombo.currentText()
        c2 = self.edaPivotCol2Combo.currentText()
        if not c1 or not c2 or c1 == c2:
            setup_table(self.pivotTable, ["Информация"], stretch_last=True)
            fill_table_rows(self.pivotTable, [["Выберите разные Признак 1 и Признак 2 для pivot."]])
            return
        ptype = self.edaPlotTypeCombo.currentText()
        mode = "count" if "счётчик" in ptype.lower() else "target_mean"
        piv = ml_engine.compute_pivot_table(df_f, c1, c2, target_col=self.target_col, mode=mode, top_n=6)
        if piv.empty:
            return
        headers = [f"{c1} \\ {c2}"] + [str(c) for c in piv.columns]
        setup_table(self.pivotTable, headers, stretch_last=False)
        rows = [[str(idx)] + [("" if pd.isna(v) else str(v)) for v in piv.loc[idx].tolist()] for idx in piv.index]
        fill_table_rows(self.pivotTable, rows)

    def plot_eda_feature(self):
        if self.df_raw is None or self.df_raw.empty:
            return None
        df_f = self._get_working_df()
        ptype = self.edaPlotTypeCombo.currentText()
        col = self.edaColCombo.currentText()
        col2 = self.edaPivotCol2Combo.currentText()
        fig = Figure(figsize=(6.0, 4.0), dpi=95)

        if "Баланс классов" in ptype:
            ax = fig.add_subplot(111)
            bal = ml_engine.compute_class_balance(df_f, self.target_col)
            if not bal["counts"]:
                ax.text(0.5, 0.5, "Нет меток классов", ha="center", va="center")
            else:
                ks = list(bal["counts"].keys())
                vs = [bal["counts"][k] for k in ks]
                bars = ax.bar(ks, vs, color=[PALETTE["accent"], PALETTE["pos_red"], PALETTE["teal"]][:len(ks)], width=0.5)
                for b, k in zip(bars, ks):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vs) * 0.02, f"{bal['counts'][k]} ({bal['shares'][k]}%)", ha="center", fontsize=9, fontweight="bold")
                ax.set_ylim(0, max(vs) * 1.18)
                ax.set_title(f"Баланс классов «{self.target_col}» (отношение {bal['ratio']}:1)", fontsize=10, color=PALETTE["heading"])
                ax.set_ylabel("Количество объектов")
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if "Heatmap" in ptype and "Pivot" not in ptype:
            ax = fig.add_subplot(111)
            corr = ml_engine.compute_corr_matrix(df_f, self.feature_specs, target_col=self.target_col)
            if corr.empty:
                ax.text(0.5, 0.5, "Недостаточно числовых столбцов", ha="center", va="center")
            else:
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 6.5})
                ax.set_title("Матрица корреляций числовых признаков и цели", fontsize=9.5, color=PALETTE["heading"])
                ax.tick_params(axis="x", rotation=40, labelsize=6.8)
                ax.tick_params(axis="y", labelsize=6.8)
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if ptype.startswith("Pivot"):
            ax = fig.add_subplot(111)
            mode = "count" if "счётчик" in ptype.lower() else "target_mean"
            piv = ml_engine.compute_pivot_table(df_f, col, col2, target_col=self.target_col, mode=mode, top_n=6)
            if piv.empty:
                ax.text(0.5, 0.5, "Выберите два разных признака", ha="center", va="center")
            else:
                fmt = "d" if mode == "count" else ".3f"
                cmap = "YlGn" if mode == "count" else "RdYlGn_r"
                sns.heatmap(piv, annot=True, fmt=fmt, cmap=cmap, ax=ax, annot_kws={"size": 8})
                lbl = "Количество профилей" if mode == "count" else f"Доля / среднее {self.target_col}"
                ax.set_title(f"Pivot ({lbl}): {col} × {col2}", fontsize=9.5, color=PALETTE["heading"])
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if col not in df_f.columns:
            return None

        if ptype.startswith("Доля класса 1"):
            ax = fig.add_subplot(111)
            parsed, is_n, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            if is_n and parsed.nunique(dropna=True) > 6:
                bt = ml_engine.compute_binned_target_rate(df_f, col, self.target_col, q=5)
                if bt.empty:
                    ax.text(0.5, 0.5, "Недостаточно данных", ha="center", va="center")
                else:
                    bars = ax.bar(bt["Интервал"], bt["Доля_%"], color=PALETTE["pos_red"])
                    for b, v in zip(bars, bt["Доля_%"]):
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
                    ax.set_ylim(0, max(100.0, float(bt["Доля_%"].max()) * 1.18))
                    ax.tick_params(axis="x", rotation=18, labelsize=8)
                    ax.set_ylabel("Доля класса 1, %")
                    ax.set_title(f"Доля класса 1 по интервалам «{col}» (ЛР3 КВ2)", fontsize=9.5, color=PALETTE["heading"])
            else:
                y_n, y_ok, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[self.target_col])
                y_s = pd.to_numeric(y_n, errors="coerce") if y_ok else (df_f[self.target_col].astype(str) == sorted(df_f[self.target_col].dropna().astype(str).unique())[-1]).astype(float)
                tmp = pd.DataFrame({"c": df_f[col].fillna("Unknown").astype(str), "y": y_s}).dropna(subset=["y"])
                top_c = tmp["c"].value_counts().nlargest(8).index
                st = tmp[tmp["c"].isin(top_c)].groupby("c")["y"].agg(["mean", "count"]).reindex(top_c).dropna()
                bars = ax.bar(st.index, st["mean"] * 100.0, color=PALETTE["accent"])
                for b, (_, rw) in zip(bars, st.iterrows()):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{rw['mean']*100:.1f}%\n(n={int(rw['count'])})", ha="center", fontsize=7.5)
                ax.set_ylim(0, 118)
                ax.tick_params(axis="x", rotation=20, labelsize=8)
                ax.set_ylabel("Доля класса 1, %")
                ax.set_title(f"Доля класса 1 по категориям «{col}»", fontsize=9.5, color=PALETTE["heading"])
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        if ptype.startswith("Scatterplot (сравнение"):
            ax0, ax1 = fig.add_subplot(121), fig.add_subplot(122)
            parsed, is_n, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            y_n, _, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[self.target_col])
            sub = pd.DataFrame({"x": pd.to_numeric(parsed, errors="coerce"), "y": pd.to_numeric(y_n, errors="coerce")}).dropna()
            if not is_n or sub.empty:
                ax0.text(0.5, 0.5, "Выберите числовой признак", ha="center", va="center")
                ax1.axis("off")
            else:
                ax0.scatter(np.log1p(np.maximum(0.0, sub["x"])), sub["y"], alpha=0.28, color=PALETTE["accent"])
                ax0.set_title("Scatterplot (точки слипаются)", fontsize=8.5)
                ax0.set_xlabel(f"log(1 + {col})")
                ax0.set_yticks([0, 1])
                bt = ml_engine.compute_binned_target_rate(df_f, col, self.target_col, q=5)
                if not bt.empty:
                    ax1.bar(bt["Интервал"], bt["Доля_%"], color=PALETTE["pos_red"])
                    ax1.set_title("Взамен: доля класса 1 (%)", fontsize=8.5)
                    ax1.tick_params(axis="x", rotation=20, labelsize=7)
            fig.tight_layout()
            embed_figure(self.edaPlotContainer, fig)
            return fig

        ax = fig.add_subplot(111)
        if ptype == "Гистограмма и KDE":
            vals, is_n, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            vals = pd.to_numeric(vals, errors="coerce").dropna() if is_n else pd.Series(dtype=float)
            if len(vals) > 0:
                q99 = vals.quantile(0.99)
                plot_vals = vals[vals <= q99] if (len(vals) > 20 and q99 > 0 and vals.max() > q99 * 3) else vals
                sns.histplot(plot_vals, kde=True, bins=30, ax=ax, color=PALETTE["accent"], edgecolor="white")
                note = " (до P99)" if len(plot_vals) < len(vals) else ""
                ax.set_title(f"Распределение: {col}{note}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} не числовой — выберите Countplot / Доля класса 1", ha="center", va="center")
        elif ptype == "Boxplot":
            vals, is_n, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            vals = pd.to_numeric(vals, errors="coerce").dropna() if is_n else pd.Series(dtype=float)
            if len(vals) > 0:
                q99 = vals.quantile(0.99)
                plot_vals = vals[vals <= q99] if (len(vals) > 20 and q99 > 0 and vals.max() > q99 * 3) else vals
                sns.boxplot(x=plot_vals, ax=ax, color=PALETTE["accent_soft"], linecolor=PALETTE["accent_dark"])
                ax.set_title(f"Boxplot (выбросы): {col}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} не числовой", ha="center", va="center")
        elif ptype == "Countplot":
            ser = df_f[col].fillna("Unknown").astype(str)
            top_cats = ser.value_counts().nlargest(8).index
            sub_s = ser[ser.isin(top_cats)]
            sns.countplot(x=sub_s, order=top_cats, ax=ax, color=PALETTE["accent"])
            ax.set_title(f"Частоты (топ-{len(top_cats)}): {col}", fontsize=10, color=PALETTE["heading"])
            ax.tick_params(axis="x", rotation=22, labelsize=8)
        elif ptype.startswith("Scatterplot"):
            x_n, x_ok, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            y_n, _, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[self.target_col])
            sub = pd.DataFrame({col: pd.to_numeric(x_n, errors="coerce"), self.target_col: pd.to_numeric(y_n, errors="coerce")}).dropna()
            if x_ok and not sub.empty:
                if len(sub) > 2500:
                    sub = sub.sample(n=2500, random_state=42)
                sns.scatterplot(data=sub, x=col, y=self.target_col, alpha=0.45, ax=ax, color=PALETTE["accent"], s=20)
                ax.set_title(f"Scatterplot: {self.target_col} от {col}", fontsize=10, color=PALETTE["heading"])
            else:
                ax.text(0.5, 0.5, f"{col} категориальный — выберите Swarmplot", ha="center", va="center")
        elif ptype.startswith("Swarmplot"):
            sub = df_f[[col, self.target_col]].dropna().copy() if col != self.target_col else pd.DataFrame()
            if sub.empty:
                ax.text(0.5, 0.5, "Выберите фактор, отличный от цели", ha="center", va="center")
            else:
                top_vals = sub[col].astype(str).value_counts().nlargest(5).index
                sub[col] = sub[col].astype(str)
                sub = sub[sub[col].isin(top_vals)]
                if len(sub) > 300:
                    sub = sub.sample(n=300, random_state=42)
                _safe_swarmplot(sub, col, self.target_col, ax)
                ax.set_title(f"Swarmplot (топ-5, n<=300): {self.target_col} от {col}", fontsize=9.5, color=PALETTE["heading"])
                ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.edaPlotContainer, fig)
        return fig

    # ------------------------------------------------------------------
    # Вкладка 2: Факторы и гипотезы
    # ------------------------------------------------------------------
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
        hyps = ml_engine.compute_hypotheses(df_f, self.target_col, self.feature_specs, existing_hyps=existing_map, task_type=self.task_type)
        self.db.save_hypotheses(self.task_id, hyps)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self.hypCollinearInfo.setText(f"Проверено факторов: {len(hyps)} (критерий выбран автоматически под тип признака и цели).")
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
                inc, h["col_name"], h.get("encoder_name") or "—",
                h["hypothesis_text"], h.get("test_name") or "-",
                f"{st_v:.3f}" if st_v is not None else "-",
                pval_str, h.get("n_obs", 0), h.get("dep_kind") or "-",
                h.get("significance") or "-", h["conclusion"],
            ])
        fill_table_rows(self.hypTable, rows, max_col_width=170)

    def _on_hyp_row_select(self):
        items = self.hypTable.selectedItems()
        if items:
            r = items[0].row()
            c_col = self.hypTable.item(r, 1)
            c_enc = self.hypTable.item(r, 2)
            c_hyp = self.hypTable.item(r, 3)
            c_conc = self.hypTable.item(r, 10)
            if c_col is not None:
                self.hypColCombo.blockSignals(True)
                self.hypColCombo.setCurrentText(c_col.text())
                self.hypColCombo.blockSignals(False)
            if c_enc is not None and c_enc.text() != "—":
                self.hypEncCombo.setCurrentText(c_enc.text())
            if c_hyp is not None:
                self.hypManualEdit.setText(c_hyp.text())
            if c_conc is not None:
                self.hypConcEdit.setText(c_conc.text())
            self.plot_factor_dependency()

    def apply_encoder_to_selected_factor(self):
        col = self.hypColCombo.currentText()
        enc = self.hypEncCombo.currentText()
        if not col:
            return
        if self.dt_by_col.get(col) == "Числовой":
            QMessageBox.information(self, "Кодировщик", f"«{col}» — числовой фактор, кодирование не требуется.")
            return
        self.db.set_factor_encoder(self.task_id, col, enc)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self.hypCollinearInfo.setText(f"Для фактора «{col}» назначен кодировщик: {enc}.")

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
        if cur_state != "Да" and (self.dt_by_col.get(col_name) == "Идентификатор" or ml_engine.is_leak_column(col_name)):
            kind_txt = "утечка данных (прокси цели)" if ml_engine.is_leak_column(col_name) else "идентификатор"
            if QMessageBox.question(self, "Предупреждение", f"«{col_name}» — {kind_txt}. Точно включить?") != QMessageBox.Yes:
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
            keep = (
                (h.get("significance") in ("Высокая", "Средняя"))
                and (self.dt_by_col.get(h["col_name"]) != "Идентификатор")
                and not ml_engine.is_leak_column(h["col_name"])
            )
            self.db.set_factor_included(self.task_id, h["col_name"], keep)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self._sync_selected_features_to_model_tab()

    def apply_diff_filter(self):
        if self.df_raw is None or not self._is_cls():
            return
        df_f = self._get_working_df()
        cat_cols = [s["col_name"] for s in self.feature_specs if s["data_type"] in ("Категориальный", "Бинарный") and s["col_name"] != self.target_col]
        useful, stat_df = ml_engine.find_useful_cat_factors(df_f, cat_cols, self.target_col, min_diff=0.20)
        if not self.db.load_hypotheses(self.task_id):
            self.run_hypotheses_and_save()
        for col in cat_cols:
            keep = (col in useful) and not ml_engine.is_leak_column(col)
            self.db.set_factor_included(self.task_id, col, keep)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self._sync_selected_features_to_model_tab()
        top_txt = ", ".join(f"{rw['Фактор']} ({rw['Разница']:.2f})" for _, rw in stat_df.head(5).iterrows()) if not stat_df.empty else "—"
        self.hypCollinearInfo.setText(f"Отбор Δдолей > 20%: оставлено {len(useful)} из {len(cat_cols)} катег. факторов. Топ: {top_txt}")

    def apply_prune_collinear(self):
        if self.df_raw is None:
            return
        if not self.db.load_hypotheses(self.task_id):
            self.run_hypotheses_and_save()
        df_f = self._get_working_df()
        thr = float(self.hypCorrThrCombo.currentText() or 0.75)
        included = self._get_selected_features()
        pairs, to_drop = ml_engine.find_collinear_pairs(
            df_f, self.target_col, self.feature_specs, cols=included, num_thr=min(thr, 0.70), cat_thr=thr
        )
        if not to_drop:
            self.hypCollinearInfo.setText(f"Дубликатов с |r| >= {thr:.2f} среди включённых признаков не найдено.")
            return
        for col in to_drop:
            self.db.set_factor_included(self.task_id, col, False)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self._sync_selected_features_to_model_tab()
        sample_p = "; ".join(f"{p['f1']}↔{p['f2']} (r={p['r']})" for p in pairs[:6])
        self.hypCollinearInfo.setText(f"Исключено коллинеарных дубликатов: {len(to_drop)}. Примеры: {sample_p}")

    def plot_factor_dependency(self):
        if self.df_raw is None or self.df_raw.empty:
            return None
        col = self.hypColCombo.currentText()
        y_col = self.hypTargetCombo.currentText() or self.target_col
        df_f = self._get_working_df()
        if col not in df_f.columns or y_col not in df_f.columns:
            return None

        fig = Figure(figsize=(5.6, 3.2), dpi=95)
        ax = fig.add_subplot(111)
        if col == y_col:
            fill_table_rows(self.aggTable, [])
            ax.text(0.5, 0.5, "Фактор 1 и Фактор 2 совпадают", ha="center", va="center")
            embed_figure(self.hypPlotContainer, fig)
            return fig

        is_count_pivot = "Pivot" in self.aggModeCombo.currentText()
        if is_count_pivot:
            piv = ml_engine.compute_pivot_table(df_f, col, y_col, mode="count", top_n=6)
            if not piv.empty:
                setup_table(self.aggTable, [f"{col} \\ {y_col}"] + [str(c) for c in piv.columns], stretch_last=False)
                fill_table_rows(self.aggTable, [[str(idx)] + [str(v) for v in piv.loc[idx].tolist()] for idx in piv.index])
                sns.heatmap(piv, annot=True, fmt="d", cmap="YlGn", ax=ax, annot_kws={"size": 8})
                ax.set_title(f"Pivot (счётчик): {col} × {y_col}", fontsize=9.5, color=PALETTE["heading"])
            fig.tight_layout()
            embed_figure(self.hypPlotContainer, fig)
            return fig

        setup_table(self.aggTable, ["Группа / значение", "Кол-во", "Среднее", "Медиана"], stretch_last=True)
        agg = ml_engine.compute_group_aggregation(df_f, col, y_col, top_n=10)
        fill_table_rows(self.aggTable, [[str(rw["Группа"]), int(rw["Количество"]), rw["Среднее"], rw["Медиана"]] for _, rw in agg.iterrows()])

        dt = self.dt_by_col.get(col, "Категориальный")
        if self._is_cls() and y_col == self.target_col:
            if dt == "Числовой":
                bt = ml_engine.compute_binned_target_rate(df_f, col, y_col, q=5)
                if not bt.empty:
                    bars = ax.bar(bt["Интервал"], bt["Доля_%"], color=PALETTE["pos_red"])
                    for b, v in zip(bars, bt["Доля_%"]):
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
                    ax.set_ylim(0, max(100.0, float(bt["Доля_%"].max()) * 1.18))
                    ax.set_ylabel("Доля класса 1, %")
                    ax.set_title(f"Доля класса 1 по бинам «{col}»", fontsize=9.5, color=PALETTE["heading"])
                    ax.tick_params(axis="x", rotation=18, labelsize=7.5)
            else:
                y_n, y_ok, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[y_col])
                y_s = pd.to_numeric(y_n, errors="coerce") if y_ok else (df_f[y_col].astype(str) == sorted(df_f[y_col].dropna().astype(str).unique())[-1]).astype(float)
                tmp = pd.DataFrame({"c": df_f[col].fillna("Unknown").astype(str), "y": y_s}).dropna(subset=["y"])
                top_c = tmp["c"].value_counts().nlargest(8).index
                st = tmp[tmp["c"].isin(top_c)].groupby("c")["y"].agg(["mean", "count"]).reindex(top_c).dropna()
                bars = ax.bar(st.index, st["mean"] * 100.0, color=PALETTE["accent"])
                for b, (_, rw) in zip(bars, st.iterrows()):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{rw['mean']*100:.1f}%\n(n={int(rw['count'])})", ha="center", fontsize=7)
                ax.set_ylim(0, 120)
                ax.set_ylabel("Доля класса 1, %")
                ax.set_title(f"Доля класса 1 по категориям «{col}»", fontsize=9.5, color=PALETTE["heading"])
                ax.tick_params(axis="x", rotation=18, labelsize=7.5)
        elif dt == "Числовой" and pd.api.types.is_numeric_dtype(df_f[y_col]):
            x_p, _, _ = ml_engine._parse_numeric_ignoring_unknown(df_f[col])
            sub = pd.DataFrame({col: pd.to_numeric(x_p, errors="coerce"), y_col: pd.to_numeric(df_f[y_col], errors="coerce")}).dropna()
            if len(sub) > 2500:
                sub = sub.sample(n=2500, random_state=42)
            sns.scatterplot(data=sub, x=col, y=y_col, alpha=0.45, ax=ax, color=PALETTE["accent"], s=22)
            ax.set_title(f"Зависимость {y_col} от {col}", fontsize=9.5, color=PALETTE["heading"])
        else:
            sub = df_f[[col, y_col]].dropna().copy()
            top_vals = sub[col].astype(str).value_counts().nlargest(5).index
            sub[col] = sub[col].astype(str)
            sub = sub[sub[col].isin(top_vals)]
            if len(sub) > 300:
                sub = sub.sample(n=300, random_state=42)
            if pd.api.types.is_numeric_dtype(sub[y_col]) and not sub.empty:
                _safe_swarmplot(sub, col, y_col, ax)
                ax.set_title(f"Swarmplot (топ-5, n<=300): {y_col} от {col}", fontsize=9.5, color=PALETTE["heading"])
            else:
                sns.countplot(data=sub, x=col, ax=ax, color=PALETTE["accent"])
                ax.set_title(f"Частоты: {col}", fontsize=9.5, color=PALETTE["heading"])
            ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.hypPlotContainer, fig)
        return fig

    # ------------------------------------------------------------------
    # Вкладка 3: Модель
    # ------------------------------------------------------------------
    def _on_algo_change(self, algo: str):
        is_logreg = algo == "LogisticRegression"
        is_ridge = algo == "Ridge"
        is_tree = "Tree" in algo
        is_ens = "Forest" in algo or "Boosting" in algo
        is_gb = "Boosting" in algo

        for w in (self.lblAlpha, self.hpAlphaEdit):
            w.setVisible(is_ridge)
        for w in (self.lblC, self.hpCEdit, self.lblSolver, self.hpSolverCombo, self.lblMaxIter, self.hpMaxIterEdit):
            w.setVisible(is_logreg)
        for w in (self.lblNest, self.hpNestEdit):
            w.setVisible(is_ens)
        for w in (self.lblDepth, self.hpDepthEdit):
            w.setVisible(is_tree or is_ens)
        for w in (self.lblLr, self.hpLrEdit):
            w.setVisible(is_gb)
        for w in (self.lblMsl, self.hpMslEdit):
            w.setVisible(is_tree or "Forest" in algo)

        if algo in ("GradientBoostingRegressor", "GradientBoostingClassifier"):
            self.hpNestEdit.setText("120")
            self.hpDepthEdit.setText("4" if "Reg" in algo else "3")
            self.hpLrEdit.setText("0.08")
        elif algo in ("RandomForestRegressor", "RandomForestClassifier"):
            self.hpNestEdit.setText("120")
            self.hpDepthEdit.setText("12")
            self.hpMslEdit.setText("2")
        elif algo in ("DecisionTreeRegressor", "DecisionTreeClassifier"):
            self.hpDepthEdit.setText("8")
            self.hpMslEdit.setText("5")

    def _get_selected_features(self) -> list:
        feats = self.db.get_included_features(self.task_id)
        if not feats:
            feats = [
                s["col_name"] for s in self.feature_specs
                if s["col_name"] != self.target_col
                and s["data_type"] != "Идентификатор"
                and not ml_engine.is_leak_column(s["col_name"])
                and s["missing_pct"] < 92.0
            ]
        return [f for f in feats if f != self.target_col]

    def _confirm_no_bad_features(self, feats: list) -> bool:
        bad_id = [f for f in feats if self.dt_by_col.get(f) == "Идентификатор"]
        bad_leak = [f for f in feats if ml_engine.is_leak_column(f)]
        if not bad_id and not bad_leak:
            return True
        lines = []
        if bad_id:
            lines.append("Идентификаторы: " + ", ".join(bad_id))
        if bad_leak:
            lines.append("Утечки данных: " + ", ".join(bad_leak))
        ans = QMessageBox.question(
            self,
            "Обнаружены ID или утечки данных",
            "В выбранные факторы попали нежелательные столбцы:\n"
            + "\n".join(lines)
            + "\n\nНажмите «No», чтобы убрать их на вкладке «Факторы и гипотезы».",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return ans == QMessageBox.Yes

    def _sync_selected_features_to_model_tab(self):
        feats = self._get_selected_features()
        preview = ", ".join(feats[:16]) + (f" … (+{len(feats) - 16})" if len(feats) > 16 else "")
        self.modFeatsLabel.setText(f"Выбрано ({len(feats)}): {preview}")
        self._update_split_preview_labels()

    def _update_split_preview_labels(self):
        if self.df_raw is None:
            return
        df_f = ml_engine.apply_universal_filter(
            self.df_raw, self.target_col,
            cap_99_target=self.chkCap99.isChecked() and not self._is_cls(),
            filter_col=self.fltColCombo.currentText(),
            filter_max_val=self.fltValEdit.text(),
            task_type=self.task_type,
            train_only=False,
        )
        feats = self._get_selected_features()
        n_tot = len(df_f)
        vp = float(self.valPctCombo.currentText() or 15)
        tp = float(self.testPctCombo.currentText() or 25)
        tr_p = max(0.0, 100.0 - vp - tp)
        n_val = int(round(n_tot * vp / 100.0))
        n_test = int(round(n_tot * tp / 100.0))
        n_train = max(0, n_tot - n_val - n_test)
        strat_note = " | stratify=y" if (self._is_cls() and self.chkStratify.isChecked()) else ""
        self.splitDimLabel.setText(
            f"Доли: {tr_p:.0f}% / {vp:.0f}% / {tp:.0f}%{strat_note}\n"
            f"Train: {n_train}×{len(feats)}, Val: {n_val}×{len(feats)}, Test: {n_test}×{len(feats)}"
        )

    def _collect_hyperparams(self) -> dict:
        return {
            "alpha": float(self.hpAlphaEdit.text() or 1.0),
            "C": float(self.hpCEdit.text() or 1.0),
            "solver": self.hpSolverCombo.currentText() or "lbfgs",
            "max_iter": int(self.hpMaxIterEdit.text() or 1000),
            "n_estimators": int(self.hpNestEdit.text() or 120),
            "max_depth": int(self.hpDepthEdit.text() or 0),
            "learning_rate": float(self.hpLrEdit.text() or 0.08),
            "min_samples_leaf": int(self.hpMslEdit.text() or 2),
        }

    def _training_df(self) -> pd.DataFrame:
        return ml_engine.apply_universal_filter(
            self.df_raw, self.target_col,
            cap_99_target=self.chkCap99.isChecked() and not self._is_cls(),
            filter_col=self.fltColCombo.currentText(),
            filter_max_val=self.fltValEdit.text(),
            task_type=self.task_type,
            train_only=False,
        )

    def _maybe_sync_to_shared_db(self, run_id: int, res: dict) -> str:
        if not self.chkSyncSharedDb.isChecked():
            return ""
        if not res.get("shared_artifact"):
            return " (пропущен экспорт в app_old.db: артефакт не сформирован)"
        try:
            ds_info = self.db.get_dataset_info()
            sh_id = self.db.sync_model_to_shared_db(run_id, res, ds_info, self.feature_specs)
            return f" | В общей БД app_old.db: #{sh_id}" if sh_id else ""
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Ошибка синхронизации общей БД",
                f"Не удалось записать модель в {self.db.shared_db_path}:\n{exc}",
            )
            return f" | Ошибка синхронизации app_old.db: {exc}"

    def run_train_single(self):
        if self.df_raw is None:
            return
        self.modSummaryLabel.setText("Идёт обучение модели и расчёт бутстрэп 95% ДИ...")
        QtWidgets.QApplication.processEvents()
        try:
            df_t = self._training_df()
            feats = self._get_selected_features()
            if not self._confirm_no_bad_features(feats):
                self.modSummaryLabel.setText("Обучение отменено: исключите ID/утечки на вкладке «Факторы и гипотезы».")
                return
            per_enc = self.db.get_factor_encoders_map(self.task_id)
            cw_mode = "balanced" if (self._is_cls() and self.chkBalanced.isChecked()) else "none"
            pos_cls = self.posClassCombo.currentText() if self._is_cls() else None

            res = ml_engine.train_and_evaluate(
                df_clean=df_t, target_col=self.target_col, selected_features=feats, feature_specs=self.feature_specs,
                algo_name=self.algoCombo.currentText(), hyperparams=self._collect_hyperparams(),
                scaler_name=self.scalerCombo.currentText(), encoder_name=self.encoderCombo.currentText(),
                imputer_name=self.imputerCombo.currentText(),
                val_size_pct=float(self.valPctCombo.currentText()), test_size_pct=float(self.testPctCombo.currentText()),
                cv_folds=int(self.cvFoldsCombo.currentText()),
                use_log_target=self.chkLogTarget.isChecked() and not self._is_cls(),
                random_state=int(self.rstateEdit.text() or 42), filter_rule=self._get_filter_desc(),
                models_dir=os.path.join(BASE_DIR, "models"),
                task_type=self.task_type,
                stratify_split=self.chkStratify.isChecked(),
                class_weight_mode=cw_mode,
                positive_class=pos_cls,
                per_feature_encoders=per_enc,
                auto_threshold=True,
            )
            run_id = self.db.save_model_run(self.task_id, res, set_active=True)
            self.db.save_interpretation(self.task_id, run_id, res["feature_interpretations"], res["summary_dict"])
            sync_note = self._maybe_sync_to_shared_db(run_id, res)

            self.last_top_effects = res["top_feature_effects"]
            self.last_cv_scores = res["cv_fold_scores"]
            self.last_thr_info = {
                "grid": res.get("threshold_grid") or [],
                "f1s": res.get("threshold_f1s") or [],
                "best_t": res.get("threshold_val", 0.50),
                "f1_05": res.get("val_f1_05", 0.0),
                "base_score_05": res.get("base_score_05"),
                "base_f1_05": res.get("base_f1_05"),
            }
            self.last_boot_f1 = res.get("boot_f1_sorted") or []
            self._show_model_weights(run_id, res, note=sync_note)
            self._refresh_all_views_after_train()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка обучения", str(e))

    def run_compare_all(self):
        if self.df_raw is None:
            return
        label_cmp = "LogReg, DT, RF, GB" if self._is_cls() else "Ridge, DT, RF, GB"
        self.modSummaryLabel.setText(f"Сравнение 4 моделей ({label_cmp})...")
        QtWidgets.QApplication.processEvents()
        try:
            df_t = self._training_df()
            feats = self._get_selected_features()
            if not self._confirm_no_bad_features(feats):
                self.modSummaryLabel.setText("Обучение отменено: исключите ID/утечки на вкладке «Факторы и гипотезы».")
                return
            per_enc = self.db.get_factor_encoders_map(self.task_id)
            cw_mode = "balanced" if (self._is_cls() and self.chkBalanced.isChecked()) else "none"
            pos_cls = self.posClassCombo.currentText() if self._is_cls() else None

            results = ml_engine.compare_models(
                df_clean=df_t, target_col=self.target_col, selected_features=feats, feature_specs=self.feature_specs,
                scaler_name=self.scalerCombo.currentText(), encoder_name=self.encoderCombo.currentText(),
                imputer_name=self.imputerCombo.currentText(),
                val_size_pct=float(self.valPctCombo.currentText()), test_size_pct=float(self.testPctCombo.currentText()),
                cv_folds=int(self.cvFoldsCombo.currentText()),
                use_log_target=self.chkLogTarget.isChecked() and not self._is_cls(),
                random_state=int(self.rstateEdit.text() or 42), filter_rule=self._get_filter_desc(),
                models_dir=os.path.join(BASE_DIR, "models"),
                task_type=self.task_type,
                stratify_split=self.chkStratify.isChecked(),
                class_weight_mode=cw_mode,
                positive_class=pos_cls,
                per_feature_encoders=per_enc,
                auto_threshold=True,
            )
            best_res = results[0]
            best_run_id = None
            for idx, res in enumerate(results):
                is_best = idx == 0
                rid = self.db.save_model_run(self.task_id, res, set_active=is_best)
                self.db.save_interpretation(self.task_id, rid, res["feature_interpretations"], res["summary_dict"])
                if is_best:
                    best_run_id = rid
            sync_note = self._maybe_sync_to_shared_db(best_run_id, best_res)

            self.last_top_effects = best_res["top_feature_effects"]
            self.last_cv_scores = best_res["cv_fold_scores"]
            self.last_thr_info = {
                "grid": best_res.get("threshold_grid") or [],
                "f1s": best_res.get("threshold_f1s") or [],
                "best_t": best_res.get("threshold_val", 0.50),
                "f1_05": best_res.get("val_f1_05", 0.0),
                "base_score_05": best_res.get("base_score_05"),
                "base_f1_05": best_res.get("base_f1_05"),
            }
            self.last_boot_f1 = best_res.get("boot_f1_sorted") or []
            sort_lbl = "Test F1" if self._is_cls() else "Test R²"
            self._show_model_weights(best_run_id, best_res, note=f"Выбрана лучшая модель по {sort_lbl}.{sync_note}")
            self._refresh_all_views_after_train()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка сравнения", str(e))

    def _show_model_weights(self, run_id: int, res: dict, note: str = ""):
        ic = f"  |  w0 (intercept): {res['intercept_val']:.4f}" if res.get("intercept_val") is not None else ""
        thr_s = f"  |  порог t={res['threshold_val']:.2f}" if self._is_cls() else ""
        summary_txt = (
            f"Активная модель #{run_id}: {res['algo_ru']} ({res['train_time_sec']} сек){ic}{thr_s}\n"
            f"Выборки ({res['split_pct_desc']}, {res.get('split_strategy', 'random')}): {res['split_sizes_desc']}\n"
            f"Предобработка: {res['imputer_name']}, {res['scaler_name']}, {res['encoder_name']}"
        )
        if note:
            summary_txt += f"\n{note.strip(' |')}"
        self.modSummaryLabel.setText(summary_txt)

        w_rows = []
        for fname, w in sorted(res.get("detailed_weights", []), key=lambda x: abs(x[1]), reverse=True)[:45]:
            if self._is_cls():
                direction = "Класс 1 (+)" if w > 0 else ("Класс 0 (-)" if w < 0 else "Нулевой")
            else:
                direction = "Положительный (+)" if w > 0 else ("Отрицательный (-)" if w < 0 else "Нулевой")
            w_rows.append([fname, res["eval_kind"], f"{w:+.4f}", direction])
        fill_table_rows(self.weightsTable, w_rows)

    def _populate_cmp_tree(self):
        runs = [r for r in self.db.load_model_runs(self.task_id) if r.get("task_type_name") == self.task_type]
        if self._is_cls():
            rows = [
                [
                    run["run_id"], run["algo_name"], run["split_pct_desc"],
                    f"{run['threshold_val']:.2f}" if run.get("threshold_val") is not None else "0.50",
                    _fmt_num(run.get("test_f1"), 4),
                    _fmt_num(run.get("test_acc"), 4),
                    _fmt_num(run.get("test_auc"), 4),
                    f"{run['train_time_sec']:.2f}",
                ]
                for run in runs
            ]
        else:
            rows = [
                [
                    run["run_id"], run["algo_name"], run["split_pct_desc"],
                    "Да" if run["use_log_target"] else "Нет",
                    _fmt_num(run.get("test_r2"), 4),
                    _fmt_num(run.get("test_rmse"), 2),
                    _fmt_num(run.get("test_mae"), 2),
                    f"{run['train_time_sec']:.2f}",
                ]
                for run in runs
            ]
        fill_table_rows(self.cmpTable, rows, max_col_width=220)

        active = self._get_active_for_task_type()
        if active and not self.weightsTable.rowCount():
            ic = f"  |  w0: {active['intercept_val']:.4f}" if active.get("intercept_val") is not None else ""
            self.modSummaryLabel.setText(f"Активная модель #{active['run_id']}: {active['algo_ru'] or active['algo_name']}{ic}\nВыборки: {active['split_sizes_desc']}")
            try:
                dw = json.loads(active.get("detailed_weights_json") or "[]")
            except Exception:
                dw = []
            if dw:
                dw_sorted = sorted(dw, key=lambda x: abs(float(x[1])), reverse=True)[:45]
                fill_table_rows(
                    self.weightsTable,
                    [[fn, "Коэф. (w)", f"{float(wv):+.4f}", ("+" if float(wv) > 0 else "-")] for fn, wv in dw_sorted],
                )

    def _get_active_for_task_type(self):
        runs = [r for r in self.db.load_model_runs(self.task_id) if r.get("task_type_name") == self.task_type]
        for r in runs:
            if r["is_active"] == 1:
                return r
        return runs[0] if runs else None

    # ------------------------------------------------------------------
    # Вкладка 4: Оценка и подбор порога
    # ------------------------------------------------------------------
    def show_metrics_dictionary(self):
        items = self.db.get_metrics_dictionary(task_scope=self.task_type)
        text = "\n".join(f"{m['name']} — {m['opt_direction']}\n  Формула: {m['formula']}" for m in items)
        QMessageBox.information(self, f"Справочник метрик ({self.task_type})", text)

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
        self.last_thr_info = {}
        self.last_boot_f1 = []
        self._refresh_eval_tab()
        self._refresh_interp_tab()

    def _on_thr_slider_changed(self, val: int):
        t = round(val / 100.0, 2)
        self.thrValLabel.setText(f"{t:.2f}")
        if self._is_cls():
            self._preview_threshold_live(t)

    def auto_select_threshold(self):
        active = self._get_active_for_task_type()
        if not active or not self._is_cls():
            return
        val_preds = self.db.load_predictions(active["run_id"], split_part="Val")
        if not val_preds:
            QMessageBox.information(self, "Порог", "У этой модели нет валидационной выборки (Val % = 0).")
            return
        y_va = np.array([int(round(p["y_actual"])) for p in val_preds], dtype=int)
        p_va = np.array([float(p["prob_pos"]) if p.get("prob_pos") is not None else 0.0 for p in val_preds], dtype=float)
        best_t, grid, f1s, f1_05 = ml_engine.sweep_threshold_f1(y_va, p_va, binary=(len(np.unique(y_va)) == 2))
        self.last_thr_info = {"grid": grid, "f1s": f1s, "best_t": best_t, "f1_05": f1_05}
        self.thrSlider.setValue(int(round(best_t * 100)))

    def _preview_threshold_live(self, thr: float):
        active = self._get_active_for_task_type()
        if not active or not self._is_cls():
            return
        val_preds = self.db.load_predictions(active["run_id"], split_part="Val")
        test_preds = self.db.load_predictions(active["run_id"], split_part="Test")
        train_preds = self.db.load_predictions(active["run_id"], split_part="Train")
        if not test_preds:
            return
        labels = sorted({str(p.get("y_actual_label") or int(round(p["y_actual"]))) for p in (train_preds + test_preds)})
        binary = len(labels) == 2
        if binary and active.get("positive_class") in labels:
            pos = str(active["positive_class"])
            neg = labels[0] if labels[1] == pos else labels[1]
            labels = [neg, pos]
        calc = ml_engine.recalculate_cls_at_threshold(val_preds, test_preds, train_preds, thr, labels, binary, n_boot=200)
        mt = calc["m_test"]
        self.kpiR2Val.setText(f"{mt['F1']:.4f}")
        self.kpiRmseVal.setText(f"{mt['Accuracy']:.4f}")
        self.kpiMaeVal.setText(f"{mt['Precision']:.3f} / {mt['Recall']:.3f}")
        f1_ci = calc["ci"].get("F1")
        self.kpiCiVal.setText(f"[{f1_ci[0]:.4f}; {f1_ci[1]:.4f}]" if f1_ci else "—")
        p_rows = [
            [p["obj_id"], p["row_index"], p["split_part"], p["y_actual_label"], p["y_pred_label"],
             f"{p['prob_pos']:.4f}", ("Верно" if p["y_actual_label"] == p["y_pred_label"] else "Ошибка")]
            for p in calc["new_test_preds"][:150]
        ]
        fill_table_rows(self.predsTable, p_rows)
        self._plot_eval_cls_diagnostics(active, val_preds, calc["new_test_preds"], thr, calc["boot_f1_sorted"], mt["F1"])

    def save_selected_threshold(self):
        active = self._get_active_for_task_type()
        if not active or not self._is_cls():
            return
        thr = round(self.thrSlider.value() / 100.0, 2)
        val_preds = self.db.load_predictions(active["run_id"], split_part="Val")
        test_preds = self.db.load_predictions(active["run_id"], split_part="Test")
        train_preds = self.db.load_predictions(active["run_id"], split_part="Train")
        labels = sorted({str(p.get("y_actual_label") or int(round(p["y_actual"]))) for p in (train_preds + test_preds)})
        binary = len(labels) == 2
        if binary and active.get("positive_class") in labels:
            pos = str(active["positive_class"])
            neg = labels[0] if labels[1] == pos else labels[1]
            labels = [neg, pos]
        calc = ml_engine.recalculate_cls_at_threshold(val_preds, test_preds, train_preds, thr, labels, binary, n_boot=1000)
        self.db.update_model_threshold(active["run_id"], thr, calc["new_test_preds"], calc["new_val_preds"], calc["metrics_rows"])
        if active.get("shared_model_id"):
            self.db.update_shared_model_threshold(active["shared_model_id"], thr, calc["shared_params_patch"], calc["shared_metrics_rows"])
        self.last_boot_f1 = calc["boot_f1_sorted"]
        self._refresh_eval_tab()
        self._refresh_stage_badges()
        QMessageBox.information(self, "Порог сохранён", f"Порог t = {thr:.2f} сохранён (Test F1 = {calc['m_test']['F1']:.4f}).")

    def _refresh_eval_tab(self):
        runs = [r for r in self.db.load_model_runs(self.task_id) if r.get("task_type_name") == self.task_type]
        if self._is_cls():
            run_rows = [
                [
                    "Да" if r["is_active"] else "-", r["run_id"], r["algo_name"],
                    _short_prep(r["scaler_name"], r["encoder_name"]),
                    f"{r['threshold_val']:.2f}" if r.get("threshold_val") is not None else "0.50",
                    _fmt_num(r.get("test_f1"), 4),
                    _fmt_num(r.get("test_acc"), 4),
                    _fmt_num(r.get("test_auc"), 4),
                ]
                for r in runs
            ]
        else:
            run_rows = [
                [
                    "Да" if r["is_active"] else "-", r["run_id"], r["algo_name"],
                    _short_prep(r["scaler_name"], r["encoder_name"], bool(r["use_log_target"])),
                    r["split_pct_desc"],
                    _fmt_num(r.get("test_r2"), 4),
                    _fmt_num(r.get("test_rmse"), 2),
                    _fmt_num(r.get("test_mae"), 2),
                ]
                for r in runs
            ]
        fill_table_rows(self.evalRunsTable, run_rows, max_col_width=220)

        active = self._get_active_for_task_type()
        if not active:
            self.kpiR2Val.setText("—")
            self.kpiRmseVal.setText("—")
            self.kpiMaeVal.setText("—")
            self.kpiCiVal.setText("—")
            self.lblSyncStatus.setText("")
            self.lblBaseCmp.setText("База t=0.50: —")
            fill_table_rows(self.metricsTable, [])
            fill_table_rows(self.predsTable, [])
            return

        sh_id = active.get("shared_model_id")
        self.lblSyncStatus.setText(f"✓ Синхр. в app_old.db (#{sh_id})" if sh_id else "Локально в partner.db")

        run_id = active["run_id"]
        metrics = self.db.load_metric_values(run_id)
        m_rows = [
            [
                m["metric_name"], m["split_part"],
                _fmt_num(m.get("value"), 4),
                _fmt_num(m.get("ci_low"), 4),
                _fmt_num(m.get("ci_high"), 4),
                m["boot_repeats"] if m.get("boot_repeats") else "-",
            ]
            for m in metrics
        ]
        fill_table_rows(self.metricsTable, m_rows, max_col_width=130)

        test_preds = self.db.load_predictions(run_id, split_part="Test")
        if self._is_cls():
            thr = float(active.get("threshold_val") if active.get("threshold_val") is not None else 0.50)
            self.thrSlider.blockSignals(True)
            self.thrSlider.setValue(max(10, min(90, int(round(thr * 100)))))
            self.thrSlider.blockSignals(False)
            self.thrValLabel.setText(f"{thr:.2f}")

            self.kpiR2Val.setText(f"{active['test_f1']:.4f}" if active.get("test_f1") is not None else "—")
            self.kpiRmseVal.setText(f"{active['test_acc']:.4f}" if active.get("test_acc") is not None else "—")
            pr_s = f"{active['test_prec']:.3f} / {active['test_rec']:.3f}" if (active.get("test_prec") is not None and active.get("test_rec") is not None) else "—"
            self.kpiMaeVal.setText(pr_s)
            f1_test = next((m for m in metrics if m["metric_name"] == "F1" and m["split_part"] == "Test"), None)
            self.kpiCiVal.setText(f"[{f1_test['ci_low']:.4f}; {f1_test['ci_high']:.4f}]" if (f1_test and f1_test.get("ci_low") is not None) else "—")

            bs05 = self.last_thr_info.get("base_score_05")
            bf05 = self.last_thr_info.get("base_f1_05")
            self.lblBaseCmp.setText(f"База t=0.50: Acc={bs05:.4f} | F1={bf05:.4f}" if bs05 is not None else "База t=0.50: см. Val-кривую")

            p_rows = [
                [p["obj_id"], p["row_index"], p["split_part"], p.get("y_actual_label") or int(p["y_actual"]),
                 p.get("y_pred_label") or int(p["y_pred"]),
                 f"{p['prob_pos']:.4f}" if p.get("prob_pos") is not None else "-",
                 ("Верно" if p["y_actual"] == p["y_pred"] else "Ошибка")]
                for p in test_preds[:150]
            ]
            fill_table_rows(self.predsTable, p_rows)

            if test_preds:
                val_preds = self.db.load_predictions(run_id, split_part="Val")
                self._plot_eval_cls_diagnostics(active, val_preds, test_preds, thr, self.last_boot_f1, active.get("test_f1") or 0.0)
        else:
            self.kpiR2Val.setText(f"{active['test_r2']:.4f}" if active.get("test_r2") is not None else "—")
            self.kpiRmseVal.setText(f"{active['test_rmse']:,.2f}" if active.get("test_rmse") is not None else "—")
            self.kpiMaeVal.setText(f"{active['test_mae']:,.2f}" if active.get("test_mae") is not None else "—")
            r2_test = next((m for m in metrics if m["metric_name"] == "R2" and m["split_part"] == "Test"), None)
            self.kpiCiVal.setText(f"[{r2_test['ci_low']:.3f}; {r2_test['ci_high']:.3f}]" if (r2_test and r2_test.get("ci_low") is not None) else "—")

            p_rows = [
                [p["obj_id"], p["row_index"], p["split_part"], f"{p['y_actual']:.2f}", f"{p['y_pred']:.2f}", f"{p['residual']:.2f}"]
                for p in test_preds[:150]
            ]
            fill_table_rows(self.predsTable, p_rows)
            if test_preds:
                self._plot_eval_reg_diagnostics(active, test_preds)

    def _plot_eval_cls_diagnostics(self, active_run: dict, val_preds: list, test_preds: list, thr: float, boot_f1_sorted: list, test_f1: float):
        fig = Figure(figsize=(11.5, 3.4), dpi=95)
        ax1, ax2, ax3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)

        if val_preds:
            yv = np.array([int(round(p["y_actual"])) for p in val_preds], dtype=int)
            pv = np.array([float(p["prob_pos"]) if p.get("prob_pos") is not None else 0.0 for p in val_preds], dtype=float)
            _, grid, f1s, f1_05 = ml_engine.sweep_threshold_f1(yv, pv, binary=(len(np.unique(yv)) == 2))
            ax1.plot(grid, f1s, marker="o", markersize=3.5, color=PALETTE["neg_blue"], label="F1 (Val)")
            ax1.axvline(0.50, color=PALETTE["slate"], linestyle="--", linewidth=1.1, label=f"t=0.50 ({f1_05:.3f})")
            ax1.axvline(thr, color=PALETTE["pos_red"], linewidth=1.6, label=f"t={thr:.2f}")
            ax1.set_title("Подбор порога по F1 (Val)", fontsize=9, color=PALETTE["heading"])
            ax1.set_xlabel("Порог вероятности t")
            ax1.set_ylabel("F1-score")
            ax1.legend(fontsize=7, loc="lower center")
        else:
            ax1.text(0.5, 0.5, "Val выборка отсутствует\n(Val % = 0)", ha="center", va="center")

        yt = np.array([int(round(p["y_actual"])) for p in test_preds], dtype=int)
        yp = np.array([int(round(p["y_pred"])) for p in test_preds], dtype=int)
        mask = yp >= 0
        lbl_names = sorted({str(p.get("y_actual_label") or int(round(p["y_actual"]))) for p in test_preds})
        if mask.any():
            cm = confusion_matrix(yt[mask], yp[mask])
            if cm.shape == (2, 2) and len(lbl_names) == 2:
                xt = [f"{lbl_names[0]}", f"{lbl_names[1]}"]
            else:
                xt = lbl_names[:cm.shape[0]]
            sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=xt, yticklabels=xt, ax=ax2)
        ax2.set_title(f"Матрица ошибок Test (t={thr:.2f})", fontsize=9, color=PALETTE["heading"])
        ax2.set_xlabel("Предсказание")
        ax2.set_ylabel("Истинный класс")

        if not boot_f1_sorted or len(boot_f1_sorted) < 50:
            _, boot_f1_sorted = ml_engine.bootstrap_ci_cls(yt, yp, binary=(len(lbl_names) == 2), n_boot=1000)
        lo_i = max(0, int(round(0.025 * len(boot_f1_sorted))))
        hi_i = min(len(boot_f1_sorted), int(round(0.975 * len(boot_f1_sorted))))
        ci_slice = boot_f1_sorted[lo_i:hi_i] or boot_f1_sorted
        sns.histplot(ci_slice, bins=22, kde=True, color=PALETTE["boot_green"], ax=ax3)
        ax3.axvline(test_f1, color=PALETTE["pos_red"], linestyle="--", linewidth=1.6, label=f"F1 Test={test_f1:.4f}")
        ax3.set_title("Бутстрэп F1 внутри 95% ДИ (n=1000)", fontsize=9, color=PALETTE["heading"])
        ax3.set_xlabel("F1-score")
        ax3.set_ylabel("Кол-во выборок")
        ax3.legend(fontsize=7)

        fig.tight_layout(pad=1.6)
        embed_figure(self.evalPlotContainer, fig)
        return fig

    def _plot_eval_reg_diagnostics(self, active_run: dict, test_preds: list):
        y_a = np.array([p["y_actual"] for p in test_preds], dtype=float)
        y_p = np.array([p["y_pred"] for p in test_preds], dtype=float)
        res = np.array([p["residual"] for p in test_preds], dtype=float)

        fig = Figure(figsize=(11.2, 3.2), dpi=95)
        ax1, ax2, ax3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)

        ax1.scatter(y_a, y_p, alpha=0.45, s=16, color=PALETTE["accent"])
        lo, hi = min(y_a.min(), y_p.min()), max(y_a.max(), y_p.max())
        ax1.plot([lo, hi], [lo, hi], "--", color=PALETTE["pos_red"], linewidth=1.3, label="Идеал y=x")
        ax1.set_title(f"Факт vs Прогноз (Test)\n{active_run['algo_name']} | R2={active_run['test_r2']:.3f}", fontsize=9, color=PALETTE["heading"])
        ax1.set_xlabel("Факт Y")
        ax1.set_ylabel("Прогноз Y^")
        ax1.legend(fontsize=8)

        ax2.scatter(y_p, res, alpha=0.45, s=16, color=PALETTE["teal"])
        ax2.axhline(0.0, color=PALETTE["pos_red"], linestyle="--", linewidth=1.2)
        ax2.set_title("Остатки (Y - Y^) от прогноза", fontsize=9, color=PALETTE["heading"])
        ax2.set_xlabel("Прогноз Y^")
        ax2.set_ylabel("Остаток")

        if self.last_cv_scores and "R2" in self.last_cv_scores:
            folds = list(range(1, len(self.last_cv_scores["R2"]) + 1))
            vals = self.last_cv_scores["R2"]
            ax3.bar(folds, vals, color=PALETTE["violet"])
            ax3.axhline(np.mean(vals), color=PALETTE["pos_red"], linestyle="--", label=f"Среднее={np.mean(vals):.3f}")
            ax3.set_title("R2 по фолдам кросс-валидации", fontsize=9, color=PALETTE["heading"])
            ax3.set_xlabel("Номер фолда")
            ax3.set_ylabel("R2")
            ax3.legend(fontsize=8)
        else:
            sns.histplot(res, bins=30, kde=True, ax=ax3, color=PALETTE["violet"])
            ax3.set_title("Распределение остатков (Test)", fontsize=9, color=PALETTE["heading"])
            ax3.set_xlabel("Ошибка (Y - Y^)")

        fig.tight_layout(pad=1.6)
        embed_figure(self.evalPlotContainer, fig)
        return fig

    # ------------------------------------------------------------------
    # Вкладка 5: Интерпретация и ручная проверка сигмоиды
    # ------------------------------------------------------------------
    def _rebuild_whatif_fields(self, top_feature_names: list):
        layout = self.wfFieldsContainer.layout()
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.wf_edits = {}
        df_f = self._training_df() if self.df_raw is not None else pd.DataFrame()
        show_feats = top_feature_names[:6] if top_feature_names else self._get_selected_features()[:6]
        sample_row = df_f.iloc[0] if len(df_f) > 0 else pd.Series(dtype=object)

        for col in show_feats:
            val = sample_row.get(col, "")
            default_txt = ("Unknown" if (pd.isna(val) and self.dt_by_col.get(col) == "Категориальный") else ("" if pd.isna(val) else str(val)))
            ed = QLineEdit(default_txt)
            self.wf_edits[col] = ed
            layout.addRow(QLabel(f"{col}:"), ed)

    def load_whatif_template(self):
        df_f = self._training_df() if self.df_raw is not None else pd.DataFrame()
        if df_f.empty:
            return
        try:
            idx_pos = max(0, min(int(self.whatifIdxEdit.text()), len(df_f) - 1))
        except Exception:
            idx_pos = 0
        row = df_f.iloc[idx_pos]
        for k, ed in self.wf_edits.items():
            val = row.get(k)
            txt = "Unknown" if (pd.isna(val) and self.dt_by_col.get(k) == "Категориальный") else ("" if pd.isna(val) else str(val))
            ed.setText(txt)
        y_actual = row.get(self.target_col)
        if self._is_cls():
            self.whatifResLabel.setText(f"Строка #{idx_pos} | Истинный класс ({self.target_col}): {y_actual}")
        else:
            self.whatifResLabel.setText(f"Строка #{idx_pos} | Факт {self.target_col}: {float(y_actual):,.2f}")

    def run_whatif_predict(self):
        active = self._get_active_for_task_type()
        if not active or not os.path.isfile(active["model_path"]):
            QMessageBox.warning(self, "Модель не найдена", "Сначала обучите модель на вкладке «Модель».")
            return
        df_f = self._training_df()
        try:
            idx_pos = max(0, min(int(self.whatifIdxEdit.text()), len(df_f) - 1))
        except Exception:
            idx_pos = 0
        base_row = df_f.iloc[idx_pos].to_dict()
        for k, ed in self.wf_edits.items():
            txt = ed.text().strip()
            if self.dt_by_col.get(k) == "Числовой":
                if txt == "" or txt.lower() == "unknown":
                    base_row[k] = np.nan
                else:
                    try:
                        base_row[k] = float(txt.replace(",", "."))
                    except ValueError:
                        base_row[k] = np.nan
            else:
                base_row[k] = txt if txt != "" else "Unknown"

        thr = float(active.get("threshold_val") if active.get("threshold_val") is not None else 0.50)
        res = ml_engine.predict_single_row(active["model_path"], base_row, threshold=thr)
        if res["task_type"] == "Классификация":
            self.whatifResLabel.setText(
                f"Прогноз ({active['algo_ru'] or active['algo_name']}): класс «{res['pred_label']}» | "
                f"P(кл.1) = {res['prob_pos']:.4f} | порог t = {res['threshold']:.2f}"
            )
            sd = res.get("sigmoid_demo")
            if sd:
                terms_txt = "\n".join(
                    f"  • {fn}: x={xs:+.2f} × w={wv:+.3f} = {prod:+.3f}"
                    for fn, xs, wv, prod in sd["top_terms"]
                )
                self.sigmoidDetailsLabel.setText(
                    f"Ручная проверка сигмоиды (ЛР3 п. 5в):\n"
                    f"w0 = {sd['w0']:.4f} | z = w0 + w·x = {sd['z']:.4f}\n"
                    f"σ(z) = 1 / (1 + e⁻ᶻ) = {sd['sigma_z']:.5f}\n"
                    f"Топ-5 слагаемых:\n{terms_txt}"
                )
            else:
                self.sigmoidDetailsLabel.setText("Для древовидных моделей формула сигмоиды не применяется.")
        else:
            self.whatifResLabel.setText(f"Прогноз ({active['algo_name']}): {res['value']:,.2f}")

    def save_edited_summary(self):
        active = self._get_active_for_task_type()
        if not active:
            return
        txt = self.interpSummaryEdit.toPlainText().strip()
        feats, _ = self.db.load_interpretation(active["run_id"])
        self.db.save_interpretation(
            self.task_id, active["run_id"], feats, {"key_drivers": txt, "limitations": "", "final_summary": ""}
        )
        self._refresh_stage_badges()
        QMessageBox.information(self, "Сохранено", "Вывод по интерпретации сохранён в БД.")

    def _refresh_interp_table_only(self):
        active = self._get_active_for_task_type()
        if not active:
            fill_table_rows(self.interpTable, [])
            return
        if "Детальные" in self.interpViewCombo.currentText():
            try:
                dw = json.loads(active.get("detailed_weights_json") or "[]")
            except Exception:
                dw = []
            dw_sorted = sorted(dw, key=lambda x: abs(float(x[1])), reverse=True)
            setup_table(self.interpTable, ["#", "Закодированный признак", "Вес (w)", "|w|", "Влияние"], stretch_last=True)
            rows = [
                [
                    idx, fn, f"{float(wv):+.4f}", f"{abs(float(wv)):.4f}",
                    ("Повышает класс 1 (+)" if float(wv) > 0 else ("Понижает / класс 0 (-)" if float(wv) < 0 else "0"))
                    if self._is_cls() else ("+" if float(wv) > 0 else "-"),
                ]
                for idx, (fn, wv) in enumerate(dw_sorted, 1)
            ]
            fill_table_rows(self.interpTable, rows)
        else:
            feats, _ = self.db.load_interpretation(active["run_id"])
            setup_table(self.interpTable, ["#", "Признак", "Вид оценки", "Вес (коэф.)", "Perm. Imp.", "Направление"], stretch_last=True)
            rows = [
                [f["rank_order"], f["col_name"], f["eval_kind"], f"{f['weight_val']:.4f}", f"{f['perm_importance']:.4f}", f["impact_direction"]]
                for f in feats
            ]
            fill_table_rows(self.interpTable, rows)

    def _refresh_interp_tab(self):
        active = self._get_active_for_task_type()
        self.interpSummaryEdit.clear()
        if not active:
            fill_table_rows(self.interpTable, [])
            self._rebuild_whatif_fields([])
            return

        feats, summary = self.db.load_interpretation(active["run_id"])
        self._refresh_interp_table_only()
        self._rebuild_whatif_fields([f["col_name"] for f in feats])

        if summary:
            parts = [p for p in [summary.get("key_drivers"), summary.get("limitations"), summary.get("final_summary")] if p]
            self.interpSummaryEdit.setPlainText("\n\n".join(parts))

        if not self.last_top_effects and feats and os.path.isfile(active["model_path"]):
            try:
                bundle = joblib.load(active["model_path"])
                df_t = self._training_df()
                if bundle.get("task_type") == "Классификация":
                    lbl_map = {lbl: i for i, lbl in enumerate(bundle.get("classes") or ["0", "1"])}
                    raw_s = df_t[self.target_col].astype(str)
                    conv = pd.to_numeric(raw_s, errors="coerce")
                    if conv.notna().all() and (conv == conv.round()).all():
                        raw_s = conv.astype(int).astype(str)
                    y_arr = raw_s.map(lbl_map).fillna(0).to_numpy(dtype=float)
                else:
                    y_arr = df_t[self.target_col].astype(float).to_numpy()
                self.last_top_effects = ml_engine.compute_top_feature_effects(
                    bundle, df_t[bundle["features"]].copy(), y_arr, [x["col_name"] for x in feats[:3]]
                )
            except Exception:
                self.last_top_effects = []

        if feats:
            try:
                dw = json.loads(active.get("detailed_weights_json") or "[]")
            except Exception:
                dw = []
            self._plot_interp_charts(feats, dw, self.last_top_effects, active["algo_name"])

    def _plot_interp_charts(self, feats: list, detailed_weights: list, effects: list, algo_name: str):
        fig = Figure(figsize=(10.6, 5.4), dpi=95)
        ax_imp = fig.add_subplot(221)

        if self._is_cls() and algo_name == "LogisticRegression" and detailed_weights:
            top12 = sorted(detailed_weights, key=lambda x: abs(float(x[1])), reverse=True)[:12]
            top12.sort(key=lambda x: float(x[1]))
            names = [str(x[0]) for x in top12]
            vals = [float(x[1]) for x in top12]
            colors = [PALETTE["pos_red"] if v > 0 else PALETTE["neg_blue"] for v in vals]
            ax_imp.barh(names, vals, color=colors)
            ax_imp.axvline(0.0, color=PALETTE["heading"], linewidth=0.8)
            ax_imp.set_title("Топ-12 коэффициентов w (террак.=кл.1, сине-сер.=кл.0)", fontsize=8.5, color=PALETTE["heading"])
            ax_imp.set_xlabel("Значение коэффициента w")
            ax_imp.tick_params(axis="y", labelsize=7.5)
        else:
            top_f = list(reversed(feats[:10]))
            ax_imp.barh([x["col_name"] for x in top_f], [max(0.0, float(x["perm_importance"])) for x in top_f], color=PALETTE["accent"])
            metric_drop = "Снижение F1" if self._is_cls() else "Снижение R2"
            ax_imp.set_title(f"Топ-10 факторов ({algo_name})", fontsize=9, color=PALETTE["heading"])
            ax_imp.set_xlabel(metric_drop)
            ax_imp.tick_params(axis="y", labelsize=7.5)

        positions = [222, 223, 224]
        for idx, eff in enumerate(effects[:3]):
            ax = fig.add_subplot(positions[idx])
            x_pos = np.arange(len(eff["labels"]))
            lbl_a = "Доля кл.1" if self._is_cls() else "Факт ср."
            lbl_p = "Ср. P(кл.1)" if self._is_cls() else "Прогноз ср."
            ax.plot(x_pos, eff["y_actual_mean"], marker="o", label=lbl_a, color=PALETTE["slate"], linewidth=1.4)
            ax.plot(x_pos, eff["y_pred_mean"], marker="s", label=lbl_p, color=PALETTE["accent"], linewidth=1.6)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([lbl[:12] for lbl in eff["labels"]], rotation=22, fontsize=7)
            ax.set_title(f"Влияние: {eff['col_name']}", fontsize=9, color=PALETTE["heading"])
            ax.legend(fontsize=7)

        fig.tight_layout(pad=2.0, h_pad=2.6)
        embed_figure(self.interpPlotContainer, fig)
        return fig

    def _refresh_all_views_after_train(self):
        self._populate_cmp_tree()
        self._refresh_eval_tab()
        self._refresh_interp_tab()
        self._refresh_stage_badges()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())