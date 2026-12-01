import inspect
import os
import sys
import time
import traceback
import warnings

import joblib
import matplotlib
try:
    matplotlib.use("Qt5Agg")
except Exception:
    pass
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns
from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QAbstractItemView, QFileDialog, QLabel, QLineEdit, QMessageBox, QTableWidgetItem

try:                                                # запуск внутри общего приложения
    from .db_manager import DatabaseManager
    from . import ml_engine
except ImportError:                                 # запуск как отдельной программы
    from db_manager import DatabaseManager
    import ml_engine


sns.set_theme(style="whitegrid")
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


def fill_table_rows(table: QtWidgets.QTableWidget, rows: list):
    table.setRowCount(len(rows))
    for r_i, row_vals in enumerate(rows):
        for c_i, val in enumerate(row_vals):
            table.setItem(r_i, c_i, QTableWidgetItem("" if val is None else str(val)))
    table.resizeColumnsToContents()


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


def save_figure_png(fig: Figure, prefix: str) -> str:
    return None


def _safe_swarmplot(sub: pd.DataFrame, x_col: str, y_col: str, ax):
    params = inspect.signature(sns.swarmplot).parameters
    kwargs = {"data": sub, "x": x_col, "y": y_col, "hue": x_col, "size": 3, "ax": ax}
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
        row_idx = items[0].row()
        cell = self.tablesListTable.item(row_idx, 0)
        if cell is None:
            return
        cols, rows = self.db.query_table_preview(cell.text(), limit=100)
        setup_table(self.tablePreviewWidget, cols, stretch_last=False)
        fill_table_rows(self.tablePreviewWidget, rows)


class TaskWindow(QtWidgets.QWidget):
    def __init__(self, db: DatabaseManager, task_id: int, df_raw: pd.DataFrame, feature_specs: list, on_close_cb=None):
        super().__init__()
        uic.loadUi(ui_path("task_window.ui"), self)
        self.db = db
        self.task_id = task_id
        self.task_info = self.db.get_task_info(task_id)
        self.target_col = self.task_info["target_col"]
        self.df_raw = df_raw
        self.feature_specs = feature_specs
        self.dt_by_col = {s["col_name"]: s["data_type"] for s in feature_specs}
        self.on_close_cb = on_close_cb

        self.last_top_effects = []
        self.last_cv_scores = {}
        self.wf_edits = {}

        self.setWindowTitle(f"{self.task_info['task_name']} — {self.task_info['assignee']}")
        self._init_ui_controls()
        self._connect_signals()
        self._load_initial_state()

    def closeEvent(self, event):
        if self.on_close_cb:
            self.on_close_cb()
        super().closeEvent(event)

    def _init_ui_controls(self):
        self.taskHeaderLabel.setText(
            f"{self.task_info['task_name']}   |   Исполнитель: {self.task_info['assignee']}   |   "
            f"Тип: {self.task_info['task_type_name']}   |   Целевой признак: {self.target_col}"
        )
        self.taskProblemLabel.setText(self.task_info["problem_statement"])

        # Вкладка 1: ИАД
        num_cols = [s["col_name"] for s in self.feature_specs if s["data_type"] in ("Числовой", "Бинарный")]
        self.fltColCombo.addItems([""] + num_cols)
        if "price_usd" in num_cols:
            self.fltColCombo.setCurrentText("price_usd")
            self.fltValEdit.setText("250")

        all_cols = [s["col_name"] for s in self.feature_specs]
        self.edaColCombo.addItems(all_cols)
        self.edaColCombo.setCurrentText(self.target_col)
        self.edaPlotTypeCombo.addItems([
            "Гистограмма и KDE",
            "Boxplot",
            "Countplot",
            "Scatterplot (против цели)",
            "Swarmplot (против цели)",
            "Матрица корреляций (Heatmap)",
        ])

        setup_table(
            self.edaTable,
            ["Признак", "Тип", "Заполн.", "Проп.%", "Уник.", "Мин / Мода", "Макс / N", "Среднее", "Мед. / Std", "Выбр.%"],
        )

        # Вкладка 2: Конструктор гипотез
        factor_cols = [c for c in all_cols if c != self.target_col]
        self.hypColCombo.addItems(factor_cols)
        default_fac = next((c for c in factor_cols if self.dt_by_col.get(c) != "Идентификатор"), factor_cols[0] if factor_cols else "")
        if default_fac:
            self.hypColCombo.setCurrentText(default_fac)

        self.hypKindCombo.addItems([
            "влияет прямо линейно",
            "влияет обратно линейно",
            "влияет нелинейно",
            "влияет по группам категорий",
            "не влияет (H0)",
        ])
        self.hypTargetCombo.addItems(all_cols)
        self.hypTargetCombo.setCurrentText(self.target_col)

        setup_table(
            self.hypTable,
            ["Вкл", "Фактор", "Гипотеза (словами)", "Критерий", "Статистика", "p-value", "N", "Вид зависимости", "Значимость", "Вывод"],
        )
        setup_table(self.aggTable, ["Группа / значение", "Кол-во", "Среднее", "Медиана"], stretch_last=True)

        # Вкладка 3: Модель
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

        setup_table(self.cmpTable, ["ID", "Алгоритм", "Доли (Tr/Val/Te)", "Размеры выборок", "log1p", "Test R2", "Test RMSE", "Test MAE", "Сек"])

        # Вкладка 4: Оценка
        setup_table(self.evalRunsTable, ["Активна", "ID", "Алгоритм", "Предобработка", "Размеры выборок", "Test R2", "Test RMSE", "Test MAE"])
        setup_table(self.metricsTable, ["Метрика", "Выборка", "Значение", "ДИ нижн. / CV min", "ДИ верхн. / CV max", "Повт. бутстрапа"])
        setup_table(self.predsTable, ["ID объекта", "Строка CSV", "Выборка", "Факт Y", "Прогноз Y^", "Остаток"])

        # Вкладка 5: Интерпретация
        setup_table(self.interpTable, ["#", "Признак", "Вид оценки", "Вес (коэф.)", "Perm. Imp.", "Направление"], stretch_last=True)

    def _connect_signals(self):
        # ИАД
        self.chkCap99.stateChanged.connect(self._on_filter_change)
        self.fltColCombo.currentTextChanged.connect(lambda _: self._on_filter_change())
        self.btnPlotEda.clicked.connect(self.plot_eda_feature)
        self.edaColCombo.currentTextChanged.connect(lambda _: self.plot_eda_feature())
        self.edaPlotTypeCombo.currentTextChanged.connect(lambda _: self.plot_eda_feature())
        self.edaTable.itemSelectionChanged.connect(self._on_eda_row_select)
        self.btnRunEda.clicked.connect(self.run_eda_and_save)

        # Гипотезы
        self.hypColCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypKindCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.hypTargetCombo.currentTextChanged.connect(self._on_hyp_builder_change)
        self.btnSaveHyp.clicked.connect(self.save_manual_hypothesis)
        self.btnRunHyp.clicked.connect(self.run_hypotheses_and_save)
        self.btnToggleFactor.clicked.connect(self.toggle_selected_factor)
        self.hypTable.itemSelectionChanged.connect(self._on_hyp_row_select)
        self.hypTable.itemDoubleClicked.connect(lambda _: self.toggle_selected_factor())

        # Модель
        self.btnRefreshFeats.clicked.connect(self._sync_selected_features_to_model_tab)
        self.valPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.testPctCombo.currentTextChanged.connect(lambda _: self._update_split_preview_labels())
        self.algoCombo.currentTextChanged.connect(self._on_algo_change)
        self.btnTrainSingle.clicked.connect(self.run_train_single)
        self.btnCompareAll.clicked.connect(self.run_compare_all)

        # Оценка
        self.btnActivateRun.clicked.connect(self.activate_selected_run)
        self.btnRefreshEval.clicked.connect(lambda: self._refresh_eval_tab(save_plot=False))
        self.btnShowMetricsDict.clicked.connect(self.show_metrics_dictionary)

        # Интерпретация
        self.btnLoadTemplate.clicked.connect(self.load_whatif_template)
        self.btnPredictWhatIf.clicked.connect(self.run_whatif_predict)
        self.btnSaveSummary.clicked.connect(self.save_edited_summary)

    def _refresh_stage_badges(self):
        stages = self.db.get_task_stages(self.task_id)
        txt = "   |   ".join(
            f"{st['stage_order']}. {st['stage_name']}: {'выполнен' if st['status'] == 'Выполнен' else 'не выполнен'}"
            for st in stages
        )
        self.stageStatusLabel.setText(txt)

    def _get_working_df(self) -> pd.DataFrame:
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
        self._update_split_preview_labels()
        self.plot_eda_feature()

    #  ИАД 
    def run_eda_and_save(self):
        df_f = self._get_working_df()
        stats_list = ml_engine.compute_eda_stats(df_f, self.feature_specs)
        fdesc = self._get_filter_desc()
        self.db.save_eda_stats(stats_list, fdesc, task_id=self.task_id)
        self._populate_eda_table(stats_list, len(df_f), fdesc)
        fig = self.plot_eda_feature()
        if fig is not None:
            pname = self.edaPlotTypeCombo.currentText()
            ptype = "Heatmap" if "Heatmap" in pname else ("Boxplot" if "Boxplot" in pname else ("Countplot" if "Countplot" in pname else "Гистограмма и KDE"))
            fpath = save_figure_png(fig, f"eda_t{self.task_id}")
            self.db.save_plot_artifact(self.task_id, None, ptype, 1, f"ИАД ({pname}): {self.edaColCombo.currentText()}", fpath)
        self._refresh_stage_badges()
        self.statusBarLabel.setText("Этап 1 (ИАД) сохранён в БД.")

    def _populate_eda_table(self, stats_list: list, n_rows: int, fdesc: str):
        n_cols = self.df_raw.shape[1] - (1 if "_db_obj_id" in self.df_raw.columns else 0)
        self.edaInfoLabel.setText(f"Исходно строк: {len(self.df_raw)}  |  После фильтра ({fdesc}): {n_rows} строк  |  Столбцов: {n_cols}")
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
                self.plot_eda_feature()

    def plot_eda_feature(self):
        df_f = self._get_working_df()
        ptype = self.edaPlotTypeCombo.currentText()
        col = self.edaColCombo.currentText()
        fig = Figure(figsize=(5.6, 4.2), dpi=95)
        ax = fig.add_subplot(111)

        if "Heatmap" in ptype:
            corr = ml_engine.compute_corr_matrix(df_f, self.feature_specs)
            if corr.empty:
                ax.text(0.5, 0.5, "Недостаточно числовых столбцов", ha="center", va="center")
            else:
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
                ax.set_title("Матрица корреляций числовых признаков", fontsize=10)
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
                sns.histplot(plot_vals, kde=True, bins=30, ax=ax, color="#2563eb")
                ax.set_title(f"Гистограмма и плотность: {col}", fontsize=10)
            else:
                ax.text(0.5, 0.5, f"{col} не числовой — выберите Countplot или Swarmplot", ha="center", va="center")
        elif ptype == "Boxplot":
            if pd.api.types.is_numeric_dtype(ser):
                sns.boxplot(x=ser.astype(float), ax=ax, color="#60a5fa")
                ax.set_title(f"Boxplot (выбросы): {col}", fontsize=10)
            else:
                ax.text(0.5, 0.5, f"{col} не числовой — Boxplot не применим", ha="center", va="center")
        elif ptype == "Countplot":
            top_cats = ser.astype(str).value_counts().nlargest(8).index
            sub_s = ser.astype(str)[ser.astype(str).isin(top_cats)]
            sns.countplot(x=sub_s, order=top_cats, ax=ax, color="#2563eb")
            ax.set_title(f"Countplot (топ-{len(top_cats)}): {col}", fontsize=10)
            ax.tick_params(axis="x", rotation=22, labelsize=8)
        elif ptype.startswith("Scatterplot"):
            sub = df_f[[col, self.target_col]].dropna().copy()
            if col == self.target_col:
                sub = pd.DataFrame({col: ser, self.target_col: ser})
            if pd.api.types.is_numeric_dtype(sub[col]):
                if len(sub) > 2500:
                    sub = sub.sample(n=2500, random_state=42)
                sns.scatterplot(data=sub, x=col, y=self.target_col, alpha=0.45, ax=ax, color="#2563eb", s=20)
                ax.set_title(f"Scatterplot: {self.target_col} от {col}", fontsize=10)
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
                ax.set_title(f"Swarmplot (топ-5, n<=300): {self.target_col} от {col}", fontsize=10)
                ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.edaPlotContainer, fig)
        return fig

    # ГИПОТЕЗЫ 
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
            QMessageBox.warning(self, "Пустая гипотеза", "Выберите фактор и впишите формулировку гипотезы словами.")
            return
        self.db.save_manual_hypothesis(self.task_id, col, htxt, ctxt)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        self.statusBarLabel.setText(f"Гипотеза по фактору «{col}» сохранена в БД.")

    def run_hypotheses_and_save(self):
        df_f = self._get_working_df()
        existing_rows = self.db.load_hypotheses(self.task_id)
        existing_map = {h["col_name"]: h for h in existing_rows} if existing_rows else None
        hyps = ml_engine.compute_hypotheses(df_f, self.target_col, self.feature_specs, existing_hyps=existing_map)
        self.db.save_hypotheses(self.task_id, hyps)
        self._populate_hyp_table(self.db.load_hypotheses(self.task_id))
        fig = self.plot_factor_dependency()
        if fig is not None:
            col = self.hypColCombo.currentText()
            ptype = "Scatterplot" if self.dt_by_col.get(col) == "Числовой" else "Swarmplot"
            fpath = save_figure_png(fig, f"hyp_t{self.task_id}")
            self.db.save_plot_artifact(self.task_id, None, ptype, 2, f"Зависимость {self.target_col} от {col}", fpath)
        self._sync_selected_features_to_model_tab()
        self._refresh_stage_badges()
        self.statusBarLabel.setText("Этап 2 (Факторы и гипотезы) сохранён в БД.")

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
            c_col = self.hypTable.item(r, 1)
            c_hyp = self.hypTable.item(r, 2)
            c_conc = self.hypTable.item(r, 9)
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
        c_state = self.hypTable.item(r, 0)
        c_col = self.hypTable.item(r, 1)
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

    def plot_factor_dependency(self):
        col = self.hypColCombo.currentText()
        y_col = self.hypTargetCombo.currentText() or self.target_col
        df_f = self._get_working_df()
        if col not in df_f.columns or y_col not in df_f.columns:
            return None

        if col == y_col:
            fill_table_rows(self.aggTable, [])
            fig = Figure(figsize=(5.5, 3.0), dpi=95)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Фактор 1 и Фактор 2 совпадают", ha="center", va="center")
            embed_figure(self.hypPlotContainer, fig)
            return fig

        agg = ml_engine.compute_group_aggregation(df_f, col, y_col, top_n=10)
        fill_table_rows(self.aggTable, [[str(row["Группа"]), int(row["Количество"]), row["Среднее"], row["Медиана"]] for _, row in agg.iterrows()])

        fig = Figure(figsize=(5.5, 3.0), dpi=95)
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
            sns.scatterplot(data=sub, x=col, y=y_col, alpha=0.45, ax=ax, color="#2563eb", s=22)
            ax.set_title(f"Scatterplot: {y_col} от {col}", fontsize=10)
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
                ax.set_title(f"Swarmplot (n<=300, топ-5): {y_col} от {col}", fontsize=10)
            else:
                sns.countplot(data=sub, x=col, ax=ax, color="#2563eb")
                ax.set_title(f"Частоты: {col}", fontsize=10)
            ax.tick_params(axis="x", rotation=18, labelsize=8)

        fig.tight_layout()
        embed_figure(self.hypPlotContainer, fig)
        return fig

    # -------------------- МОДЕЛЬ --------------------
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
        self.modFeatsLabel.setText(f"({len(feats)} шт.): {', '.join(feats)}")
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
        self.statusBarLabel.setText("Идёт обучение модели...")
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
            self._write_model_log(run_id, res)
            self._refresh_all_views_after_train(save_plots=True)
            self.statusBarLabel.setText(f"Модель #{run_id} ({res['algo_name']}) обучена.")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка обучения", str(e))
            self.statusBarLabel.setText("Ошибка обучения.")

    def run_compare_all(self):
        self.statusBarLabel.setText("Обучение и сравнение 4 моделей...")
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
            self._write_model_log(best_run_id, best_res, note="По итогам сравнения выбрана лучшая модель по Test R2.")
            self._refresh_all_views_after_train(save_plots=True)
            self.statusBarLabel.setText(f"Сравнение завершено. Активна модель #{best_run_id}: {best_res['algo_name']}.")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка сравнения", str(e))
            self.statusBarLabel.setText("Ошибка обучения.")

    def _write_model_log(self, run_id: int, res: dict, note: str = ""):
        lines = [
            f"Обучение #{run_id}: {res['algo_name']} | Время: {res['train_time_sec']} сек",
            f"Выборки ({res['split_pct_desc']}): {res['split_sizes_desc']}",
            f"Масштабирование: {res['scaler_name']} | Кодирование: {res['encoder_name']} | log1p: {res['use_log_target']}",
            f"Файл модели: {res['model_path']}",
            "",
            f"--- Отображение весов после обучения ({res['eval_kind']}) ---",
        ]
        if res.get("intercept_val") is not None:
            lines.append(f"Свободный член (intercept): {res['intercept_val']:.4f}")
        for fname, w in res.get("detailed_weights", [])[:25]:
            lines.append(f"  {fname}: {w:+.5f}")
        if len(res.get("detailed_weights", [])) > 25:
            lines.append(f"  ... и ещё {len(res['detailed_weights']) - 25} весов (см. вкладку Интерпретация)")
        if note:
            lines.append("\n" + note)
        self.modelLogEdit.setPlainText("\n".join(lines))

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

    # -------------------- ОЦЕНКА --------------------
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
            fill_table_rows(self.metricsTable, [])
            fill_table_rows(self.predsTable, [])
            return

        run_id = active["run_id"]
        m_rows = [
            [
                m["metric_name"], m["split_part"],
                f"{m['value']:.4f}" if m["value"] is not None else "-",
                f"{m['ci_low']:.4f}" if m["ci_low"] is not None else "-",
                f"{m['ci_high']:.4f}" if m["ci_high"] is not None else "-",
                m["boot_repeats"] if m.get("boot_repeats") else "-",
            ]
            for m in self.db.load_metric_values(run_id)
        ]
        fill_table_rows(self.metricsTable, m_rows)

        test_preds = self.db.load_predictions(run_id, split_part="Test")
        p_rows = [[p["obj_id"], p["row_index"], p["split_part"], f"{p['y_actual']:.2f}", f"{p['y_pred']:.2f}", f"{p['residual']:.2f}"] for p in test_preds[:150]]
        fill_table_rows(self.predsTable, p_rows)

        if test_preds:
            fig = self._plot_eval_diagnostics(active, test_preds)
            if save_plot and fig is not None:
                fpath = save_figure_png(fig, f"eval_r{run_id}")
                self.db.save_plot_artifact(self.task_id, run_id, "Диагностика модели", 4, f"Оценка #{run_id}", fpath)

    def _plot_eval_diagnostics(self, active_run: dict, test_preds: list):
        y_a = np.array([p["y_actual"] for p in test_preds], dtype=float)
        y_p = np.array([p["y_pred"] for p in test_preds], dtype=float)
        res = np.array([p["residual"] for p in test_preds], dtype=float)

        fig = Figure(figsize=(11.2, 3.1), dpi=95)
        ax1, ax2, ax3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)

        ax1.scatter(y_a, y_p, alpha=0.45, s=16, color="#2563eb")
        lo, hi = min(y_a.min(), y_p.min()), max(y_a.max(), y_p.max())
        ax1.plot([lo, hi], [lo, hi], "r--", linewidth=1.3, label="Идеал y=x")
        ax1.set_title(f"Факт vs Прогноз (Test)\n{active_run['algo_name']} | R2={active_run['test_r2']:.3f}", fontsize=9)
        ax1.set_xlabel("Факт Y")
        ax1.set_ylabel("Прогноз Y^")
        ax1.legend(fontsize=8)

        ax2.scatter(y_p, res, alpha=0.45, s=16, color="#0d9488")
        ax2.axhline(0.0, color="red", linestyle="--", linewidth=1.2)
        ax2.set_title("Остатки (Y - Y^) от прогноза", fontsize=9)
        ax2.set_xlabel("Прогноз Y^")
        ax2.set_ylabel("Остаток")

        if self.last_cv_scores and "R2" in self.last_cv_scores:
            folds = list(range(1, len(self.last_cv_scores["R2"]) + 1))
            vals = self.last_cv_scores["R2"]
            ax3.bar(folds, vals, color="#4f46e5")
            ax3.axhline(np.mean(vals), color="red", linestyle="--", label=f"Среднее={np.mean(vals):.3f}")
            ax3.set_title("R2 по фолдам кросс-валидации", fontsize=9)
            ax3.set_xlabel("Номер фолда")
            ax3.set_ylabel("R2")
            ax3.legend(fontsize=8)
        else:
            sns.histplot(res, bins=30, kde=True, ax=ax3, color="#4f46e5")
            ax3.set_title("Распределение остатков (Test)", fontsize=9)
            ax3.set_xlabel("Ошибка (Y - Y^)")

        fig.tight_layout()
        embed_figure(self.evalPlotContainer, fig)
        return fig

    # -------------------- ИНТЕРПРЕТАЦИЯ --------------------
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
        self.whatifResLabel.setText(f"Строка #{idx_pos} | Факт {self.target_col}: {row.get(self.target_col):.2f}")

    def run_whatif_predict(self):
        active = self.db.get_active_model_run(self.task_id)
        if not active or not os.path.isfile(active["model_path"]):
            QMessageBox.warning(self, "Модель не найдена", "Сначала обучите модель во вкладке «Модель».")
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
            fig = self._plot_interp_charts(feats, self.last_top_effects, active["algo_name"])
            if save_plot and fig is not None:
                fpath = save_figure_png(fig, f"interp_r{active['run_id']}")
                self.db.save_plot_artifact(self.task_id, active["run_id"], "Важность признаков", 5, f"Интерпретация #{active['run_id']}", fpath)

    def _plot_interp_charts(self, feats: list, effects: list, algo_name: str):
        n_eff = len(effects)
        fig = Figure(figsize=(11.4, 3.0), dpi=95)
        ax_imp = fig.add_subplot(1, 1 + max(n_eff, 1), 1)
        top_f = list(reversed(feats[:10]))
        ax_imp.barh([x["col_name"] for x in top_f], [max(0.0, float(x["perm_importance"])) for x in top_f], color="#2563eb")
        ax_imp.set_title(f"Топ-10 факторов (Perm. Imp.)\n{algo_name}", fontsize=9)
        ax_imp.set_xlabel("Снижение R2")
        ax_imp.tick_params(axis="y", labelsize=8)

        for i, eff in enumerate(effects, start=2):
            ax = fig.add_subplot(1, 1 + n_eff, i)
            x_pos = np.arange(len(eff["labels"]))
            ax.plot(x_pos, eff["y_actual_mean"], marker="o", label="Факт ср.", color="#64748b", linewidth=1.3)
            ax.plot(x_pos, eff["y_pred_mean"], marker="s", label="Прогноз ср.", color="#dc2626", linewidth=1.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([lbl[:11] for lbl in eff["labels"]], rotation=28, fontsize=7)
            ax.set_title(f"Влияние: {eff['col_name']}", fontsize=9)
            if i == 2:
                ax.legend(fontsize=7)

        fig.tight_layout()
        embed_figure(self.interpPlotContainer, fig)
        return fig

    def _refresh_all_views_after_train(self, save_plots: bool = False):
        self._populate_cmp_tree()
        self._refresh_eval_tab(save_plot=save_plots)
        self._refresh_interp_tab(save_plot=save_plots)
        self._refresh_stage_badges()

    def _load_initial_state(self):
        self._refresh_stage_badges()
        fdesc = self._get_filter_desc()
        eda_saved = self.db.load_eda_stats(fdesc)
        df_f = self._get_working_df()
        if eda_saved:
            self._populate_eda_table(eda_saved, len(df_f), fdesc)
        else:
            self.edaInfoLabel.setText(f"Строк после фильтра ({fdesc}): {len(df_f)}. Нажмите «Рассчитать ИАД и сохранить в БД».")
        self.plot_eda_feature()

        hyps_saved = self.db.load_hypotheses(self.task_id)
        if hyps_saved:
            self._populate_hyp_table(hyps_saved)
        self._compose_hypothesis_text()
        self.plot_factor_dependency()
        self._sync_selected_features_to_model_tab()
        self._populate_cmp_tree()
        self._refresh_eval_tab()
        self._refresh_interp_tab()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, db_path: str | None = None):
        super().__init__()
        uic.loadUi(ui_path("main_window.ui"), self)
        self.db = DatabaseManager(db_path or os.path.join(BASE_DIR, "ml_app.db"))
        self.df_raw = None
        self.feature_specs = []
        self.child_windows = []

        setup_table(self.featuresTable, ["N", "Имя столбца", "Авто-тип данных", "Уникальных", "Доля пропусков"], stretch_last=True)
        setup_table(self.previewTable, [], stretch_last=False)

        self.btnLoadCsv.clicked.connect(self.load_from_dialog)
        self.btnSaveDesc.clicked.connect(self.save_ds_description)
        self.btnViewDb.clicked.connect(self.open_db_viewer)
        self.btnOpenTask1.clicked.connect(lambda: self.open_task_form(1))
        self.btnOpenTask2.clicked.connect(lambda: self.open_task_form(2))

        self._auto_init_data()

    def _auto_init_data(self):
        if self.db.has_dataset():
            self.df_raw = self.db.load_dataset_df()
            self.feature_specs = self.db.get_features_metadata()
        else:
            local_csv = ml_engine.find_local_csv()
            if local_csv:
                try:
                    self._load_csv_into_db(local_csv)
                except Exception:
                    self.df_raw = None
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
        self.feature_specs = self.db.get_features_metadata()

    def load_from_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV-файл датасета", BASE_DIR, "CSV files (*.csv);;All files (*.*)")
        if not path:
            return
        try:
            self.dsInfoLabel.setText("Чтение CSV и сохранение в базу данных SQLite...")
            QtWidgets.QApplication.processEvents()
            self._load_csv_into_db(path)
            self.refresh_main_view()
            QMessageBox.information(self, "Готово", f"Загружено строк: {len(self.df_raw)}, столбцов: {self.df_raw.shape[1]}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка загрузки", str(e))
            self.refresh_main_view()

    def save_ds_description(self):
        if not self.db.has_dataset():
            return
        self.db.update_dataset_description(self.dsNameEdit.text().strip(), self.dsDescEdit.toPlainText().strip())
        QMessageBox.information(self, "Сохранено", "Название и описание датасета сохранены в БД.")

    def open_db_viewer(self):
        w = DBViewerWindow(self.db)
        w.show()
        self.child_windows.append(w)

    def refresh_main_view(self):
        ds = self.db.get_dataset_info()
        if ds:
            self.dsNameEdit.setText(ds.get("name", ""))
            self.dsDescEdit.setPlainText(ds.get("description_topic", ""))
            self.dsInfoLabel.setText(
                f"Файл: {ds.get('source_file', '')} (разделитель '{ds.get('delimiter', ',')}')   |   "
                f"Размерность: {ds.get('raw_row_count', 0)} строк x {ds.get('feature_count', 0)} столбцов"
            )
        else:
            self.dsInfoLabel.setText("Датасет не загружен. Нажмите «Загрузить датасет (CSV)...».")

        num_cols = [f["col_name"] for f in self.feature_specs if f["data_type"] in ("Числовой", "Бинарный")]
        self.t1TargetCombo.clear()
        self.t2TargetCombo.clear()
        self.t1TargetCombo.addItems(num_cols)
        self.t2TargetCombo.addItems(num_cols)

        t1_info, t2_info = self.db.get_task_info(1), self.db.get_task_info(2)
        if t1_info:
            self.t1UserEdit.setText(t1_info.get("assignee", "Ахмадишин А.А."))
            self.t1TargetCombo.setCurrentText(t1_info.get("target_col", ""))
        if t2_info:
            self.t2UserEdit.setText(t2_info.get("assignee", "Мусина А.Р."))
            self.t2TargetCombo.setCurrentText(t2_info.get("target_col", ""))

        for tid, lbl in [(1, self.t1StatusLabel), (2, self.t2StatusLabel)]:
            stages = self.db.get_task_stages(tid)
            if not stages:
                lbl.setText("Этапы: -")
                continue
            done_cnt = sum(1 for s in stages if s["status"] == "Выполнен")
            details = ", ".join(f"{s['stage_order']}.{s['stage_name']}: {'+' if s['status'] == 'Выполнен' else '-'}" for s in stages)
            lbl.setText(f"Этапы ({done_cnt}/5): {details}")

        fill_table_rows(self.featuresTable, [[f["col_index"], f["col_name"], f["data_type"], f["unique_count"], f"{f['missing_pct']:.1f}%"] for f in self.feature_specs])

        if self.df_raw is not None and not self.df_raw.empty:
            cols = [c for c in self.df_raw.columns[:14] if c != "_db_obj_id"]
            setup_table(self.previewTable, cols, stretch_last=False)
            fill_table_rows(self.previewTable, [["" if pd.isna(row[c]) else str(row[c])[:40] for c in cols] for _, row in self.df_raw.head(100).iterrows()])

    def open_task_form(self, task_id: int):
        if self.df_raw is None or self.df_raw.empty:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите CSV-файл датасета на главной форме.")
            return
        tcol = self.t1TargetCombo.currentText() if task_id == 1 else self.t2TargetCombo.currentText()
        user = (self.t1UserEdit.text() if task_id == 1 else self.t2UserEdit.text()).strip() or f"Участник {task_id}"
        if not tcol:
            QMessageBox.warning(self, "Целевой признак", "Выберите целевой числовой столбец для задачи.")
            return
        self.db.update_task_config(task_id, tcol, user)
        self.refresh_main_view()
        w = TaskWindow(self.db, task_id, self.df_raw, self.feature_specs, on_close_cb=self.refresh_main_view)
        w.show()
        self.child_windows.append(w)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())