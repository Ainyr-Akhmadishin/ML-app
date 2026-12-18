"""Подготовка данных: качество, пропуски, дубли, константы, откат изменений."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QMessageBox, QTableWidgetItem

from ..core import plots
from ..core.ml import (
    drop_high_corr, drop_low_variability, drop_empty_columns, fill_missing,
    high_corr_pairs, low_variability
)

from .helpers import _clean_factors
from .constants import TYPE_SHORT


class PrepTabMixin:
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
                if c == 5 and str(value) != "-":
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
        """None - все факторы, иначе отмеченные в таблице качества."""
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
        """Последнее действие - целиком, оно многострочное."""
        return self._prep_log[-1] if self._prep_log else ""

    def _on_prep_options_changed(self, *_args) -> None:
        """Пороги меняют пометки «будет удалён» в отчёте и дубли в факторах."""
        if self.state.df is not None and not self.state.df.empty:
            self._refresh_prep(redraw=False)
            self._fill_factors_table(self.state.df)

    def _on_quality_row_clicked(self, row: int, column: int) -> None:
        """Клик по ячейке показывает подходящий к ней график справа.

        «Проп.» - матрица пропусков, «r» - связь с целью,
        «Проблема» - график по типу найденной проблемы.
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

    def _push_prep_state(self, kind: str = "prep", tab: str = "eda") -> None:
        """Запоминает данные и состояние кодирования до действия.

        ``kind`` - что за действие («prep» - подготовка, «delete» - удаление
        факторов, «encoding» - кодирование), ``tab`` - этап, с которого оно
        сделано: «← Назад» откатывает только действия того этапа, на котором
        пользователь сейчас находится.
        """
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
            "kind": kind,
            "tab": tab,
        })
        if len(self._prep_history) > 20:
            self._prep_history.pop(0)

    def _restore_prep_snapshot(self, snapshot: dict) -> None:
        """Восстанавливает состояние данных из снимка истории."""
        self.state.df = snapshot["df"]
        self.state.factors = [f for f in snapshot["factors"]
                              if f in self.state.df.columns]
        self._factors_loaded = True
        self._encoded_groups = dict(snapshot["groups"])
        self._encoded_label = snapshot["label"]
        self._base_df = snapshot["base_df"]
        self._base_factors = list(snapshot["base_factors"])
        self._expanded_groups = set(snapshot["expanded"])
        self.refresh()

    def _last_action_on(self, tab: str, kinds: tuple[str, ...]) -> dict | None:
        """Последний снимок истории, сделанный на этапе ``tab``."""
        for snapshot in reversed(self._prep_history):
            if snapshot.get("tab") == tab and snapshot.get("kind") in kinds:
                return snapshot
        return None

    def _apply_prep_result(self, df: pd.DataFrame, message: str) -> None:
        if self.state.target and self.state.target not in df.columns:
            self._prep_history.pop()
            QMessageBox.warning(self, "Подготовка данных",
                                "Действие удалило целевую переменную - отменено.")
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
            QMessageBox.information(self, "Пропуски", "Пропусков нет - "
                                                      "обрабатывать нечего.")
            return
        if len(filled) == 0:
            self._prep_history.pop()
            QMessageBox.warning(self, "Пропуски",
                                "Все строки содержат пропуски - действие отменено.")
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
                                "признаках - действие отменено.")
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
        if snapshot.get("kind") == "encoding":
            # «Отменить кодирование» - отдельное действие: снимаем только
            # кодирование, не трогая удаления/подготовку.
            self.state.df = snapshot["df"]
            self._base_df = snapshot["base_df"]
            self._base_factors = list(snapshot["base_factors"])
        else:
            self._prep_log = self._prep_log[:-1]
        self._restore_prep_snapshot(snapshot)

    def undo_last_action(self, tab: str, kinds: tuple[str, ...]) -> bool:
        """Откатывает последнее действие этапа ``tab`` (если оно было).

        Снимок ищется с конца истории: действие могло быть сделано раньше
        других на соседнем этапе - тогда снимается именно оно, а более
        поздние чужие действия остаются.
        """
        for index in range(len(self._prep_history) - 1, -1, -1):
            snapshot = self._prep_history[index]
            if snapshot.get("tab") == tab and snapshot.get("kind") in kinds:
                del self._prep_history[index]
                if snapshot.get("kind") == "prep":
                    self._prep_log = self._prep_log[:-1]
                self._restore_prep_snapshot(snapshot)
                return True
        return False
