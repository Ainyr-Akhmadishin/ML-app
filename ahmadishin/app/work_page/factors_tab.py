"""Вкладка «Факторы и гипотезы»: отбор признаков, кодирование, гипотезы."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics
from PyQt5.QtWidgets import QHeaderView, QMessageBox, QTableWidgetItem

from ..core.ml import auto_factors, detect_kind, encode_factors, factor_profile

from .helpers import _is_leak, _clean_factors
from .constants import FACTOR_CHECKS, STATUS_COL, STATUS_SHORT, TYPE_SHORT


class FactorsTabMixin:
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
        self.lbl_factors_table.setText("Доступные признаки - отбор автоматический"
                                       if checked else "Доступные признаки")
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
                                    "Ни один фактор не отмечен - удалять нечего.")
            return
        names = ", ".join(chosen[:20]) + (" …" if len(chosen) > 20 else "")
        answer = QMessageBox.question(
            self, "Удалить выбранные",
            f"Удалить из данных отмеченных столбцов: {len(chosen)}?\n\n{names}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self._push_prep_state(kind="delete", tab="factors")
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

        # Снимок до кодирования: «← Назад» с «Факторов» вернёт данные и
        # факторы к этому состоянию так же, как «Отменить кодирование».
        self._push_prep_state(kind="encoding", tab="factors")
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
        """Кнопка «Отменить кодирование»: возврат к состоянию до кодирования."""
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
                             else "-")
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
        """Чек-лист гипотез на вкладке «Интерпретация»."""
        table = self.tbl_interp_hypotheses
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
            other_item = self.tbl_interp_hypotheses.item(row, other)
            if other_item is not None:
                other_item.setCheckState(Qt.Unchecked)
            self._loading_hypotheses = False
        record["verdict"] = verdict
        self.state.db.set_hypothesis_verdict(record["id"], verdict)
        status = self.tbl_hypotheses.item(row, 2)
        if status is not None:
            status.setText(verdict or "не проверена")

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
