"""Мелкие помощники для таблиц и колонок."""
from __future__ import annotations

import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem
)

from ..core import plots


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
