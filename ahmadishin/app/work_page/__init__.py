"""Рабочая страница (пакет).

page.py          - каркас: инициализация, раскладка, графики
dataset_tab.py   - «Данные» и «ИАД»
prep_tab.py      - «Подготовка данных»
factors_tab.py   - «Факторы и гипотезы»
model_tab.py     - «Модель»
eval_tab.py      - «Оценка»
interpret_tab.py - «Интерпретация»
task_sync.py     - тип задачи и синхронизация контролов
constants.py     - константы и настройки
helpers.py       - помощники для таблиц
"""
from __future__ import annotations

from .constants import (
    ALGOS, ALGOS_SELECTABLE, BINARY_METRICS, CLS_ALGOS, CLS_ALGOS_SELECTABLE,
    CLS_METRICS, CORR_THRESHOLDS, CV_STRATEGIES, ENCODERS, FACTOR_CHECKS,
    FILL_STRATEGIES, METRICS, PER_CLASS_METRICS, SCALERS, STATUS_COL,
    STATUS_SHORT, STRONG_SHARE, TYPE_SHORT, WEAK_SHARE
)
from .helpers import (
    _is_leak, _clean_factors, _fill_table, _set_headers, _fit_columns,
    _balance_columns
)
from .page import WorkPage

