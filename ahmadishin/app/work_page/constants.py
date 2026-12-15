"""Константы и настройки рабочей страницы."""
from __future__ import annotations

from ..core.ml import CLASS_MULTI_METRICS, CLASS_BINARY_METRICS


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
