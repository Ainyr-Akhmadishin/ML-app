from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import (KFold, StratifiedKFold,
                                     train_test_split)
from sklearn.preprocessing import (LabelEncoder, MinMaxScaler, RobustScaler,
                                   StandardScaler)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MIN_CORR = 0.1
MIN_OMEGA = 0.02
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_CONF = 0.95
IMBALANCE_RATIO = 2.0
THRESHOLD_MAX_POINTS = 7
MAX_CLASS_TARGET_VALUES = 20
CLASS_RATE_METRICS = ("Accuracy", "Precision", "Recall", "F1",
                      "Precision (macro)", "Precision (weighted)",
                      "Recall (macro)", "Recall (weighted)",
                      "F1 (macro)", "F1 (weighted)")
CLASS_COUNT_METRICS = ("TP", "FP", "TN", "FN")
CLASS_METRICS = CLASS_RATE_METRICS + CLASS_COUNT_METRICS
# Набор для бинарной задачи: macro/weighted совпадают по смыслу с обычными.
CLASS_BINARY_METRICS = ("Accuracy", "Precision", "Recall", "F1",
                        "TP", "FP", "TN", "FN")
# Набор для многокласса: precision/recall/f1 в двух усреднениях.
CLASS_MULTI_METRICS = ("Accuracy", "Precision (macro)", "Precision (weighted)",
                       "Recall (macro)", "Recall (weighted)",
                       "F1 (macro)", "F1 (weighted)",
                       "Coverage", "TP", "FP", "TN", "FN")
LEAK_KEYWORDS = ("value_price_usd", "sale_price_usd", "child_min_price",
                 "child_max_price", "child_count")


def coerce_numeric(series: pd.Series, threshold: float = 0.9) -> pd.Series:
    """Текстовый столбец, почти целиком состоящий из чисел, приводим к числу."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    converted = pd.to_numeric(series, errors="coerce")
    share = converted.notna().sum() / max(1, series.notna().sum())
    return converted if share >= threshold else series


def as_text(series: pd.Series, na: str = "пропуск") -> pd.Series:
    """Строковое представление без пропусков.

    В pandas 3.0 `.astype(str)` оставляет NaN как float, из-за чего
    `sorted(series.unique())` падает на смеси float и str.
    """
    return series.fillna(na).astype(str)


def describe(df: pd.DataFrame) -> pd.DataFrame:
    numeric = {}
    for col in df.columns:
        coerced = coerce_numeric(df[col])
        if pd.api.types.is_numeric_dtype(coerced):
            numeric[str(col)] = coerced
    if not numeric:
        return pd.DataFrame()
    num = pd.DataFrame(numeric)
    out = pd.DataFrame({
        "Признак": num.columns,
        "Число наблюдений": num.notna().sum().to_numpy(),
        "Пропуски, %": (num.isna().mean() * 100).round(2).to_numpy(),
        "Минимум": num.min().round(3).to_numpy(),
        "Максимум": num.max().round(3).to_numpy(),
        "Среднее": num.mean().round(3).to_numpy(),
        "Медиана": num.median().round(3).to_numpy(),
        "Стд. отклонение": num.std().round(3).to_numpy(),
    })
    out["Коэф. вариации, %"] = (num.std() / num.mean().abs().replace(0, np.nan) * 100).round(2).to_numpy()
    return out


def correlations(df: pd.DataFrame, target: str, factors: list[str]) -> pd.DataFrame:
    """Корреляция Пирсона факторов с целевой переменной."""
    rows = []
    y = pd.to_numeric(df[target], errors="coerce")
    for col in factors:
        x = coerce_numeric(df[col])
        if not pd.api.types.is_numeric_dtype(x):
            rows.append({"Признак": col, "Корреляция с целью": None})
            continue
        pair = pd.concat([x, y], axis=1).dropna()
        if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2:
            r = np.nan
        else:
            r = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        rows.append({"Признак": col, "Корреляция с целью": None if pd.isna(r) else round(float(r), 4)})
    out = pd.DataFrame(rows)
    order = pd.to_numeric(out["Корреляция с целью"], errors="coerce").abs()
    return out.reindex(order.sort_values(ascending=False).index).reset_index(drop=True)


def detect_kind(series: pd.Series) -> str:
    return ("Числовой" if pd.api.types.is_numeric_dtype(coerce_numeric(series))
            else "Категориальный")


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Делит столбцы на числовые и категориальные (без цели и утечек)."""
    numeric: list[str] = []
    categorical: list[str] = []
    for col in df.columns:
        name = str(col)
        if any(k in name.lower() for k in LEAK_KEYWORDS):
            continue
        if detect_kind(df[col]) == "Числовой":
            numeric.append(name)
        else:
            categorical.append(name)
    return numeric, categorical


def target_columns(df: pd.DataFrame, task: str) -> list[str]:
    """Кандидаты в цель по типу задачи.

    Регрессия - числовые столбцы. Классификация - категориальные, а также
    числовые с малым числом уникальных значений (бинарные 0/1 и подобные).
    """
    numeric, categorical = split_columns(df)
    if task == "Регрессия":
        return numeric
    low_cardinality = [c for c in numeric
                       if df[c].nunique(dropna=True) <= MAX_CLASS_TARGET_VALUES]
    return categorical + low_cardinality


def task_kind(df: pd.DataFrame, target: str) -> str:
    """Тип задачи по цели: классификация, если категориальная или мало значений."""
    if target not in df.columns:
        return "Регрессия"
    if detect_kind(df[target]) != "Числовой":
        return "Классификация"
    return "Классификация" if df[target].nunique(dropna=True) <= 20 else "Регрессия"


def suggest_criterion(series: pd.Series) -> str:
    if detect_kind(series) == "Числовой":
        return "Корреляция Пирсона"
    return "Критерий Стьюдента" if series.nunique(dropna=True) == 2 else "Критерий Фишера"


def validate_pair(df: pd.DataFrame, factor: str, criterion: str) -> None:
    numeric = detect_kind(df[factor]) == "Числовой"
    if numeric and criterion != "Корреляция Пирсона":
        raise ValueError("Для числового фактора используется корреляция Пирсона.")
    if not numeric and criterion == "Корреляция Пирсона":
        raise ValueError("Для категориального фактора выберите критерий "
                         "Стьюдента или Фишера.")
    if not numeric and criterion == "Критерий Стьюдента" \
            and df[factor].nunique(dropna=True) != 2:
        raise ValueError("Критерий Стьюдента применим только к двум категориям - "
                         "выберите критерий Фишера.")


def check_factor(df: pd.DataFrame, factor: str, target: str, criterion: str) -> dict:
    """Проверка связи фактора с целью выбранным критерием."""
    y = pd.to_numeric(df[target], errors="coerce")
    validate_pair(df, factor, criterion)

    if detect_kind(df[factor]) == "Числовой":
        x = coerce_numeric(df[factor])
        pair = pd.concat([x, y], axis=1).dropna()
        if len(pair) < 3:
            raise ValueError("Слишком мало наблюдений для проверки.")
        if pair.iloc[:, 0].nunique() < 2:
            raise ValueError("Фактор не меняется - связь проверить нельзя.")
        r, p = stats.pearsonr(pair.iloc[:, 0].to_numpy(dtype=float),
                              pair.iloc[:, 1].to_numpy(dtype=float))
        return {"stat": float(r), "p_value": float(p)}

    frame = pd.DataFrame({"g": df[factor].astype(object).where(
        df[factor].notna(), other=None), "y": y}).dropna()
    groups = [g["y"].to_numpy(dtype=float) for _, g in frame.groupby("g") if len(g) >= 2]
    if len(groups) < 2:
        raise ValueError("Нужно хотя бы две категории с данными.")

    if criterion == "Критерий Стьюдента":
        if len(groups) != 2:
            raise ValueError("Критерий Стьюдента применим только к двум категориям.")
        stat, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
    else:
        stat, p = stats.f_oneway(*groups)

    return {"stat": float(stat), "p_value": float(p)}


SCALERS = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
}

ALGORITHMS = {
    "Линейная регрессия": LinearRegression,
    "Дерево решений": DecisionTreeRegressor,
    "Логистическая регрессия": LogisticRegression,
    "Дерево классификации": DecisionTreeClassifier,
}

CLASSIFICATION_ALGOS = ("Логистическая регрессия", "Дерево классификации")


def tree_kwargs(params: dict | None) -> dict:
    """Параметры остановки дерева; 0 означает «без ограничения»."""
    if not params:
        return {}
    depth = int(params.get("max_depth", 0) or 0)
    leaves = int(params.get("max_leaf_nodes", 0) or 0)
    return {
        "max_depth": None if depth <= 0 else depth,
        "min_samples_split": max(2, int(params.get("min_samples_split", 2) or 2)),
        "min_samples_leaf": max(1, int(params.get("min_samples_leaf", 1) or 1)),
        "max_leaf_nodes": None if leaves <= 0 else leaves,
    }


def association_strength(series: pd.Series, y: pd.Series,
                         max_groups: int = 20) -> tuple[float | None, float | None]:
    """Корреляционное отношение η и ω² для категориального фактора.

    Связь считается на той же группировке, что и кодирование: редкие
    категории сводятся в «прочее». Так столбцы-идентификаторы с тысячами
    уникальных значений не получают фиктивно высокий η.
    """
    text = as_text(series)
    if text.nunique() > max_groups:
        top = text.value_counts().head(max_groups).index
        text = text.where(text.isin(top), other="прочее")
    part = pd.DataFrame({"g": text, "y": y}).dropna()
    n = len(part)
    k = int(part["g"].nunique())
    if k < 2 or n < 10:
        return None, None
    overall = float(part["y"].mean())
    ss_total = float(((part["y"] - overall) ** 2).sum())
    if ss_total <= 0:
        return None, None
    stats_by_group = part.groupby("g")["y"].agg(["mean", "count"])
    ss_between = float((stats_by_group["count"]
                        * (stats_by_group["mean"] - overall) ** 2).sum())
    eta = float(np.sqrt(max(0.0, ss_between / ss_total)))
    df_within = n - k
    if df_within <= 0:
        return eta, None
    ms_within = (ss_total - ss_between) / df_within
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    return eta, float(omega2)


def factor_profile(df: pd.DataFrame, target: str, columns: list[str],
                   corr_threshold: float = 0.9) -> pd.DataFrame:
    """Характеристики факторов: тип, уникальные, связь с целью и дубли."""
    raw_target = df[target] if target in df.columns else None
    categorical_target = (raw_target is not None
                          and not pd.api.types.is_numeric_dtype(
                              coerce_numeric(raw_target)))
    y = (pd.to_numeric(raw_target, errors="coerce")
         if raw_target is not None and not categorical_target else None)
    # Для категориальной цели связь считаем через η/ω², а не корреляцию.
    y_codes = None
    if categorical_target:
        codes = pd.factorize(raw_target)[0]
        y_codes = pd.Series(codes, index=df.index).where(raw_target.notna())
    rows = []
    numeric = {}

    for col in columns:
        series = df[col]
        coerced = coerce_numeric(series)
        is_numeric = pd.api.types.is_numeric_dtype(coerced)
        unique = int(coerced.nunique(dropna=True))

        r = None
        eta = None
        omega2 = None
        if y is not None:
            if is_numeric:
                pair = pd.concat([coerced, y], axis=1).dropna()
                if len(pair) >= 3 and pair.iloc[:, 0].nunique() > 1:
                    value = pair.iloc[:, 0].corr(pair.iloc[:, 1])
                    if not pd.isna(value):
                        r = float(value)
            else:
                eta, omega2 = association_strength(series, y)
        elif y_codes is not None:
            if is_numeric:
                # Группировка - класс цели, значение - числовой фактор.
                eta, omega2 = association_strength(as_text(raw_target), coerced)
            else:
                eta, omega2 = association_strength(series, y_codes)
            if eta is not None:
                r = float(eta)

        rows.append({
            "Признак": str(col),
            "Тип": "Числовой" if is_numeric else "Категориальный",
            "Проп., %": round(float(series.isna().mean() * 100), 1),
            "Уникальных": unique,
            "r с целью": round(r, 4) if r is not None else (
                round(eta, 4) if eta is not None else None),
            "ω²": None if omega2 is None else round(omega2, 4),
        })
        if is_numeric:
            numeric[str(col)] = (coerced, r, unique)

    status: dict[str, str] = {}
    partner: dict[str, str] = {}
    partner_r: dict[str, float] = {}
    for name, (_values, _r, unique) in numeric.items():
        if unique < 2:
            status[name] = "постоянный"

    names = [n for n, (_v, _r, u) in numeric.items() if u >= 2]
    if len(names) >= 2:
        frame = pd.DataFrame({n: numeric[n][0] for n in names})
        corr = frame.corr().abs()
        pairs = []
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                value = corr.loc[left, right]
                if not pd.isna(value) and value >= corr_threshold:
                    pairs.append((float(value), left, right))
        pairs.sort(key=lambda item: item[0], reverse=True)

        dropped: set[str] = set()
        for _value, left, right in pairs:
            if left in dropped or right in dropped:
                continue
            r_left = abs(numeric[left][1]) if numeric[left][1] is not None else -1.0
            r_right = abs(numeric[right][1]) if numeric[right][1] is not None else -1.0
            drop, keep = (right, left) if r_left >= r_right else (left, right)
            dropped.add(drop)
            status[drop] = "дубль"
            partner[drop] = keep
            partner_r[drop] = _value

    for row in rows:
        row["Статус"] = status.get(row["Признак"], "")
        row["Дубль"] = partner.get(row["Признак"], "")
        row["r дубля"] = partner_r.get(row["Признак"])

    return pd.DataFrame(rows, columns=["Признак", "Тип", "Проп., %", "Уникальных",
                                       "r с целью", "ω²", "Статус", "Дубль", "r дубля"])


def numeric_candidate(series: pd.Series, threshold: float = 0.9) -> pd.Series | None:
    """Числовой ряд, если большая часть значений приводится к числу.

    Текст «1 234,5» тоже распознаётся: убираем пробелы, запятую меняем
    на точку. Если числом является меньше `threshold` непустых значений
    (например, колонка с «Unknown»), возвращаем None - это категория.
    """
    filled = int(series.notna().sum())
    if not filled:
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    direct = pd.to_numeric(series, errors="coerce")
    if int(direct.notna().sum()) / filled >= threshold:
        return direct
    text = series.astype("string").str.strip()
    text = text.str.replace("\u00a0", "", regex=False).str.replace(" ", "", regex=False)
    text = text.str.replace(",", ".", regex=False)
    alt = pd.to_numeric(text, errors="coerce")
    if int(alt.notna().sum()) / filled >= threshold:
        return alt
    return None


def variability(series: pd.Series) -> float | None:
    """Изменчивость признака на шкале 0…1 (None - значений нет).

    Числовые: 4·var/(max−min)² - доля разброса относительно диапазона.
    Категориальные: нормированная примесь Джини (1−Σpᵢ²)·k/(k−1).
    Для двух категорий обе формулы совпадают, поэтому порог общий.
    """
    values = series.dropna()
    if values.empty:
        return None

    numeric = numeric_candidate(series)
    is_numeric = numeric is not None and (
        pd.api.types.is_numeric_dtype(series)
        or pd.to_numeric(values, errors="coerce").notna().all())

    if is_numeric:
        numbers = numeric.dropna().astype(float)
        if numbers.empty or numbers.nunique() <= 1:
            return 0.0
        span = float(numbers.max() - numbers.min())
        if span <= 0:
            return 0.0
        score = 4.0 * float(numbers.var(ddof=0)) / (span ** 2)
        return max(0.0, min(1.0, score))

    counts = values.astype(str).value_counts()
    total = float(counts.sum())
    k = int(len(counts))
    if k <= 1:
        return 0.0
    shares = counts.to_numpy(dtype=float) / total
    gini = 1.0 - float((shares ** 2).sum())
    return max(0.0, min(1.0, gini * k / (k - 1)))


VARIANCE_THRESHOLDS = ("0", "0.001", "0.01", "0.05")
MISSING_SHARE_THRESHOLDS = ("20", "30", "40", "50", "60", "70", "80", "90")


def low_variability(df: pd.DataFrame, threshold: float = 0.0,
                    skip: list[str] | None = None) -> list[tuple[str, float | None]]:
    """Столбцы с изменчивостью ниже порога (по возрастанию значения)."""
    skipped = {str(c) for c in (skip or [])}
    found = []
    for col in df.columns:
        if str(col) in skipped:
            continue
        score = variability(df[col])
        if score is None:
            found.append((str(col), None))
        elif score < threshold or (threshold <= 0 and score <= 0):
            found.append((str(col), score))
    return sorted(found, key=lambda item: -1.0 if item[1] is None else item[1])


def drop_low_variability(df: pd.DataFrame, threshold: float = 0.0,
                         skip: list[str] | None = None
                         ) -> tuple[pd.DataFrame, list[str]]:
    """Удаляет столбцы с изменчивостью ниже порога.

    При пороге 0 остаются только постоянные и полностью пустые столбцы.
    """
    dropped = [name for name, _score in low_variability(df, threshold, skip)]
    return df.drop(columns=dropped, errors="ignore"), dropped


def empty_columns(df: pd.DataFrame, threshold: float = 50.0,
                  columns: list[str] | None = None,
                  skip: list[str] | None = None) -> list[tuple[str, float]]:
    """Столбцы, доля пропусков которых не ниже порога (в %).

    Возвращает пары (имя, доля пропусков в %), по убыванию доли.
    """
    skipped = {str(c) for c in (skip or [])}
    used = [c for c in (columns if columns is not None else df.columns)
            if c in df.columns and str(c) not in skipped]
    found = []
    for col in used:
        share = float(df[col].isna().mean() * 100.0)
        if share >= threshold:
            found.append((str(col), share))
    return sorted(found, key=lambda item: -item[1])


def drop_empty_columns(df: pd.DataFrame, threshold: float = 50.0,
                       columns: list[str] | None = None,
                       skip: list[str] | None = None
                       ) -> tuple[pd.DataFrame, list[tuple[str, float]]]:
    """Удаляет столбцы, в которых пропусков не меньше порога (в %)."""
    dropped = empty_columns(df, threshold, columns, skip)
    return df.drop(columns=[name for name, _share in dropped],
                   errors="ignore"), dropped



def high_corr_pairs(df: pd.DataFrame, threshold: float = 0.9,
                    columns: list[str] | None = None) -> pd.DataFrame:
    """Пары числовых столбцов с |r| не ниже порога."""
    fields = ["Признак A", "Признак B", "r"]
    numeric = {}
    for col in (columns or df.columns):
        if col not in df.columns:
            continue
        values = numeric_candidate(df[col])
        if values is not None:
            numeric[str(col)] = values.astype(float)
    names = list(numeric)
    if len(names) < 2:
        return pd.DataFrame(columns=fields)
    corr = pd.DataFrame(numeric).corr().abs()
    rows = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            value = corr.loc[left, right]
            if not pd.isna(value) and value >= threshold:
                rows.append({"Признак A": left, "Признак B": right,
                             "r": round(float(value), 4)})
    if not rows:
        return pd.DataFrame(columns=fields)
    return pd.DataFrame(rows, columns=fields).sort_values(
        "r", ascending=False).reset_index(drop=True)


def duplicate_losers(df: pd.DataFrame, threshold: float = 0.9,
                     target: str = "") -> dict[str, str]:
    """Какие столбцы будут удалены при «Убрать дубли» и на что они похожи.

    Логика та же, что в drop_high_corr: из пары остаётся столбец сильнее
    связанный с целью (или сама цель).
    """
    pairs = high_corr_pairs(df, threshold)
    if target in df.columns:
        y = pd.to_numeric(df[target], errors="coerce")
    else:
        y = None

    def strength(name: str) -> float:
        if y is None:
            return 0.0
        values = numeric_candidate(df[name])
        if values is None:
            return 0.0
        pair = pd.concat([values, y], axis=1).dropna()
        if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2:
            return 0.0
        value = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        return 0.0 if pd.isna(value) else abs(float(value))

    removed: set[str] = set()
    losers: dict[str, str] = {}
    for _, row in pairs.iterrows():
        left, right = row["Признак A"], row["Признак B"]
        if left in removed or right in removed:
            continue
        if left == target:
            loser, winner = right, left
        elif right == target:
            loser, winner = left, right
        else:
            keep_left = strength(left) >= strength(right)
            loser, winner = (right, left) if keep_left else (left, right)
        removed.add(loser)
        losers[loser] = winner
    return losers


def quality_report(df: pd.DataFrame, threshold: float = 0.9,
                   target: str = "",
                   var_threshold: float = 0.0) -> pd.DataFrame:
    """Сводка проблем по каждому столбцу: пропуски, изменчивость, дубли."""
    pairs = high_corr_pairs(df, threshold)
    partner: dict[str, str] = {}
    pair_r: dict[str, float] = {}
    for _, row in pairs.iterrows():
        partner.setdefault(row["Признак A"], row["Признак B"])
        partner.setdefault(row["Признак B"], row["Признак A"])
        pair_r.setdefault(row["Признак A"], float(row["r"]))
        pair_r.setdefault(row["Признак B"], float(row["r"]))
    losers = duplicate_losers(df, threshold, target)

    rows = []
    total = max(1, len(df))
    for col in df.columns:
        name = str(col)
        series = df[col]
        missing = int(series.isna().sum())
        numeric = numeric_candidate(series)
        score = variability(series)

        if score is None:
            spread = "- все значения пусты"
        elif score < var_threshold or (var_threshold <= 0 and score <= 0):
            spread = f"{score:.3f} -> удалить"
        elif score < 0.001:
            spread = f"{score:.3f} постоянный"
        elif score < 0.05:
            spread = f"{score:.3f} мало меняется"
        else:
            spread = f"{score:.3f} меняется"

        problems = []
        if missing:
            note = ""
            if target and name == str(target):
                note = " - целевая, не заполняется"
            problems.append(f"пропуски: {missing}{note}")
        if name in partner:
            link = f"дублирует «{partner[name]}», r = {pair_r[name]:.2f}"
            problems.append(link + (" - будет удалён" if name in losers
                                    else " - останется"))

        rows.append({
            "Признак": name,
            "Тип": "Числовой" if numeric is not None else "Категориальный",
            "Пропуски": (f"{missing} · {missing / total * 100:.0f}%"
                         if missing else "0"),
            "Уник": int(series.nunique(dropna=True)),
            "Изменчивость": spread,
            "Проблема": "; ".join(problems) if problems else "-",
        })
    return pd.DataFrame(rows, columns=["Признак", "Тип", "Пропуски",
                                       "Уник", "Изменчивость", "Проблема"])


def fill_missing(df: pd.DataFrame, how: str,
                 columns: list[str] | None = None,
                 skip: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Заполняет пропуски выбранной стратегией. Возвращает данные и журнал."""
    out = df.copy()
    skip_set = {str(c) for c in (skip or [])}
    used = [c for c in (columns or out.columns)
            if c in out.columns and str(c) not in skip_set]
    log: list[str] = []

    if how.startswith("Удалить строки"):
        before = len(out)
        if not used:
            return out, []
        filled = out.dropna(subset=used)
        removed = before - len(filled)
        if not removed:
            return out, []
        return filled, [f"Удалено строк с пропусками в выбранных признаках "
                        f"({len(used)}): {removed}"]

    for col in used:
        series = out[col]
        missing = int(series.isna().sum())
        if not missing:
            continue
        filled_values = series.dropna()
        numeric = None
        if pd.api.types.is_numeric_dtype(series):
            numeric = series.astype(float)
        elif len(filled_values) and pd.to_numeric(
                filled_values, errors="coerce").notna().all():
            numeric = pd.to_numeric(series, errors="coerce")

        strategy = how
        if how == "Авто (медиана / мода)":
            strategy = "Медиана" if numeric is not None else "Отдельная категория"
        if strategy in ("Среднее", "Медиана") and numeric is None:
            strategy = "Мода"

        if strategy == "Среднее":
            value = float(numeric.mean())
            out[col] = numeric.fillna(value)
            log.append(f"{col}: {missing} -> среднее {value:.4g}")
        elif strategy == "Медиана":
            value = float(numeric.median())
            out[col] = numeric.fillna(value)
            log.append(f"{col}: {missing} -> медиана {value:.4g}")
        elif strategy == "Ноль":
            if numeric is not None:
                out[col] = numeric.fillna(0.0)
                log.append(f"{col}: {missing} -> 0")
            else:
                out[col] = series.astype("string").fillna("0").astype(object)
                log.append(f"{col}: {missing} -> категория «0»")
        elif strategy == "Мода":
            modes = series.mode(dropna=True)
            value = modes.iloc[0] if len(modes) else "пропуск"
            out[col] = series.where(series.notna(), value)
            log.append(f"{col}: {missing} -> мода «{value}»")
        else:
            if numeric is not None:
                value = float(numeric.median())
                out[col] = numeric.fillna(value)
                log.append(f"{col}: {missing} -> медиана {value:.4g}")
            else:
                out[col] = series.astype("string").fillna("пропуск").astype(object)
                log.append(f"{col}: {missing} -> категория «пропуск»")

    skipped = [c for c in (skip or []) if c in out.columns]
    if skipped:
        left = int(out[skipped].isna().sum().sum())
        if left:
            log.append(f"целевая переменная не заполняется - пропусков в ней: {left}")
    return out, log


def drop_high_corr(df: pd.DataFrame, threshold: float = 0.9,
                   target: str = "") -> tuple[pd.DataFrame, list[str]]:
    """Удаляет по одному столбцу из каждой сильно коррелирующей пары.

    При заданной цели оставляем тот столбец, который сильнее связан с ней.
    """
    losers = duplicate_losers(df, threshold, target)
    dropped = list(losers)
    return df.drop(columns=dropped, errors="ignore"), dropped


def auto_factors(df: pd.DataFrame, target: str, factors: list[str],
                 corr_threshold: float = 0.9) -> list[str]:
    """Автоподбор факторов, связанных с целью.

    Числовые проверяются по |r| Пирсона, категориальные - по ω²
    (с поправкой на число категорий, чтобы отсечь ID-подобные столбцы).
    """
    profile = factor_profile(df, target, factors, corr_threshold)
    kept = []
    for _, row in profile.iterrows():
        if row["Статус"] or row["r с целью"] is None:
            continue
        if str(row["Тип"]) == "Числовой":
            if abs(float(row["r с целью"])) >= MIN_CORR:
                kept.append(row["Признак"])
        else:
            omega2 = row["ω²"]
            if omega2 is not None and float(omega2) >= MIN_OMEGA:
                kept.append(row["Признак"])
    return kept


def factor_importance(coefs: pd.DataFrame, columns: list[str],
                      signed: bool = True) -> pd.DataFrame:
    """Суммарный вклад коэффициентов или важности по исходным факторам.

    После One-Hot и Target один фактор даёт десятки колонок
    (brand_name_Shiseido, brand_name_X, ...). Если считать вклад по ним,
    сильный категориальный фактор теряется среди dummy-столбцов. Поэтому
    каждая колонка относится к самому длинному имени из columns, за
    которым следует «_», и вклады суммируются.
    """
    fields = ["Фактор", "Вклад, %", "Коэффициент", "Направление"]
    if coefs is None or len(coefs) == 0:
        return pd.DataFrame(columns=fields)

    known = {str(c) for c in columns}
    ordered = sorted(known, key=len, reverse=True)

    rows = []
    has_share = "Вклад, %" in coefs.columns
    for _, row in coefs.iterrows():
        feature = str(row["Фактор"])
        source = feature
        if feature not in known:
            source = next((c for c in ordered if feature.startswith(c + "_")), feature)
        share = float(row["Вклад, %"]) if has_share else 0.0
        rows.append({
            "Фактор": source,
            "Коэффициент": float(row["Коэффициент"]),
            "Вклад, %": 0.0 if np.isnan(share) else share,
        })

    frame = pd.DataFrame(rows)
    positive = frame["Коэффициент"] > 0
    negative = frame["Коэффициент"] < 0
    grouped = pd.DataFrame({
        "Вклад, %": frame["Вклад, %"].groupby(frame["Фактор"]).sum().round(2),
        "Коэффициент": frame["Коэффициент"].groupby(frame["Фактор"]).sum(),
        "Модуль": frame["Коэффициент"].abs().groupby(frame["Фактор"]).sum(),
        "Плюс": positive.groupby(frame["Фактор"]).sum().astype(int),
        "Минус": negative.groupby(frame["Фактор"]).sum().astype(int),
    }).reset_index()
    if grouped["Вклад, %"].abs().sum() < 1e-12:
        total = grouped["Модуль"].sum() or 1.0
        grouped["Вклад, %"] = (grouped["Модуль"] / total * 100).round(2)
    grouped["Направление"] = np.select(
        [(grouped["Плюс"] == 0) & (grouped["Минус"] == 0),
         grouped["Минус"] == 0,
         grouped["Плюс"] == 0],
        ["не влияет", "повышает", "снижает"],
        default="по-разному")
    if not signed:
        grouped["Направление"] = "-"
    grouped = grouped.sort_values("Вклад, %", ascending=False)
    return grouped[fields].reset_index(drop=True)


MAX_CATEGORIES = 20
TARGET_SMOOTHING = 10.0


def encode_factors(df: pd.DataFrame, factors: list[str], encoder: str,
                   target: str = "") -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Кодирует факторы и возвращает данные вместе с группами новых столбцов."""
    categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]
    y = pd.to_numeric(df[target], errors="coerce") if target in df.columns else None
    if encoder == "Target" and y is None:
        encoder = "Ordinal"
    encoded, _means, _fallback, _cats, _tops, _encoders = _encode(
        df, factors, categorical, encoder, y)

    groups: dict[str, list[str]] = {}
    ordered = sorted(factors, key=len, reverse=True)
    for column in encoded.columns:
        source = column
        if column not in factors:
            source = next((f for f in ordered if column.startswith(f + "_")), column)
        groups.setdefault(source, []).append(column)
    return encoded, groups


def _category_means(series: pd.Series, y: pd.Series) -> pd.Series:
    """Среднее цели по категории со сглаживанием к общему среднему."""
    values = np.asarray(y, dtype=float)
    frame = pd.DataFrame({"g": as_text(series, na="пропуск"), "y": values})
    stats = frame.groupby("g")["y"].agg(["sum", "count"])
    global_mean = float(np.nanmean(values)) if len(values) else 0.0
    smoothed = ((stats["sum"] + TARGET_SMOOTHING * global_mean)
                / (stats["count"] + TARGET_SMOOTHING))
    return smoothed


def _binary_columns(codes: np.ndarray, width: int) -> dict[str, np.ndarray]:
    """Раскладывает номер категории в битовые колонки."""
    out = {}
    for bit in range(width):
        out[bit] = ((codes.astype(int) >> bit) & 1).astype(float)
    return out


def _encode(df: pd.DataFrame, factors: list[str], categorical: list[str],
            encoder: str, y_fit: pd.Series | None = None,
            means: dict[str, pd.Series] | None = None,
            fallback: float | None = None,
            categories: dict[str, list[str]] | None = None,
            tops: dict[str, list[str]] | None = None,
            encoders: dict[str, str] | None = None
            ) -> tuple[pd.DataFrame, dict[str, pd.Series], float,
                       dict[str, list[str]], dict[str, list[str]],
                       dict[str, str]]:
    """Кодирует факторы; при Target-кодировании средние берутся из обучающей части.

    Возвращает также состояние кодирования (means/fallback/categories/tops/
    encoders), чтобы повторить преобразование на новых данных.
    """
    parts = {}
    fitted: dict[str, pd.Series] = {}
    fitted_categories: dict[str, list[str]] = {}
    fitted_tops: dict[str, list[str]] = {}
    fitted_encoders: dict[str, str] = {}

    if fallback is None:
        fallback = float(np.nanmean(y_fit.to_numpy(dtype=float))) if y_fit is not None else 0.0

    for col in factors:
        if col not in categorical:
            parts[col] = coerce_numeric(df[col]).astype(float).to_numpy()

    for col in factors:
        if col not in categorical:
            continue
        series = as_text(df[col])
        if encoders and col in encoders:
            encoder_here = encoders[col]
        elif encoder == "Target" and series.nunique() > MAX_CATEGORIES:
            encoder_here = "Ordinal"
        else:
            encoder_here = encoder
        fitted_encoders[col] = encoder_here

        if encoder_here == "Ordinal":
            order = (categories or {}).get(col)
            if order is None:
                order = sorted(series.unique())
                fitted_categories[col] = order
            positions = {name: i for i, name in enumerate(order)}
            parts[col] = series.map(positions).fillna(-1.0).astype(float).to_numpy()
        elif encoder_here == "Target":
            table = (means or {}).get(col)
            if table is None:
                table = _category_means(series, y_fit)
                fitted[col] = table
            parts[col] = series.map(table).fillna(fallback).astype(float).to_numpy()
        elif encoder_here == "Бинарное":
            order = (categories or {}).get(col)
            if order is None:
                order = sorted(series.unique())
                fitted_categories[col] = order
            positions = {name: i for i, name in enumerate(order)}
            codes = series.map(positions).fillna(-1).to_numpy()
            width = max(1, int(np.ceil(np.log2(max(2, len(order))))))
            for bit, values in _binary_columns(codes, width).items():
                parts[f"{col}_бит{bit}"] = values
        else:
            top = (tops or {}).get(col)
            if top is None:
                top = list(series.value_counts().head(MAX_CATEGORIES).index)
                fitted_tops[col] = top
            # Набор категорий фиксируем по train: иначе на одной строке
            # get_dummies построит колонки только для её значений и все
            # остальные dummy-столбцы получат нули.
            order = [str(v) for v in top]
            grouped = series.where(series.isin(top), other="прочее")
            categorical_values = pd.Categorical(
                grouped, categories=[*order, "прочее"])
            dummies = pd.get_dummies(categorical_values, prefix=col,
                                     drop_first=True, dtype=float)
            for name in dummies.columns:
                parts[name] = dummies[name].to_numpy()

    return (pd.DataFrame(parts), fitted, fallback, fitted_categories,
            fitted_tops, fitted_encoders)


def _fit_pipeline(frames: dict[str, pd.DataFrame], y_train: pd.Series,
                  factors: list[str], categorical: list[str], encoder: str,
                  scaler_name: str, algo: str,
                  tree_params: dict | None = None,
                  balanced: bool = False):
    """Кодирует все части по статистикам train, масштабирует и обучает модель."""
    (X_train_enc, means, fallback, cats, tops,
     encoders) = _encode(frames["train"], factors, categorical, encoder, y_train)
    encoded = {}
    for name, frame in frames.items():
        if name == "train":
            continue
        part, _, _, _, _, _ = _encode(frame, factors, categorical, encoder, None,
                                      means, fallback, cats, tops, encoders)
        encoded[name] = part.reindex(columns=X_train_enc.columns, fill_value=0.0)

    keep = [c for c in X_train_enc.columns if X_train_enc[c].std(ddof=0) > 0]
    if not keep:
        raise ValueError("После кодирования не осталось признаков.")

    X_train_enc = X_train_enc[keep].fillna(0.0)
    matrices = {"train": X_train_enc.to_numpy()}
    for name, frame in encoded.items():
        matrices[name] = frame[keep].fillna(0.0).to_numpy()

    scaler_cls = SCALERS.get(scaler_name)
    scaler = None if scaler_cls is None else scaler_cls()
    if scaler is not None:
        matrices["train"] = scaler.fit_transform(matrices["train"])
        for name in encoded:
            matrices[name] = scaler.transform(matrices[name])

    algo_cls = ALGORITHMS.get(algo, LinearRegression)
    kwargs = (tree_kwargs(tree_params)
              if algo in ("Дерево решений", "Дерево классификации") else {})
    # Взвешивание классов: редким классам больший вес. Работает только для
    # классификаторов, которые поддерживают class_weight (логистика и дерево).
    if balanced and algo in CLASSIFICATION_ALGOS:
        kwargs["class_weight"] = "balanced"
    model = algo_cls(**kwargs)
    model.fit(matrices["train"], y_train.to_numpy(dtype=float))

    # Всё, что нужно повторить предсказание на новых данных, кроме самой модели:
    # порядок факторов, состояние кодирования, список колонок и скейлер.
    artifact = {
        "model": model,
        "scaler": scaler,
        "scaler_name": scaler_name,
        "algo": algo,
        "tree_params": tree_params,
        "factors": list(factors),
        "categorical": list(categorical),
        "encoder": encoder,
        "keep": list(keep),
        "means": {k: v.to_dict() for k, v in means.items()},
        "fallback": float(fallback),
        "categories": {k: list(v) for k, v in cats.items()},
        "tops": {k: list(v) for k, v in tops.items()},
        "encoders": dict(encoders),
    }
    return model, keep, matrices, artifact


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R²": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
    }


CLASS_SUMMARY_METRICS = ("Accuracy", "Precision", "Recall", "F1")


def class_mode(values) -> str:
    """Бинарная или многоклассовая классификация по числу классов."""
    series = pd.Series(values).dropna().astype(str)
    return "Бинарная" if series.nunique() <= 2 else "Многоклассовая"


def class_balance(values) -> dict:
    """Проверка дисбаланса классов: частоты, доли, отношение, флаг."""
    series = pd.Series(values).dropna().astype(str)
    counts = series.value_counts()
    total = int(counts.sum()) or 1
    shares = {str(k): float(v) / total for k, v in counts.items()}
    if len(counts) <= 1:
        return {"counts": {str(k): int(v) for k, v in counts.items()},
                "shares": shares, "ratio": 1.0, "imbalanced": False}
    majority = float(counts.max())
    minority = float(counts.min())
    ratio = majority / minority if minority else float("inf")
    return {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "shares": shares,
        "ratio": ratio,
        "imbalanced": ratio >= IMBALANCE_RATIO,
    }


def _class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   labels: list | None = None,
                   binary: bool = True) -> dict[str, float]:
    """Метрики классификации: Accuracy, Precision, Recall, F1, TP/FP/TN/FN.

    Для бинарной задачи Precision/Recall/F1 считаются по положительному
    классу (второму в отсортированном списке). Для многоклассовой добавляются
    два усреднения: macro (среднее по классам, все классы равноправны) и
    weighted (среднее с весом числа объектов класса).
    TP/FP/TN/FN для многоклассовой задачи - micro-суммы по всем классам.
    Предсказания -1 (объект ниже порога уверенности) исключаются: метрики
    считаются по объектам, для которых модель дала прогноз.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    total = len(yt)
    keep = yp >= 0
    if not keep.all():
        yt, yp = yt[keep], yp[keep]
    if len(yt) == 0:
        out = {name: 0.0 for name in CLASS_METRICS}
        out["Coverage"] = 0.0
        return out
    out: dict[str, float] = {}
    if binary:
        known = [0, 1]
        precision = precision_score(yt, yp, pos_label=1, average="binary",
                                    labels=known, zero_division=0)
        recall = recall_score(yt, yp, pos_label=1, average="binary",
                              labels=known, zero_division=0)
        f1 = f1_score(yt, yp, pos_label=1, average="binary", labels=known,
                      zero_division=0)
        out = {
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1),
            "Precision (macro)": float(precision),
            "Recall (macro)": float(recall),
            "Precision (weighted)": float(precision),
            "Recall (weighted)": float(recall),
            # В бинаре macro/weighted и обычные F1 совпадают по определению.
            "F1 (macro)": float(f1),
            "F1 (weighted)": float(f1),
        }
    else:
        precision = precision_score(yt, yp, average="macro", zero_division=0)
        recall = recall_score(yt, yp, average="macro", zero_division=0)
        f1 = f1_score(yt, yp, average="macro", zero_division=0)
        precision_w = precision_score(yt, yp, average="weighted", zero_division=0)
        recall_w = recall_score(yt, yp, average="weighted", zero_division=0)
        f1_w = f1_score(yt, yp, average="weighted", zero_division=0)
        out = {
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1),
            "Precision (macro)": float(precision),
            "Recall (macro)": float(recall),
            "Precision (weighted)": float(precision_w),
            "Recall (weighted)": float(recall_w),
            "F1 (macro)": float(f1),
            "F1 (weighted)": float(f1_w),
        }

    try:
        matrix = confusion_matrix(yt, yp, labels=[0, 1] if binary else None)
    except ValueError:
        matrix = np.zeros((1, 1), dtype=int)
    if binary and matrix.shape == (2, 2):
        tn, fp, fn, tp = matrix.ravel()
        tp, fp, tn, fn = int(tp), int(fp), int(tn), int(fn)
    else:
        n_samples = int(matrix.sum())
        classes = max(int(matrix.shape[0]), 1)
        tp = int(np.trace(matrix))
        fp = int(n_samples - tp)
        fn = int(n_samples - tp)
        # Micro по K бинарным one-vs-rest: TN = NK - TP - FP - FN.
        tn = int(classes * n_samples - tp - fp - fn)

    out.update({
        "Accuracy": float(accuracy_score(yt, yp)),
        "Coverage": float(len(yt) / total) if total else 0.0,
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    })
    return out


def class_predictions(proba: np.ndarray, threshold: float = 0.5,
                      binary: bool = True) -> np.ndarray:
    """Классы по вероятностям.

    Бинарная задача - порог по вероятности положительного класса.
    Многоклассовая - argmax; объекты с максимальной вероятностью ниже порога
    получают -1 («отказ от прогноза»), т.е. порог задаёт требуемую уверенность.
    """
    values = np.asarray(proba, dtype=float)
    if binary and values.ndim == 2 and values.shape[1] >= 2:
        return (values[:, 1] >= float(threshold)).astype(int)
    if values.ndim == 2:
        best = np.argmax(values, axis=1).astype(int)
        confident = values.max(axis=1) >= float(threshold)
        return np.where(confident, best, -1).astype(int)
    return (values >= float(threshold)).astype(int)


def ovr_confusion(predictions: list[dict], classes: list[str],
                  label_index: int) -> list[list[int]] | None:
    """Матрица ошибок 2x2 для одного класса: «класс / прочее».

    «Ниже порога уверенности» - это отсутствие прогноза, а не отдельный
    класс: объект не выбрасывается. Если факт совпадает с целевым классом,
    он попадает в FN, иначе в TN. Поэтому сумма четырёх ячеек равна числу
    объектов, а строка класса - числу фактических объектов класса.
    Порядок строк/колонок: [класс, прочее].
    """
    labels = [str(c) for c in (classes or [])]
    if not labels or not 0 <= label_index < len(labels):
        return None
    target = labels[label_index]
    rows: list[tuple[bool, bool]] = []
    for row in predictions or []:
        rows.append((str(row.get("y_true", "")) == target,
                     str(row.get("predicted", "")) == target))
    if not rows:
        return None
    tp = sum(1 for fact, pred in rows if fact and pred)
    fn = sum(1 for fact, pred in rows if fact and not pred)
    fp = sum(1 for fact, pred in rows if not fact and pred)
    tn = sum(1 for fact, pred in rows if not fact and not pred)
    return [[tp, fn], [fp, tn]]


def class_ovr_metrics(predictions: list[dict], classes: list[str],
                      label_index: int) -> dict[str, float]:
    """Метрики 2x2 «класс / прочее» по выбранному классу.

    Считаются по всем объектам: отсутствие прогноза («ниже порога») - это
    не отдельный класс, а «класс не предсказан» (FN для фактов класса,
    TN для остальных). Поэтому TP+FN = числу фактов класса, а TP+TN+FP+FN =
    числу объектов.
    """
    labels = [str(c) for c in (classes or [])]
    matrix = ovr_confusion(predictions, labels, label_index)
    if not matrix:
        return {}
    (tp, fn), (fp, tn) = matrix
    total = tp + fn + fp + tn
    if total == 0:
        return {}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    predicted_count = sum(1 for row in predictions or []
                          if str(row.get("predicted", "")) in labels)
    return {
        "Accuracy": (tp + tn) / total,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
        "Coverage": predicted_count / total,
    }


def build_thresholds(proba: np.ndarray, limit: int = THRESHOLD_MAX_POINTS,
                     binary: bool = True) -> list[float]:
    """До `limit` порогов из вероятностей, предложенных объектам.

    Бинарная задача - вероятности положительного класса. Многоклассовая -
    максимальная вероятность объекта (порог уверенности). Значения прореживаются
    по квантилям распределения, плюс всегда добавляется 0.5.
    """
    if proba is None or len(proba) == 0:
        return [0.5]
    values = np.asarray(proba, dtype=float)
    multi = values.ndim == 2 and values.shape[1] > 2
    if multi:
        values = values.max(axis=1)
    elif values.ndim == 2 and values.shape[1] == 2:
        values = values[:, 1]
    values = np.ravel(values)
    values = values[np.isfinite(values)]
    values = values[(values >= 0.0) & (values <= 1.0)]
    if len(values) == 0:
        return [0.5]
    unique = np.unique(np.round(values, 4))
    # Берём репрезентативные вероятности по квантилям, а не первые попавшиеся.
    target = max(1, int(limit) - 1)  # одно место оставляем под 0.5
    if len(unique) > target or multi:
        # Для многокласса не берём крайние значения: порог, равный максимуму
        # вероятности, отбрасывал бы все объекты («отказ от прогноза»).
        span = (0.05, 0.95) if multi else (0.0, 1.0)
        quantiles = np.linspace(*span, min(target, len(unique)))
        picks = np.quantile(unique, quantiles)
        # Привязываем к ближайшей реальной вероятности, убираем дубли.
        unique = np.unique(np.array([unique[np.abs(unique - p).argmin()]
                                     for p in picks]))
    thresholds = {0.5, *(round(float(v), 4) for v in unique)}
    return sorted(thresholds)


def _display_names(artifact: dict, keep: list[str]) -> dict[str, str]:
    """Имя колонки для формулы: исходный фактор или «фактор[значение]»."""
    factors = [str(f) for f in (artifact.get("factors") or [])]
    known = set(factors)
    ordered = sorted(factors, key=len, reverse=True)
    names: dict[str, str] = {}
    for name in keep:
        if name in known:
            names[name] = name
            continue
        source = next((f for f in ordered if name.startswith(f + "_")), "")
        if not source:
            names[name] = name
            continue
        suffix = name[len(source) + 1:]
        names[name] = f"{source}[{suffix}]"
    return names


def predict_with_artifact(artifact: dict, values: dict, threshold: float | None = None) -> dict:
    """Предсказание по сохранённому артефакту (модель + состояние кодирования).

    values - словарь «фактор -> введённое значение» (строка или число).
    Возвращает {"value": ..., "proba": [...], "probability": ...}:
    для регрессии - число, для классификации - метка класса (или
    «ниже порога» для многокласса, если уверенность ниже порога).
    """
    factors = list(artifact.get("factors") or [])
    if not factors:
        raise ValueError("В артефакте модели не сохранён список факторов.")
    row = {f: values.get(f, "") for f in factors}
    frame = pd.DataFrame([row], columns=factors)
    categorical = list(artifact.get("categorical") or [])
    encoder = artifact.get("encoder", "One-Hot")
    means = {k: pd.Series(v) for k, v in (artifact.get("means") or {}).items()}
    fallback = artifact.get("fallback", 0.0)
    cats = artifact.get("categories") or {}
    tops = artifact.get("tops") or {}
    encoders = artifact.get("encoders") or {}

    encoded, _, _, _, _, _ = _encode(
        frame, factors, categorical, encoder, None,
        means, fallback, cats, tops, encoders)
    keep = list(artifact.get("keep") or [])
    if not keep:
        raise ValueError("В артефакте модели не сохранён список признаков.")
    encoded = encoded.reindex(columns=keep, fill_value=0.0).fillna(0.0)
    raw = encoded.to_numpy(dtype=float)
    names = _display_names(artifact, keep)
    features = {names.get(name, name): float(raw[0, i])
                for i, name in enumerate(keep)}
    matrix = raw
    scaler = artifact.get("scaler")
    if scaler is not None:
        matrix = scaler.transform(matrix)
    model = artifact.get("model")
    if model is None:
        raise ValueError("В артефакте отсутствует обученная модель.")

    task = artifact.get("task", "Регрессия")
    if task != "Классификация":
        return {"value": float(model.predict(matrix)[0]),
                "probability": None, "proba": None,
                "features": features}

    classes = [str(c) for c in (artifact.get("classes") or [])]
    binary = bool(artifact.get("binary", True))
    if threshold is None:
        threshold = 0.5
    proba = class_probabilities(model, matrix)
    if proba is None:
        idx = int(model.predict(matrix)[0])
        return {"value": classes[idx] if idx < len(classes) else str(idx),
                "probability": None, "proba": None,
                "features": features}
    proba_row = np.asarray(proba, dtype=float)[0]
    if binary and len(proba_row) >= 2:
        probability = float(proba_row[1])
        value = classes[1] if probability >= float(threshold) else (
            classes[0] if classes else "0")
    else:
        probability = float(proba_row.max())
        if probability >= float(threshold):
            idx = int(np.argmax(proba_row))
            value = classes[idx] if idx < len(classes) else str(idx)
        else:
            value = "ниже порога"
    return {"value": value, "probability": probability,
            "proba": [float(v) for v in proba_row],
            "features": features}


def _scaler_affine(scaler, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Преобразование скейлера в вид x * a + b по каждому признаку."""
    if scaler is None:
        return np.ones(n), np.zeros(n)
    if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        s = np.asarray(scaler.scale_, dtype=float)
        s = np.where(s == 0, 1.0, s)
        return 1.0 / s, -np.asarray(scaler.mean_, dtype=float) / s
    if hasattr(scaler, "min_") and hasattr(scaler, "scale_"):
        return (np.asarray(scaler.scale_, dtype=float),
                np.asarray(scaler.min_, dtype=float))
    if hasattr(scaler, "center_") and hasattr(scaler, "scale_"):
        s = np.asarray(scaler.scale_, dtype=float)
        s = np.where(s == 0, 1.0, s)
        return 1.0 / s, -np.asarray(scaler.center_, dtype=float) / s
    return np.ones(n), np.zeros(n)


def _column_sources(artifact: dict, keep: list[str]) -> dict[str, str]:
    """К какому исходному фактору относится колонка после кодирования.

    Числовая колонка совпадает с фактором; One-Hot/битовая - «фактор_...».
    """
    factors = [str(f) for f in (artifact.get("factors") or [])]
    known = set(factors)
    ordered = sorted(factors, key=len, reverse=True)
    sources: dict[str, str] = {}
    for name in keep:
        if name in known:
            sources[name] = name
            continue
        source = next((f for f in ordered if name.startswith(f + "_")), name)
        sources[name] = source
    return sources


def linear_formula(artifact: dict) -> dict:
    """Линейная формула модели, сгруппированная по исходным факторам.

    Коэффициенты модели относятся к закодированным и масштабированным
    признакам. Здесь они пересчитываются обратно в масштаб исходных факторов,
    а One-Hot/битовые колонки сворачиваются в один пункт на исходный фактор -
    так видно, какой из вводимых пользователем факторов влияет сильнее.

    Для категориального фактора дополнительно считается вклад каждой
    категории (``categories``) - он нужен для подсказки в формуле. Сила
    фактора - разброс вкладов по категориям (для числового - |вес|),
    поэтому факторы отсортированы по реальному влиянию, а не по одному весу.
    """
    model = artifact.get("model")
    task = artifact.get("task", "Регрессия")
    target = str(artifact.get("target", "") or "")
    classes = [str(c) for c in (artifact.get("classes") or [])]
    binary = bool(artifact.get("binary", True))
    keep = [str(k) for k in (artifact.get("keep") or [])]
    info = {"applicable": False, "task": task, "target": target,
            "classes": classes, "binary": binary, "equations": [],
            "reason": ""}
    if model is None or not hasattr(model, "coef_"):
        info["reason"] = ("Модель - дерево решений: предсказание строится по "
                          "правилам дерева, линейная формула не применима.")
        return info

    coef = np.asarray(model.coef_, dtype=float)
    intercept = (np.asarray(model.intercept_, dtype=float)
                 if hasattr(model, "intercept_") else np.zeros(1))
    n = len(keep)
    a, b = _scaler_affine(artifact.get("scaler"), n)
    if coef.ndim == 1:
        rows = [coef]
        base = [float(intercept.ravel()[0]) if intercept.size else 0.0]
    else:
        rows = [coef[i] for i in range(coef.shape[0])]
        base = [float(intercept.ravel()[i]) if i < intercept.size else 0.0
                for i in range(coef.shape[0])]

    names = _display_names(artifact, keep)
    sources = _column_sources(artifact, keep)
    categorical = set(artifact.get("categorical") or [])
    encoders = artifact.get("encoders") or {}
    # Значения внутренних кодов категорий (Ordinal/Бинарное) и сглаженные
    # средние (Target) нужны, чтобы перевести вес закодированной колонки
    # обратно в вклад выбранной пользователем категории.
    categories = artifact.get("categories") or {}
    tops = artifact.get("tops") or {}
    means = {str(k): dict(v) for k, v in (artifact.get("means") or {}).items()}

    def build_groups(row, base0) -> tuple[float, list[dict]]:
        weights = row * a
        b0 = base0 + float(np.dot(row, b))
        ordered: dict[str, dict] = {}
        for j, column in enumerate(keep):
            source = sources.get(column, column)
            group = ordered.setdefault(source, {
                "name": source,
                "kind": "categorical" if source in categorical else "numeric",
                "encoder": encoders.get(source, artifact.get("encoder", "")),
                "items": [],
            })
            group["items"].append((names.get(column, column), float(weights[j])))
        groups = []
        for group in ordered.values():
            items = group["items"]
            rep = max(items, key=lambda item: abs(item[1]))
            values = [w for _, w in items]
            group["rep_display"] = rep[0]
            group["max_abs"] = abs(rep[1])
            group["min_w"] = min(values)
            group["max_w"] = max(values)
            if group["kind"] == "categorical":
                group["categories"] = _category_contributions(
                    group, categories, tops, means)
                if group["categories"]:
                    cat_values = [c["weight"] for c in group["categories"]]
                    group["min_w"] = min(cat_values)
                    group["max_w"] = max(cat_values)
            groups.append(group)
        for group in groups:
            if group["kind"] == "categorical":
                # Разброс вкладов показывает, насколько фактор различает
                # категории; это честнее одиночного максимального веса.
                group["spread"] = group["max_w"] - group["min_w"]
                group["strength"] = group["spread"]
            else:
                group["spread"] = 0.0
                group["strength"] = group["max_abs"]
        groups.sort(key=lambda g: g["strength"], reverse=True)
        return b0, groups

    equations = []
    if task == "Классификация" and not binary and len(rows) > 1:
        for k, row in enumerate(rows):
            b0, groups = build_groups(row, base[k])
            title = classes[k] if k < len(classes) else f"класс {k}"
            equations.append({"title": f"z({title})", "intercept": b0,
                              "groups": groups, "class_label": title})
    else:
        b0, groups = build_groups(rows[0], base[0])
        title = target if task != "Классификация" else "z"
        class_label = (classes[1] if (task == "Классификация"
                                      and binary and len(classes) > 1) else "")
        equations.append({"title": title or "y", "intercept": b0,
                          "groups": groups, "class_label": class_label})
    info["applicable"] = True
    info["equations"] = equations
    return info


def _fmt_weight(weight: float) -> str:
    value = abs(float(weight))
    if value == 0 or value >= 1e-4:
        return f"{value:.4f}"
    return f"{value:.3g}"


def _categorical_suffix(display: str, source: str) -> str:
    """Подпись выбранной категории для One-Hot/битового признака."""
    for prefix in (source + "_", source):
        if display.startswith(prefix) and len(display) > len(prefix):
            rest = display[len(prefix):]
            if rest.startswith("[") and rest.endswith("]"):
                rest = rest[1:-1]
            elif rest.startswith("="):
                rest = rest[1:]
            else:
                continue
            if rest.startswith("бит"):
                return f"бит {rest[3:]}"
            return rest
    return display


def _demo_weight(name: str, low: float, high: float) -> float:
    """Одно «представительное» число для категориального фактора.

    Настоящий вес категориального фактора зависит от выбранной категории
    (диапазон low..high). Для наглядной формулы показываем одно значение из
    этого диапазона - детерминированно, чтобы текст не менялся между
    перерисовками. На расчёт оно не влияет: при подстановке значений
    используется реальный вес активной категории.
    """
    if high < low:
        low, high = high, low
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(str(name)))
    frac = (seed % 1000) / 1000.0
    return low + frac * (high - low)


def _category_contributions(group: dict,
                            categories: dict, tops: dict,
                            means: dict) -> list[dict]:
    """Вклад каждой категории фактора в единицах итоговой формулы.

    Веса категорий уже пересчитаны в масштаб исходных факторов в
    ``group["items"]``. Здесь они раскладываются по категориям с учётом
    выбранного кодирования:

    - One-Hot: вес dummy-колонки; базовая категория (drop_first) = 0;
    - Ordinal: вес × внутренний номер категории (0, 1, 2, ...);
    - Target: вес × сглаженное среднее категории;
    - Бинарное: сумма вес_бита × бит для кода категории.

    Возвращает список словарей ``{"label", "weight", "base"}`` в порядке
    категорий, как их видит пользователь.
    """
    name = group["name"]
    encoder = group["encoder"]
    items = group["items"]
    weights = dict(items)

    def label_of(value: str) -> str:
        return str(value)

    rows: list[dict] = []
    if encoder == "Ordinal":
        order = [str(v) for v in (categories.get(name) or [])]
        if not order:
            return rows
        weight = items[0][1] if items else 0.0
        for pos, category in enumerate(order):
            rows.append({"label": label_of(category),
                         "weight": weight * pos, "base": pos == 0})
        return rows
    if encoder == "Target":
        table = means.get(name) or {}
        order = list(table.keys())
        if not order:
            return rows
        weight = items[0][1] if items else 0.0
        for category in order:
            value = float(table.get(category, 0.0) or 0.0)
            rows.append({"label": label_of(category),
                         "weight": weight * value, "base": False})
        return rows
    if encoder == "Бинарное":
        order = [str(v) for v in (categories.get(name) or [])]
        if not order:
            return rows
        bit_weights: dict[int, float] = {}
        for display, weight in items:
            suffix = _categorical_suffix(display, name)
            if suffix.startswith("бит "):
                try:
                    bit_weights[int(suffix[4:])] = weight
                except ValueError:
                    continue
        width = max(bit_weights) + 1 if bit_weights else 0
        for pos, category in enumerate(order):
            contribution = 0.0
            for bit in range(width):
                if (pos >> bit) & 1:
                    contribution += bit_weights.get(bit, 0.0)
            rows.append({"label": label_of(category),
                         "weight": contribution, "base": pos == 0})
        return rows

    # One-Hot (по умолчанию): одна dummy-колонка на категорию из tops.
    order = [str(v) for v in (tops.get(name) or [])]
    if not order:
        return rows
    by_suffix: dict[str, float] = {}
    for display, weight in items:
        by_suffix[_categorical_suffix(display, name)] = weight
    base_label = order[0]
    rows.append({"label": base_label, "weight": 0.0, "base": True})
    for category in order[1:]:
        rows.append({"label": category,
                     "weight": by_suffix.get(category, 0.0), "base": False})
    if "прочее" in by_suffix and "прочее" not in order:
        rows.append({"label": "прочее", "weight": by_suffix["прочее"],
                     "base": False})
    return rows


def _extremes(group: dict) -> tuple[str, float, str, float]:
    """Самый положительный и самый отрицательный вклад среди категорий."""
    rows = group.get("categories") or []
    if not rows:
        return "", group["max_w"], "", group["min_w"]
    hi = max(rows, key=lambda item: item["weight"])
    lo = min(rows, key=lambda item: item["weight"])
    return hi["label"], hi["weight"], lo["label"], lo["weight"]


def _short(text: str, limit: int = 18) -> str:
    """Обрезает длинную подпись категории по середине."""
    text = str(text)
    if len(text) <= limit:
        return text
    left = (limit - 1) // 2
    right = limit - 1 - left
    return text[:left] + "…" + text[-right:]


def _categorical_text(group: dict) -> str:
    """Символическая запись категориального фактора: крайние + размах."""
    hi_label, hi_w, lo_label, lo_w = _extremes(group)
    if not hi_label and not lo_label:
        return f"{group['name']} [категориальный]"
    return (f"{group['name']} [{_short(lo_label)} {lo_w:+.2f} … "
            f"{_short(hi_label)} {hi_w:+.2f}]")


def _group_contribution(group: dict,
                        features: dict | None) -> tuple[float, str, float]:
    """Вклад исходного фактора, его запись в формуле и знак для отображения.

    Без features - символическая запись (числовой фактор: вес*имя,
    категориальный: крайние категории и размах вместо одного веса).
    С features - реальный вклад при введённых значениях (для One-Hot
    берётся активная категория).
    """
    name = group["name"]
    items = group["items"]
    is_split = any(display != name for display, _ in items)
    if not is_split:
        # Числовой фактор или Ordinal/Target: одна колонка = сам фактор.
        weight = items[0][1]
        if features is None:
            return 0.0, f"{_fmt_weight(weight)}*{name}", weight
        value = float(features.get(name, 0.0) or 0.0)
        if abs(value) <= 1e-12:
            return 0.0, "", 0.0
        return weight * value, f"{_fmt_weight(weight)}*{name} ({value:.4g})", weight

    if features is None:
        if group.get("kind") == "categorical" and group.get("categories"):
            hi_label, hi_w, _lo_label, _lo_w = _extremes(group)
            return 0.0, _categorical_text(group), hi_w
        weight = _demo_weight(name, group["min_w"], group["max_w"])
        return 0.0, f"{_fmt_weight(weight)}*{name}", weight
    active = []
    for display, weight in items:
        value = float(features.get(display, 0.0) or 0.0)
        if abs(value) > 1e-12:
            active.append((display, weight, value))
    if not active:
        # Выбрана базовая категория One-Hot (drop_first): все dummy = 0.
        return 0.0, f"{name} [базовая категория]", 0.0
    total = sum(weight * value for _, weight, value in active)
    parts = []
    for display, weight, _value in active:
        suffix = _categorical_suffix(display, name)
        parts.append(f"{_fmt_weight(weight)}*{name} [{suffix}]")
    return total, "+ ".join(parts), total


def _equation_text(equation: dict, features: dict | None = None) -> str:
    intercept = float(equation["intercept"])
    head = f"{equation['title']} = "
    pieces = [f"- {abs(intercept):.4f}" if intercept < 0 else f"{intercept:.4f}"]
    total = intercept
    limit = 40
    shown = 0
    groups = equation.get("groups") or []
    for group in groups:
        contribution, text, sign_weight = _group_contribution(group, features)
        if not text:
            continue
        if shown >= limit:
            break
        if features is not None:
            total += contribution
        sign = "-" if sign_weight < 0 else "+"
        pieces.append(f"{sign} {text}")
        shown += 1
    text_out = head + " ".join(pieces)
    rest = len(groups) - shown
    if rest > 0:
        text_out += f" + ... (ещё {rest} факт.)"
    if features is not None:
        text_out += f" = {total:.4f}"
    return text_out


def format_formula(info: dict, features: dict | None = None,
                   threshold: float | None = None) -> str:
    """Строка формулы модели; при features - с подстановкой значений."""
    if not info.get("applicable"):
        return info.get("reason") or "Формула не применима."
    task = info.get("task", "Регрессия")
    classes = info.get("classes") or []
    binary = bool(info.get("binary", True))
    equations = info.get("equations") or []
    lines: list[str] = []

    if task == "Классификация" and not binary and len(equations) > 1:
        for equation in equations:
            lines.append(_equation_text(equation, features))
        return "\n".join(lines)

    equation = equations[0]
    lines.append(_equation_text(equation, features))
    return "\n".join(lines)


# --- Формула с подсказками (rich text) -------------------------------------

_TOOLTIP_LIMIT = 40


def category_tooltip_html(group: dict, class_title: str = "") -> str:
    """HTML-подсказка: все категории фактора и их вклад.

    Используется во всплывающей подсказке при наведении на категориальный
    фрагмент формулы. Показывает всю картину сразу, поэтому сама формула
    остаётся компактной.
    """
    rows = group.get("categories") or []
    if not rows:
        return ""
    rows = sorted(rows, key=lambda item: item["weight"], reverse=True)
    name = escape(str(group["name"]))
    encoder = escape(str(group.get("encoder") or "One-Hot"))
    head = f"<b>{name}</b> · {encoder}"
    if class_title:
        head += f" · класс «{escape(str(class_title))}»"
    shown = rows[: _TOOLTIP_LIMIT]
    body = []
    for row in shown:
        label = escape(str(row["label"]))
        weight = row["weight"]
        marker = " (база)" if row.get("base") else ""
        body.append(
            f"<tr><td>{label}{marker}</td>"
            f"<td align='right'><b>{weight:+.4f}</b></td></tr>")
    rest = len(rows) - len(shown)
    if rest > 0:
        body.append(f"<tr><td colspan='2'>… ещё {rest}</td></tr>")
    table = ("<table cellspacing='0' cellpadding='2'>"
             + "".join(body) + "</table>")
    return f"{head}<br>{table}"


def _formula_rows(equation: dict, features: dict | None,
                  limit: int) -> tuple[list[tuple[str, str, str]], dict[str, str], float]:
    """Строки уравнения: [(знак, фактор_html, подпись_фактора), ...],
    подсказки и сумма показанных вкладов при подстановке."""
    tooltips: dict[str, str] = {}
    rows: list[tuple[str, str, str]] = []
    total = float(equation["intercept"])
    groups = equation.get("groups") or []
    shown = 0
    for index, group in enumerate(groups):
        if shown >= limit:
            break
        contribution, text, sign_weight = _group_contribution(group, features)
        if not text:
            continue
        sign = "-" if sign_weight < 0 else "+"
        safe = escape(text)
        plain = text
        if group.get("kind") == "categorical" and group.get("categories"):
            href = f"cat:{id(equation)}:{index}"
            tooltip = category_tooltip_html(group,
                                            equation.get("class_label", ""))
            tooltips[href] = tooltip
            safe = (f"<a href='{href}' style='color:inherit;"
                    f"text-decoration:none;'>{safe}</a>")
        if features is not None:
            total += contribution
        rows.append((sign, safe, plain))
        shown += 1
    rest = len(groups) - shown
    if rest > 0:
        rows.append(("+", f"… ещё {rest} факт.", f"… ещё {rest} факт."))
    return rows, tooltips, total


def _equation_html(equation: dict, features: dict | None,
                   limit: int) -> tuple[str, dict[str, str]]:
    """Многострочное HTML-уравнение: заголовок, свободный член, по фактору
    на строку с выравниванием знаков и факторов в таблице без рамок."""
    rows, tips, total = _formula_rows(equation, features, limit)
    title = escape(str(equation["title"]))
    intercept = float(equation["intercept"])
    base_sign = "-" if intercept < 0 else "+"
    base_text = f"{abs(intercept):.4f}"
    head = f"<tr><td style='padding:0 0 2px 0; white-space:nowrap;'>" \
           f"<b>{title}</b> = </td>" \
           f"<td style='padding:0 0 2px 6px;'>{base_sign} {base_text}</td></tr>"
    body = []
    for sign, safe, _plain in rows:
        body.append(
            f"<tr><td style='padding:0 0 0 18px; white-space:nowrap;"
            f" text-align:right; vertical-align:top;'>{sign}&nbsp;</td>"
            f"<td style='padding:0 0 0 4px; vertical-align:top;'>{safe}</td></tr>")
    if features is not None:
        body.append(
            f"<tr><td style='padding:4px 0 0 0;'></td>"
            f"<td style='padding:4px 0 0 0;'><b>= {total:.4f}</b></td></tr>")
    table = ("<table cellspacing='0' cellpadding='0' style='border-collapse:collapse;'>"
             f"{head}{''.join(body)}</table>")
    return table, tips


def formula_html(info: dict, features: dict | None = None,
                 multi_limit: int = 6,
                 single_limit: int = 40) -> tuple[str, dict[str, str]]:
    """HTML-формула с подсказками по категориальным факторам.

    Возвращает (html, подсказки), где подсказки - словарь «href -> HTML».
    Каждый фактор выводится отдельной строкой с выравниванием по знаку;
    многокласс - блок на класс с заголовком z(класс), топ-N факторов и
    подсказками по полному набору весов категорий.
    """
    if not info.get("applicable"):
        reason = escape(info.get("reason") or "Формула не применима.")
        return reason, {}
    task = info.get("task", "Регрессия")
    binary = bool(info.get("binary", True))
    equations = info.get("equations") or []

    is_multi = task == "Классификация" and not binary and len(equations) > 1
    html_lines: list[str] = []
    all_tips: dict[str, str] = {}
    if is_multi:
        for equation in equations:
            table, tips = _equation_html(equation, features, multi_limit)
            all_tips.update(tips)
            html_lines.append(table)
        return "<br>".join(html_lines), all_tips

    table, tips = _equation_html(equations[0], features, single_limit)
    all_tips.update(tips)
    return table, all_tips


def recompute_at_threshold(predictions: list[dict], classes: list[str],
                          binary: bool = True,
                          threshold: float = 0.5) -> dict:
    """Пересчёт метрик/матрицы/предсказаний при смене порога.

    Работает по сохранённым вероятностям объектов (без переобучения модели).
    Для многоклассовой задачи порог не применяется - используется argmax.
    """
    if not predictions:
        return {"metrics": {}, "confusion": None, "predictions": []}
    labels = [str(c) for c in (classes or [])]
    if not labels:
        return {"metrics": {}, "confusion": None, "predictions": predictions}
    codes = {label: i for i, label in enumerate(labels)}

    y_true = np.array([
        int(row["y_true_code"]) if row.get("y_true_code") is not None
        else codes.get(str(row.get("y_true")), -1)
        for row in predictions], dtype=int)

    def class_index(i: int) -> int:
        row = predictions[i]
        matrix = row.get("proba")
        if not binary and isinstance(matrix, (list, tuple)):
            values = np.asarray(matrix, dtype=float)
            best = int(np.argmax(values))
            # Порог уверенности: объекты ниже порога не получают прогноз.
            return best if values[best] >= float(threshold) else -1
        value = row.get("probability")
        if value is None:
            return codes.get(str(row.get("predicted")), 0)
        return int(float(value) >= float(threshold))

    y_pred = np.array([class_index(i) for i in range(len(predictions))],
                      dtype=int)
    keep = (y_true >= 0) & (y_pred >= 0)
    total = int(len(y_true))
    covered = int(keep.sum())
    if not keep.all():
        y_true, y_pred = y_true[keep], y_pred[keep]

    metrics = _class_metrics(y_true, y_pred, labels, binary)
    # Покрытие - доля объектов с прогнозом от всех; _class_metrics видит
    # только отфильтрованные строки, поэтому считаем здесь.
    metrics["Coverage"] = covered / total if total else 0.0
    try:
        matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
        confusion = matrix.tolist()
    except ValueError:
        confusion = None

    rows = []
    for i, row in enumerate(predictions):
        idx = class_index(i)
        if idx < 0:
            predicted = "ниже порога"
        elif idx < len(labels):
            predicted = labels[idx]
        else:
            predicted = ""
        rows.append({
            "y_true": row.get("y_true"),
            "y_true_code": row.get("y_true_code"),
            "probability": row.get("probability"),
            "proba": row.get("proba"),
            "predicted": predicted,
        })
    return {"metrics": metrics, "confusion": confusion, "predictions": rows}


def class_probabilities(model, matrix: np.ndarray) -> np.ndarray | None:
    """Вероятности классов (predict_proba), если модель их умеет."""
    if not hasattr(model, "predict_proba"):
        return None
    try:
        return np.asarray(model.predict_proba(matrix), dtype=float)
    except Exception:
        return None


def class_rows(y_true: np.ndarray, proba: np.ndarray, labels: list[str],
               binary: bool, threshold: float) -> list[dict]:
    """Строки «факт / вероятность / прогноз» для одной выборки."""
    rows: list[dict] = []
    labels = [str(c) for c in (labels or [])]
    if proba is None or np.asarray(proba).ndim != 2:
        return rows
    proba = np.asarray(proba, dtype=float)
    for i, true_code in enumerate(y_true):
        code = int(true_code)
        row = {
            "y_true": labels[code] if labels and code < len(labels) else str(code),
            "y_true_code": code,
            "probability": None,
            "proba": [float(v) for v in proba[i]],
            "predicted": "",
        }
        if binary and proba.shape[1] >= 2:
            row["probability"] = float(proba[i, 1])
            row["predicted"] = (labels[1] if proba[i, 1] >= threshold
                                else (labels[0] if labels else "0"))
        else:
            row["probability"] = float(proba[i].max())
            if proba[i].max() >= threshold:
                idx = int(np.argmax(proba[i]))
                row["predicted"] = (labels[idx] if idx < len(labels) else str(idx))
            else:
                row["predicted"] = "ниже порога"
        rows.append(row)
    return rows


def bootstrap_ci_class(y_true, y_pred, labels: list | None = None,
                       binary: bool = True, iters: int = BOOTSTRAP_ITERS,
                       conf: float = BOOTSTRAP_CONF,
                       seed: int = 42) -> dict[str, tuple[float, float]]:
    """Доверительный интервал метрик классификации через бутстрэп."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    if n < 5 or iters < 10:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    samples = []
    for row in idx:
        try:
            samples.append(_class_metrics(yt[row], yp[row], labels, binary))
        except Exception:
            continue
    if not samples:
        return {}
    tail = (1.0 - conf) / 2.0 * 100.0
    out = {}
    for name in CLASS_RATE_METRICS:
        values = np.array([s[name] for s in samples], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 10:
            continue
        low, high = np.nanpercentile(values, [tail, 100.0 - tail])
        if np.isfinite(low) and np.isfinite(high):
            out[name] = (float(low), float(high))
    return out


def bootstrap_ci(y_true, y_pred, iters: int = BOOTSTRAP_ITERS,
                 conf: float = BOOTSTRAP_CONF, seed: int = 42) -> dict[str, tuple[float, float]]:
    """Доверительный интервал метрик: пересэмплирование предсказаний с возвращением."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n < 5 or iters < 10:
        return {}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    sample_true, sample_pred = yt[idx], yp[idx]
    error = sample_true - sample_pred

    mae = np.abs(error).mean(axis=1)
    mse = (error ** 2).mean(axis=1)
    spread = sample_true.var(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - (error ** 2).mean(axis=1) / spread
    r2[~np.isfinite(r2)] = np.nan

    tail = (1.0 - conf) / 2.0 * 100.0
    out = {}
    for name, values in (("MAE", mae), ("MSE", mse), ("R²", r2)):
        low, high = np.nanpercentile(values, [tail, 100.0 - tail])
        if np.isfinite(low) and np.isfinite(high):
            out[name] = (float(low), float(high))
    return out


def class_coverage(parts: dict[str, tuple[pd.DataFrame, pd.Series]]) -> dict:
    """Сколько объектов каждого класса попало в каждую выборку.

    Возвращает части, список классов, счётчики и перечень «класс - часть»,
    где класс отсутствует (нулевое покрытие).
    """
    names = [name for name in ("train", "val", "test") if name in parts]
    labels = sorted({str(value) for name in names
                     for value in parts[name][1].dropna().tolist()})
    counts = {label: {name: 0 for name in names} for label in labels}
    for name in names:
        series = parts[name][1].astype(str)
        value_counts = series.value_counts()
        for label in labels:
            counts[label][name] = int(value_counts.get(label, 0))
    missing = [{"class": label, "part": name}
               for label in labels for name in names
               if counts[label][name] == 0]
    return {"parts": names, "labels": labels, "counts": counts,
            "missing": missing}


def _ensure_class_coverage(parts: dict[str, tuple[pd.DataFrame, pd.Series]]) -> None:
    """Гарантирует наличие каждого класса в каждой выборке.

    Если класс пропал из выборки, объект переносится из выборки, где этого
    класса с избытком; для сохранения размера выборок выполняется обмен
    с объектом другого класса.
    """
    names = [name for name in ("train", "val", "test") if name in parts]
    if len(names) < 2:
        return
    labels = sorted({str(value) for name in names
                     for value in parts[name][1].dropna().tolist()})
    if not labels:
        return
    # Ограничение на число правок: каждая правка исправляет одно пропускание.
    for _guard in range(4 * len(labels) * len(names)):
        counts = {name: parts[name][1].astype(str).value_counts().to_dict()
                  for name in names}
        missing = [(name, label) for name in names for label in labels
                   if counts[name].get(label, 0) == 0
                   and any(counts[other].get(label, 0) > 0
                           for other in names if other != name)]
        if not missing:
            return
        part, label = missing[0]
        donors = [name for name in names if name != part
                  and counts[name].get(label, 0) >= 2]
        if not donors:
            # Единственный объект тоже переносим - лучше, чем пустая часть.
            donors = [name for name in names if name != part
                      and counts[name].get(label, 0) >= 1]
        if not donors:
            return
        donor = max(donors, key=lambda name: counts[name].get(label, 0))

        x_donor, y_donor = parts[donor]
        moving_index = y_donor[y_donor.astype(str) == label].index[0]
        x_dest, y_dest = parts[part]
        # Обмен: возвращаем в донора объект класса, которого в нужной
        # выборке с избытком, чтобы размеры выборок не менялись.
        back_index = None
        for candidate, count in counts[part].items():
            if count < 2:
                continue
            candidates = y_dest[y_dest.astype(str) == str(candidate)].index
            if len(candidates):
                back_index = candidates[0]
                break

        parts[donor] = (x_donor.drop(index=moving_index),
                        y_donor.drop(index=moving_index))
        parts[part] = (pd.concat([x_dest, x_donor.loc[[moving_index]]]),
                       pd.concat([y_dest, y_donor.loc[[moving_index]]]))
        if back_index is not None:
            x_dest, y_dest = parts[part]
            parts[part] = (x_dest.drop(index=back_index),
                           y_dest.drop(index=back_index))
            x_donor, y_donor = parts[donor]
            parts[donor] = (pd.concat([x_donor, x_dest.loc[[back_index]]]),
                            pd.concat([y_donor, y_dest.loc[[back_index]]]))


SPLIT_MODES = ("Стратификация", "Без стратификации", "По порядку")

MIN_TEST_OBJECTS = 10
MIN_VAL_OBJECTS = 10


def split_limits(n_rows: int) -> dict:
    """Допустимые доли нарезки в зависимости от размера датасета.

    Маленькому датасету нельзя отдавать под тест/валидацию большой процент:
    выборки получаются слишком короткими, и оценка теряет смысл. Возвращает
    максимальные доли test/val и минимальное число объектов в них.
    """
    n = max(1, int(n_rows))
    if n < 200:
        max_test, max_val = 0.10, 0.10
    elif n < 500:
        max_test, max_val = 0.20, 0.15
    elif n < 2000:
        max_test, max_val = 0.30, 0.20
    else:
        max_test, max_val = 0.40, 0.25
    # Минимум объектов не должен превышать физически возможное при max-доле:
    # иначе маленький датасет нельзя было бы нарезать вообще.
    min_test = max(3, min(50, int(round(n * 0.06))))
    min_val = max(3, min(40, int(round(n * 0.04))))
    min_test = max(0, min(min_test, int(n * max_test)))
    min_val = max(0, min(min_val, int(n * max_val)))
    return {
        "rows": n,
        "max_test": max_test,
        "max_val": max_val,
        "min_test": min(min_test, max(0, n - 2)),
        "min_val": min(min_val, max(0, n - 2)),
        "test_range": (min_test / n, max_test),
        "val_range": (min_val / n, max_val),
    }


def split_limits_text(n_rows: int) -> str:
    """Подсказка для формы: какой процент нарезки допустим."""
    limits = split_limits(n_rows)
    n = max(1, int(limits["rows"]))
    lo_test = limits["min_test"] / n * 100
    lo_val = limits["min_val"] / n * 100
    text = (f"Данные: {n} строк. Test: {lo_test:.0f}–{limits['max_test'] * 100:.0f} %, "
            f"валидация: {lo_val:.0f}–{limits['max_val'] * 100:.0f} %")
    if limits["min_test"]:
        text += (f" (не менее {limits['min_test']} и {limits['min_val']} "
                 "объектов).")
    else:
        text = (f"Данные: {n} строк. Test: до {limits['max_test'] * 100:.0f} %, "
                f"валидация: до {limits['max_val'] * 100:.0f} % "
                "(данных слишком мало для надёжного теста).")
    return text


def default_positive_class(labels: list[str]) -> str:
    """Класс, который считается положительным (1) по умолчанию.

    Для 0/1 положительным берётся «1», для словесных меток - последний
    по алфавиту (как было до появления ручного выбора).
    """
    labels = [str(c) for c in (labels or [])]
    if len(labels) < 2:
        return labels[0] if labels else ""
    if set(labels) == {"0", "1"}:
        return "1"
    return sorted(labels)[1]


def _binary_labels(labels: list[str], positive_class: str | None) -> list[str]:
    """Порядок классов для бинаря: положительный класс всегда индекс 1."""
    labels = sorted(str(c) for c in labels)
    if len(labels) == 2 and positive_class is not None:
        positive = str(positive_class)
        if positive in labels:
            other = labels[0] if labels[1] == positive else labels[1]
            return [other, positive]
    return labels


def split_parts(df: pd.DataFrame, target: str, factors: list[str],
                train_share: float, val_share: float,
                seed: int, task: str = "Регрессия",
                split_mode: str = "Стратификация") -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Делит данные на train/val/test так же, как это делает обучение модели.

    В регрессии валидационная выборка не используется - всегда train/test.
    В классификации каждый класс обязан присутствовать в каждой выборке.
    split_mode: «Стратификация» (случайно с сохранением долей классов),
    «Без стратификации» (случайно) или «По порядку» (последовательные срезы).
    """
    if task == "Классификация":
        y_all = df[target].astype("string")
    else:
        y_all = pd.to_numeric(df[target], errors="coerce")
        val_share = 0.0
    data = df[factors]
    mask = y_all.notna()
    data, y_all = data[mask], y_all[mask]

    # Ограничение нарезки по размеру датасета: маленькому датасету нельзя
    # отдавать под тест/валидацию большой процент.
    total_rows = len(y_all)
    limits = split_limits(total_rows)
    test_share = max(0.0, 1.0 - train_share - val_share)
    if test_share > limits["max_test"] + 1e-9:
        raise ValueError(
            f"Датасет из {total_rows} строк: доля test не должна превышать "
            f"{limits['max_test'] * 100:.0f} % (сейчас {test_share * 100:.0f} %). "
            "Увеличьте долю train.")
    if test_share > 0 and total_rows * test_share < limits["min_test"] - 1e-9:
        raise ValueError(
            f"Датасет из {total_rows} строк: в test получается менее "
            f"{limits['min_test']} объектов. Уменьшите долю test.")
    if val_share > 0:
        if val_share > limits["max_val"] + 1e-9:
            raise ValueError(
                f"Датасет из {total_rows} строк: доля валидации не должна "
                f"превышать {limits['max_val'] * 100:.0f} % "
                f"(сейчас {val_share * 100:.0f} %).")
        if total_rows * val_share < limits["min_val"] - 1e-9:
            raise ValueError(
                f"Датасет из {total_rows} строк: в валидации получается менее "
                f"{limits['min_val']} объектов. Увеличьте долю валидации.")

    classification = task == "Классификация"
    sequential = split_mode == "По порядку"
    # Требование «каждый класс в каждой выборке» относится только к
    # стратификации: без неё редкие классы могут не попасть в часть выборок,
    # и это не повод блокировать разбиение.
    if classification and split_mode == "Стратификация":
        counts = y_all.astype(str).value_counts()
        # Валидация создаётся только при достаточном остатке после train.
        has_val = val_share > 0 and len(y_all) * (1 - train_share) > 10
        need = 3 if has_val else 2
        short = counts[counts < need]
        if len(short):
            label = str(short.idxmin())
            amount = int(short.min())
            parts_text = "train/val/test" if need == 3 else "train/test"
            raise ValueError(
                f"Класс «{label}» встречается {amount} раз(а), а для деления "
                f"на {parts_text} нужно минимум {need} объекта(ов) каждого "
                "класса. Объедините редкие классы или уменьшите долю "
                "валидации.")

    if sequential:
        total = len(y_all)
        n_train = max(1, min(total - 1, int(total * train_share)))
        rest = total - n_train
        n_val = 0
        if val_share > 0 and rest > 10:
            rel = max(0.05, min(0.95, val_share / (1 - train_share)))
            n_val = max(1, min(rest - 1, int(rest * rel)))
        parts = {"train": (data.iloc[:n_train], y_all.iloc[:n_train])}
        if n_val:
            parts["val"] = (data.iloc[n_train:n_train + n_val],
                            y_all.iloc[n_train:n_train + n_val])
            parts["test"] = (data.iloc[n_train + n_val:],
                             y_all.iloc[n_train + n_val:])
        else:
            parts["test"] = (data.iloc[n_train:], y_all.iloc[n_train:])
        return parts

    stratify = None
    if classification and split_mode == "Стратификация":
        counts = y_all.astype(str).value_counts()
        if len(counts) > 1 and int(counts.min()) >= 2:
            stratify = y_all
    X_train, X_rest, y_train, y_rest = train_test_split(
        data, y_all, train_size=train_share, random_state=seed,
        stratify=stratify,
    )
    parts = {"train": (X_train, y_train)}
    if val_share > 0 and len(X_rest) > 10:
        rel = max(0.05, min(0.95, val_share / (1 - train_share)))
        stratify_rest = None
        if stratify is not None:
            counts = y_rest.astype(str).value_counts()
            if len(counts) > 1 and int(counts.min()) >= 2:
                stratify_rest = y_rest
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, train_size=rel, random_state=seed,
            stratify=stratify_rest,
        )
        parts["val"] = (X_val, y_val)
        parts["test"] = (X_test, y_test)
    else:
        parts["test"] = (X_rest, y_rest)
    if classification and split_mode == "Стратификация":
        _ensure_class_coverage(parts)
    return parts


def compare_candidates(df: pd.DataFrame, target: str, factors: list[str],
                       candidates: list[dict], folds: int = 5,
                       strategy: str = "k-fold",
                       task: str = "Регрессия",
                       balanced: bool = False,
                       split_mode: str = "Стратификация",
                       positive_class: str | None = None) -> list[dict]:
    """Сравнение кандидатов на train+val - тест в оценке не участвует.

    strategy="k-fold" - k-кратная кросс-валидация на train+val;
    strategy="hold-out" - обучение на train, проверка на отложенной валидации.
    """
    if not factors:
        raise ValueError("Не выбрано ни одного фактора.")
    if not candidates:
        raise ValueError("Не задано ни одного кандидата.")
    if strategy == "k-fold" and folds < 2:
        raise ValueError("Число фолдов должно быть не меньше 2.")

    results = []
    for candidate in candidates:
        algo = candidate["algo"]
        encoder = candidate.get("encoder", "One-Hot")
        tree_params = candidate.get("tree")
        scaler_name = candidate.get("scaler", "StandardScaler")
        seed = int(candidate.get("seed", 42))
        train_share = float(candidate.get("train_share", 0.7))
        val_share = float(candidate.get("val_share", 0.15))

        classification = task == "Классификация"
        metric_names = (("Accuracy", "Precision", "Recall", "F1")
                        if classification else ("MAE", "MSE", "R²"))
        if classification:
            labels = sorted(df[target].dropna().astype(str).unique())
            labels = _binary_labels(labels, positive_class)
            binary = len(labels) <= 2
            label_codes = {label: i for i, label in enumerate(labels)}

        def prepare(labels_series):
            if not classification:
                return labels_series.to_numpy(dtype=float)
            series = labels_series.astype(str)
            # Кодируем метки в индексы, чтобы бинарная положительная = 1.
            codes = [label_codes.get(v, -1) for v in series]
            return np.asarray(codes, dtype=int)

        def fit_target(labels_series) -> pd.Series:
            """Целевые значения для обучения: числа для регрессии, коды классов."""
            if not classification:
                return pd.to_numeric(labels_series, errors="coerce")
            series = labels_series.astype(str)
            return pd.Series([label_codes.get(v, -1) for v in series],
                             index=labels_series.index, dtype=int)

        def score(y_true, y_pred):
            if classification:
                return _class_metrics(np.asarray(y_true), np.asarray(y_pred),
                                      labels, binary)
            return _metrics(np.asarray(y_true, dtype=float), y_pred)

        parts = split_parts(df, target, factors, train_share, val_share, seed,
                            task=task, split_mode=split_mode)
        categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]
        if classification and algo not in CLASSIFICATION_ALGOS:
            algo = CLASSIFICATION_ALGOS[0]

        if strategy == "hold-out":
            if "val" not in parts:
                raise ValueError("Для hold-out задайте долю валидации больше 0.")
            x_train, y_train = parts["train"]
            x_val, y_val = parts["val"]
            model, _keep, matrices, _artifact = _fit_pipeline(
                {"train": x_train, "val": x_val}, fit_target(y_train), factors,
                categorical, encoder, scaler_name, algo, tree_params,
                balanced=balanced,
            )
            pred = model.predict(matrices["val"])
            row = score(prepare(y_val), pred)
            summary = {metric: (float(row[metric]), 0.0)
                       for metric in metric_names}
            rows = [row]
            n_cv = int(len(x_val))
            used_folds = 1
        else:
            frames = [parts["train"][0]]
            targets = [parts["train"][1]]
            if "val" in parts:
                frames.append(parts["val"][0])
                targets.append(parts["val"][1])
            data = pd.concat(frames)
            y_all = pd.concat(targets)
            if len(data) < folds * 2:
                raise ValueError(f"«{algo}»: для {folds} фолдов нужно минимум "
                                 f"{folds * 2} объектов, доступно {len(data)}.")

            if classification:
                strat = y_all.astype(str)
                counts = strat.value_counts()
                if int(counts.min()) < folds:
                    short = counts[counts < folds]
                    label = str(short.idxmin())
                    amount = int(short.min())
                    raise ValueError(
                        f"«{algo}»: класс «{label}» встречается {amount} раз(а), "
                        f"а для {folds} стратифицированных фолдов нужно "
                        f"минимум {folds}. Уменьшите число фолдов или "
                        "объедините редкие классы.")
                splitter = StratifiedKFold(n_splits=folds, shuffle=True,
                                           random_state=seed)
                splits = splitter.split(data, strat)
            else:
                splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
                splits = splitter.split(data)
            rows = []
            for train_idx, test_idx in splits:
                fold_parts = {"train": (data.iloc[train_idx], y_all.iloc[train_idx]),
                              "test": (data.iloc[test_idx], y_all.iloc[test_idx])}
                if classification:
                    coverage = class_coverage(fold_parts)
                    if coverage["missing"]:
                        item = coverage["missing"][0]
                        raise ValueError(
                            f"«{algo}»: в фолде отсутствует класс "
                            f"«{item['class']}» ({item['part']}). Уменьшите "
                            "число фолдов или объедините редкие классы.")
                model, _keep, matrices, _artifact = _fit_pipeline(
                    {"train": fold_parts["train"][0],
                     "test": fold_parts["test"][0]},
                    fit_target(y_all.iloc[train_idx]), factors, categorical,
                    encoder, scaler_name, algo, tree_params,
                    balanced=balanced,
                )
                pred = model.predict(matrices["test"])
                rows.append(score(prepare(y_all.iloc[test_idx]), pred))

            summary = {}
            for metric in metric_names:
                values = np.array([row[metric] for row in rows], dtype=float)
                summary[metric] = (float(values.mean()), float(values.std(ddof=1)))
            n_cv = int(len(data))
            used_folds = folds

        results.append({
            "algo": algo, "encoder": encoder, "scaler": scaler_name,
            "tree": tree_params, "strategy": strategy,
            "seed": seed, "train_share": train_share, "val_share": val_share,
            "folds": used_folds, "n_cv": n_cv, "metrics": summary,
            "multi_class": bool(classification and not binary),
            "per_fold": rows, "balanced": bool(balanced and classification),
            "split_mode": split_mode,
        })
    return results


def train_model(df: pd.DataFrame, target: str, factors: list[str], algo: str, scaler_name: str,
                encoder: str, train_share: float, val_share: float,
                seed: int, tree_params: dict | None = None,
                task: str = "Регрессия", threshold: float | None = None,
                balanced: bool = False,
                split_mode: str = "Стратификация",
                positive_class: str | None = None) -> dict:
    """Обучение модели: сплит, кодирование, масштабирование, вклады, метрики."""
    if not factors:
        raise ValueError("Не выбрано ни одного фактора.")
    if not 0 < train_share < 1:
        raise ValueError("Доля train должна быть между 0 и 1.")
    classification = task == "Классификация"

    categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]

    parts = split_parts(df, target, factors, train_share, val_share, seed,
                        task=task, split_mode=split_mode)
    X_train, y_train = parts["train"]
    X_test, y_test = parts["test"]
    X_val, y_val = parts.get("val", (None, None))

    labels: list[str] = []
    binary = True
    balance = {}
    if classification:
        # Словарь классов берём по всему столбцу цели, а не только по train:
        # редкий класс может целиком попасть в val/test и уронить LabelEncoder.
        labels = sorted(df[target].dropna().astype(str).unique())
        labels = _binary_labels(labels, positive_class)
        codes = {label: i for i, label in enumerate(labels)}
        if len(codes) < 2:
            raise ValueError(
                f"В целевой переменной «{target}» найден только один класс - "
                "для классификации нужно хотя бы два.")
        y_train = pd.Series(y_train.astype(str).map(codes), index=y_train.index)
        if y_val is not None:
            y_val = pd.Series(y_val.astype(str).map(codes), index=y_val.index)
        y_test = pd.Series(y_test.astype(str).map(codes), index=y_test.index)
        if y_train.isna().any():
            raise ValueError(
                "В обучающей выборке оказался класс, отсутствующий в целевой "
                "переменной: проверьте пропуски в цели.")
        binary = len(labels) <= 2
        balance = class_balance(df[target])

    frames = {"train": X_train, "test": X_test}
    if X_val is not None:
        frames["val"] = X_val
    if classification and algo not in CLASSIFICATION_ALGOS:
        algo = CLASSIFICATION_ALGOS[0]
    model, keep, matrices, artifact = _fit_pipeline(
        frames, y_train, factors, categorical, encoder,
        scaler_name, algo, tree_params, balanced=balanced and classification)

    y_np = {"train": np.asarray(y_train)}
    y_np["test"] = np.asarray(y_test)
    if y_val is not None:
        y_np["val"] = np.asarray(y_val)

    probabilities = {}
    thresholds: list[float] = [0.5]
    used_threshold = 0.5
    threshold_source = "test"
    if classification:
        for part in y_np:
            proba = class_probabilities(model, matrices[part])
            probabilities[part] = proba
        # Порог подбираем по вероятностям валидации, если она есть.
        tune_proba = probabilities.get("val")
        if tune_proba is not None and len(tune_proba):
            threshold_source = "val"
        else:
            tune_proba = probabilities.get("test")
        thresholds = build_thresholds(tune_proba, binary=binary)
        if threshold is not None:
            used_threshold = float(threshold)
        if used_threshold not in thresholds:
            thresholds = sorted({*thresholds, used_threshold})
        metrics = {}
        for part, y_true in y_np.items():
            proba = probabilities[part]
            if proba is not None:
                pred = class_predictions(proba, used_threshold, binary)
            else:
                pred = model.predict(matrices[part])
            metrics[part] = _class_metrics(y_true, pred, labels, binary)
    else:
        y_np = {k: np.asarray(v, dtype=float) for k, v in y_np.items()}
        metrics = {part: _metrics(y_true, model.predict(matrices[part]))
                   for part, y_true in y_np.items()}

    is_tree = hasattr(model, "feature_importances_")
    if is_tree:
        values = np.asarray(model.feature_importances_, dtype=float)
    elif classification:
        coef = np.asarray(model.coef_, dtype=float)
        values = (coef if coef.ndim == 1 else np.abs(coef).max(axis=0))
    else:
        values = np.ravel(np.asarray(model.coef_, dtype=float))
    coefs = pd.DataFrame({"Фактор": keep, "Коэффициент": values})
    total = coefs["Коэффициент"].abs().sum() or 1.0
    coefs["Вклад, %"] = (coefs["Коэффициент"].abs() / total * 100).round(2)
    coefs = coefs.reindex(coefs["Коэффициент"].abs().sort_values(ascending=False).index)
    coefs["Ранг"] = np.arange(1, len(coefs) + 1)
    coefs = coefs.reset_index(drop=True)

    if classification:
        test_proba = probabilities.get("test")
        if test_proba is not None:
            test_pred = class_predictions(test_proba, used_threshold, binary)
        else:
            test_pred = model.predict(matrices["test"])
        ci = bootstrap_ci_class(y_np["test"], test_pred, labels, binary, seed=seed)
    else:
        test_pred = model.predict(matrices["test"])
        ci = bootstrap_ci(y_np["test"], test_pred, seed=seed)

    test_rows: list[dict] = []
    val_rows: list[dict] = []
    confusion = None
    if classification:
        test_proba = probabilities.get("test")
        val_proba = probabilities.get("val")
        if test_proba is not None:
            test_rows = class_rows(y_np["test"], test_proba, labels, binary,
                                   used_threshold)
        else:
            test_rows = [{"y_true": labels[int(t)] if labels else str(t),
                          "y_true_code": int(t), "probability": None,
                          "proba": None, "predicted": str(test_pred[i])}
                         for i, t in enumerate(y_np["test"])]
        if val_proba is not None and "val" in y_np:
            val_rows = class_rows(y_np["val"], val_proba, labels, binary,
                                  used_threshold)
        try:
            known = test_pred[test_pred >= 0]
            matrix = confusion_matrix(y_np["test"][test_pred >= 0], known,
                                      labels=list(range(len(labels))) if labels else None)
            confusion = matrix.tolist()
        except ValueError:
            confusion = None

    artifact.update({
        "task": task,
        "classes": list(labels) if classification else [],
        "binary": bool(binary),
        "target": target,
    })
    return {
        "algo": algo,
        "task": task,
        "is_tree": is_tree,
        "tree": tree_params,
        "scaler": scaler_name,
        "encoder": encoder,
        "artifact": artifact,
        "intercept": 0.0 if (is_tree or classification) else float(model.intercept_),
        "classes": (list(labels) if classification else []),
        "positive_class": (labels[1] if classification and binary
                           and len(labels) == 2 else ""),
        "split_mode": split_mode,
        "class_mode": (class_mode(df[target]) if classification else ""),
        "binary": binary,
        "imbalanced": bool(balance.get("imbalanced")) if classification else False,
        "balance": balance,
        "balanced": bool(balanced and classification),
        "threshold": used_threshold,
        "thresholds": thresholds,
        "threshold_source": threshold_source,
        "predictions": test_rows,
        "val_predictions": val_rows,
        "confusion": confusion,
        "n_factors": len(keep),
        "n_source": len(factors),
        "split": (int(len(matrices["train"])),
                  0 if X_val is None else int(len(matrices["val"])),
                  int(len(matrices["test"]))),
        "class_coverage": (class_coverage(parts)
                           if classification else None),
        "coefs": coefs,
        "metrics": metrics,
        "ci": ci,
        "n_boot": BOOTSTRAP_ITERS,
        "conf": BOOTSTRAP_CONF,
    }
