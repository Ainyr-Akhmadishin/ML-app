from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

MIN_CORR = 0.1


def coerce_numeric(series: pd.Series, threshold: float = 0.9) -> pd.Series:
    """Текстовый столбец, почти целиком состоящий из чисел, приводим к числу."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    converted = pd.to_numeric(series, errors="coerce")
    share = converted.notna().sum() / max(1, series.notna().sum())
    return converted if share >= threshold else series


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
    return out.reindex(out["Корреляция с целью"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def detect_kind(series: pd.Series) -> str:
    return ("Числовой" if pd.api.types.is_numeric_dtype(coerce_numeric(series))
            else "Категориальный")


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
        raise ValueError("Критерий Стьюдента применим только к двум категориям — "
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
            raise ValueError("Фактор не меняется — связь проверить нельзя.")
        r, p = stats.pearsonr(pair.iloc[:, 0].to_numpy(dtype=float),
                              pair.iloc[:, 1].to_numpy(dtype=float))
        return {"stat": float(r), "p_value": float(p)}

    frame = pd.DataFrame({"g": df[factor].astype(str), "y": y}).dropna(subset=["y"])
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
    "Ridge": Ridge,
    "Lasso": Lasso,
}


def factor_profile(df: pd.DataFrame, target: str, columns: list[str],
                   corr_threshold: float = 0.9) -> pd.DataFrame:
    """Характеристики факторов: тип, уникальные, связь с целью и дубли."""
    y = pd.to_numeric(df[target], errors="coerce") if target in df.columns else None
    rows = []
    numeric = {}

    for col in columns:
        series = df[col]
        coerced = coerce_numeric(series)
        is_numeric = pd.api.types.is_numeric_dtype(coerced)
        unique = int(coerced.nunique(dropna=True))

        r = None
        if is_numeric and y is not None:
            pair = pd.concat([coerced, y], axis=1).dropna()
            if len(pair) >= 3 and pair.iloc[:, 0].nunique() > 1:
                value = pair.iloc[:, 0].corr(pair.iloc[:, 1])
                if not pd.isna(value):
                    r = float(value)

        rows.append({
            "Признак": str(col),
            "Тип": "Числовой" if is_numeric else "Категориальный",
            "Проп., %": round(float(series.isna().mean() * 100), 1),
            "Уникальных": unique,
            "r с целью": None if r is None else round(r, 4),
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
                                       "r с целью", "Статус", "Дубль", "r дубля"])


def auto_factors(df: pd.DataFrame, target: str, factors: list[str],
                 corr_threshold: float = 0.9) -> list[str]:
    """Автоподбор: значимые по |r| числовые факторы без постоянных и дублей."""
    profile = factor_profile(df, target, factors, corr_threshold)
    kept = []
    for _, row in profile.iterrows():
        if row["Статус"] or row["r с целью"] is None:
            continue
        if abs(float(row["r с целью"])) >= MIN_CORR:
            kept.append(row["Признак"])
    return kept


MAX_CATEGORIES = 20
TARGET_SMOOTHING = 10.0


def encode_factors(df: pd.DataFrame, factors: list[str], encoder: str,
                   target: str = "") -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Кодирует факторы и возвращает данные вместе с группами новых столбцов."""
    categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]
    y = pd.to_numeric(df[target], errors="coerce") if target in df.columns else None
    encoded, _means, _fallback, _cats = _encode(df, factors, categorical, encoder, y)

    groups: dict[str, list[str]] = {}
    for column in encoded.columns:
        source = column
        if column not in factors:
            source = next((f for f in factors if column.startswith(f + "_")), column)
        groups.setdefault(source, []).append(column)
    return encoded, groups


def _category_means(series: pd.Series, y: pd.Series) -> pd.Series:
    """Среднее цели по категории со сглаживанием к общему среднему."""
    values = np.asarray(y, dtype=float)
    frame = pd.DataFrame({"g": series.astype(str), "y": values})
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
            categories: dict[str, list[str]] | None = None
            ) -> tuple[pd.DataFrame, dict[str, pd.Series], float, dict[str, list[str]]]:
    """Кодирует факторы; при Target-кодировании средние берутся из обучающей части."""
    parts = {}
    fitted: dict[str, pd.Series] = {}
    fitted_categories: dict[str, list[str]] = {}

    if fallback is None:
        fallback = float(np.nanmean(y_fit.to_numpy(dtype=float))) if y_fit is not None else 0.0

    for col in factors:
        if col not in categorical:
            parts[col] = coerce_numeric(df[col]).astype(float).to_numpy()

    for col in factors:
        if col not in categorical:
            continue
        series = df[col].astype(str)
        if encoder == "Target" and series.nunique() > MAX_CATEGORIES:
            encoder_here = "Ordinal"
        else:
            encoder_here = encoder

        if encoder_here == "Ordinal":
            parts[col] = series.astype("category").cat.codes.astype(float).to_numpy()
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
            top = series.value_counts().head(MAX_CATEGORIES).index
            grouped = series.where(series.isin(top), other="прочее")
            dummies = pd.get_dummies(grouped, prefix=col, drop_first=True, dtype=float)
            for name in dummies.columns:
                parts[name] = dummies[name].to_numpy()

    return pd.DataFrame(parts), fitted, fallback, fitted_categories


def train_model(df: pd.DataFrame, target: str, factors: list[str], algo: str, scaler_name: str,
                encoder: str, train_share: float, val_share: float, seed: int,
                alpha: float = 1.0) -> dict:
    """Обучение регрессии: сплит, кодирование, масштабирование, коэффициенты, метрики."""
    if not factors:
        raise ValueError("Не выбрано ни одного фактора.")
    if not 0 < train_share < 1:
        raise ValueError("Доля train должна быть между 0 и 1.")

    y_all = pd.to_numeric(df[target], errors="coerce")
    categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]

    data = df[factors]
    mask = y_all.notna()
    data, y_all = data[mask], y_all[mask]

    X_train, X_rest, y_train, y_rest = train_test_split(
        data, y_all, train_size=train_share, random_state=seed,
    )
    if val_share > 0 and len(X_rest) > 10:
        rel = max(0.05, min(0.95, val_share / (1 - train_share)))
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, train_size=rel, random_state=seed,
        )
    else:
        X_val, y_val = None, None
        X_test, y_test = X_rest, y_rest

    X_train_enc, means, fallback, cats = _encode(X_train, factors, categorical, encoder,
                                                 y_train)
    X_test_enc, _, _, _ = _encode(X_test, factors, categorical, encoder, None, means,
                                  fallback, cats)
    X_val_enc = None
    if X_val is not None:
        X_val_enc, _, _, _ = _encode(X_val, factors, categorical, encoder, None, means,
                                     fallback, cats)

    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)
    if X_val_enc is not None:
        X_val_enc = X_val_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)

    keep = [c for c in X_train_enc.columns if X_train_enc[c].std(ddof=0) > 0]
    X_train_enc, X_test_enc = X_train_enc[keep], X_test_enc[keep]
    if X_val_enc is not None:
        X_val_enc = X_val_enc[keep]
    if not keep:
        raise ValueError("После кодирования не осталось признаков.")

    X_train_enc = X_train_enc.fillna(0.0)
    X_test_enc = X_test_enc.fillna(0.0)
    if X_val_enc is not None:
        X_val_enc = X_val_enc.fillna(0.0)

    scaler_cls = SCALERS.get(scaler_name)
    if scaler_cls is None:
        X_train_s = X_train_enc.to_numpy()
        X_test_s = X_test_enc.to_numpy()
        X_val_s = None if X_val_enc is None else X_val_enc.to_numpy()
    else:
        scaler = scaler_cls()
        X_train_s = scaler.fit_transform(X_train_enc)
        X_test_s = scaler.transform(X_test_enc)
        X_val_s = None if X_val_enc is None else scaler.transform(X_val_enc)

    algo_cls = ALGORITHMS.get(algo, LinearRegression)
    kwargs = {"alpha": alpha} if algo in ("Ridge", "Lasso") else {}
    model = algo_cls(**kwargs)
    model.fit(X_train_s, y_train.to_numpy(dtype=float))

    def metrics(X, y):
        if X is None or y is None:
            return None
        pred = model.predict(X)
        return {
            "R²": float(r2_score(y, pred)),
            "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        }

    coefs = pd.DataFrame({
        "Фактор": keep,
        "Коэффициент": np.ravel(np.asarray(model.coef_, dtype=float)),
    })
    total = coefs["Коэффициент"].abs().sum() or 1.0
    coefs["Вклад, %"] = (coefs["Коэффициент"].abs() / total * 100).round(2)
    coefs = coefs.reindex(coefs["Коэффициент"].abs().sort_values(ascending=False).index)
    coefs["Ранг"] = np.arange(1, len(coefs) + 1)
    coefs = coefs.reset_index(drop=True)

    y_train_np = y_train.to_numpy(dtype=float)
    y_test_np = y_test.to_numpy(dtype=float)
    y_val_np = None if y_val is None else y_val.to_numpy(dtype=float)

    return {
        "algo": algo,
        "scaler": scaler_name,
        "encoder": encoder,
        "intercept": float(model.intercept_),
        "n_factors": len(keep),
        "n_source": len(factors),
        "split": (int(len(X_train_enc)),
                  0 if X_val_enc is None else int(len(X_val_enc)),
                  int(len(X_test_enc))),
        "coefs": coefs,
        "metrics": {
            "train": metrics(X_train_s, y_train_np),
            "val": metrics(X_val_s, y_val_np),
            "test": metrics(X_test_s, y_test_np),
        },
    }