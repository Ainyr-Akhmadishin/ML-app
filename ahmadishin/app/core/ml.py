from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

MIN_CORR = 0.1
MIN_OMEGA = 0.02
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_CONF = 0.95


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
    "Ridge": Ridge,
    "Lasso": Lasso,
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
    y = pd.to_numeric(df[target], errors="coerce") if target in df.columns else None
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

        rows.append({
            "Признак": str(col),
            "Тип": "Числовой" if is_numeric else "Категориальный",
            "Проп., %": round(float(series.isna().mean() * 100), 1),
            "Уникальных": unique,
            # числовой — r Пирсона, категориальный — η (только сила связи)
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


def auto_factors(df: pd.DataFrame, target: str, factors: list[str],
                 corr_threshold: float = 0.9) -> list[str]:
    """Автоподбор факторов, связанных с целью.

    Числовые проверяются по |r| Пирсона, категориальные — по ω²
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


def factor_importance(coefs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Суммарный вклад коэффициентов по исходным факторам.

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
    # Если доли не переданы (старые веса), опираемся на сумму |коэффициентов|:
    # у категориального фактора (One-Hot) итоговый коэффициент может быть ~0.
    if grouped["Вклад, %"].abs().sum() < 1e-12:
        total = grouped["Модуль"].sum() or 1.0
        grouped["Вклад, %"] = (grouped["Модуль"] / total * 100).round(2)
    grouped["Направление"] = np.select(
        [(grouped["Плюс"] == 0) & (grouped["Минус"] == 0),
         grouped["Минус"] == 0,
         grouped["Плюс"] == 0],
        ["не влияет", "повышает", "снижает"],
        default="по-разному")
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
    encoded, _means, _fallback, _cats = _encode(df, factors, categorical, encoder, y)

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
        series = as_text(df[col])
        if encoder == "Target" and series.nunique() > MAX_CATEGORIES:
            encoder_here = "Ordinal"
        else:
            encoder_here = encoder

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
            top = series.value_counts().head(MAX_CATEGORIES).index
            grouped = series.where(series.isin(top), other="прочее")
            dummies = pd.get_dummies(grouped, prefix=col, drop_first=True, dtype=float)
            for name in dummies.columns:
                parts[name] = dummies[name].to_numpy()

    return pd.DataFrame(parts), fitted, fallback, fitted_categories


def _fit_pipeline(frames: dict[str, pd.DataFrame], y_train: pd.Series,
                  factors: list[str], categorical: list[str], encoder: str,
                  scaler_name: str, algo: str, alpha: float):
    """Кодирует все части по статистикам train, масштабирует и обучает модель."""
    X_train_enc, means, fallback, cats = _encode(frames["train"], factors, categorical,
                                                 encoder, y_train)
    encoded = {}
    for name, frame in frames.items():
        if name == "train":
            continue
        part, _, _, _ = _encode(frame, factors, categorical, encoder, None, means,
                                fallback, cats)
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
    kwargs = {"alpha": alpha} if algo in ("Ridge", "Lasso") else {}
    model = algo_cls(**kwargs)
    model.fit(matrices["train"], y_train.to_numpy(dtype=float))
    return model, keep, matrices


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R²": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
    }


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


def split_parts(df: pd.DataFrame, target: str, factors: list[str],
                train_share: float, val_share: float,
                seed: int) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Делит данные на train/val/test так же, как это делает обучение модели."""
    y_all = pd.to_numeric(df[target], errors="coerce")
    data = df[factors]
    mask = y_all.notna()
    data, y_all = data[mask], y_all[mask]

    X_train, X_rest, y_train, y_rest = train_test_split(
        data, y_all, train_size=train_share, random_state=seed,
    )
    parts = {"train": (X_train, y_train)}
    if val_share > 0 and len(X_rest) > 10:
        rel = max(0.05, min(0.95, val_share / (1 - train_share)))
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, train_size=rel, random_state=seed,
        )
        parts["val"] = (X_val, y_val)
        parts["test"] = (X_test, y_test)
    else:
        parts["test"] = (X_rest, y_rest)
    return parts


def compare_candidates(df: pd.DataFrame, target: str, factors: list[str],
                       candidates: list[dict], folds: int = 5) -> list[dict]:
    """k-fold сравнение кандидатов на train+val — тест в оценке не участвует.

    Каждый кандидат задаёт свои параметры: алгоритм, alpha, кодирование,
    масштабирование, доли разбивки и random_state.
    """
    if not factors:
        raise ValueError("Не выбрано ни одного фактора.")
    if not candidates:
        raise ValueError("Не задано ни одного кандидата.")
    if folds < 2:
        raise ValueError("Число фолдов должно быть не меньше 2.")

    results = []
    for candidate in candidates:
        algo = candidate["algo"]
        alpha = float(candidate.get("alpha", 1.0))
        encoder = candidate.get("encoder", "One-Hot")
        scaler_name = candidate.get("scaler", "StandardScaler")
        seed = int(candidate.get("seed", 42))
        train_share = float(candidate.get("train_share", 0.7))
        val_share = float(candidate.get("val_share", 0.15))

        parts = split_parts(df, target, factors, train_share, val_share, seed)
        frames = [parts["train"][0]]
        labels = [parts["train"][1]]
        if "val" in parts:
            frames.append(parts["val"][0])
            labels.append(parts["val"][1])
        data = pd.concat(frames)
        y_all = pd.concat(labels)
        if len(data) < folds * 2:
            raise ValueError(f"«{algo}»: для {folds} фолдов нужно минимум "
                             f"{folds * 2} объектов, доступно {len(data)}.")

        categorical = [c for c in factors if detect_kind(df[c]) != "Числовой"]
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        rows: list[dict[str, float]] = []
        for train_idx, test_idx in splitter.split(data):
            model, _keep, matrices = _fit_pipeline(
                {"train": data.iloc[train_idx], "test": data.iloc[test_idx]},
                y_all.iloc[train_idx], factors, categorical, encoder, scaler_name,
                algo, alpha,
            )
            pred = model.predict(matrices["test"])
            rows.append(_metrics(y_all.iloc[test_idx].to_numpy(dtype=float), pred))

        summary = {}
        for metric in ("MAE", "MSE", "R²"):
            values = np.array([row[metric] for row in rows], dtype=float)
            summary[metric] = (float(values.mean()), float(values.std(ddof=1)))
        results.append({
            "algo": algo, "alpha": alpha, "encoder": encoder, "scaler": scaler_name,
            "seed": seed, "train_share": train_share, "val_share": val_share,
            "folds": folds, "n_cv": int(len(data)), "metrics": summary,
            "per_fold": rows,
        })
    return results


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

    parts = split_parts(df, target, factors, train_share, val_share, seed)
    X_train, y_train = parts["train"]
    X_test, y_test = parts["test"]
    X_val, y_val = parts.get("val", (None, None))

    frames = {"train": X_train, "test": X_test}
    if X_val is not None:
        frames["val"] = X_val
    model, keep, matrices = _fit_pipeline(frames, y_train, factors, categorical, encoder,
                                          scaler_name, algo, alpha)

    y_np = {"train": y_train.to_numpy(dtype=float),
            "test": y_test.to_numpy(dtype=float)}
    if y_val is not None:
        y_np["val"] = y_val.to_numpy(dtype=float)

    metrics = {part: _metrics(y_true, model.predict(matrices[part]))
               for part, y_true in y_np.items()}

    coefs = pd.DataFrame({
        "Фактор": keep,
        "Коэффициент": np.ravel(np.asarray(model.coef_, dtype=float)),
    })
    total = coefs["Коэффициент"].abs().sum() or 1.0
    coefs["Вклад, %"] = (coefs["Коэффициент"].abs() / total * 100).round(2)
    coefs = coefs.reindex(coefs["Коэффициент"].abs().sort_values(ascending=False).index)
    coefs["Ранг"] = np.arange(1, len(coefs) + 1)
    coefs = coefs.reset_index(drop=True)

    test_pred = model.predict(matrices["test"])
    ci = bootstrap_ci(y_np["test"], test_pred, seed=seed)

    return {
        "algo": algo,
        "scaler": scaler_name,
        "encoder": encoder,
        "intercept": float(model.intercept_),
        "n_factors": len(keep),
        "n_source": len(factors),
        "split": (int(len(matrices["train"])),
                  0 if X_val is None else int(len(matrices["val"])),
                  int(len(matrices["test"]))),
        "coefs": coefs,
        "metrics": metrics,
        "ci": ci,
        "n_boot": BOOTSTRAP_ITERS,
        "conf": BOOTSTRAP_CONF,
    }