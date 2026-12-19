import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


UNKNOWN_TOKENS = {"unknown", "n/a", "na", "null", "none", "nan", ""}
MAX_OH_CATEGORIES = 20
HIGH_CARD_THRESHOLD = 12
TARGET_SMOOTHING = 10.0

LEAK_KEYWORDS = (
    "value_price_usd",
    "sale_price_usd",
    "child_min_price",
    "child_max_price",
    "child_count",
)


def is_leak_column(col_name: str) -> bool:
    low = str(col_name).lower().strip()
    return any(k in low for k in LEAK_KEYWORDS)


CLASSIFICATION_ALGOS = {
    "LogisticRegression": "Логистическая регрессия",
    "DecisionTreeClassifier": "Дерево классификации",
    "RandomForestClassifier": "Случайный лес (классификация)",
    "GradientBoostingClassifier": "Градиентный бустинг (классификация)",
}
REGRESSION_ALGOS = {
    "LinearRegression": "Линейная регрессия",
    "Ridge": "Гребневая регрессия (Ridge)",
    "DecisionTreeRegressor": "Дерево решений",
    "RandomForestRegressor": "Случайный лес",
    "GradientBoostingRegressor": "Градиентный бустинг",
}
ALL_ALGO_RU = {**REGRESSION_ALGOS, **CLASSIFICATION_ALGOS}

CLASS_RATE_METRICS = ("Accuracy", "Precision", "Recall", "F1")
CLASS_ALL_METRICS = ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "TP", "FP", "TN", "FN")


def _log1p_safe(x):
    return np.log1p(np.maximum(0.0, np.asarray(x, dtype=float)))


def _expm1_safe(x):
    return np.maximum(0.0, np.expm1(np.clip(np.asarray(x, dtype=float), -20.0, 20.0)))


def _sigmoid(z):
    z_arr = np.clip(np.asarray(z, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def find_local_csv():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for d in [os.getcwd(), base_dir, os.path.join(os.getcwd(), "data"), os.path.join(base_dir, "data")]:
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if fname.lower().endswith(".csv"):
                return os.path.join(d, fname)
    return None


def _clean_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            non_na = df[col].dropna().astype(str)
            if len(non_na) > 0:
                sample = non_na.iloc[:20]
                if (sample.str.startswith("[") & sample.str.endswith("]")).mean() >= 0.5:
                    cleaned = (
                        non_na.str.replace("[", "", regex=False)
                        .str.replace("]", "", regex=False)
                        .str.replace("'", "", regex=False)
                        .str.split(",")
                        .str[0]
                        .str.strip()
                        .str[:24]
                    )
                    df.loc[cleaned.index, col] = cleaned
    return df


def read_csv_file(csv_path: str):
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
    sep = ";" if first_line.count(";") > first_line.count(",") else ","

    df = None
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin1"):
        try:
            df = pd.read_csv(csv_path, sep=sep, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        df = pd.read_csv(csv_path, sep=sep, encoding="latin1")
    return _clean_dataframe_columns(df), sep, os.path.basename(csv_path)


def _looks_like_id_name(col_name: str) -> bool:
    low = col_name.lower().strip()
    return low in ("id", "refid", "row_id", "index") or low.endswith("_id") or low.startswith("id_")


def _is_unknown_mask(ser: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(ser):
        return pd.Series(False, index=ser.index)
    return ser.notna() & ser.astype(str).str.strip().str.lower().isin(UNKNOWN_TOKENS)


def _parse_numeric_ignoring_unknown(ser: pd.Series) -> tuple[pd.Series, bool, bool]:
    """
    Возвращает (series, is_numeric_after_unknown, has_unknown_tokens).
    Корректно распознаёт subscribers_count (где смешаны числа и 'Unknown'),
    но оставляет малокардинальные анкетные признаки (has_photo 0/1/Unknown) категориальными.
    """
    if pd.api.types.is_numeric_dtype(ser):
        return ser, True, False

    unk_mask = _is_unknown_mask(ser)
    has_unk = bool(unk_mask.any())
    valid_text = ser[ser.notna() & ~unk_mask].astype(str).str.strip().str.replace(",", ".", regex=False)
    if len(valid_text) == 0:
        return ser, False, has_unk

    conv = pd.to_numeric(valid_text, errors="coerce")
    share_num = float(conv.notna().mean())
    if share_num < 0.85:
        return ser, False, has_unk

    full_clean = ser.where(ser.notna() & ~unk_mask, np.nan).astype(object)
    full_num = pd.to_numeric(
        full_clean.where(full_clean.notna(), "").astype(str).str.strip()
        .str.replace(",", ".", regex=False).where(full_clean.notna(), np.nan),
        errors="coerce",
    )
    return full_num, True, has_unk


def infer_feature_specs(df: pd.DataFrame) -> list:
    """
    Определяет типы столбцов с учётом явных NaN и строковых 'Unknown':
    - если >15 уникальных не-Unknown числовых значений (subscribers_count) -> 'Числовой';
    - если <=15 (has_photo 0/1/Unknown, gender, marital_status 0..7/Unknown) -> 'Категориальный'.
    """
    n_rows = max(len(df), 1)
    specs = []
    for col in df.columns:
        raw_ser = df[col]
        nan_cnt = int(raw_ser.isna().sum())
        unk_cnt = int(_is_unknown_mask(raw_ser).sum())
        miss_pct = round(float((nan_cnt + unk_cnt) / n_rows * 100.0), 2)

        parsed_ser, is_num, has_unk = _parse_numeric_ignoring_unknown(raw_ser)
        uniq_total = int(raw_ser.dropna().astype(str).nunique())
        uniq_non_unk = int(parsed_ser.dropna().nunique())

        if pd.api.types.is_numeric_dtype(raw_ser):
            uniq_vals = set(raw_ser.dropna().unique())
            if _looks_like_id_name(col):
                dt = "Идентификатор"
            elif 0 < len(uniq_vals) <= 2 and uniq_vals.issubset({0, 1, 0.0, 1.0}):
                dt = "Бинарный"
            else:
                dt = "Числовой"
            uniq_out = int(raw_ser.nunique(dropna=True))
        elif is_num and (not has_unk or uniq_non_unk > 15):
            dt = "Идентификатор" if _looks_like_id_name(col) else "Числовой"
            uniq_out = uniq_non_unk
        elif is_num and has_unk and uniq_non_unk <= 15:
            dt = "Категориальный"
            uniq_out = uniq_total
        else:
            if _looks_like_id_name(col) or (uniq_total / n_rows > 0.7 and uniq_total > 50):
                dt = "Идентификатор"
            else:
                dt = "Категориальный"
            uniq_out = uniq_total

        specs.append({
            "col_name": col,
            "data_type": dt,
            "nan_count": nan_cnt,
            "unknown_count": unk_cnt,
            "missing_pct": miss_pct,
            "unique_count": uniq_out,
        })
    return specs


def infer_task_type(df: pd.DataFrame, target_col: str, feature_specs: list | None = None) -> str:
    if not target_col or target_col not in df.columns:
        return "Регрессия"
    spec_map = {s["col_name"]: s for s in (feature_specs or [])}
    sp = spec_map.get(target_col)
    if sp:
        dt = sp["data_type"]
        uniq = int(sp["unique_count"])
        if dt in ("Бинарный", "Категориальный") and 2 <= uniq <= 20:
            return "Классификация"
        if target_col.lower() in ("target", "label", "class", "is_bot", "y") and 2 <= uniq <= 20:
            return "Классификация"
        return "Регрессия"
    ser = df[target_col].dropna()
    uniq = ser.nunique()
    if not pd.api.types.is_numeric_dtype(ser) or uniq <= 10:
        return "Классификация" if 2 <= uniq <= 20 else "Регрессия"
    return "Регрессия"


def pick_default_targets(feature_specs: list) -> tuple:
    names = [s["col_name"] for s in feature_specs]
    lower_map = {n.lower(): n for n in names}

    if "price_usd" in names and "loves_count" in names:
        return "price_usd", "loves_count"
    if "target" in lower_map:
        t_col = lower_map["target"]
        num_others = [s["col_name"] for s in feature_specs if s["data_type"] == "Числовой" and s["col_name"] != t_col]
        first = num_others[0] if num_others else t_col
        return first, t_col

    num_cols = [s["col_name"] for s in feature_specs if s["data_type"] == "Числовой"]
    if not num_cols:
        num_cols = [s["col_name"] for s in feature_specs if s["data_type"] == "Бинарный"]
    if not num_cols:
        num_cols = names
    return num_cols[0], (num_cols[1] if len(num_cols) > 1 else num_cols[0])


def count_clean_rows(df: pd.DataFrame, exclude_cols: list | None = None) -> int:
    """Количество строк вообще без явных NaN и без строковых 'Unknown' (ЛР3 п. 3б)."""
    exc = set(exclude_cols or []) | {"_db_obj_id"}
    cols = [c for c in df.columns if c not in exc]
    if not cols or df.empty:
        return 0
    bad = pd.Series(False, index=df.index)
    for c in cols:
        bad = bad | df[c].isna() | _is_unknown_mask(df[c])
    return int((~bad).sum())


def apply_universal_filter(
    df: pd.DataFrame,
    target_col: str,
    cap_99_target: bool = False,
    filter_col: str = "",
    filter_max_val: str = "",
    task_type: str = "Регрессия",
    train_only: bool = False,
    train_frac: float = 0.75,
    random_state: int = 42,
) -> pd.DataFrame:
    out = df.copy()
    if target_col in out.columns:
        if task_type == "Классификация":
            out = out[out[target_col].notna() & ~_is_unknown_mask(out[target_col])].copy()
        else:
            out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
            out = out[out[target_col].notna()].copy()

    if filter_col and filter_col in out.columns and str(filter_max_val).strip() != "":
        try:
            thr = float(str(filter_max_val).strip())
            ser_f, is_n, _ = _parse_numeric_ignoring_unknown(out[filter_col])
            if is_n:
                out = out[ser_f.notna() & (ser_f <= thr)].copy()
        except ValueError:
            pass

    if task_type != "Классификация" and cap_99_target and target_col in out.columns and len(out) > 20:
        out = out[out[target_col] <= out[target_col].quantile(0.99)].copy()

    if train_only and len(out) > 20:
        strat = None
        if task_type == "Классификация" and target_col in out.columns:
            vc = out[target_col].astype(str).value_counts()
            if len(vc) >= 2 and int(vc.min()) >= 2:
                strat = out[target_col].astype(str)
        out, _ = train_test_split(out, train_size=float(train_frac), random_state=int(random_state), stratify=strat)
    return out


def compute_class_balance(df: pd.DataFrame, target_col: str) -> dict:
    if not target_col or target_col not in df.columns:
        return {"counts": {}, "shares": {}, "ratio": 1.0, "imbalanced": False}
    s = df[target_col].dropna()
    s = s[~_is_unknown_mask(s)].astype(str)
    vc = s.value_counts().sort_index()
    total = int(vc.sum()) or 1
    counts = {str(k): int(v) for k, v in vc.items()}
    shares = {str(k): round(float(v / total * 100.0), 2) for k, v in vc.items()}
    ratio = float(vc.max() / vc.min()) if (len(vc) >= 2 and vc.min() > 0) else 1.0
    return {"counts": counts, "shares": shares, "ratio": round(ratio, 2), "imbalanced": ratio >= 2.0}


def compute_corr_matrix(df: pd.DataFrame, feature_specs: list, target_col: str = "") -> pd.DataFrame:
    num_cols = [
        s["col_name"] for s in feature_specs
        if s["data_type"] in ("Числовой", "Бинарный") and s["col_name"] in df.columns
    ]
    if target_col and target_col in df.columns and target_col not in num_cols:
        _, is_n, _ = _parse_numeric_ignoring_unknown(df[target_col])
        if is_n:
            num_cols.append(target_col)
    cols_use = num_cols[:20]
    if target_col in num_cols and target_col not in cols_use:
        cols_use[-1] = target_col
    if len(cols_use) < 2:
        return pd.DataFrame()
    work = pd.DataFrame(index=df.index)
    for c in cols_use:
        s, _, _ = _parse_numeric_ignoring_unknown(df[c])
        work[c] = pd.to_numeric(s, errors="coerce")
    return work.corr()


def compute_eda_stats(df: pd.DataFrame, feature_specs: list) -> list:
    n_total = max(len(df), 1)
    stats_list = []
    for spec in feature_specs:
        col, dt = spec["col_name"], spec["data_type"]
        if col not in df.columns:
            continue
        ser = df[col]
        nan_cnt = int(ser.isna().sum())
        unk_cnt = int(_is_unknown_mask(ser).sum())
        non_null = int(len(ser) - nan_cnt - unk_cnt)
        miss_pct = round(float((nan_cnt + unk_cnt) / n_total * 100.0), 2)

        if dt in ("Числовой", "Бинарный"):
            parsed, is_n, _ = _parse_numeric_ignoring_unknown(ser)
            if is_n and pd.api.types.is_numeric_dtype(parsed):
                valid = parsed.dropna().astype(float)
                uniq = int(valid.nunique())
                if len(valid) > 0:
                    q25, q75 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
                    iqr = q75 - q25
                    outlier_pct = (
                        0.0 if (dt == "Бинарный" or iqr == 0)
                        else float(((valid < q25 - 1.5 * iqr) | (valid > q75 + 1.5 * iqr)).mean() * 100.0)
                    )
                    stats_list.append({
                        "col_name": col, "data_type": dt,
                        "non_null_count": non_null, "nan_count": nan_cnt, "unknown_count": unk_cnt,
                        "missing_pct": miss_pct, "unique_count": uniq,
                        "min_or_mode": f"{valid.min():.2f}", "max_val": f"{valid.max():.2f}",
                        "mean_val": round(float(valid.mean()), 3),
                        "median_val": round(float(valid.median()), 3),
                        "std_val": round(float(valid.std(ddof=1)), 3) if len(valid) > 1 else 0.0,
                        "outlier_pct": round(outlier_pct, 2),
                    })
                    continue

        s_cat = ser.fillna("NaN").astype(str)
        uniq = int(ser.fillna("Unknown").astype(str).nunique())
        vc = s_cat.value_counts()
        mode_val = vc.index[0] if len(vc) > 0 else "-"
        mode_cnt = int(vc.iloc[0]) if len(vc) > 0 else 0
        stats_list.append({
            "col_name": col, "data_type": dt,
            "non_null_count": non_null, "nan_count": nan_cnt, "unknown_count": unk_cnt,
            "missing_pct": miss_pct, "unique_count": uniq,
            "min_or_mode": f"Мода: {mode_val[:18]}", "max_val": f"N={mode_cnt}",
            "mean_val": None, "median_val": None, "std_val": None, "outlier_pct": None,
        })
    return stats_list


def compute_pivot_table(
    df: pd.DataFrame, col1: str, col2: str, target_col: str = "",
    mode: str = "target_mean", top_n: int = 8
) -> pd.DataFrame:
    """
    Сводная таблица (ЛР3 п. 3б и 3е):
    - mode='target_mean': среднее target (доля класса 1) по парам категорий;
    - mode='count': количество объектов в каждой комбинации (проверка дубликатов).
    """
    if col1 not in df.columns or col2 not in df.columns or col1 == col2:
        return pd.DataFrame()
    work = pd.DataFrame(index=df.index)
    s1 = df[col1].fillna("Unknown").astype(str)
    s2 = df[col2].fillna("Unknown").astype(str)
    top1 = s1.value_counts().nlargest(top_n).index
    top2 = s2.value_counts().nlargest(top_n).index
    work[col1] = s1.where(s1.isin(top1), other="прочее")
    work[col2] = s2.where(s2.isin(top2), other="прочее")

    if mode == "count" or not target_col or target_col not in df.columns:
        work["_v"] = 1
        piv = work.groupby([col1, col2], as_index=False)["_v"].count().pivot(
            index=col1, columns=col2, values="_v"
        ).fillna(0).astype(int)
        return piv

    y_num, is_n, _ = _parse_numeric_ignoring_unknown(df[target_col])
    if is_n:
        work["_v"] = pd.to_numeric(y_num, errors="coerce")
    else:
        pos = sorted(df[target_col].dropna().astype(str).unique())[-1]
        work["_v"] = (df[target_col].astype(str) == pos).astype(float)
    piv = work.groupby([col1, col2], as_index=False)["_v"].mean().pivot(
        index=col1, columns=col2, values="_v"
    ).round(3)
    return piv


def compute_binned_target_rate(df: pd.DataFrame, col: str, target_col: str, q: int = 5) -> pd.DataFrame:
    """Доля класса 1 (%) по квантильным бинам числового признака (КВ2 из ЛР3)."""
    if col not in df.columns or target_col not in df.columns:
        return pd.DataFrame(columns=["Интервал", "Количество", "Доля_%"])
    x, is_n, _ = _parse_numeric_ignoring_unknown(df[col])
    if not is_n:
        return pd.DataFrame(columns=["Интервал", "Количество", "Доля_%"])
    y_raw = df[target_col]
    y_num, y_is_n, _ = _parse_numeric_ignoring_unknown(y_raw)
    if y_is_n:
        y = pd.to_numeric(y_num, errors="coerce")
        uniq = sorted(y.dropna().unique())
        if len(uniq) == 2 and set(uniq) != {0, 1}:
            y = (y == uniq[1]).astype(float)
    else:
        pos = sorted(y_raw.dropna().astype(str).unique())[-1]
        y = (y_raw.astype(str) == pos).astype(float)

    valid = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": y}).dropna()
    if len(valid) < 5 or valid["x"].nunique() < 2:
        return pd.DataFrame(columns=["Интервал", "Количество", "Доля_%"])
    try:
        bins = pd.qcut(valid["x"], q=q, duplicates="drop")
    except Exception:
        return pd.DataFrame(columns=["Интервал", "Количество", "Доля_%"])
    grp = valid.groupby(bins, observed=False)["y"].agg(Количество="count", Доля="mean").reset_index()
    grp["Интервал"] = [
        f"{iv.left:.0f}–{iv.right:.0f}" if abs(iv.right) >= 10 else f"{iv.left:.2f}–{iv.right:.2f}"
        for iv in grp.iloc[:, 0]
    ]
    grp["Доля_%"] = (grp["Доля"] * 100.0).round(2)
    return grp[["Интервал", "Количество", "Доля_%"]]


def _cramers_v(chi2: float, n: int, r: int, k: int) -> float:
    denom = n * max(1, min(r - 1, k - 1))
    return float(np.sqrt(max(0.0, chi2 / max(denom, 1))))


def suggest_encoder_for_feature(col_name: str, data_type: str, unique_count: int, has_unknown: bool = False) -> str:
    """Автоматический подбор кодировщика по логике ЛР3 (без привязки к именам столбцов)."""
    if data_type == "Числовой":
        return "—"
    low = col_name.lower()
    if unique_count > HIGH_CARD_THRESHOLD:
        return "BinaryEncoder"
    if any(tok in low for tok in ("status", "rating", "score", "grade", "level", "rank")) and unique_count >= 4:
        return "TargetEncoder"
    if has_unknown and 4 <= unique_count <= HIGH_CARD_THRESHOLD:
        return "TargetEncoder"
    return "OneHotEncoder"


def find_useful_cat_factors(df: pd.DataFrame, cat_cols: list, target_col: str, min_diff: float = 0.20) -> tuple[set, pd.DataFrame]:
    """Аналог find_useful_cat_factors_mar из ЛР3 (п. 3д): разница долей класса 1 между категориями."""
    if target_col not in df.columns:
        return set(), pd.DataFrame()
    y_raw = df[target_col]
    y_num, y_is_n, _ = _parse_numeric_ignoring_unknown(y_raw)
    if y_is_n:
        y = pd.to_numeric(y_num, errors="coerce")
        uniq = sorted(y.dropna().unique())
        if len(uniq) == 2 and set(uniq) != {0, 1}:
            y = (y == uniq[1]).astype(float)
    else:
        pos = sorted(y_raw.dropna().astype(str).unique())[-1]
        y = (y_raw.astype(str) == pos).astype(float)

    useful = set()
    rows = []
    for col in cat_cols:
        if col not in df.columns or col == target_col:
            continue
        tmp = pd.DataFrame({"c": df[col].fillna("Unknown").astype(str), "y": y}).dropna(subset=["y"])
        if tmp.empty:
            continue
        st = tmp.groupby("c")["y"].agg(["mean", "count"])
        valid = st[st["count"] >= 10]
        if len(valid) < 2:
            valid = st
        if len(valid) < 2:
            diff = 0.0
            mn, mx = float(valid["mean"].min()), float(valid["mean"].max())
        else:
            mn, mx = float(valid["mean"].min()), float(valid["mean"].max())
            diff = mx - mn
        if diff > min_diff:
            useful.add(col)
        rows.append({"Фактор": col, "Мин_доля": round(mn, 3), "Макс_доля": round(mx, 3), "Разница": round(diff, 3)})
    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df = res_df.sort_values("Разница", ascending=False).reset_index(drop=True)
    return useful, res_df


def _build_proxy_df_for_collinearity(df: pd.DataFrame, cols: list, feature_specs: list) -> pd.DataFrame:
    """
    Числовые признаки -> медиана; категориальные -> коды (или частота для высокой кардинальности),
    как в ЛР3 п. 3г и 3е, чтобы выявлять коллинеарность в обоих типах признаков.
    """
    spec_map = {s["col_name"]: s for s in feature_specs}
    proxy = pd.DataFrame(index=df.index)
    for col in cols:
        if col not in df.columns:
            continue
        dt = spec_map.get(col, {}).get("data_type", "Категориальный")
        if dt in ("Числовой", "Бинарный"):
            p, is_n, _ = _parse_numeric_ignoring_unknown(df[col])
            if is_n:
                s = pd.to_numeric(p, errors="coerce")
                med = s.median()
                proxy[col] = s.fillna(0.0 if pd.isna(med) else med).astype(float)
                continue
        s_cat = df[col].fillna("Unknown").astype(str)
        if s_cat.nunique() > HIGH_CARD_THRESHOLD:
            freq = s_cat.value_counts()
            proxy[col] = s_cat.map(freq).astype(float)
        else:
            conv = pd.to_numeric(s_cat.replace("Unknown", "-1"), errors="coerce")
            if conv.notna().mean() >= 0.85:
                proxy[col] = conv.fillna(-1.0).astype(float)
            else:
                proxy[col] = pd.Categorical(s_cat).codes.astype(float)
    return proxy


def find_collinear_pairs(
    df: pd.DataFrame, target_col: str, feature_specs: list,
    cols: list | None = None, num_thr: float = 0.70, cat_thr: float = 0.75
) -> tuple[list, set]:
    """Возвращает (список пар [{f1, f2, r, r1_y, r2_y, drop_col, group}], множество_к_удалению)."""
    spec_map = {s["col_name"]: s for s in feature_specs}
    use_cols = [c for c in (cols or [s["col_name"] for s in feature_specs]) if c != target_col and c in df.columns]
    use_cols = [
        c for c in use_cols
        if spec_map.get(c, {}).get("data_type") != "Идентификатор" and not is_leak_column(c)
    ]
    if len(use_cols) < 2 or target_col not in df.columns:
        return [], set()

    y_raw, y_is_n, _ = _parse_numeric_ignoring_unknown(df[target_col])
    if y_is_n:
        y = pd.to_numeric(y_raw, errors="coerce")
    else:
        y = pd.Series(pd.Categorical(df[target_col].fillna("Unknown").astype(str)).codes, index=df.index, dtype=float)
    y = y.fillna(y.median() if y.notna().any() else 0.0)

    num_cols = [c for c in use_cols if spec_map.get(c, {}).get("data_type") in ("Числовой", "Бинарный")]
    cat_cols = [c for c in use_cols if c not in num_cols]

    pairs = []
    to_drop = set()

    for grp_name, grp_cols, thr in (("Числовые", num_cols, num_thr), ("Категориальные", cat_cols, cat_thr)):
        if len(grp_cols) < 2:
            continue
        proxy = _build_proxy_df_for_collinearity(df, grp_cols, feature_specs)
        proxy["_target"] = y.values
        corr = proxy.corr()
        y_abs = corr["_target"].drop("_target").abs().fillna(0.0)

        ordered = list(y_abs.sort_values(ascending=False).index)
        kept = []
        for col in ordered:
            clash = None
            for k in kept:
                r_val = corr.loc[col, k]
                if pd.notna(r_val) and abs(float(r_val)) >= thr:
                    clash = (k, float(r_val))
                    break
            if clash is not None:
                partner, r_val = clash
                to_drop.add(col)
                pairs.append({
                    "f1": partner, "f2": col, "r": round(r_val, 3),
                    "r1_y": round(float(y_abs[partner]), 3),
                    "r2_y": round(float(y_abs[col]), 3),
                    "drop_col": col, "group": grp_name,
                })
            else:
                kept.append(col)

    return pairs, to_drop


def compute_hypotheses(
    df: pd.DataFrame, target_col: str, feature_specs: list,
    existing_hyps: dict = None, task_type: str = "Регрессия"
) -> list:
    results = []
    n_total = max(len(df), 1)
    is_cls = task_type == "Классификация"

    y_raw = df[target_col] if target_col in df.columns else pd.Series(dtype=object)
    y_num, y_is_num, _ = _parse_numeric_ignoring_unknown(y_raw)
    is_binary_cls = False
    if is_cls and target_col in df.columns:
        valid_y = y_raw.dropna()
        valid_y = valid_y[~_is_unknown_mask(valid_y)]
        is_binary_cls = valid_y.astype(str).nunique() == 2
        if is_binary_cls:
            if y_is_num:
                vals_u = sorted(pd.to_numeric(y_num, errors="coerce").dropna().unique())
                y_bin = (pd.to_numeric(y_num, errors="coerce") == vals_u[-1]).astype(float)
            else:
                pos = sorted(valid_y.astype(str).unique())[-1]
                y_bin = (y_raw.astype(str) == pos).astype(float).where(y_raw.notna())
        else:
            y_bin = None
    else:
        y_bin = None

    for spec in feature_specs:
        col, dt = spec["col_name"], spec["data_type"]
        if col == target_col or col not in df.columns:
            continue

        prev = existing_hyps.get(col) if existing_hyps else None
        suggested_enc = suggest_encoder_for_feature(
            col, dt, int(spec.get("unique_count", 0)), int(spec.get("unknown_count", 0)) > 0
        )
        enc_name = prev.get("encoder_name") if (prev and prev.get("encoder_name")) else suggested_enc

        if is_leak_column(col):
            htxt = (
                prev["hypothesis_text"]
                if (prev and prev.get("hypothesis_text"))
                else f"Утечка данных ({col}) — прокси целевого признака"
            )
            results.append({
                "col_name": col, "data_type": dt, "test_name": None,
                "hypothesis_text": htxt, "stat_value": 0.0, "p_value": 1.0,
                "n_obs": int(df[col].notna().sum()), "dep_kind": "Слабая / отсутствует",
                "significance": "Низкая", "conclusion": "Исключено: утечка данных",
                "encoder_name": "—", "included_in_model": False,
            })
            continue

        if dt == "Идентификатор":
            inc = bool(prev["included_in_model"]) if prev else False
            htxt = prev["hypothesis_text"] if (prev and prev.get("hypothesis_text")) else f"Служебный код ({col}), влияние на {target_col} отсутствует"
            results.append({
                "col_name": col, "data_type": dt, "test_name": "Технический идентификатор",
                "hypothesis_text": htxt, "stat_value": 0.0, "p_value": 1.0,
                "n_obs": int(df[col].notna().sum()), "dep_kind": "Слабая / отсутствует",
                "significance": "Низкая", "conclusion": "Служебный идентификатор",
                "encoder_name": "—", "included_in_model": inc,
            })
            continue

        stat_val, p_val = 0.0, 1.0
        if is_cls:
            if dt == "Числовой":
                x_num, _, _ = _parse_numeric_ignoring_unknown(df[col])
                y_use = y_bin if is_binary_cls else pd.Series(pd.Categorical(y_raw.fillna("Unknown").astype(str)).codes, index=df.index, dtype=float)
                valid = pd.DataFrame({"x": pd.to_numeric(x_num, errors="coerce"), "y": y_use}).dropna()
                n_obs = int(len(valid))
                test_name = "Корреляция Пирсона" if is_binary_cls else "Критерий Краскела-Уоллиса"
                default_hyp = f"Значение {col} различается между классами {target_col}"
                if is_binary_cls and n_obs >= 5 and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
                    try:
                        r_v, p_v = stats.pearsonr(valid["x"], valid["y"])
                        stat_val = 0.0 if np.isnan(r_v) else float(r_v)
                        p_val = 1.0 if np.isnan(p_v) else float(p_v)
                    except Exception:
                        pass
                    abs_r = abs(stat_val)
                    if p_val < 0.001 and abs_r >= 0.15:
                        signif = "Высокая"
                        dep_kind = "Прямая линейная" if stat_val > 0 else "Обратная линейная"
                    elif abs_r >= 0.05 and p_val < 0.05:
                        signif = "Средняя"
                        dep_kind = "Прямая нелинейная" if stat_val > 0 else "Обратная нелинейная"
                    else:
                        signif = "Низкая"
                        dep_kind = "Слабая / отсутствует"
                    conc = f"r={stat_val:.3f}, p={p_val:.2e}" if abs_r >= 0.05 else f"Слабый (|r|<0.05: {stat_val:.3f})"
                    inc_auto = abs_r >= 0.05 and p_val < 0.05
                else:
                    groups = [g["x"].values for _, g in valid.groupby("y") if len(g) >= 2]
                    if len(groups) >= 2:
                        try:
                            h_st, p_v = stats.kruskal(*groups)
                            stat_val, p_val = float(h_st), float(p_v)
                        except Exception:
                            pass
                    signif = "Высокая" if p_val < 0.001 else ("Средняя" if p_val < 0.05 else "Низкая")
                    dep_kind = "Различие долей классов" if p_val < 0.05 else "Слабая / отсутствует"
                    conc = f"H={stat_val:.1f}, p={p_val:.2e}" if p_val < 0.05 else f"Незначимо (p={p_val:.3f})"
                    inc_auto = p_val < 0.05
            else:
                s_cat = df[col].fillna("Unknown").astype(str)
                s_y = y_raw.dropna()
                s_y = s_y[~_is_unknown_mask(s_y)].astype(str)
                tmp = pd.DataFrame({"c": s_cat.loc[s_y.index], "y": s_y})
                n_obs = int(len(tmp))
                ct = pd.crosstab(tmp["c"], tmp["y"])
                test_name = "Хи-квадрат (V Крамера)"
                default_hyp = f"Категории {col} влияют на распределение классов {target_col}"
                v_cramer = 0.0
                if ct.shape[0] >= 2 and ct.shape[1] >= 2 and n_obs >= 5:
                    try:
                        chi2, p_v, _, _ = stats.chi2_contingency(ct)
                        p_val = float(p_v)
                        v_cramer = _cramers_v(float(chi2), n_obs, ct.shape[0], ct.shape[1])
                        stat_val = v_cramer
                    except Exception:
                        pass
                diff_txt = ""
                diff_val = 0.0
                if is_binary_cls and y_bin is not None:
                    tb = pd.DataFrame({"c": s_cat, "y": y_bin}).dropna(subset=["y"])
                    st = tb.groupby("c")["y"].agg(["mean", "count"])
                    v_st = st[st["count"] >= 10] if len(st[st["count"] >= 10]) >= 2 else st
                    if len(v_st) >= 2:
                        diff_val = float(v_st["mean"].max() - v_st["mean"].min())
                        diff_txt = f", Δдоли={diff_val * 100:.1f}%"
                if p_val < 0.001 and (v_cramer >= 0.25 or diff_val > 0.20):
                    signif, dep_kind = "Высокая", "Различие долей классов"
                elif p_val < 0.05 and (v_cramer >= 0.08 or diff_val > 0.10):
                    signif, dep_kind = "Средняя", "Различие долей классов"
                else:
                    signif, dep_kind = "Низкая", "Слабая / отсутствует"
                conc = f"V={v_cramer:.3f}, p={p_val:.2e}{diff_txt}" if p_val < 0.05 else f"Незначимо (p={p_val:.3f}{diff_txt})"
                inc_auto = (diff_val > 0.20) if is_binary_cls else (p_val < 0.05 and v_cramer >= 0.08)
        else:
            valid = pd.DataFrame({"x": df[col], "y": pd.to_numeric(y_raw, errors="coerce")}).dropna(subset=["y"])
            if dt in ("Числовой", "Бинарный"):
                x_p, _, _ = _parse_numeric_ignoring_unknown(valid["x"])
                valid["x"] = pd.to_numeric(x_p, errors="coerce")
            valid = valid.dropna()
            n_obs = int(len(valid))
            miss_rate = 1.0 - n_obs / n_total

            if dt == "Бинарный":
                test_name = "U-критерий Манна-Уитни"
                default_hyp = f"Значение признака {col} (0 или 1) влияет на {target_col}"
                g0 = valid[valid["x"] == 0]["y"].values
                g1 = valid[valid["x"] == 1]["y"].values
                if len(g0) >= 2 and len(g1) >= 2:
                    try:
                        u_st, p_val = stats.mannwhitneyu(g0, g1, alternative="two-sided")
                        stat_val, p_val = float(u_st), float(p_val)
                    except Exception:
                        pass
                m0 = float(np.mean(g0)) if len(g0) else 0.0
                m1 = float(np.mean(g1)) if len(g1) else 0.0
                diff_pct = abs(m1 - m0) / max(abs(m0), 1e-6) * 100.0
                if p_val < 0.001 and diff_pct >= 25:
                    dep_kind, signif = "Категориальная (ступенчатая)", "Высокая"
                elif p_val < 0.05:
                    dep_kind, signif = "Категориальная (ступенчатая)", "Средняя"
                else:
                    dep_kind, signif = "Слабая / отсутствует", "Низкая"
                conc = f"Ср. при 0: {m0:.2f}, при 1: {m1:.2f} (p={p_val:.2e})" if p_val < 0.05 else f"Незначимо (p={p_val:.3f})"
                inc_auto = (signif in ("Высокая", "Средняя")) and (miss_rate < 0.92)
            elif dt == "Числовой":
                test_name = "Корреляция Спирмена"
                default_hyp = f"С ростом {col} закономерно изменяется {target_col}"
                r_p = 0.0
                if n_obs >= 5 and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
                    try:
                        rho, p_v = stats.spearmanr(valid["x"], valid["y"])
                        stat_val = 0.0 if np.isnan(rho) else float(rho)
                        p_val = 1.0 if np.isnan(p_v) else float(p_v)
                        r_raw, _ = stats.pearsonr(valid["x"].astype(float), valid["y"].astype(float))
                        r_p = 0.0 if np.isnan(r_raw) else abs(float(r_raw))
                    except Exception:
                        pass
                abs_r = abs(stat_val)
                if p_val < 0.001 and abs_r >= 0.25:
                    signif = "Высокая"
                    dep_kind = (
                        ("Прямая линейная" if stat_val > 0 else "Обратная линейная")
                        if r_p >= 0.3 else ("Прямая нелинейная" if stat_val > 0 else "Обратная нелинейная")
                    )
                elif p_val < 0.05 and abs_r >= 0.08:
                    signif = "Средняя"
                    dep_kind = "Прямая нелинейная" if stat_val > 0 else "Обратная нелинейная"
                else:
                    signif = "Низкая"
                    dep_kind = "Слабая / отсутствует"
                conc = f"Подтверждена (rho={stat_val:.3f}, p={p_val:.2e})" if p_val < 0.05 else f"Не подтверждена (rho={stat_val:.3f}, p={p_val:.3f})"
                inc_auto = (signif in ("Высокая", "Средняя")) and (miss_rate < 0.92)
            else:
                test_name = "Критерий Краскела-Уоллиса"
                default_hyp = f"Группы категории {col} различаются по {target_col}"
                top_cats = valid["x"].astype(str).value_counts().nlargest(10).index
                sub = valid[valid["x"].astype(str).isin(top_cats)]
                groups = [sub[sub["x"].astype(str) == c]["y"].values for c in top_cats if len(sub[sub["x"].astype(str) == c]) >= 2]
                if len(groups) >= 2:
                    try:
                        h_st, p_v = stats.kruskal(*groups)
                        stat_val, p_val = float(h_st), float(p_v)
                    except ValueError:
                        pass
                if p_val < 0.001 and stat_val >= 80:
                    dep_kind, signif = "Категориальная (групповая)", "Высокая"
                elif p_val < 0.05:
                    dep_kind, signif = "Категориальная (групповая)", "Средняя"
                else:
                    dep_kind, signif = "Слабая / отсутствует", "Низкая"
                conc = f"Подтверждена (H={stat_val:.1f}, p={p_val:.2e})" if p_val < 0.05 else f"Незначимо (p={p_val:.3f})"
                inc_auto = (signif in ("Высокая", "Средняя")) and (miss_rate < 0.92)

        inc = bool(prev["included_in_model"]) if prev else inc_auto
        htxt = prev["hypothesis_text"] if (prev and prev.get("hypothesis_text")) else default_hyp

        results.append({
            "col_name": col, "data_type": dt, "test_name": test_name,
            "hypothesis_text": htxt, "stat_value": round(stat_val, 4), "p_value": p_val,
            "n_obs": n_obs, "dep_kind": dep_kind, "significance": signif,
            "conclusion": conc, "encoder_name": enc_name, "included_in_model": inc,
        })

    return results


def compute_group_aggregation(df: pd.DataFrame, feature_col: str, target_col: str, top_n: int = 10) -> pd.DataFrame:
    if feature_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame(columns=["Группа", "Количество", "Среднее", "Медиана"])
    x_raw = df[feature_col]
    y_num, y_is_n, _ = _parse_numeric_ignoring_unknown(df[target_col])
    if y_is_n:
        y = pd.to_numeric(y_num, errors="coerce")
    else:
        pos = sorted(df[target_col].dropna().astype(str).unique())[-1]
        y = (df[target_col].astype(str) == pos).astype(float)

    x_num, x_is_n, _ = _parse_numeric_ignoring_unknown(x_raw)
    if x_is_n and x_num.nunique(dropna=True) > 15:
        sub = pd.DataFrame({"x": pd.to_numeric(x_num, errors="coerce"), "y": y}).dropna()
        try:
            sub["_grp"] = pd.qcut(sub["x"], q=6, duplicates="drop").astype(str)
            grp_col = "_grp"
        except Exception:
            grp_col = "x"
    else:
        sub = pd.DataFrame({"x": x_raw.fillna("Unknown").astype(str), "y": y}).dropna(subset=["y"])
        grp_col = "x"

    agg = (
        sub.groupby(grp_col, dropna=False)["y"]
        .agg(Количество="count", Среднее="mean", Медиана="median")
        .sort_values(by="Количество", ascending=False)
        .head(top_n)
        .reset_index()
    )
    agg.columns = ["Группа", "Количество", "Среднее", "Медиана"]
    agg["Среднее"] = agg["Среднее"].round(3)
    agg["Медиана"] = agg["Медиана"].round(3)
    return agg


# ----------------------------------------------------------------------
# Кодирование, масштабирование и совместимость с app_old.db (ModelTestPage)
# ----------------------------------------------------------------------
def _parse_imputer_name(imputer_name: str) -> tuple[str, bool]:
    low = str(imputer_name or "").lower()
    num_strat = "mean" if "mean" in low or "средн" in low else "median"
    cat_use_unknown = ("unknown" in low) or ("мода" not in low and "most_frequent" not in low)
    return num_strat, cat_use_unknown


def _scaler_label_shared(name: str) -> str:
    if "StandardScaler" in name:
        return "StandardScaler"
    if "MinMaxScaler" in name:
        return "MinMaxScaler"
    if "RobustScaler" in name:
        return "RobustScaler"
    return "Без масштабирования"


def _make_scaler(name: str):
    if "StandardScaler" in name:
        return StandardScaler()
    if "MinMaxScaler" in name:
        return MinMaxScaler()
    if "RobustScaler" in name:
        return RobustScaler()
    return None


def _encoder_to_shared(enc_name: str) -> str:
    mapping = {
        "OneHotEncoder": "One-Hot",
        "BinaryEncoder": "Бинарное",
        "TargetEncoder": "Target",
        "OrdinalEncoder": "Ordinal",
    }
    return mapping.get(enc_name, "One-Hot")


def _used_source_factors(factors: list[str], keep_cols: list[str]) -> list[str]:
    ordered = sorted((str(f) for f in factors), key=len, reverse=True)
    used = set()
    for col in keep_cols:
        name = str(col)
        if name in factors:
            used.add(name)
            continue
        for f in ordered:
            if name.startswith(f + "_"):
                used.add(f)
                break
    return [str(f) for f in factors if str(f) in used]


def _fit_transform_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    num_cols: list,
    cat_cols: list,
    global_encoder: str,
    per_feature_encoders: dict | None,
    imputer_name: str,
    scaler_name: str,
    is_binary_cls: bool,
    is_cls: bool,
):
    """
    Чистый sklearn/pandas-пайплайн, полностью совместимый по формату кодирования
    с predict_with_artifact() в обновлённой форме ModelTestPage:
    - One-Hot: top-20 категорий + 'прочее' (drop_first=True)
    - Бинарное: битовое разложение на ceil(log2(K)) столбцов ({col}_бит{b})
    - Target: сглаженное m-estimate среднее (явный dtype 'category')
    - Ordinal: сортированные целочисленные коды
    """
    num_strat, cat_use_unknown = _parse_imputer_name(imputer_name)
    all_factors = list(num_cols) + list(cat_cols)
    per_map = per_feature_encoders or {}

    num_fill_vals = {}
    cat_fill_vals = {}
    for c in num_cols:
        s_tr, _, _ = _parse_numeric_ignoring_unknown(X_train[c])
        s_tr = pd.to_numeric(s_tr, errors="coerce")
        val = float(s_tr.mean()) if num_strat == "mean" else float(s_tr.median())
        if np.isnan(val):
            val = 0.0
        num_fill_vals[c] = val
    for c in cat_cols:
        if cat_use_unknown:
            cat_fill_vals[c] = "Unknown"
        else:
            s_tr = X_train[c].dropna().astype(str)
            modes = s_tr.mode()
            cat_fill_vals[c] = str(modes.iloc[0]) if len(modes) else "Unknown"

    def _clean_part(df_p: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df_p.index)
        for c in num_cols:
            s_p, _, _ = _parse_numeric_ignoring_unknown(df_p[c])
            out[c] = pd.to_numeric(s_p, errors="coerce").fillna(num_fill_vals[c]).astype(float)
        for c in cat_cols:
            s_p = df_p[c].where(df_p[c].notna(), cat_fill_vals[c]).astype(str).str.strip()
            if not cat_use_unknown:
                s_p = s_p.where(~s_p.str.lower().isin(UNKNOWN_TOKENS), cat_fill_vals[c])
            out[c] = s_p.where(s_p != "", cat_fill_vals[c])
        return out

    tr_c = _clean_part(X_train)
    va_c = _clean_part(X_val) if len(X_val) > 0 else pd.DataFrame(columns=tr_c.columns)
    te_c = _clean_part(X_test)

    encoders_shared = {}
    for c in cat_cols:
        chosen = per_map.get(c) or global_encoder
        if chosen in ("Auto (ЛР3: OH/Bin/Target)", "Auto", "", None):
            has_u = bool((tr_c[c] == "Unknown").any())
            chosen = suggest_encoder_for_feature(c, "Категориальный", int(tr_c[c].nunique()), has_u)
        sh_enc = _encoder_to_shared(chosen)
        if sh_enc == "Target" and is_cls and not is_binary_cls:
            sh_enc = "Ordinal"
        encoders_shared[c] = sh_enc

    global_mean_y = float(np.nanmean(y_train.astype(float))) if len(y_train) else 0.0
    means_dict = {}
    categories_dict = {}
    tops_dict = {}

    def _encode_split(df_c: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        parts = {}
        for c in num_cols:
            parts[c] = df_c[c].to_numpy(dtype=float) if len(df_c) else np.array([], dtype=float)
        for c in cat_cols:
            enc_here = encoders_shared[c]
            ser = df_c[c].fillna(cat_fill_vals[c]).astype(str) if len(df_c) else pd.Series(dtype=str)
            if enc_here == "Ordinal":
                if fit:
                    order = sorted(ser.unique().tolist())
                    categories_dict[c] = order
                else:
                    order = categories_dict[c]
                pos = {name: i for i, name in enumerate(order)}
                parts[c] = ser.map(pos).fillna(-1.0).astype(float).to_numpy()
            elif enc_here == "Target":
                cat_ser = pd.Categorical(ser)
                if fit:
                    tmp = pd.DataFrame({"g": cat_ser, "y": y_train.astype(float)})
                    grp = tmp.groupby("g", observed=False)["y"].agg(["sum", "count"])
                    smoothed = (grp["sum"] + TARGET_SMOOTHING * global_mean_y) / (grp["count"] + TARGET_SMOOTHING)
                    means_dict[c] = {str(k): float(v) for k, v in smoothed.items()}
                tbl = means_dict[c]
                parts[c] = ser.map(tbl).fillna(global_mean_y).astype(float).to_numpy()
            elif enc_here == "Бинарное":
                if fit:
                    order = sorted(ser.unique().tolist())
                    categories_dict[c] = order
                else:
                    order = categories_dict[c]
                pos = {name: i for i, name in enumerate(order)}
                codes = ser.map(pos).fillna(-1).to_numpy()
                width = max(1, int(np.ceil(np.log2(max(2, len(order))))))
                for bit in range(width):
                    parts[f"{c}_бит{bit}"] = ((codes.astype(int) >> bit) & 1).astype(float)
            else:
                if fit:
                    top = [str(v) for v in ser.value_counts().head(MAX_OH_CATEGORIES).index]
                    tops_dict[c] = top
                else:
                    top = tops_dict[c]
                grouped = ser.where(ser.isin(top), other="прочее")
                cat_vals = pd.Categorical(grouped, categories=[*top, "прочее"])
                dummies = pd.get_dummies(cat_vals, prefix=c, drop_first=True, dtype=float)
                for dcol in dummies.columns:
                    parts[dcol] = dummies[dcol].to_numpy()
        return pd.DataFrame(parts)

    X_tr_enc = _encode_split(tr_c, fit=True)
    X_va_enc = (
        _encode_split(va_c, fit=False).reindex(columns=X_tr_enc.columns, fill_value=0.0)
        if len(va_c) else pd.DataFrame(columns=X_tr_enc.columns)
    )
    X_te_enc = _encode_split(te_c, fit=False).reindex(columns=X_tr_enc.columns, fill_value=0.0)

    keep = [c for c in X_tr_enc.columns if X_tr_enc[c].std(ddof=0) > 0]
    if not keep:
        raise ValueError("После кодирования не осталось информативных признаков (нулевая дисперсия).")

    M_tr = X_tr_enc[keep].fillna(0.0).to_numpy(dtype=float)
    M_va = X_va_enc[keep].fillna(0.0).to_numpy(dtype=float) if len(va_c) else np.empty((0, len(keep)), dtype=float)
    M_te = X_te_enc[keep].fillna(0.0).to_numpy(dtype=float)

    scaler = _make_scaler(scaler_name)
    if scaler is not None:
        M_tr = scaler.fit_transform(M_tr)
        if len(M_va) > 0:
            M_va = scaler.transform(M_va)
        M_te = scaler.transform(M_te)

    enc_state = {
        "factors": all_factors,
        "num_cols": list(num_cols),
        "cat_cols": list(cat_cols),
        "num_fill_vals": num_fill_vals,
        "cat_fill_vals": cat_fill_vals,
        "cat_use_unknown": cat_use_unknown,
        "encoders": encoders_shared,
        "encoder_fallback": _encoder_to_shared(global_encoder) if global_encoder != "Auto (ЛР3: OH/Bin/Target)" else "One-Hot",
        "means": means_dict,
        "fallback": global_mean_y,
        "categories": categories_dict,
        "tops": tops_dict,
        "keep": keep,
        "scaler": scaler,
        "scaler_label": _scaler_label_shared(scaler_name),
    }
    return M_tr, M_va, M_te, keep, scaler, enc_state


def _apply_enc_state(df_rows: pd.DataFrame, enc_state: dict) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (raw_encoded_matrix, scaled_matrix)."""
    num_cols = enc_state["num_cols"]
    cat_cols = enc_state["cat_cols"]
    num_fill = enc_state["num_fill_vals"]
    cat_fill = enc_state["cat_fill_vals"]
    cat_use_unk = enc_state["cat_use_unknown"]
    encoders_sh = enc_state["encoders"]
    keep = enc_state["keep"]

    parts = {}
    for c in num_cols:
        s_p, _, _ = (
            _parse_numeric_ignoring_unknown(df_rows[c])
            if c in df_rows.columns else (pd.Series([np.nan] * len(df_rows)), True, False)
        )
        parts[c] = pd.to_numeric(s_p, errors="coerce").fillna(num_fill[c]).astype(float).to_numpy()
    for c in cat_cols:
        raw_c = df_rows[c] if c in df_rows.columns else pd.Series([np.nan] * len(df_rows))
        ser = raw_c.where(raw_c.notna(), cat_fill[c]).astype(str).str.strip()
        if not cat_use_unk:
            ser = ser.where(~ser.str.lower().isin(UNKNOWN_TOKENS), cat_fill[c])
        ser = ser.where(ser != "", cat_fill[c])
        enc_here = encoders_sh[c]
        if enc_here == "Ordinal":
            pos = {name: i for i, name in enumerate(enc_state["categories"][c])}
            parts[c] = ser.map(pos).fillna(-1.0).astype(float).to_numpy()
        elif enc_here == "Target":
            parts[c] = ser.map(enc_state["means"][c]).fillna(enc_state["fallback"]).astype(float).to_numpy()
        elif enc_here == "Бинарное":
            order = enc_state["categories"][c]
            pos = {name: i for i, name in enumerate(order)}
            codes = ser.map(pos).fillna(-1).to_numpy()
            width = max(1, int(np.ceil(np.log2(max(2, len(order))))))
            for bit in range(width):
                parts[f"{c}_бит{bit}"] = ((codes.astype(int) >> bit) & 1).astype(float)
        else:
            top = enc_state["tops"][c]
            grouped = ser.where(ser.isin(top), other="прочее")
            cat_vals = pd.Categorical(grouped, categories=[*top, "прочее"])
            dummies = pd.get_dummies(cat_vals, prefix=c, drop_first=True, dtype=float)
            for dcol in dummies.columns:
                parts[dcol] = dummies[dcol].to_numpy()

    raw_df = pd.DataFrame(parts).reindex(columns=keep, fill_value=0.0).fillna(0.0)
    raw = raw_df.to_numpy(dtype=float)
    scaler = enc_state["scaler"]
    scaled = scaler.transform(raw) if scaler is not None else raw.copy()
    return raw, scaled


def _make_estimator(algo_name: str, hyperparams: dict, random_state: int, class_weight=None):
    md_raw = hyperparams.get("max_depth", 0)
    md = None if (md_raw is None or int(md_raw) <= 0) else int(md_raw)
    msl = max(1, int(hyperparams.get("min_samples_leaf", 2)))
    nest = max(10, int(hyperparams.get("n_estimators", 100)))
    lr = float(hyperparams.get("learning_rate", 0.08))

    if algo_name == "LinearRegression":
        return LinearRegression()
    if algo_name == "Ridge":
        return Ridge(alpha=float(hyperparams.get("alpha", 1.0)))
    if algo_name == "DecisionTreeRegressor":
        return DecisionTreeRegressor(max_depth=md or 10, min_samples_leaf=msl, random_state=random_state)
    if algo_name == "RandomForestRegressor":
        return RandomForestRegressor(n_estimators=nest, max_depth=md, min_samples_leaf=msl, n_jobs=1, random_state=random_state)
    if algo_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(n_estimators=nest, learning_rate=lr, max_depth=max(1, md or 4), random_state=random_state)

    if algo_name == "LogisticRegression":
        C_val = float(hyperparams.get("C", 1.0))
        max_iter = max(200, int(hyperparams.get("max_iter", 1000)))
        solver = str(hyperparams.get("solver", "lbfgs"))
        return LogisticRegression(C=C_val, max_iter=max_iter, solver=solver, class_weight=class_weight, random_state=random_state)
    if algo_name == "DecisionTreeClassifier":
        return DecisionTreeClassifier(max_depth=md or 10, min_samples_leaf=msl, class_weight=class_weight, random_state=random_state)
    if algo_name == "RandomForestClassifier":
        return RandomForestClassifier(n_estimators=nest, max_depth=md, min_samples_leaf=msl, class_weight=class_weight, n_jobs=1, random_state=random_state)
    if algo_name == "GradientBoostingClassifier":
        return GradientBoostingClassifier(n_estimators=nest, learning_rate=lr, max_depth=max(1, md or 4), random_state=random_state)

    raise ValueError(f"Неизвестный алгоритм: {algo_name}")


def _calc_reg_metrics(y_true, y_pred) -> dict:
    y_t, y_p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    return {
        "R2": float(r2_score(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "MedAE": float(median_absolute_error(y_t, y_p)),
        "MAPE": float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0) if np.any(mask) else 0.0,
    }


def calc_cls_metrics(y_true, y_pred, y_proba=None, binary: bool = True, n_classes: int = 2) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    valid = yp >= 0
    total = len(yt)
    if not valid.all():
        yt_v, yp_v = yt[valid], yp[valid]
    else:
        yt_v, yp_v = yt, yp

    if len(yt_v) == 0:
        return {
            "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "ROC_AUC": 0.5,
            "Precision (macro)": 0.0, "Recall (macro)": 0.0, "F1 (macro)": 0.0,
            "Precision (weighted)": 0.0, "Recall (weighted)": 0.0, "F1 (weighted)": 0.0,
            "Coverage": 0.0, "TP": 0, "FP": 0, "TN": 0, "FN": 0,
        }

    acc = float(accuracy_score(yt_v, yp_v))
    if binary:
        prec = float(precision_score(yt_v, yp_v, pos_label=1, zero_division=0))
        rec = float(recall_score(yt_v, yp_v, pos_label=1, zero_division=0))
        f1 = float(f1_score(yt_v, yp_v, pos_label=1, zero_division=0))
        prec_m, rec_m, f1_m = prec, rec, f1
        prec_w, rec_w, f1_w = prec, rec, f1
        cm = confusion_matrix(yt_v, yp_v, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        auc = 0.5
        if y_proba is not None and len(np.unique(yt)) >= 2:
            try:
                p1 = np.asarray(y_proba, dtype=float)
                if p1.ndim == 2:
                    p1 = p1[:, 1]
                auc = float(roc_auc_score(yt, p1))
            except Exception:
                auc = 0.5
    else:
        prec_m = float(precision_score(yt_v, yp_v, average="macro", zero_division=0))
        rec_m = float(recall_score(yt_v, yp_v, average="macro", zero_division=0))
        f1_m = float(f1_score(yt_v, yp_v, average="macro", zero_division=0))
        prec_w = float(precision_score(yt_v, yp_v, average="weighted", zero_division=0))
        rec_w = float(recall_score(yt_v, yp_v, average="weighted", zero_division=0))
        f1_w = float(f1_score(yt_v, yp_v, average="weighted", zero_division=0))
        prec, rec, f1 = prec_m, rec_m, f1_m
        cm = confusion_matrix(yt_v, yp_v, labels=list(range(n_classes)))
        tp = int(np.trace(cm))
        ns = int(cm.sum())
        fp = ns - tp
        fn = ns - tp
        tn = max(0, n_classes * ns - tp - fp - fn)
        auc = 0.5
        if y_proba is not None and len(np.unique(yt)) >= 2:
            try:
                auc = float(roc_auc_score(yt, np.asarray(y_proba, dtype=float), multi_class="ovr"))
            except Exception:
                auc = 0.5

    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC_AUC": auc,
        "Precision (macro)": prec_m,
        "Recall (macro)": rec_m,
        "F1 (macro)": f1_m,
        "Precision (weighted)": prec_w,
        "Recall (weighted)": rec_w,
        "F1 (weighted)": f1_w,
        "Coverage": float(len(yt_v) / total) if total else 0.0,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def sweep_threshold_f1(y_val, proba_val, binary: bool = True) -> tuple[float, list, list, float]:
    """Подбор порога по сетке 0.10..0.90 с шагом 0.05 (ЛР3 п. 5ж)."""
    yt = np.asarray(y_val, dtype=int)
    pr = np.asarray(proba_val, dtype=float)
    grid = [float(round(t, 2)) for t in np.arange(0.10, 0.91, 0.05)]
    f1s = []
    for t in grid:
        if binary:
            p1 = pr[:, 1] if pr.ndim == 2 else pr
            yp = (p1 >= t).astype(int)
            f1s.append(float(f1_score(yt, yp, zero_division=0)))
        else:
            yp = np.where(pr.max(axis=1) >= t, np.argmax(pr, axis=1), -1)
            mask = yp >= 0
            f1s.append(float(f1_score(yt[mask], yp[mask], average="macro", zero_division=0)) if mask.any() else 0.0)
    max_f1 = max(f1s)
    cands = [t for t, f in zip(grid, f1s) if f >= max_f1 - 0.001]
    best_t = float(min(cands, key=lambda t: abs(t - 0.50)))
    idx_05 = grid.index(0.50) if 0.50 in grid else 0
    return best_t, grid, f1s, f1s[idx_05]


def bootstrap_ci_reg(y_true, y_pred, n_boot: int = 500, random_state: int = 42) -> dict:
    y_t, y_p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    n = len(y_t)
    rng = np.random.RandomState(random_state)
    acc = {k: [] for k in ["R2", "RMSE", "MAE", "MedAE", "MAPE"]}
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        m = _calc_reg_metrics(y_t[idx], y_p[idx])
        for k in acc:
            acc[k].append(m[k])
    return {k: (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) for k, vals in acc.items()}


def bootstrap_ci_cls(y_true, y_pred, binary: bool = True, n_boot: int = 1000, random_state: int = 42) -> tuple[dict, list]:
    """Бутстрэп 1000 повторов для 95% ДИ (ЛР3 п. 7). Для бинарного случая векторизован в NumPy."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    rng = np.random.RandomState(random_state)

    if binary and n >= 5:
        idx = rng.randint(0, n, size=(n_boot, n))
        yt_s = yt[idx]
        yp_s = yp[idx]
        tp = ((yt_s == 1) & (yp_s == 1)).sum(axis=1).astype(float)
        fp = ((yt_s == 0) & (yp_s == 1)).sum(axis=1).astype(float)
        fn = ((yt_s == 1) & (yp_s == 0)).sum(axis=1).astype(float)
        tn = ((yt_s == 0) & (yp_s == 0)).sum(axis=1).astype(float)
        acc = (tp + tn) / max(1.0, float(n))
        prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
        rec = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
        f1 = np.where((prec + rec) > 0, 2.0 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
        f1_sorted = sorted(float(v) for v in f1)
        lo_i = max(0, int(round(0.025 * n_boot)))
        hi_i = min(n_boot - 1, int(round(0.975 * n_boot)) - 1)
        ci = {
            "Accuracy": (float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))),
            "Precision": (float(np.percentile(prec, 2.5)), float(np.percentile(prec, 97.5))),
            "Recall": (float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))),
            "F1": (f1_sorted[lo_i], f1_sorted[hi_i]),
        }
        return ci, f1_sorted

    acc_l, prec_l, rec_l, f1_l = [], [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt_b, yp_b = yt[idx], yp[idx]
        m = yp_b >= 0
        if not m.any():
            continue
        acc_l.append(float(accuracy_score(yt_b[m], yp_b[m])))
        prec_l.append(float(precision_score(yt_b[m], yp_b[m], average="macro", zero_division=0)))
        rec_l.append(float(recall_score(yt_b[m], yp_b[m], average="macro", zero_division=0)))
        f1_l.append(float(f1_score(yt_b[m], yp_b[m], average="macro", zero_division=0)))
    f1_sorted = sorted(f1_l) if f1_l else [0.0]
    ci = {
        "Accuracy": (float(np.percentile(acc_l, 2.5)), float(np.percentile(acc_l, 97.5))) if acc_l else (0.0, 0.0),
        "Precision": (float(np.percentile(prec_l, 2.5)), float(np.percentile(prec_l, 97.5))) if prec_l else (0.0, 0.0),
        "Recall": (float(np.percentile(rec_l, 2.5)), float(np.percentile(rec_l, 97.5))) if rec_l else (0.0, 0.0),
        "F1": (float(np.percentile(f1_l, 2.5)), float(np.percentile(f1_l, 97.5))) if f1_l else (0.0, 0.0),
    }
    return ci, f1_sorted


def _extract_model_weights(estimator, keep_cols: list, selected_features: list) -> tuple:
    inner = estimator.regressor_ if hasattr(estimator, "regressor_") else estimator
    intercept_val = None
    if hasattr(inner, "intercept_"):
        ic = np.ravel(np.asarray(inner.intercept_, dtype=float))
        intercept_val = float(ic[0]) if len(ic) else None

    raw_weights = {c: 0.0 for c in selected_features}
    detailed_weights = []
    ordered_src = sorted(selected_features, key=len, reverse=True)

    if hasattr(inner, "coef_"):
        eval_kind = "Коэффициент (w)"
        coef_arr = np.asarray(inner.coef_, dtype=float)
        vals = coef_arr[0] if coef_arr.ndim == 2 and coef_arr.shape[0] == 1 else (
            coef_arr if coef_arr.ndim == 1 else np.mean(np.abs(coef_arr), axis=0)
        )
    elif hasattr(inner, "feature_importances_"):
        eval_kind = "Важность (Imp.)"
        vals = np.ravel(np.asarray(inner.feature_importances_, dtype=float))
    else:
        return raw_weights, detailed_weights, intercept_val, "—"

    for name, w in zip(keep_cols, vals):
        detailed_weights.append((str(name), float(w)))
        src = name if name in raw_weights else next((f for f in ordered_src if name.startswith(f + "_")), None)
        if src is not None:
            raw_weights[src] += float(w)
    return raw_weights, detailed_weights, intercept_val, eval_kind


def compute_top_feature_effects(bundle: dict, X_df: pd.DataFrame, y_vals: np.ndarray, top_cols: list) -> list:
    _, M_x = _apply_enc_state(X_df, bundle["enc_state"])
    model = bundle["model"]
    is_cls = bundle.get("task_type") == "Классификация"
    if is_cls and hasattr(model, "predict_proba"):
        pr = model.predict_proba(M_x)
        y_pred = pr[:, 1] if (bundle.get("binary", True) and pr.shape[1] >= 2) else pr.max(axis=1)
    else:
        y_pred = model.predict(M_x)
        if not is_cls and bundle.get("use_log_target"):
            if not bundle.get("target_transformed_in_model") and not hasattr(model, "regressor_"):
                y_pred = _expm1_safe(y_pred)
            else:
                y_pred = np.maximum(0.0, np.clip(y_pred, -1.0, 1e12))

    df_tmp = pd.DataFrame(index=X_df.index)
    df_tmp["_y_true"] = np.asarray(y_vals, dtype=float)
    df_tmp["_y_pred"] = np.asarray(y_pred, dtype=float)
    num_set = set(bundle["enc_state"]["num_cols"])

    effects = []
    for col in top_cols[:3]:
        if col not in X_df.columns:
            continue
        if col in num_set:
            s_n, _, _ = _parse_numeric_ignoring_unknown(X_df[col])
            sub = pd.DataFrame({"x": pd.to_numeric(s_n, errors="coerce"), "_y_true": df_tmp["_y_true"], "_y_pred": df_tmp["_y_pred"]}).dropna()
            if len(sub) < 5 or sub["x"].nunique() < 2:
                continue
            try:
                sub["_bin"] = pd.qcut(sub["x"], q=5, duplicates="drop")
            except Exception:
                sub["_bin"] = sub["x"].astype(str)
            grp = sub.groupby("_bin", observed=False)[["_y_true", "_y_pred"]].mean().reset_index()
            effects.append({
                "col_name": col,
                "labels": [str(x) for x in grp["_bin"]],
                "y_actual_mean": grp["_y_true"].tolist(),
                "y_pred_mean": grp["_y_pred"].tolist(),
            })
        else:
            sub = pd.DataFrame({"x": X_df[col].fillna("Unknown").astype(str), "_y_true": df_tmp["_y_true"], "_y_pred": df_tmp["_y_pred"]})
            top_cats = sub["x"].value_counts().nlargest(6).index.tolist()
            sub = sub[sub["x"].isin(top_cats)]
            grp = sub.groupby("x")[["_y_true", "_y_pred"]].mean().reindex(top_cats).dropna().reset_index()
            effects.append({
                "col_name": col,
                "labels": grp["x"].astype(str).tolist(),
                "y_actual_mean": grp["_y_true"].tolist(),
                "y_pred_mean": grp["_y_pred"].tolist(),
            })
    return effects


def _binary_labels_order(unique_labels: list, positive_class: str | None) -> list:
    labels = sorted(str(c) for c in unique_labels)
    if len(labels) == 2 and positive_class is not None:
        pos = str(positive_class)
        if pos in labels:
            neg = labels[0] if labels[1] == pos else labels[1]
            return [neg, pos]
    return labels


def _class_coverage(y_tr, y_va, y_te, labels: list) -> dict:
    parts_d = {"train": y_tr, "test": y_te}
    if len(y_va) > 0:
        parts_d["val"] = y_va
    names = [n for n in ("train", "val", "test") if n in parts_d]
    counts = {}
    missing = []
    for i, lbl in enumerate(labels):
        counts[lbl] = {}
        for nm in names:
            c = int((np.asarray(parts_d[nm]) == i).sum())
            counts[lbl][nm] = c
            if c == 0:
                missing.append({"class": lbl, "part": nm})
    return {"parts": names, "labels": labels, "counts": counts, "missing": missing}


def _shared_cls_rows(y_true_arr, proba_arr, labels: list, binary: bool, threshold: float) -> list:
    rows = []
    for i, code in enumerate(y_true_arr):
        c = int(code)
        p_vec = [float(v) for v in proba_arr[i]]
        if binary and len(p_vec) >= 2:
            prob = float(p_vec[1])
            pred_lbl = labels[1] if prob >= threshold else labels[0]
        else:
            prob = float(max(p_vec))
            idx = int(np.argmax(p_vec))
            pred_lbl = labels[idx] if prob >= threshold else "ниже порога"
        rows.append({
            "y_true": labels[c] if c < len(labels) else str(c),
            "y_true_code": c,
            "probability": prob,
            "proba": p_vec,
            "predicted": pred_lbl,
        })
    return rows


def train_and_evaluate(
    df_clean: pd.DataFrame,
    target_col: str,
    selected_features: list,
    feature_specs: list,
    algo_name: str,
    hyperparams: dict,
    scaler_name: str = "StandardScaler (Стандартизация)",
    encoder_name: str = "Auto (ЛР3: OH/Bin/Target)",
    imputer_name: str = "median + Unknown (ЛР3)",
    val_size_pct: float = 15.0,
    test_size_pct: float = 25.0,
    cv_folds: int = 5,
    use_log_target: bool = False,
    random_state: int = 42,
    filter_rule: str = "",
    models_dir: str = "models",
    task_type: str = "Регрессия",
    stratify_split: bool = True,
    class_weight_mode: str = "none",
    positive_class: str | None = None,
    per_feature_encoders: dict | None = None,
    auto_threshold: bool = True,
) -> dict:
    if target_col not in df_clean.columns:
        raise ValueError(f"Целевой признак {target_col} не найден.")
    is_cls = task_type == "Классификация"

    work_df = df_clean[df_clean[target_col].notna()].copy()
    if is_cls:
        work_df = work_df[~_is_unknown_mask(work_df[target_col])].copy()
    valid_feats = [f for f in selected_features if f != target_col and f in work_df.columns]
    if not valid_feats:
        raise ValueError("Не выбран ни один фактор во вкладке «Факторы и гипотезы».")

    val_pct = max(0.0, float(val_size_pct))
    test_pct = max(5.0, float(test_size_pct))
    if val_pct + test_pct >= 60.0:
        raise ValueError("Сумма долей Validation + Test должна быть меньше 60%.")
    train_pct = 100.0 - val_pct - test_pct

    dt_by_col = {s["col_name"]: s["data_type"] for s in feature_specs}
    X = work_df[valid_feats].copy()
    obj_ids = work_df["_db_obj_id"].values if "_db_obj_id" in work_df.columns else work_df.index.values

    labels = []
    binary = True
    balance = {}
    if is_cls:
        raw_labels = work_df[target_col].astype(str)
        conv_lbl = pd.to_numeric(raw_labels, errors="coerce")
        if conv_lbl.notna().all() and (conv_lbl == conv_lbl.round()).all():
            raw_labels = conv_lbl.astype(int).astype(str)
        labels = _binary_labels_order(raw_labels.unique().tolist(), positive_class)
        if len(labels) < 2:
            raise ValueError(f"В цели «{target_col}» только один класс — для классификации нужно ≥ 2.")
        code_map = {lbl: i for i, lbl in enumerate(labels)}
        y_all = raw_labels.map(code_map).to_numpy(dtype=int)
        binary = len(labels) == 2
        balance = compute_class_balance(pd.DataFrame({target_col: raw_labels}), target_col)
    else:
        y_all = pd.to_numeric(work_df[target_col], errors="coerce").to_numpy(dtype=float)
        if use_log_target and np.any(y_all < 0):
            raise ValueError("Логарифмирование log1p(Y) применимо только к неотрицательной цели (Y >= 0).")

    holdout_frac = (val_pct + test_pct) / 100.0
    use_strat = False
    if is_cls and stratify_split:
        _, cnts = np.unique(y_all, return_counts=True)
        min_need = 3 if val_pct > 0 else 2
        use_strat = int(cnts.min()) >= min_need

    strat_1 = y_all if use_strat else None
    X_train, X_temp, y_train, y_temp, oid_train, oid_temp = train_test_split(
        X, y_all, obj_ids, test_size=holdout_frac, random_state=int(random_state), stratify=strat_1
    )
    if val_pct > 0 and len(X_temp) >= 4:
        test_ratio = test_pct / (val_pct + test_pct)
        strat_2 = None
        if use_strat:
            _, cnts2 = np.unique(y_temp, return_counts=True)
            if int(cnts2.min()) >= 2:
                strat_2 = y_temp
        X_val, X_test, y_val, y_test, oid_val, oid_test = train_test_split(
            X_temp, y_temp, oid_temp, test_size=test_ratio, random_state=int(random_state), stratify=strat_2
        )
    else:
        X_val, y_val, oid_val = X_temp.iloc[:0], np.array([], dtype=y_all.dtype), np.array([], dtype=int)
        X_test, y_test, oid_test = X_temp, y_temp, oid_temp

    num_cols, cat_cols = [], []
    for c in valid_feats:
        if dt_by_col.get(c) == "Числовой":
            p_c, is_n, _ = _parse_numeric_ignoring_unknown(X_train[c])
            if is_n and p_c.notna().sum() > 0:
                num_cols.append(c)
                continue
        cat_cols.append(c)
    kept_feats = num_cols + cat_cols
    if not kept_feats:
        raise ValueError("Выбранные факторы пусты в обучающей выборке.")

    cw = "balanced" if (is_cls and class_weight_mode == "balanced") else None

    def _build_model():
        base = _make_estimator(algo_name, hyperparams, int(random_state), class_weight=cw)
        if not is_cls and use_log_target:
            return TransformedTargetRegressor(
                regressor=base,
                func=np.log1p,
                inverse_func=np.expm1,
                check_inverse=False,
            )
        return base

    t0 = time.perf_counter()

    n_folds = max(2, int(cv_folds))
    cv_acc = {k: [] for k in (["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"] if is_cls else ["R2", "RMSE", "MAE", "MedAE", "MAPE"])}
    if is_cls:
        _, cnts_tr = np.unique(y_train, return_counts=True)
        n_folds_eff = min(n_folds, int(cnts_tr.min()))
        if n_folds_eff >= 2:
            splitter = StratifiedKFold(n_splits=n_folds_eff, shuffle=True, random_state=int(random_state))
            cv_splits = list(splitter.split(X_train, y_train))
        else:
            cv_splits = []
    else:
        n_folds_eff = n_folds
        splitter = KFold(n_splits=n_folds_eff, shuffle=True, random_state=int(random_state))
        cv_splits = list(splitter.split(X_train))

    for tr_idx, va_idx in cv_splits:
        M_f_tr, _, M_f_va, _, _, _ = _fit_transform_features(
            X_train.iloc[tr_idx], X_train.iloc[:0], X_train.iloc[va_idx], y_train[tr_idx],
            num_cols, cat_cols, encoder_name, per_feature_encoders, imputer_name, scaler_name,
            binary, is_cls,
        )
        est_f = _build_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est_f.fit(M_f_tr, y_train[tr_idx])
            yp_f = est_f.predict(M_f_va)
        if not is_cls and use_log_target:
            if not np.all(np.isfinite(yp_f)):
                raise ValueError(
                    "При log1p(Y) модель выдала переполнение expm1. "
                    "Выберите Ridge, RandomForestRegressor или GradientBoostingRegressor."
                )
            yp_f = np.maximum(0.0, yp_f)
        if is_cls:
            pr_f = est_f.predict_proba(M_f_va) if hasattr(est_f, "predict_proba") else None
            m_f = calc_cls_metrics(y_train[va_idx], yp_f, pr_f, binary=binary, n_classes=len(labels))
        else:
            m_f = _calc_reg_metrics(y_train[va_idx], yp_f)
        for k in cv_acc:
            cv_acc[k].append(m_f[k])

    M_tr, M_va, M_te, keep_cols, scaler_obj, enc_state = _fit_transform_features(
        X_train, X_val, X_test, y_train,
        num_cols, cat_cols, encoder_name, per_feature_encoders, imputer_name, scaler_name,
        binary, is_cls,
    )
    estimator = _build_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(M_tr, y_train)
    train_time = round(time.perf_counter() - t0, 3)

    metrics_rows = []
    shared_metrics_rows = []
    predictions = []
    shared_params = {}
    best_t = 0.50
    grid_t, grid_f1, val_f1_05 = [], [], 0.0
    boot_f1_sorted = []
    base_score_05 = None
    base_f1_05 = None
    boot_repeats = 1000 if is_cls else 500

    if is_cls:
        pr_tr = estimator.predict_proba(M_tr)
        pr_va = estimator.predict_proba(M_va) if len(M_va) > 0 else np.empty((0, len(labels)))
        pr_te = estimator.predict_proba(M_te)

        if auto_threshold and len(M_va) > 0:
            best_t, grid_t, grid_f1, val_f1_05 = sweep_threshold_f1(y_val, pr_va, binary=binary)
        elif len(M_va) > 0:
            _, grid_t, grid_f1, val_f1_05 = sweep_threshold_f1(y_val, pr_va, binary=binary)
            best_t = 0.50
        else:
            best_t = 0.50

        def _pred_at(pr_arr, thr):
            if len(pr_arr) == 0:
                return np.array([], dtype=int)
            if binary:
                return (pr_arr[:, 1] >= thr).astype(int)
            return np.where(pr_arr.max(axis=1) >= thr, np.argmax(pr_arr, axis=1), -1)

        yp_tr = _pred_at(pr_tr, 0.50)
        yp_va = _pred_at(pr_va, best_t)
        yp_te = _pred_at(pr_te, best_t)

        base_score_05 = float(estimator.score(M_te, y_test))
        base_pred_05 = estimator.predict(M_te)
        base_f1_05 = float(f1_score(y_test, base_pred_05, average=("binary" if binary else "macro"), zero_division=0))

        m_train = calc_cls_metrics(y_train, yp_tr, pr_tr, binary=binary, n_classes=len(labels))
        m_val = calc_cls_metrics(y_val, yp_va, pr_va, binary=binary, n_classes=len(labels)) if len(M_va) > 0 else None
        m_test = calc_cls_metrics(y_test, yp_te, pr_te, binary=binary, n_classes=len(labels))

        boot_ci, boot_f1_sorted = bootstrap_ci_cls(y_test, yp_te, binary=binary, n_boot=boot_repeats, random_state=int(random_state))

        for k in CLASS_ALL_METRICS:
            metrics_rows.append({"metric_name": k, "split_part": "Train", "value": round(float(m_train[k]), 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
            if m_val is not None:
                metrics_rows.append({"metric_name": k, "split_part": "Val", "value": round(float(m_val[k]), 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
            if k in cv_acc and cv_acc[k]:
                metrics_rows.append({"metric_name": k, "split_part": "CV", "value": round(float(np.mean(cv_acc[k])), 4), "ci_low": round(float(np.min(cv_acc[k])), 4), "ci_high": round(float(np.max(cv_acc[k])), 4), "confidence_level": None, "boot_repeats": None})
            ci_l, ci_h = boot_ci.get(k, (None, None))
            metrics_rows.append({
                "metric_name": k, "split_part": "Test", "value": round(float(m_test[k]), 4),
                "ci_low": round(ci_l, 4) if ci_l is not None else None,
                "ci_high": round(ci_h, 4) if ci_h is not None else None,
                "confidence_level": 95.0 if ci_l is not None else None,
                "boot_repeats": boot_repeats if ci_l is not None else None,
            })

        for p_name, m_dict in (("Train", m_train), ("Val", m_val), ("Test", m_test)):
            if m_dict is None:
                continue
            for k in (
                "Accuracy", "Precision", "Recall", "F1",
                "Precision (macro)", "Precision (weighted)",
                "Recall (macro)", "Recall (weighted)",
                "F1 (macro)", "F1 (weighted)", "Coverage",
                "TP", "FP", "TN", "FN",
            ):
                ci_l, ci_h = boot_ci.get(k, (None, None)) if p_name == "Test" else (None, None)
                shared_metrics_rows.append({
                    "metric_name": k, "split_part": p_name, "value": float(m_dict[k]),
                    "ci_low": ci_l, "ci_high": ci_h,
                    "confidence_level": 95.0 if ci_l is not None else None,
                    "boot_repeats": boot_repeats if ci_l is not None else None,
                })

        for sp_name, oids, yt_a, yp_a, pr_a in (
            ("Test", oid_test, y_test, yp_te, pr_te),
            ("Val", oid_val, y_val, yp_va, pr_va),
            ("Train", oid_train, y_train, yp_tr, pr_tr),
        ):
            for oid, ya, yp, pr_row in zip(oids, yt_a, yp_a, pr_a):
                prob_p = float(pr_row[1]) if (binary and len(pr_row) >= 2) else float(pr_row.max())
                ya_lbl = labels[int(ya)]
                yp_lbl = labels[int(yp)] if int(yp) >= 0 else "ниже порога"
                predictions.append({
                    "obj_id": int(oid), "split_part": sp_name,
                    "y_actual": float(ya), "y_pred": float(yp), "residual": float(ya != yp),
                    "y_actual_label": ya_lbl, "y_pred_label": yp_lbl, "prob_pos": prob_p,
                })

        cm_te = confusion_matrix(
            y_test[yp_te >= 0], yp_te[yp_te >= 0], labels=list(range(len(labels)))
        ).tolist() if (yp_te >= 0).any() else []
        cov = _class_coverage(y_train, y_val, y_test, labels)
        sh_test_rows = _shared_cls_rows(y_test, pr_te, labels, binary, best_t)
        sh_val_rows = _shared_cls_rows(y_val, pr_va, labels, binary, best_t) if len(M_va) > 0 else []
        grid_sh = sorted({0.5, *grid_t, round(best_t, 4)})
        shared_params = {
            "classes": labels,
            "class_mode": "Бинарная" if binary else "Многоклассовая",
            "binary": binary,
            "imbalanced": bool(balance.get("imbalanced")),
            "balance": balance,
            "balanced": cw == "balanced",
            "threshold": float(best_t),
            "thresholds": grid_sh,
            "threshold_source": "val" if len(M_va) > 0 else "test",
            "predictions": sh_test_rows,
            "val_predictions": sh_val_rows,
            "confusion": cm_te,
            "class_coverage": cov,
        }
        main_score_text = f"Test F1 = {m_test['F1']:.4f}, Acc = {m_test['Accuracy']:.4f}, AUC = {m_test['ROC_AUC']:.4f} (t={best_t:.2f})"
        cm_for_ret = cm_te
        cov_for_ret = cov
    else:
        yp_tr = estimator.predict(M_tr)
        yp_va = estimator.predict(M_va) if len(M_va) > 0 else np.array([])
        yp_te = estimator.predict(M_te)
        if use_log_target:
            for arr_name, arr in (("Train", yp_tr), ("Val", yp_va), ("Test", yp_te)):
                if len(arr) > 0 and not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"На выборке {arr_name} при log1p(Y) получено переполнение expm1. "
                        "Используйте Ridge (alpha >= 1), RandomForestRegressor или GradientBoostingRegressor."
                    )
            yp_tr = np.maximum(0.0, yp_tr)
            yp_va = np.maximum(0.0, yp_va) if len(yp_va) > 0 else yp_va
            yp_te = np.maximum(0.0, yp_te)

        m_train = _calc_reg_metrics(y_train, yp_tr)
        m_val = _calc_reg_metrics(y_val, yp_va) if len(M_va) > 0 else None
        m_test = _calc_reg_metrics(y_test, yp_te)
        boot_ci = bootstrap_ci_reg(y_test, yp_te, n_boot=boot_repeats, random_state=int(random_state))

        for k in ("R2", "RMSE", "MAE", "MedAE", "MAPE"):
            metrics_rows.append({"metric_name": k, "split_part": "Train", "value": round(m_train[k], 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
            if m_val is not None:
                metrics_rows.append({"metric_name": k, "split_part": "Val", "value": round(m_val[k], 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
            if cv_acc[k]:
                metrics_rows.append({"metric_name": k, "split_part": "CV", "value": round(float(np.mean(cv_acc[k])), 4), "ci_low": round(float(np.min(cv_acc[k])), 4), "ci_high": round(float(np.max(cv_acc[k])), 4), "confidence_level": None, "boot_repeats": None})
            metrics_rows.append({
                "metric_name": k, "split_part": "Test", "value": round(m_test[k], 4),
                "ci_low": round(boot_ci[k][0], 4), "ci_high": round(boot_ci[k][1], 4),
                "confidence_level": 95.0, "boot_repeats": boot_repeats,
            })

        for p_name, m_dict in (("Train", m_train), ("Val", m_val), ("Test", m_test)):
            if m_dict is None:
                continue
            shared_metrics_rows.append({"metric_name": "R²", "split_part": p_name, "value": m_dict["R2"], "ci_low": boot_ci["R2"][0] if p_name == "Test" else None, "ci_high": boot_ci["R2"][1] if p_name == "Test" else None, "confidence_level": 95.0, "boot_repeats": boot_repeats})
            shared_metrics_rows.append({"metric_name": "MAE", "split_part": p_name, "value": m_dict["MAE"], "ci_low": boot_ci["MAE"][0] if p_name == "Test" else None, "ci_high": boot_ci["MAE"][1] if p_name == "Test" else None, "confidence_level": 95.0, "boot_repeats": boot_repeats})
            mse_val = m_dict["RMSE"] ** 2
            shared_metrics_rows.append({"metric_name": "MSE", "split_part": p_name, "value": mse_val, "ci_low": (boot_ci["RMSE"][0] ** 2) if p_name == "Test" else None, "ci_high": (boot_ci["RMSE"][1] ** 2) if p_name == "Test" else None, "confidence_level": 95.0, "boot_repeats": boot_repeats})

        for sp_name, oids, yt_a, yp_a in (("Test", oid_test, y_test, yp_te), ("Val", oid_val, y_val, yp_va), ("Train", oid_train, y_train, yp_tr)):
            for oid, ya, yp in zip(oids, yt_a, yp_a):
                predictions.append({
                    "obj_id": int(oid), "split_part": sp_name,
                    "y_actual": float(ya), "y_pred": float(yp), "residual": float(ya - yp),
                    "y_actual_label": None, "y_pred_label": None, "prob_pos": None,
                })
        main_score_text = f"Test R2 = {m_test['R2']:.4f}, RMSE = {m_test['RMSE']:.2f}"
        cm_for_ret = None
        cov_for_ret = None

    raw_weights, detailed_weights, intercept_val, eval_kind = _extract_model_weights(estimator, keep_cols, kept_feats)

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"model_{target_col}_{algo_name}_{time.strftime('%Y%m%d_%H%M%S')}.joblib")
    bundle = {
        "model": estimator,
        "enc_state": enc_state,
        "features": kept_feats,
        "target": target_col,
        "task_type": task_type,
        "classes": labels,
        "binary": binary,
        "threshold": float(best_t),
        "positive_class": labels[1] if (is_cls and binary and len(labels) == 2) else "",
        "use_log_target": bool(use_log_target and not is_cls),
        "target_transformed_in_model": bool(use_log_target and not is_cls),
    }
    joblib.dump(bundle, model_path)

    feat_interp_list = []
    try:
        def _perm_score(X_sub_raw: pd.DataFrame) -> float:
            _, M_s = _apply_enc_state(X_sub_raw, enc_state)
            if is_cls:
                pr_s = estimator.predict_proba(M_s)
                yp_s = (pr_s[:, 1] >= best_t).astype(int) if binary else np.where(pr_s.max(axis=1) >= best_t, np.argmax(pr_s, axis=1), -1)
                if not binary:
                    mk = yp_s >= 0
                    return float(f1_score(y_test[mk], yp_s[mk], average="macro", zero_division=0)) if mk.any() else 0.0
                return float(f1_score(y_test, yp_s, zero_division=0))
            p_s = estimator.predict(M_s)
            if use_log_target and not hasattr(estimator, "regressor_"):
                p_s = _expm1_safe(p_s)
            elif use_log_target:
                p_s = np.maximum(0.0, np.clip(p_s, -1.0, 1e12))
            return float(r2_score(y_test, p_s))

        base_s = _perm_score(X_test)
        rng_p = np.random.RandomState(int(random_state))
        perm_means = []
        for col in kept_feats:
            drops = []
            for _ in range(3):
                Xp = X_test.copy()
                Xp[col] = rng_p.permutation(Xp[col].values)
                drops.append(base_s - _perm_score(Xp))
            perm_means.append(float(np.mean(drops)))
    except Exception:
        perm_means = [0.0] * len(kept_feats)

    for i, col in enumerate(kept_feats):
        w_val = float(raw_weights.get(col, 0.0))
        p_imp = float(perm_means[i])
        if is_cls:
            if col in num_cols:
                direction = "Повышает P(кл.1)" if w_val > 0 else ("Понижает P(кл.1)" if w_val < 0 else "Смешанное")
            else:
                direction = "Категория → класс"
        else:
            if col in num_cols:
                direction = "Прямое (+)" if w_val > 0 else ("Обратное (-)" if w_val < 0 else "Нелинейное")
            else:
                direction = "Групповое"
        feat_interp_list.append({
            "col_name": col, "eval_kind": eval_kind,
            "weight_val": round(w_val, 5), "perm_importance": round(p_imp, 5),
            "impact_direction": direction,
        })

    feat_interp_list.sort(key=lambda d: (abs(d["perm_importance"]), abs(d["weight_val"])), reverse=True)
    for rank, item in enumerate(feat_interp_list, start=1):
        item["rank_order"] = rank

    top_cols = [x["col_name"] for x in feat_interp_list[:3]]
    top_effects = compute_top_feature_effects(bundle, X_test, y_test, top_cols)

    # Строим 100% совместимый артефакт для обновлённой формы ModelTestPage
    # (включая used_factors и fill_values для restrict_artifact()).
    used_factors = _used_source_factors(kept_feats, keep_cols)
    used_set = set(used_factors)
    fill_values_shared = {
        c: (str(enc_state["cat_fill_vals"][c]) if c in cat_cols else float(enc_state["num_fill_vals"][c]))
        for c in used_factors
    }
    shared_params["used_factors"] = list(used_factors)

    algo_ru = ALL_ALGO_RU.get(algo_name, algo_name)
    shared_algo_label = f"{algo_ru} (log1p)" if (not is_cls and use_log_target) else algo_ru
    used_encs = {k: v for k, v in enc_state["encoders"].items() if k in used_set}
    unique_encs = sorted(set(used_encs.values()))
    enc_shared_label = unique_encs[0] if len(unique_encs) == 1 else "One-Hot"
    shared_artifact = {
        "model": estimator,
        "scaler": scaler_obj,
        "scaler_name": enc_state["scaler_label"],
        "algo": shared_algo_label,
        "tree_params": hyperparams if "Tree" in algo_name else None,
        "factors": list(used_factors),
        "used_factors": list(used_factors),
        "categorical": [c for c in cat_cols if c in used_set],
        "encoder": enc_shared_label,
        "keep": list(keep_cols),
        "means": {k: v for k, v in enc_state["means"].items() if k in used_set},
        "fallback": float(enc_state["fallback"]),
        "categories": {k: v for k, v in enc_state["categories"].items() if k in used_set},
        "tops": {k: v for k, v in enc_state["tops"].items() if k in used_set},
        "encoders": used_encs,
        "fill_values": fill_values_shared,
        "task": task_type,
        "classes": list(labels) if is_cls else [],
        "binary": bool(binary),
        "target": target_col,
    }

    top_desc = "; ".join(f"{x['col_name']} ({x['impact_direction']})" for x in feat_interp_list[:3])
    if is_cls:
        lim_txt = f"Дисбаланс: {balance.get('ratio', 1.0)}:1; стратификация={'Да' if use_strat else 'Нет'}; порог={best_t:.2f}."
        if base_score_05 is not None:
            lim_txt += f" База t=0.50: Acc={base_score_05:.4f}, F1={base_f1_05:.4f}."
    else:
        lim_txt = f"Асимметрия цели: {float(pd.Series(y_all).skew()):.2f}."

    summary_dict = {
        "key_drivers": f"Для «{target_col}» модель {shared_algo_label} показала {main_score_text}. Главные факторы: {top_desc}.",
        "limitations": lim_txt,
        "final_summary": f"Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}, признаков={len(used_factors)} (после кодирования {len(keep_cols)}).",
    }

    return {
        "task_type": task_type,
        "target_col": target_col,
        "algo_name": algo_name,
        "algo_ru": algo_ru,
        "scaler_name": scaler_name,
        "encoder_name": encoder_name,
        "imputer_name": imputer_name,
        "use_log_target": bool(use_log_target and not is_cls),
        "hyperparams": hyperparams,
        "filter_rule": filter_rule,
        "split_pct_desc": f"{train_pct:.0f}% / {val_pct:.0f}% / {test_pct:.0f}%",
        "split_sizes_desc": f"Train: {len(X_train)}x{len(used_factors)} | Val: {len(X_val)}x{len(used_factors)} | Test: {len(X_test)}x{len(used_factors)} (код. {len(keep_cols)})",
        "split_strategy": "stratified" if use_strat else "random",
        "cv_folds": int(n_folds_eff if is_cls else n_folds),
        "random_state": int(random_state),
        "threshold_val": float(best_t),
        "positive_class": labels[1] if (is_cls and binary and len(labels) == 2) else "",
        "class_weight_mode": class_weight_mode if is_cls else "none",
        "oid_train": oid_train, "oid_val": oid_val, "oid_test": oid_test,
        "intercept_val": intercept_val,
        "detailed_weights": detailed_weights,
        "eval_kind": eval_kind,
        "train_time_sec": train_time,
        "model_path": model_path,
        "metrics_rows": metrics_rows,
        "shared_metrics_rows": shared_metrics_rows,
        "cv_fold_scores": cv_acc,
        "predictions": predictions,
        "feature_interpretations": feat_interp_list,
        "top_feature_effects": top_effects,
        "kept_features": kept_feats,
        "used_factors": used_factors,
        "summary_dict": summary_dict,
        "threshold_grid": grid_t,
        "threshold_f1s": grid_f1,
        "val_f1_05": val_f1_05,
        "boot_f1_sorted": boot_f1_sorted,
        "base_score_05": base_score_05,
        "base_f1_05": base_f1_05,
        "confusion_matrix": cm_for_ret,
        "classes": labels,
        "binary": binary,
        "shared_artifact": shared_artifact,
        "shared_params": shared_params,
        "shared_class_coverage": cov_for_ret,
        "shared_encoder_label": enc_shared_label,
        "shared_scaler_label": enc_state["scaler_label"],
    }


def compare_models(
    df_clean, target_col, selected_features, feature_specs,
    scaler_name, encoder_name, imputer_name,
    val_size_pct=15.0, test_size_pct=25.0, cv_folds=5, use_log_target=False,
    random_state=42, filter_rule="", models_dir="models",
    task_type="Регрессия", stratify_split=True, class_weight_mode="none",
    positive_class=None, per_feature_encoders=None, auto_threshold=True,
) -> list:
    if task_type == "Классификация":
        candidates = [
            ("LogisticRegression", {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"}),
            ("DecisionTreeClassifier", {"max_depth": 8, "min_samples_leaf": 5}),
            ("RandomForestClassifier", {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 2}),
            ("GradientBoostingClassifier", {"n_estimators": 120, "learning_rate": 0.08, "max_depth": 3}),
        ]
        sort_metric = "F1"
    else:
        candidates = [
            ("Ridge", {"alpha": 1.0}),
            ("DecisionTreeRegressor", {"max_depth": 10, "min_samples_leaf": 5}),
            ("RandomForestRegressor", {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 2}),
            ("GradientBoostingRegressor", {"n_estimators": 150, "learning_rate": 0.08, "max_depth": 4}),
        ]
        sort_metric = "R2"

    results = [
        train_and_evaluate(
            df_clean, target_col, selected_features, feature_specs, algo, hp,
            scaler_name, encoder_name, imputer_name, val_size_pct, test_size_pct,
            cv_folds, use_log_target, random_state, filter_rule, models_dir,
            task_type=task_type, stratify_split=stratify_split,
            class_weight_mode=class_weight_mode, positive_class=positive_class,
            per_feature_encoders=per_feature_encoders, auto_threshold=auto_threshold,
        )
        for algo, hp in candidates
    ]
    results.sort(
        key=lambda r: next(
            (m["value"] for m in r["metrics_rows"] if m["metric_name"] == sort_metric and m["split_part"] == "Test"),
            -1e9,
        ),
        reverse=True,
    )
    return results


def recalculate_cls_at_threshold(
    val_preds: list, test_preds: list, train_preds: list,
    new_threshold: float, labels: list, binary: bool, random_state: int = 42, n_boot: int = 1000
) -> dict:
    """Пересчитывает метрики, прогнозы, матрицу ошибок и 95% ДИ бутстрэпом при новом пороге t."""
    def _apply_list(rows, thr):
        out = []
        yt_l, yp_l, pr_l = [], [], []
        for r in rows:
            ya = int(round(float(r["y_actual"])))
            p = float(r["prob_pos"]) if r.get("prob_pos") is not None else 0.0
            if binary:
                yp = 1 if p >= thr else 0
            else:
                yp = int(round(float(r["y_pred"]))) if p >= thr else -1
            yp_lbl = labels[yp] if 0 <= yp < len(labels) else "ниже порога"
            item = dict(r)
            item["y_pred"] = float(yp)
            item["residual"] = float(ya != yp)
            item["y_pred_label"] = yp_lbl
            out.append(item)
            yt_l.append(ya)
            yp_l.append(yp)
            pr_l.append(p)
        return out, np.array(yt_l, dtype=int), np.array(yp_l, dtype=int), np.array(pr_l, dtype=float)

    new_te, yt_te, yp_te, pr_te = _apply_list(test_preds, new_threshold)
    new_va, yt_va, yp_va, pr_va = _apply_list(val_preds, new_threshold)
    _, yt_tr, yp_tr, pr_tr = _apply_list(train_preds, 0.50)

    m_te = calc_cls_metrics(yt_te, yp_te, pr_te if binary else None, binary=binary, n_classes=len(labels))
    m_va = calc_cls_metrics(yt_va, yp_va, pr_va if binary else None, binary=binary, n_classes=len(labels)) if len(yt_va) else None
    m_tr = calc_cls_metrics(yt_tr, yp_tr, pr_tr if binary else None, binary=binary, n_classes=len(labels)) if len(yt_tr) else None
    ci, boot_f1_sorted = bootstrap_ci_cls(yt_te, yp_te, binary=binary, n_boot=n_boot, random_state=int(random_state))

    metrics_rows = []
    for k in CLASS_ALL_METRICS:
        if m_tr is not None:
            metrics_rows.append({"metric_name": k, "split_part": "Train", "value": round(float(m_tr[k]), 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
        if m_va is not None:
            metrics_rows.append({"metric_name": k, "split_part": "Val", "value": round(float(m_va[k]), 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
        ci_l, ci_h = ci.get(k, (None, None))
        metrics_rows.append({
            "metric_name": k, "split_part": "Test", "value": round(float(m_te[k]), 4),
            "ci_low": round(ci_l, 4) if ci_l is not None else None,
            "ci_high": round(ci_h, 4) if ci_h is not None else None,
            "confidence_level": 95.0 if ci_l is not None else None,
            "boot_repeats": n_boot if ci_l is not None else None,
        })

    shared_metrics = []
    for p_nm, md in (("Train", m_tr), ("Val", m_va), ("Test", m_te)):
        if md is None:
            continue
        for k in (
            "Accuracy", "Precision", "Recall", "F1",
            "Precision (macro)", "Precision (weighted)",
            "Recall (macro)", "Recall (weighted)",
            "F1 (macro)", "F1 (weighted)", "Coverage",
            "TP", "FP", "TN", "FN",
        ):
            ci_l, ci_h = ci.get(k, (None, None)) if p_nm == "Test" else (None, None)
            shared_metrics.append({
                "metric_name": k, "split_part": p_nm, "value": float(md[k]),
                "ci_low": ci_l, "ci_high": ci_h,
                "confidence_level": 95.0 if ci_l is not None else None,
                "boot_repeats": n_boot if ci_l is not None else None,
            })

    cm = confusion_matrix(yt_te[yp_te >= 0], yp_te[yp_te >= 0], labels=list(range(len(labels)))).tolist() if (yp_te >= 0).any() else []
    sh_te_rows = [
        {
            "y_true": r["y_actual_label"],
            "y_true_code": int(round(r["y_actual"])),
            "probability": float(r["prob_pos"]),
            "proba": [1.0 - float(r["prob_pos"]), float(r["prob_pos"])] if binary else None,
            "predicted": r["y_pred_label"],
        }
        for r in new_te
    ]
    sh_va_rows = [
        {
            "y_true": r["y_actual_label"],
            "y_true_code": int(round(r["y_actual"])),
            "probability": float(r["prob_pos"]),
            "proba": [1.0 - float(r["prob_pos"]), float(r["prob_pos"])] if binary else None,
            "predicted": r["y_pred_label"],
        }
        for r in new_va
    ]

    return {
        "threshold": float(new_threshold),
        "new_test_preds": new_te,
        "new_val_preds": new_va,
        "metrics_rows": metrics_rows,
        "shared_metrics_rows": shared_metrics,
        "shared_params_patch": {
            "threshold": float(new_threshold),
            "predictions": sh_te_rows,
            "val_predictions": sh_va_rows,
            "confusion": cm,
        },
        "m_test": m_te,
        "ci": ci,
        "boot_f1_sorted": boot_f1_sorted,
        "confusion": cm,
    }


def predict_single_row(model_path: str, row_dict: dict, threshold: float | None = None) -> dict:
    """
    Универсальный прогноз для What-If симулятора.
    Для LogisticRegression возвращает также ручной расчёт z = w0 + w·x и σ(z) (ЛР3 п. 5в).
    """
    bundle = joblib.load(model_path)
    enc_state = bundle["enc_state"]
    model = bundle["model"]
    row_df = pd.DataFrame([{c: row_dict.get(c, np.nan) for c in bundle["features"]}])
    _, M_x = _apply_enc_state(row_df, enc_state)

    if bundle.get("task_type") != "Классификация":
        raw_p = float(model.predict(M_x)[0])
        if (
            bundle.get("use_log_target")
            and not bundle.get("target_transformed_in_model")
            and not hasattr(model, "regressor_")
        ):
            val = float(_expm1_safe(raw_p))
        else:
            val = float(max(0.0, raw_p)) if bundle.get("use_log_target") else raw_p
        return {"task_type": "Регрессия", "value": val}

    labels = bundle.get("classes") or ["0", "1"]
    binary = bool(bundle.get("binary", True))
    thr = float(bundle.get("threshold", 0.5) if threshold is None else threshold)
    pr = model.predict_proba(M_x)[0]
    prob_pos = float(pr[1]) if (binary and len(pr) >= 2) else float(pr.max())
    if binary:
        pred_idx = 1 if prob_pos >= thr else 0
        pred_label = labels[pred_idx]
    else:
        pred_idx = int(np.argmax(pr))
        pred_label = labels[pred_idx] if prob_pos >= thr else "ниже порога"

    out = {
        "task_type": "Классификация",
        "pred_label": pred_label,
        "prob_pos": prob_pos,
        "proba": [float(v) for v in pr],
        "threshold": thr,
        "classes": labels,
        "binary": binary,
    }
    if binary and hasattr(model, "coef_") and hasattr(model, "intercept_"):
        w0 = float(np.ravel(model.intercept_)[0])
        w = np.ravel(model.coef_[0])
        x_sc = M_x[0]
        z = float(w0 + np.dot(w, x_sc))
        sigma_z = float(_sigmoid(z))
        terms = [
            (enc_state["keep"][i], float(x_sc[i]), float(w[i]), float(w[i] * x_sc[i]))
            for i in range(len(w))
        ]
        terms.sort(key=lambda t: abs(t[3]), reverse=True)
        out["sigmoid_demo"] = {"w0": w0, "z": z, "sigma_z": sigma_z, "top_terms": terms[:5]}
    return out