import inspect
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def _log1p_safe(x):
    return np.log1p(np.maximum(0.0, np.asarray(x, dtype=float)))


def _expm1_safe(x):
    return np.maximum(0.0, np.expm1(np.clip(np.asarray(x, dtype=float), -20.0, 20.0)))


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


def _try_numeric(ser: pd.Series, threshold: float = 0.85):
    if pd.api.types.is_numeric_dtype(ser):
        return ser, True
    non_na = ser.dropna()
    if len(non_na) == 0:
        return ser, False
    cleaned = non_na.astype(str).str.strip().str.replace(",", ".", regex=False)
    conv = pd.to_numeric(cleaned, errors="coerce")
    if conv.notna().sum() / len(non_na) >= threshold:
        full = ser.astype(str).str.strip().str.replace(",", ".", regex=False)
        return pd.to_numeric(full.where(ser.notna(), np.nan), errors="coerce"), True
    return ser, False


def infer_feature_specs(df: pd.DataFrame) -> list:
    n_rows = max(len(df), 1)
    specs = []
    for col in df.columns:
        ser, is_num = _try_numeric(df[col])
        miss_pct = round(float(ser.isna().sum() / n_rows * 100.0), 2)
        uniq = int(ser.nunique(dropna=True))

        if is_num:
            non_na = ser.dropna()
            uniq_vals = set(non_na.unique()) if len(non_na) > 0 else set()
            if _looks_like_id_name(col):
                dt = "Идентификатор"
            elif 0 < len(uniq_vals) <= 2 and uniq_vals.issubset({0, 1, 0.0, 1.0}):
                dt = "Бинарный"
            else:
                dt = "Числовой"
        else:
            if _looks_like_id_name(col) or (uniq / n_rows > 0.7 and uniq > 50):
                dt = "Идентификатор"
            else:
                dt = "Категориальный"

        specs.append({"col_name": col, "data_type": dt, "missing_pct": miss_pct, "unique_count": uniq})
    return specs


def pick_default_targets(feature_specs: list) -> tuple:
    num_cols = [s["col_name"] for s in feature_specs if s["data_type"] == "Числовой"]
    if not num_cols:
        num_cols = [s["col_name"] for s in feature_specs if s["data_type"] == "Бинарный"]
    if not num_cols:
        num_cols = [s["col_name"] for s in feature_specs]
    if "price_usd" in num_cols and "loves_count" in num_cols:
        return "price_usd", "loves_count"
    return num_cols[0], (num_cols[1] if len(num_cols) > 1 else num_cols[0])


def apply_universal_filter(df: pd.DataFrame, target_col: str, cap_99_target: bool = False, filter_col: str = "", filter_max_val: str = "") -> pd.DataFrame:
    out = df.copy()
    if target_col in out.columns:
        out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
        out = out[out[target_col].notna()].copy()

    if filter_col and filter_col in out.columns and filter_max_val.strip() != "":
        try:
            thr = float(filter_max_val.strip())
            ser_f = pd.to_numeric(out[filter_col], errors="coerce")
            out = out[ser_f.notna() & (ser_f <= thr)].copy()
        except ValueError:
            pass

    if cap_99_target and target_col in out.columns and len(out) > 20:
        out = out[out[target_col] <= out[target_col].quantile(0.99)].copy()
    return out


def compute_corr_matrix(df: pd.DataFrame, feature_specs: list) -> pd.DataFrame:
    num_cols = [s["col_name"] for s in feature_specs if s["data_type"] in ("Числовой", "Бинарный") and s["col_name"] in df.columns]
    return df[num_cols[:14]].corr()


def compute_eda_stats(df: pd.DataFrame, feature_specs: list) -> list:
    n_total = max(len(df), 1)
    stats_list = []
    for spec in feature_specs:
        col, dt = spec["col_name"], spec["data_type"]
        if col not in df.columns:
            continue
        ser = df[col]
        non_null = int(ser.notna().sum())
        miss_pct = round(float(ser.isna().sum() / n_total * 100.0), 2)
        uniq = int(ser.nunique(dropna=True))

        if dt in ("Числовой", "Бинарный") and pd.api.types.is_numeric_dtype(ser):
            valid = ser.dropna().astype(float)
            if len(valid) > 0:
                q25, q75 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
                iqr = q75 - q25
                outlier_pct = 0.0 if (dt == "Бинарный" or iqr == 0) else float(((valid < q25 - 1.5 * iqr) | (valid > q75 + 1.5 * iqr)).mean() * 100.0)
                stats_list.append({
                    "col_name": col, "data_type": dt, "non_null_count": non_null,
                    "missing_pct": miss_pct, "unique_count": uniq,
                    "min_or_mode": f"{valid.min():.2f}", "max_val": f"{valid.max():.2f}",
                    "mean_val": round(float(valid.mean()), 3),
                    "median_val": round(float(valid.median()), 3),
                    "std_val": round(float(valid.std(ddof=1)), 3) if len(valid) > 1 else 0.0,
                    "outlier_pct": round(outlier_pct, 2),
                })
                continue

        vc = ser.dropna().astype(str).value_counts()
        mode_val = vc.index[0] if len(vc) > 0 else "-"
        mode_cnt = int(vc.iloc[0]) if len(vc) > 0 else 0
        stats_list.append({
            "col_name": col, "data_type": dt, "non_null_count": non_null,
            "missing_pct": miss_pct, "unique_count": uniq,
            "min_or_mode": f"Мода: {mode_val[:18]}", "max_val": f"N={mode_cnt}",
            "mean_val": None, "median_val": None, "std_val": None, "outlier_pct": None,
        })
    return stats_list


def compute_hypotheses(df: pd.DataFrame, target_col: str, feature_specs: list, existing_hyps: dict = None) -> list:
    results = []
    n_total = max(len(df), 1)

    for spec in feature_specs:
        col, dt = spec["col_name"], spec["data_type"]
        if col == target_col or col not in df.columns:
            continue

        prev = existing_hyps.get(col) if existing_hyps else None

        if dt == "Идентификатор":
            inc = bool(prev["included_in_model"]) if prev else False
            htxt = prev["hypothesis_text"] if (prev and prev.get("hypothesis_text")) else f"Служебный код ({col}), влияние на {target_col} отсутствует"
            results.append({
                "col_name": col, "data_type": dt, "test_name": "Технический идентификатор",
                "hypothesis_text": htxt, "stat_value": 0.0, "p_value": 1.0,
                "n_obs": int(df[col].notna().sum()), "dep_kind": "Слабая / отсутствует",
                "significance": "Низкая", "conclusion": "Служебный идентификатор", "included_in_model": inc,
            })
            continue

        valid = df[[col, target_col]].dropna()
        n_obs = int(len(valid))
        miss_rate = 1.0 - n_obs / n_total
        stat_val, p_val = 0.0, 1.0

        if dt == "Бинарный":
            test_name = "U-критерий Манна-Уитни"
            default_hyp = f"Значение признака {col} (0 или 1) влияет на {target_col}"
            g0 = valid[valid[col] == 0][target_col].values
            g1 = valid[valid[col] == 1][target_col].values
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

        elif dt == "Числовой":
            test_name = "Корреляция Спирмена"
            default_hyp = f"С ростом {col} закономерно изменяется {target_col}"
            r_p = 0.0
            if n_obs >= 5 and valid[col].nunique() > 1 and valid[target_col].nunique() > 1:
                try:
                    rho, p_val = stats.spearmanr(valid[col], valid[target_col])
                    stat_val = float(rho) if not np.isnan(rho) else 0.0
                    p_val = float(p_val) if not np.isnan(p_val) else 1.0
                    r_raw, _ = stats.pearsonr(valid[col].astype(float), valid[target_col].astype(float))
                    r_p = abs(float(r_raw)) if not np.isnan(r_raw) else 0.0
                except Exception:
                    pass
            abs_r = abs(stat_val)
            if p_val < 0.001 and abs_r >= 0.25:
                signif = "Высокая"
                dep_kind = ("Прямая линейная" if stat_val > 0 else "Обратная линейная") if r_p >= 0.3 else ("Прямая нелинейная" if stat_val > 0 else "Обратная нелинейная")
            elif p_val < 0.05 and abs_r >= 0.08:
                signif = "Средняя"
                dep_kind = "Прямая нелинейная" if stat_val > 0 else "Обратная нелинейная"
            else:
                signif = "Низкая"
                dep_kind = "Слабая / отсутствует"
            conc = f"Подтверждена (rho={stat_val:.3f}, p={p_val:.2e})" if p_val < 0.05 else f"Не подтверждена (rho={stat_val:.3f}, p={p_val:.3f})"

        else:
            test_name = "Критерий Краскела-Уоллиса"
            default_hyp = f"Группы категории {col} различаются по {target_col}"
            top_cats = valid[col].astype(str).value_counts().nlargest(10).index
            sub = valid[valid[col].astype(str).isin(top_cats)]
            groups = [sub[sub[col].astype(str) == c][target_col].values for c in top_cats if len(sub[sub[col].astype(str) == c]) >= 2]
            if len(groups) >= 2:
                try:
                    h_st, p_val = stats.kruskal(*groups)
                    stat_val, p_val = float(h_st), float(p_val)
                except ValueError:
                    pass
            if p_val < 0.001 and stat_val >= 80:
                dep_kind, signif = "Категориальная (групповая)", "Высокая"
            elif p_val < 0.05:
                dep_kind, signif = "Категориальная (групповая)", "Средняя"
            else:
                dep_kind, signif = "Слабая / отсутствует", "Низкая"
            conc = f"Подтверждена (H={stat_val:.1f}, p={p_val:.2e})" if p_val < 0.05 else f"Незначимо (p={p_val:.3f})"

        inc = bool(prev["included_in_model"]) if prev else ((signif in ("Высокая", "Средняя")) and (miss_rate < 0.92))
        htxt = prev["hypothesis_text"] if (prev and prev.get("hypothesis_text")) else default_hyp

        results.append({
            "col_name": col, "data_type": dt, "test_name": test_name,
            "hypothesis_text": htxt, "stat_value": round(stat_val, 4), "p_value": p_val,
            "n_obs": n_obs, "dep_kind": dep_kind, "significance": signif,
            "conclusion": conc, "included_in_model": inc,
        })

    return results


def compute_group_aggregation(df: pd.DataFrame, feature_col: str, target_col: str, top_n: int = 10) -> pd.DataFrame:
    if feature_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame(columns=["Группа", "Количество", "Среднее", "Медиана"])
    sub = df[[feature_col, target_col]].dropna().copy()
    if pd.api.types.is_numeric_dtype(sub[feature_col]) and sub[feature_col].nunique() > 15:
        try:
            sub["_grp"] = pd.qcut(sub[feature_col], q=6, duplicates="drop").astype(str)
            grp_col = "_grp"
        except Exception:
            grp_col = feature_col
    else:
        grp_col = feature_col

    agg = (
        sub.groupby(grp_col, dropna=False)[target_col]
        .agg(Количество="count", Среднее="mean", Медиана="median")
        .sort_values(by="Количество", ascending=False)
        .head(top_n)
        .reset_index()
    )
    agg.columns = ["Группа", "Количество", "Среднее", "Медиана"]
    agg["Среднее"] = agg["Среднее"].round(2)
    agg["Медиана"] = agg["Медиана"].round(2)
    return agg


def _make_ohe():
    params = inspect.signature(OneHotEncoder.__init__).parameters
    kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in params:
        kwargs["sparse_output"] = False
    else:
        kwargs["sparse"] = False
    if "max_categories" in params:
        kwargs["max_categories"] = 20
    return OneHotEncoder(**kwargs)


def _make_scaler(name: str):
    if "StandardScaler" in name:
        return StandardScaler()
    if "MinMaxScaler" in name:
        return MinMaxScaler()
    if "RobustScaler" in name:
        return RobustScaler()
    return "passthrough"


def _make_regressor(algo_name: str, hyperparams: dict, random_state: int):
    if algo_name == "LinearRegression":
        return LinearRegression()
    if algo_name == "Ridge":
        return Ridge(alpha=float(hyperparams.get("alpha", 1.0)))
    if algo_name == "DecisionTreeRegressor":
        md = hyperparams.get("max_depth", 10)
        md = None if (md is None or int(md) <= 0) else int(md)
        return DecisionTreeRegressor(max_depth=md, min_samples_leaf=max(1, int(hyperparams.get("min_samples_leaf", 3))), random_state=random_state)
    if algo_name == "RandomForestRegressor":
        md = hyperparams.get("max_depth", 14)
        md = None if (md is None or int(md) <= 0) else int(md)
        return RandomForestRegressor(n_estimators=max(10, int(hyperparams.get("n_estimators", 100))), max_depth=md, min_samples_leaf=max(1, int(hyperparams.get("min_samples_leaf", 2))), n_jobs=1, random_state=random_state)
    if algo_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(n_estimators=max(10, int(hyperparams.get("n_estimators", 150))), learning_rate=float(hyperparams.get("learning_rate", 0.08)), max_depth=max(1, int(hyperparams.get("max_depth", 4))), random_state=random_state)
    raise ValueError(f"Неизвестный алгоритм: {algo_name}")


def _calc_metrics_dict(y_true, y_pred) -> dict:
    y_t, y_p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    return {
        "R2": float(r2_score(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "MedAE": float(median_absolute_error(y_t, y_p)),
        "MAPE": float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0) if np.any(mask) else 0.0,
    }


def _bootstrap_ci(y_true, y_pred, n_boot: int = 300, random_state: int = 42) -> dict:
    y_t, y_p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    n = len(y_t)
    rng = np.random.RandomState(random_state)
    acc = {k: [] for k in ["R2", "RMSE", "MAE", "MedAE", "MAPE"]}
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        m = _calc_metrics_dict(y_t[idx], y_p[idx])
        for k in acc:
            acc[k].append(m[k])
    return {k: (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) for k, vals in acc.items()}


def _build_pipeline(num_cols, cat_cols, algo_name, hyperparams, scaler_name, encoder_name, imputer_name, use_log_target, random_state):
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy=imputer_name)), ("scaler", _make_scaler(scaler_name))]), num_cols))
    if cat_cols:
        enc = _make_ohe() if encoder_name == "OneHotEncoder" else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", enc)]), cat_cols))
    preproc = ColumnTransformer(transformers=transformers, remainder="drop")
    reg = _make_regressor(algo_name, hyperparams, random_state)
    if use_log_target:
        reg = TransformedTargetRegressor(regressor=reg, func=_log1p_safe, inverse_func=_expm1_safe)
    return Pipeline([("preproc", preproc), ("model", reg)])


def _extract_weights_and_intercept(pipeline: Pipeline, selected_features: list) -> tuple:
    model_step = pipeline.named_steps["model"]
    est = model_step.regressor_ if hasattr(model_step, "regressor_") else model_step
    intercept_val = float(est.intercept_) if hasattr(est, "intercept_") else None

    preproc = pipeline.named_steps["preproc"]
    raw_weights = {c: 0.0 for c in selected_features}
    detailed_weights = []
    eval_kind = "Важность"

    if hasattr(est, "coef_"):
        eval_kind = "Коэффициент (вес)"
        coefs = np.ravel(est.coef_)
        try:
            out_names = list(preproc.get_feature_names_out())
        except Exception:
            out_names = [f"x_{i}" for i in range(len(coefs))]
        for name, w in zip(out_names, coefs):
            clean = name.split("__", 1)[-1]
            detailed_weights.append((clean, float(w)))
            for c in selected_features:
                if clean == c or clean.startswith(c + "_"):
                    raw_weights[c] += float(w)
                    break
    elif hasattr(est, "feature_importances_"):
        eval_kind = "Вес (Importance)"
        imps = np.ravel(est.feature_importances_)
        try:
            out_names = list(preproc.get_feature_names_out())
        except Exception:
            out_names = [f"x_{i}" for i in range(len(imps))]
        for name, w in zip(out_names, imps):
            clean = name.split("__", 1)[-1]
            detailed_weights.append((clean, float(w)))
            for c in selected_features:
                if clean == c or clean.startswith(c + "_"):
                    raw_weights[c] += float(w)
                    break

    return raw_weights, detailed_weights, intercept_val, eval_kind


def compute_top_feature_effects(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, top_cols: list) -> list:
    y_pred = pipeline.predict(X_test)
    df_tmp = X_test.copy()
    df_tmp["_y_true"] = y_test.values
    df_tmp["_y_pred"] = y_pred

    effects = []
    for col in top_cols[:3]:
        if col not in df_tmp.columns:
            continue
        ser = df_tmp[col]
        if pd.api.types.is_numeric_dtype(ser) and ser.nunique(dropna=True) > 6:
            sub = df_tmp[[col, "_y_true", "_y_pred"]].dropna().copy()
            if len(sub) < 5:
                continue
            try:
                sub["_bin"] = pd.qcut(sub[col], q=6, duplicates="drop")
            except Exception:
                sub["_bin"] = sub[col].astype(str)
            grp = sub.groupby("_bin", observed=False)[["_y_true", "_y_pred"]].mean().reset_index()
            effects.append({"col_name": col, "labels": [str(x) for x in grp["_bin"]], "y_actual_mean": grp["_y_true"].tolist(), "y_pred_mean": grp["_y_pred"].tolist()})
        else:
            sub = df_tmp[[col, "_y_true", "_y_pred"]].dropna().copy()
            sub[col] = sub[col].astype(str)
            top_cats = sub[col].value_counts().nlargest(6).index.tolist()
            sub = sub[sub[col].isin(top_cats)]
            grp = sub.groupby(col)[["_y_true", "_y_pred"]].mean().reindex(top_cats).dropna().reset_index()
            effects.append({"col_name": col, "labels": grp[col].astype(str).tolist(), "y_actual_mean": grp["_y_true"].tolist(), "y_pred_mean": grp["_y_pred"].tolist()})
    return effects


def train_and_evaluate(
    df_clean: pd.DataFrame, target_col: str, selected_features: list, feature_specs: list,
    algo_name: str, hyperparams: dict,
    scaler_name: str = "StandardScaler (Стандартизация)",
    encoder_name: str = "OneHotEncoder",
    imputer_name: str = "median",
    val_size_pct: float = 15.0,
    test_size_pct: float = 15.0,
    cv_folds: int = 5,
    use_log_target: bool = False,
    random_state: int = 42,
    filter_rule: str = "",
    models_dir: str = "models",
) -> dict:
    if target_col not in df_clean.columns:
        raise ValueError(f"Целевой признак {target_col} не найден.")
    work_df = df_clean[df_clean[target_col].notna()].copy()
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
    y = work_df[target_col].astype(float).copy()
    obj_ids = work_df["_db_obj_id"].values if "_db_obj_id" in work_df.columns else work_df.index.values

    holdout_frac = (val_pct + test_pct) / 100.0
    X_train, X_temp, y_train, y_temp, oid_train, oid_temp = train_test_split(
        X, y, obj_ids, test_size=holdout_frac, random_state=int(random_state)
    )
    if val_pct > 0:
        test_ratio = test_pct / (val_pct + test_pct)
        X_val, X_test, y_val, y_test, oid_val, oid_test = train_test_split(
            X_temp, y_temp, oid_temp, test_size=test_ratio, random_state=int(random_state)
        )
    else:
        X_val, y_val, oid_val = X_temp.iloc[:0], y_temp.iloc[:0], np.array([], dtype=int)
        X_test, y_test, oid_test = X_temp, y_temp, oid_temp

    kept_feats = [c for c in valid_feats if X_train[c].notna().sum() > 0]
    if not kept_feats:
        raise ValueError("Выбранные факторы пусты в обучающей выборке.")
    X_train = X_train[kept_feats].copy()
    X_val = X_val[kept_feats].copy()
    X_test = X_test[kept_feats].copy()

    num_cols = [c for c in kept_feats if dt_by_col.get(c) in ("Числовой", "Бинарный") and pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in kept_feats if c not in num_cols]
    for c in cat_cols:
        for df_p in (X_train, X_val, X_test):
            df_p[c] = df_p[c].where(df_p[c].notna(), np.nan).astype(object)

    t0 = time.perf_counter()

    kf = KFold(n_splits=int(cv_folds), shuffle=True, random_state=int(random_state))
    cv_acc = {k: [] for k in ["R2", "RMSE", "MAE", "MedAE", "MAPE"]}
    for tr_idx, val_idx in kf.split(X_train):
        fold_pipe = _build_pipeline(num_cols, cat_cols, algo_name, hyperparams, scaler_name, encoder_name, imputer_name, use_log_target, int(random_state))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold_pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        m_fold = _calc_metrics_dict(y_train.iloc[val_idx], fold_pipe.predict(X_train.iloc[val_idx]))
        for k in cv_acc:
            cv_acc[k].append(m_fold[k])

    pipeline = _build_pipeline(num_cols, cat_cols, algo_name, hyperparams, scaler_name, encoder_name, imputer_name, use_log_target, int(random_state))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(X_train, y_train)
    train_time = round(time.perf_counter() - t0, 3)

    y_pred_train = pipeline.predict(X_train)
    y_pred_val = pipeline.predict(X_val) if len(X_val) > 0 else np.array([])
    y_pred_test = pipeline.predict(X_test)

    try:
        n_encoded = int(pipeline.named_steps["preproc"].transform(X_train.iloc[:5]).shape[1])
    except Exception:
        n_encoded = len(kept_feats)

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"model_{target_col}_{algo_name}_{time.strftime('%Y%m%d_%H%M%S')}.joblib")
    joblib.dump({"pipeline": pipeline, "features": kept_feats, "target": target_col, "num_cols": num_cols}, model_path)

    m_train = _calc_metrics_dict(y_train, y_pred_train)
    m_val = _calc_metrics_dict(y_val, y_pred_val) if len(X_val) > 0 else None
    m_test = _calc_metrics_dict(y_test, y_pred_test)
    n_boot = 300
    boot_ci = _bootstrap_ci(y_test, y_pred_test, n_boot=n_boot, random_state=int(random_state))

    metrics_rows = []
    for k in ["R2", "RMSE", "MAE", "MedAE", "MAPE"]:
        metrics_rows.append({"metric_name": k, "split_part": "Train", "value": round(m_train[k], 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
        if m_val is not None:
            metrics_rows.append({"metric_name": k, "split_part": "Val", "value": round(m_val[k], 4), "ci_low": None, "ci_high": None, "confidence_level": None, "boot_repeats": None})
        metrics_rows.append({"metric_name": k, "split_part": "CV", "value": round(float(np.mean(cv_acc[k])), 4), "ci_low": round(float(np.min(cv_acc[k])), 4), "ci_high": round(float(np.max(cv_acc[k])), 4), "confidence_level": None, "boot_repeats": None})
        metrics_rows.append({"metric_name": k, "split_part": "Test", "value": round(m_test[k], 4), "ci_low": round(boot_ci[k][0], 4), "ci_high": round(boot_ci[k][1], 4), "confidence_level": 95.0, "boot_repeats": n_boot})

    predictions = []
    for oid, ya, yp in zip(oid_test, y_test.values, y_pred_test):
        predictions.append({"obj_id": int(oid), "split_part": "Test", "y_actual": float(ya), "y_pred": float(yp), "residual": float(ya - yp)})
    for oid, ya, yp in zip(oid_val, y_val.values, y_pred_val):
        predictions.append({"obj_id": int(oid), "split_part": "Val", "y_actual": float(ya), "y_pred": float(yp), "residual": float(ya - yp)})
    for oid, ya, yp in zip(oid_train, y_train.values, y_pred_train):
        predictions.append({"obj_id": int(oid), "split_part": "Train", "y_actual": float(ya), "y_pred": float(yp), "residual": float(ya - yp)})

    raw_weights, detailed_weights, intercept_val, eval_kind = _extract_weights_and_intercept(pipeline, kept_feats)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=int(random_state), scoring="r2", n_jobs=1)
    perm_means = perm.importances_mean

    feat_interp_list = []
    for i, col in enumerate(kept_feats):
        p_imp = float(perm_means[i])
        w_val = float(raw_weights.get(col, 0.0))
        dt = dt_by_col.get(col, "Числовой")
        if dt == "Числовой" and col in num_cols:
            sub = X_test[[col]].copy()
            sub["_yp"] = y_pred_test
            sub = sub.dropna()
            rho_val = float(stats.spearmanr(sub[col], sub["_yp"])[0]) if (len(sub) >= 5 and sub[col].nunique() > 1) else 0.0
            if np.isnan(rho_val):
                rho_val = 0.0
            direction = "Прямое (+)" if rho_val > 0.05 else ("Обратное (-)" if rho_val < -0.05 else "Нелинейное")
        elif dt == "Бинарный":
            s0, s1 = y_pred_test[X_test[col].values == 0], y_pred_test[X_test[col].values == 1]
            diff = (float(np.mean(s1)) - float(np.mean(s0))) if (len(s0) and len(s1)) else 0.0
            direction = "Повышает при 1" if diff > 0 else "Снижает при 1"
        else:
            direction = "Групповое"

        feat_interp_list.append({
            "col_name": col, "eval_kind": eval_kind, "weight_val": round(w_val, 5),
            "perm_importance": round(p_imp, 5), "impact_direction": direction,
        })

    feat_interp_list.sort(key=lambda d: (d["perm_importance"], abs(d["weight_val"])), reverse=True)
    for rank, item in enumerate(feat_interp_list, start=1):
        item["rank_order"] = rank

    top_cols = [x["col_name"] for x in feat_interp_list[:3]]
    top_effects = compute_top_feature_effects(pipeline, X_test, y_test, top_cols)
    skew_val = float(y.skew()) if len(y) > 3 else 0.0
    top_desc = "; ".join(f"{x['col_name']} ({x['impact_direction']})" for x in feat_interp_list[:3])

    summary_dict = {
        "key_drivers": f"Для «{target_col}» модель {algo_name} дала Test R2 = {m_test['R2']:.4f}, RMSE = {m_test['RMSE']:.2f}. Главные признаки: {top_desc}.",
        "limitations": f"Асимметрия цели: {skew_val:.2f}.",
        "final_summary": f"Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}, признаков={len(kept_feats)} (после кодирования {n_encoded}).",
    }

    return {
        "algo_name": algo_name, "scaler_name": scaler_name, "encoder_name": encoder_name, "imputer_name": imputer_name,
        "use_log_target": use_log_target, "hyperparams": hyperparams, "filter_rule": filter_rule,
        "split_pct_desc": f"{train_pct:.0f}% / {val_pct:.0f}% / {test_pct:.0f}%",
        "split_sizes_desc": f"Train: {len(X_train)}x{len(kept_feats)} | Val: {len(X_val)}x{len(kept_feats)} | Test: {len(X_test)}x{len(kept_feats)} (код. {n_encoded})",
        "cv_folds": int(cv_folds), "random_state": int(random_state),
        "oid_train": oid_train, "oid_val": oid_val, "oid_test": oid_test,
        "intercept_val": intercept_val, "detailed_weights": detailed_weights, "eval_kind": eval_kind,
        "train_time_sec": train_time, "model_path": model_path,
        "metrics_rows": metrics_rows, "cv_fold_scores": cv_acc, "predictions": predictions,
        "feature_interpretations": feat_interp_list, "top_feature_effects": top_effects,
        "summary_dict": summary_dict, "kept_features": kept_feats,
    }


def compare_models(
    df_clean, target_col, selected_features, feature_specs,
    scaler_name, encoder_name, imputer_name,
    val_size_pct=15.0, test_size_pct=15.0, cv_folds=5, use_log_target=False,
    random_state=42, filter_rule="", models_dir="models",
) -> list:
    candidates = [
        ("Ridge", {"alpha": 1.0}),
        ("DecisionTreeRegressor", {"max_depth": 10, "min_samples_leaf": 5}),
        ("RandomForestRegressor", {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 2}),
        ("GradientBoostingRegressor", {"n_estimators": 150, "learning_rate": 0.08, "max_depth": 4}),
    ]
    results = [
        train_and_evaluate(
            df_clean, target_col, selected_features, feature_specs, algo, hp,
            scaler_name, encoder_name, imputer_name, val_size_pct, test_size_pct,
            cv_folds, use_log_target, random_state, filter_rule, models_dir,
        )
        for algo, hp in candidates
    ]
    results.sort(key=lambda r: next((m["value"] for m in r["metrics_rows"] if m["metric_name"] == "R2" and m["split_part"] == "Test"), -1e9), reverse=True)
    return results


def predict_single_row(model_path: str, row_dict: dict) -> float:
    bundle = joblib.load(model_path)
    pipeline, feats, num_cols = bundle["pipeline"], bundle["features"], set(bundle.get("num_cols", []))
    row_df = pd.DataFrame([{c: row_dict.get(c, np.nan) for c in feats}])
    for c in feats:
        if c in num_cols:
            row_df[c] = pd.to_numeric(row_df[c], errors="coerce")
        else:
            row_df[c] = row_df[c].where(row_df[c].notna(), np.nan).astype(object)
    return float(pipeline.predict(row_df)[0])