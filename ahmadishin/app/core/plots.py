from __future__ import annotations

from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

ANALYSIS_CHARTS = [
    ("hist", "Гистограмма распределения признака", False),
    ("box", "Диаграмма размаха", False),
    ("scatter", "Диаграмма рассеяния", True),
    ("missing", "Матрица пропусков", False),
    ("corr_target", "Линейчатая диаграмма корреляций с целью", True),
    ("heatmap", "Тепловая карта корреляций", False),
    ("count", "Распределение частот категорий", False),
]

LEAK_KEYWORDS = ("value_price_usd", "sale_price_usd", "child_min_price",
                 "child_max_price", "child_count")


FILL_DPI = 100


def _png(fig, exact: bool = False) -> bytes:
    """PNG фигуры.

    exact=True - картинка рендерится ровно в размер контейнера
    (figsize задан в дюймах при dpi=FILL_DPI). Никакого bbox_inches='tight':
    он менял пропорции, и картинка приходила в холст не того размера,
    из-за чего её приходилось растягивать и текст «плющило».
    """
    fig.tight_layout()
    buffer = BytesIO()
    if exact:
        fig.savefig(buffer, format="png", dpi=FILL_DPI, facecolor="white")
    else:
        fig.savefig(buffer, format="png", dpi=140, facecolor="white",
                    bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return buffer.getvalue()


def hist(df: pd.DataFrame, col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 4))
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    bins = min(50, max(10, int(s.nunique() ** 0.5 * 3)))
    ax.hist(s, bins=bins, color="#7c3aed", edgecolor="white")
    ax.set_title(f"Распределение признака «{col}»")
    ax.set_xlabel(col)
    ax.set_ylabel("Частота")
    return _png(fig)


def box(df: pd.DataFrame, col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    ax.boxplot(s, vert=False, patch_artist=True,
               boxprops=dict(facecolor="#ede9fe", edgecolor="#6d28d9"))
    ax.set_title(f"Диаграмма размаха: «{col}»")
    ax.set_xlabel(col)
    return _png(fig)


def scatter(df: pd.DataFrame, x_col: str, y_col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    data = pd.DataFrame({
        "x": pd.to_numeric(df[x_col], errors="coerce"),
        "y": pd.to_numeric(df[y_col], errors="coerce"),
    }).dropna()
    ax.scatter(data["x"], data["y"], s=14, alpha=0.45, color="#7c3aed")
    ax.set_title(f"Зависимость: «{y_col}» от «{x_col}»")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    return _png(fig)


def missing_map(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sample = df.isna()
    if len(sample) > 400:
        sample = sample.sample(400, random_state=42).sort_index()
    ax.imshow(sample.T.to_numpy(), aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_yticks(range(len(df.columns)))
    ax.set_yticklabels([str(c)[:22] for c in df.columns], fontsize=6)
    ax.set_title("Матрица пропусков (жёлтый - пропуск)")
    ax.set_xlabel("Индекс строки")
    return _png(fig)


def corr_bar(corr: pd.DataFrame, target: str) -> bytes:
    data = corr.dropna().sort_values("Корреляция с целью")
    fig, ax = plt.subplots(figsize=(7, max(3.2, 0.28 * len(data) + 1.4)))
    colors = ["#c0392b" if v < 0 else "#6d28d9" for v in data["Корреляция с целью"]]
    ax.barh(data["Признак"], data["Корреляция с целью"], color=colors)
    ax.axvline(0, color="#6b7a90", lw=0.8)
    ax.set_title(f"Корреляции факторов с целью «{target}»")
    ax.set_xlabel("Коэффициент корреляции Пирсона")
    return _png(fig)


def heatmap(df: pd.DataFrame) -> bytes:
    numeric = {}
    for col in df.columns:
        if any(k in str(col).lower() for k in LEAK_KEYWORDS):
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        share = coerced.notna().sum() / max(1, df[col].notna().sum())
        if pd.api.types.is_numeric_dtype(df[col]) or share >= 0.9:
            numeric[str(col)] = coerced
    num = pd.DataFrame(numeric)
    corr = num.corr()
    if corr.empty:
        raise ValueError("Нет числовых столбцов для матрицы корреляций.")
    size = max(6, min(14, 0.55 * len(corr) + 3))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels([str(c)[:14] for c in corr.columns], rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels([str(c)[:18] for c in corr.index], fontsize=7)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=5, color="#12263f")
    ax.set_title("Матрица корреляций числовых факторов")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    return _png(fig)


def count(df: pd.DataFrame, col: str) -> bytes:
    s = df[col].fillna("пропуск").astype(str)
    counts = s.value_counts().head(20)
    fig, ax = plt.subplots(figsize=(7.5, max(3.4, 0.32 * len(counts) + 1.4)))
    ax.barh(counts.index[::-1], counts.to_numpy()[::-1], color="#7c3aed")
    ax.set_title(f"Частоты категорий признака «{col}»")
    ax.set_xlabel("Количество строк")
    return _png(fig)


def class_balance(df: pd.DataFrame, target: str,
                  figsize: tuple[float, float] | None = None) -> bytes:
    """Дисбаланс классов цели: все классы, число объектов и доля.

    В отличие от count() не обрезает до топ-20, иначе редкие классы
    (например, 4 объекта из 8493) просто не видны на графике.
    """
    if not target or target not in df.columns:
        raise ValueError("Целевая переменная не выбрана.")
    s = df[target].dropna().astype(str)
    counts = s.value_counts()  # сортировка по убыванию
    if counts.empty:
        raise ValueError("В целевой переменной нет значений.")
    total = int(counts.sum())
    shares = counts.to_numpy() / max(1, total) * 100.0

    height = max(3.6, 0.34 * len(counts) + 1.6)
    fig, ax = plt.subplots(figsize=figsize or (8.2, height))
    positions = np.arange(len(counts))
    majority = int(counts.max())
    minority = int(counts.min())
    colors = ["#c0392b" if v == minority and minority != majority else "#7c3aed"
              for v in counts.to_numpy()]
    ax.barh(positions[::-1], counts.to_numpy()[::-1], color=colors[::-1])
    ax.set_yticks(positions[::-1])
    ax.set_yticklabels([str(c)[:28] for c in counts.index[::-1]], fontsize=8)
    ax.set_xlabel("Количество строк")
    for pos, value, share in zip(positions[::-1], counts.to_numpy()[::-1],
                                 shares[::-1]):
        ax.text(value + majority * 0.01, pos, f"{value} ({share:.2f} %)",
                va="center", fontsize=7.5, color="#12263f")
    ax.set_xlim(0, majority * 1.22)
    ratio = majority / minority if minority else float("inf")
    ax.set_title(f"Классы цели «{target}»: {len(counts)} классов, "
                 f"дисбаланс {ratio:.1f}:1")
    return _png(fig, exact=figsize is not None)


def group_means(df: pd.DataFrame, feature: str, target: str,
                max_groups: int = 20) -> bytes:
    """Среднее цели по категориям признака.

    Берём самые частые категории (редкие сводятся в «прочее»), чтобы
    столбики с единичными наблюдениями не создавали ложных выбросов.
    """
    y = pd.to_numeric(df[target], errors="coerce")
    text = df[feature].astype(object).where(df[feature].notna(), other=None)
    part = pd.DataFrame({"g": text, "y": y}).dropna()
    if part.empty:
        raise ValueError("Нет общих наблюдений у признака и цели.")

    part["g"] = part["g"].astype(str)
    if part["g"].nunique() > max_groups:
        top = part["g"].value_counts().head(max_groups).index
        part["g"] = part["g"].where(part["g"].isin(top), other="прочее")

    stats = part.groupby("g")["y"].agg(["mean", "count"])
    stats = stats.sort_values("mean")
    if len(stats) < 2:
        raise ValueError("Нужно хотя бы две категории с данными.")

    overall = float(part["y"].mean())
    fig, ax = plt.subplots(figsize=(8, max(3.4, 0.34 * len(stats) + 1.6)))
    colors = ["#c0392b" if v < overall else "#6d28d9" for v in stats["mean"]]
    bars = ax.barh(stats.index, stats["mean"], color=colors)
    ax.axvline(overall, color="#6b7a90", lw=1.0, ls="--",
               label=f"среднее по данным: {overall:.3g}")
    low = min(0.0, float(stats["mean"].min()))
    high = max(0.0, float(stats["mean"].max()))
    pad = (high - low) or abs(high) or 1.0
    ax.set_xlim(low - 0.02 * pad, high + 0.16 * pad)
    labels = [f"n={int(c)}" for c in stats["count"]]
    ax.bar_label(bars, labels=labels, padding=3, fontsize=7, color="#3b4757")
    ax.set_title(f"Среднее «{target}» по категориям «{feature}»")
    ax.set_xlabel(f"Среднее значение {target}")
    ax.legend(fontsize=8, loc="lower right")
    return _png(fig)


def coef_bar(coefs: pd.DataFrame,
             title: str = "Коэффициенты модели",
             figsize: tuple[float, float] | None = None) -> bytes:
    data = coefs.head(20).iloc[::-1]
    size = figsize or (7, max(3.2, 0.32 * len(data) + 1.4))
    fig, ax = plt.subplots(figsize=size)
    colors = ["#c0392b" if v < 0 else "#6d28d9" for v in data["Коэффициент"]]
    ax.barh(data["Фактор"], data["Коэффициент"], color=colors)
    ax.axvline(0, color="#6b7a90", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("Вклад фактора в прогноз")
    ax.tick_params(labelsize=9)
    return _png(fig, exact=figsize is not None)


def metrics_bar(names: list[str], values: dict[str, list[float]],
                intervals: dict[str, list[tuple[float, float] | None]] | None = None,
                title: str = "Метрики сохранённых моделей (test)",
                figsize: tuple[float, float] | None = None,
                metrics: tuple[str, ...] | None = None,
                titles: dict[str, str] | None = None) -> bytes:
    """Столбики метрик по моделям, по отдельной панели на метрику.

    metrics - список метрик (по умолчанию MAE/MSE/R²);
    intervals - доверительные интервалы (низ, верх) для каждого столбика;
    если заданы, на столбиках рисуются усы;
    titles - подписи панелей (например, «F1 (macro)» вместо ключа «F1»).
    """
    if not names:
        return b""
    metrics = metrics or ("MAE", "MSE", "R²")
    if figsize is not None:
        size = figsize
    elif len(metrics) > 2:
        # Много метрик - сетка 2×N: картинка ближе к квадрату и не
        # превращается в тонкую полоску в широкой панели.
        size = (max(6.0, 4.2 * min(2, len(metrics))),
                max(4.0, 0.40 * len(names) * ((len(metrics) + 1) // 2) + 1.9))
    else:
        size = (max(3.2, 3.4 * len(metrics)),
                max(3.0, 0.42 * len(names) + 1.6))
    if len(metrics) > 2:
        rows = (len(metrics) + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=size, squeeze=False)
    else:
        fig, axes = plt.subplots(1, len(metrics), figsize=size, squeeze=False)
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        data = values.get(metric, [0.0] * len(names))
        errs = (intervals or {}).get(metric)
        xerr = None
        if errs:
            lower = np.array([max(0.0, d - (p[0] if p else d))
                              for d, p in zip(data[::-1], errs[::-1])])
            upper = np.array([max(0.0, (p[1] if p else d) - d)
                              for d, p in zip(data[::-1], errs[::-1])])
            xerr = np.vstack([lower, upper])
        ax.barh(names[::-1], data[::-1], color="#7c3aed", xerr=xerr,
                capsize=3, error_kw={"ecolor": "#1a2433", "lw": 1.0})
        ax.axvline(0, color="#6b7a90", lw=0.8)
        ax.set_title((titles or {}).get(metric, metric))
        ax.tick_params(labelsize=8)
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.suptitle(title)
    return _png(fig, exact=figsize is not None)
