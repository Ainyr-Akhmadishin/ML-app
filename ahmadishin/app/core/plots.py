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
    ("hist", "Гистограмма выбранного признака", False),
    ("box", "Ящик с усами выбранного признака", False),
    ("scatter", "Диаграмма рассеяния: признак — цель", True),
    ("missing", "Карта пропусков по всем признакам", False),
    ("corr_target", "Столбчатая диаграмма корреляций с целью", True),
    ("heatmap", "Тепловая карта корреляций числовых факторов", False),
    ("count", "Частоты категорий выбранного признака", False),
]

# признаки-утечки: исключаются из факторов и матриц корреляций
LEAK_KEYWORDS = ("value_price_usd", "sale_price_usd", "child_min_price",
                 "child_max_price", "child_count")


def _png(fig) -> bytes:
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def hist(df: pd.DataFrame, col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 4))
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    bins = min(50, max(10, int(s.nunique() ** 0.5 * 3)))
    ax.hist(s, bins=bins, color="#2f6fed", edgecolor="white")
    ax.set_title(f"Распределение признака «{col}»")
    ax.set_xlabel(col)
    ax.set_ylabel("Частота")
    return _png(fig)


def box(df: pd.DataFrame, col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    ax.boxplot(s, vert=False, patch_artist=True,
               boxprops=dict(facecolor="#dbe7fb", edgecolor="#245bd0"))
    ax.set_title(f"Ящик с усами: «{col}»")
    ax.set_xlabel(col)
    return _png(fig)


def scatter(df: pd.DataFrame, x_col: str, y_col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    data = pd.DataFrame({
        "x": pd.to_numeric(df[x_col], errors="coerce"),
        "y": pd.to_numeric(df[y_col], errors="coerce"),
    }).dropna()
    ax.scatter(data["x"], data["y"], s=14, alpha=0.45, color="#2f6fed")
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
    ax.set_title("Карта пропусков (жёлтый — пропуск)")
    ax.set_xlabel("Индекс строки")
    return _png(fig)


def corr_bar(corr: pd.DataFrame, target: str) -> bytes:
    data = corr.dropna().sort_values("Корреляция с целью")
    fig, ax = plt.subplots(figsize=(7, max(3.2, 0.28 * len(data) + 1.4)))
    colors = ["#c0392b" if v < 0 else "#245bd0" for v in data["Корреляция с целью"]]
    ax.barh(data["Признак"], data["Корреляция с целью"], color=colors)
    ax.axvline(0, color="#6b7a90", lw=0.8)
    ax.set_title(f"Корреляция факторов с целью «{target}»")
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
    s = df[col].astype(str)
    counts = s.value_counts().head(20)
    fig, ax = plt.subplots(figsize=(7.5, max(3.4, 0.32 * len(counts) + 1.4)))
    ax.barh(counts.index[::-1], counts.to_numpy()[::-1], color="#2f6fed")
    ax.set_title(f"Частоты категорий признака «{col}»")
    ax.set_xlabel("Количество строк")
    return _png(fig)


def coef_bar(coefs: pd.DataFrame) -> bytes:
    data = coefs.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3.2, 0.32 * len(data) + 1.4)))
    colors = ["#c0392b" if v < 0 else "#245bd0" for v in data["Коэффициент"]]
    ax.barh(data["Фактор"], data["Коэффициент"], color=colors)
    ax.axvline(0, color="#6b7a90", lw=0.8)
    ax.set_title("Коэффициенты модели")
    ax.set_xlabel("Вклад фактора в прогноз")
    return _png(fig)