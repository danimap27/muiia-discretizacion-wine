"""
Análisis exploratorio del dataset Wine Quality (red).

Genera las figuras que luego se incrustan en el informe PDF: distribución de la
variable objetivo, histogramas por feature, matriz de correlación y boxplots
por nivel de calidad. La idea no es generar trescientas gráficas, sino las
mínimas que de verdad ayuden a entender el problema antes de modelar.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "winequality-red.csv"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def load() -> pd.DataFrame:
    return pd.read_csv(DATA, sep=";")


def figure_target_distribution(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    counts = df["quality"].value_counts().sort_index()
    bars = ax.bar(counts.index.astype(str), counts.values, color="#8b1e3f", alpha=0.85)
    ax.set_xlabel("Calidad")
    ax.set_ylabel("Número de muestras")
    ax.set_title("Distribución de la variable objetivo (quality)")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = OUT / "target_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_histograms(df: pd.DataFrame) -> Path:
    features = [c for c in df.columns if c != "quality"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.5))
    for ax, col in zip(axes.flat, features):
        ax.hist(df[col], bins=30, color="#3a6ea5", alpha=0.85, edgecolor="white")
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
    # Ocultar el eje sobrante
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.suptitle("Histogramas de las variables predictoras", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = OUT / "histograms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_correlation(df: pd.DataFrame) -> Path:
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Matriz de correlación de Pearson")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    path = OUT / "correlation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_boxplots_by_quality(df: pd.DataFrame) -> Path:
    features = [c for c in df.columns if c != "quality"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    palette = sns.color_palette("YlOrRd", n_colors=df["quality"].nunique())
    for ax, col in zip(axes.flat, features):
        sns.boxplot(data=df, x="quality", y=col, ax=ax, palette=palette, hue="quality", legend=False)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.suptitle("Distribución de cada variable por nivel de calidad", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = OUT / "boxplots_by_quality.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    desc = df.describe().T
    desc["missing"] = df.isna().sum()
    desc["skew"] = df.skew(numeric_only=True)
    return desc[["count", "mean", "std", "min", "50%", "max", "skew", "missing"]].round(3)


def main() -> dict:
    df = load()
    paths = {
        "target": figure_target_distribution(df),
        "histograms": figure_histograms(df),
        "correlation": figure_correlation(df),
        "boxplots": figure_boxplots_by_quality(df),
    }
    stats = summary_stats(df)
    stats.to_csv(OUT / "summary_stats.csv")
    print("Figuras EDA generadas en", OUT)
    print(stats)
    return {"paths": paths, "stats": stats, "df": df}


if __name__ == "__main__":
    main()
