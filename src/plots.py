"""Gráficas de resultados: heatmap de deltas y barras agrupadas por clasificador."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

PREP_ORDER = [
    "Sin discretización",
    "Equal-width (4 bins)",
    "Equal-frequency (4 bins)",
    "MDLP (Fayyad-Irani)",
]
CLF_ORDER = ["1-NN", "3-NN", "J48 (C4.5)", "Naive Bayes", "MLP"]


def load_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "results.csv")


def figure_grouped_bars(df: pd.DataFrame) -> Path:
    pivot = df.pivot(index="clasificador", columns="preprocesamiento", values="accuracy_mean")
    pivot = pivot.reindex(index=CLF_ORDER, columns=PREP_ORDER)
    err = df.pivot(index="clasificador", columns="preprocesamiento", values="accuracy_std")
    err = err.reindex(index=CLF_ORDER, columns=PREP_ORDER)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(pivot.index))
    width = 0.2
    palette = ["#525252", "#3a6ea5", "#2a9d8f", "#8b1e3f"]
    for i, prep in enumerate(PREP_ORDER):
        ax.bar(
            x + (i - 1.5) * width,
            pivot[prep].values,
            width,
            yerr=err[prep].values,
            capsize=3,
            label=prep,
            color=palette[i],
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("Accuracy (5-fold CV)")
    ax.set_ylim(0, 0.75)
    ax.set_title("Accuracy por clasificador y método de discretización")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG / "accuracy_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_delta_heatmap(df: pd.DataFrame) -> Path:
    pivot = df.pivot(index="clasificador", columns="preprocesamiento", values="accuracy_mean")
    pivot = pivot.reindex(index=CLF_ORDER, columns=PREP_ORDER)
    baseline = pivot["Sin discretización"]
    delta = pivot.subtract(baseline, axis=0).drop(columns=["Sin discretización"])

    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.heatmap(
        delta,
        annot=True,
        fmt="+.3f",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "Δ accuracy vs sin discretización"},
        vmin=-0.15,
        vmax=0.15,
        ax=ax,
    )
    ax.set_title("Cambio en accuracy respecto al baseline continuo")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path = FIG / "delta_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_metric_panel(df: pd.DataFrame) -> Path:
    metrics = [("accuracy_mean", "Accuracy"), ("f1_mean", "F1 macro"), ("kappa_mean", "Kappa")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    palette = sns.color_palette("colorblind", n_colors=len(PREP_ORDER))
    for ax, (col, title) in zip(axes, metrics):
        pivot = df.pivot(index="clasificador", columns="preprocesamiento", values=col)
        pivot = pivot.reindex(index=CLF_ORDER, columns=PREP_ORDER)
        x = np.arange(len(pivot.index))
        width = 0.2
        for i, prep in enumerate(PREP_ORDER):
            ax.bar(
                x + (i - 1.5) * width,
                pivot[prep].values,
                width,
                label=prep if title == "Accuracy" else None,
                color=palette[i],
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if title == "Kappa":
            ax.set_ylim(0, 0.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.6, -0.15), ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Comparativa de métricas (media de 5 folds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    path = FIG / "metric_panel.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    df = load_results()
    paths = {
        "bars": figure_grouped_bars(df),
        "heatmap": figure_delta_heatmap(df),
        "panel": figure_metric_panel(df),
    }
    for k, p in paths.items():
        print(k, "->", p)
    return paths


if __name__ == "__main__":
    main()
