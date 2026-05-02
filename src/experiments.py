"""
Experimento principal: efecto de la discretización en cinco clasificadores.

Diseño:
  - Dataset: Wine Quality (red), 1599 muestras, 11 atributos continuos,
    objetivo 'quality' (categórico, valores 3-8).
  - Validación: 5-fold cross-validation estratificada con shuffle.
  - Pipelines (siempre dentro del CV para evitar fuga de información):
        * Sin discretización: StandardScaler -> clasificador.
        * Equal-width (4 bins).
        * Equal-frequency (4 bins).
        * MDLP (Fayyad-Irani, supervisado).
    Para clasificadores sensibles a la escala (kNN, MLP) se aplica además
    StandardScaler tras la discretización. Para árboles y Naive Bayes no
    se escala (no aporta y, en NB, distorsiona la lectura de probabilidades).
  - Clasificadores: 1-NN, 3-NN, J48 (DecisionTree con criterio entropía),
    Naive Bayes y MLP (50 unidades ocultas).
        * Naive Bayes: Gaussiano cuando se trabaja con variables continuas y
          Categórico cuando los datos llegan discretizados. Es la elección
          natural y separa el efecto de la discretización del de un modelo
          mal especificado.
  - Métricas: accuracy, F1 macro y kappa de Cohen, todas promediadas sobre
    los 5 folds, con desviación estándar.

Salida: results/results.csv con la tabla completa, lista para incrustar en
el informe.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdlp import MDLPDiscretizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_BINS = 4
N_SPLITS = 5

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*Bins whose width.*")


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(ROOT / "data" / "winequality-red.csv", sep=";")
    y = df["quality"].to_numpy()
    X = df.drop(columns=["quality"]).to_numpy(dtype=float)
    return X, y, df.columns[:-1].tolist()


# Clasificadores: cada entrada es (factory, scale_features, supports_continuous, supports_discrete).
# scale_features=True: aplicar StandardScaler antes del modelo.
def classifier_factories() -> dict:
    return {
        "1-NN": dict(
            factory=lambda: KNeighborsClassifier(n_neighbors=1),
            scale=True,
            nb_variant=None,
        ),
        "3-NN": dict(
            factory=lambda: KNeighborsClassifier(n_neighbors=3),
            scale=True,
            nb_variant=None,
        ),
        "J48 (C4.5)": dict(
            factory=lambda: DecisionTreeClassifier(
                criterion="entropy", random_state=RANDOM_STATE
            ),
            scale=False,
            nb_variant=None,
        ),
        "Naive Bayes": dict(
            factory=None,  # se decide según preprocesamiento
            scale=False,
            nb_variant="auto",
        ),
        "MLP": dict(
            factory=lambda: MLPClassifier(
                hidden_layer_sizes=(50,),
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
            scale=True,
            nb_variant=None,
        ),
    }


def preprocessor_factories() -> dict:
    return {
        "Sin discretización": dict(factory=lambda: None, discrete=False),
        "Equal-width (4 bins)": dict(
            factory=lambda: KBinsDiscretizer(
                n_bins=N_BINS, encode="ordinal", strategy="uniform"
            ),
            discrete=True,
        ),
        "Equal-frequency (4 bins)": dict(
            factory=lambda: KBinsDiscretizer(
                n_bins=N_BINS, encode="ordinal", strategy="quantile"
            ),
            discrete=True,
        ),
        "MDLP (Fayyad-Irani)": dict(
            factory=lambda: MDLPDiscretizer(),
            discrete=True,
        ),
    }


def make_classifier(spec: dict, discrete_input: bool):
    if spec["nb_variant"] == "auto":
        return CategoricalNB() if discrete_input else GaussianNB()
    return spec["factory"]()


def build_pipeline(prep_factory, classifier, scale: bool) -> Pipeline:
    steps = []
    prep = prep_factory()
    if prep is not None:
        steps.append(("disc", prep))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", classifier))
    return Pipeline(steps)


def evaluate_fold(pipeline: Pipeline, X_tr, y_tr, X_te, y_te) -> dict:
    pipeline.fit(X_tr, y_tr)
    preds = pipeline.predict(X_te)
    return {
        "accuracy": accuracy_score(y_te, preds),
        "f1_macro": f1_score(y_te, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_te, preds),
    }


def average_bins(prep_factory, X, y) -> float:
    disc = prep_factory()
    if disc is None:
        return float("nan")
    try:
        disc.fit(X, y)
    except TypeError:
        disc.fit(X)
    if hasattr(disc, "n_bins_"):
        n_bins = np.asarray(disc.n_bins_, dtype=float)
        return float(n_bins.mean())
    return float("nan")


def run() -> pd.DataFrame:
    X, y, _ = load_dataset()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    clf_specs = classifier_factories()
    prep_specs = preprocessor_factories()

    rows = []
    for prep_name, prep_info in prep_specs.items():
        for clf_name, clf_spec in clf_specs.items():
            fold_scores = {"accuracy": [], "f1_macro": [], "kappa": []}
            for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
                clf = make_classifier(clf_spec, discrete_input=prep_info["discrete"])
                # CategoricalNB no admite escalado: requiere índices enteros >=0.
                scale = clf_spec["scale"] and not isinstance(clf, CategoricalNB)
                pipe = build_pipeline(prep_info["factory"], clf, scale=scale)
                scores = evaluate_fold(pipe, X[tr], y[tr], X[te], y[te])
                for k, v in scores.items():
                    fold_scores[k].append(v)
            row = {
                "preprocesamiento": prep_name,
                "clasificador": clf_name,
                "accuracy_mean": np.mean(fold_scores["accuracy"]),
                "accuracy_std": np.std(fold_scores["accuracy"]),
                "f1_mean": np.mean(fold_scores["f1_macro"]),
                "f1_std": np.std(fold_scores["f1_macro"]),
                "kappa_mean": np.mean(fold_scores["kappa"]),
                "kappa_std": np.std(fold_scores["kappa"]),
            }
            rows.append(row)
            print(
                f"{prep_name:>26s} | {clf_name:>14s} | "
                f"acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "results.csv", index=False)

    bins_info = {}
    for name, prep_info in prep_specs.items():
        bins_info[name] = average_bins(prep_info["factory"], X, y)
    pd.Series(bins_info, name="avg_bins").to_csv(RESULTS / "avg_bins.csv")
    print("\nNº medio de bins por discretizador:")
    for k, v in bins_info.items():
        print(f"  {k}: {v:.2f}" if not np.isnan(v) else f"  {k}: continuo")

    return df


if __name__ == "__main__":
    run()
