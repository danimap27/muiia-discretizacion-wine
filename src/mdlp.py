"""
Discretización supervisada Fayyad-Irani (MDLP).

Idea: para cada atributo continuo, ir partiendo el rango mediante el corte que
maximice la ganancia de información, y parar cuando el principio de longitud
mínima de descripción (MDL) ya no compense añadir un corte más.

Referencia: Fayyad, U.M. y Irani, K.B. (1993). "Multi-interval discretization
of continuous-valued attributes for classification learning". IJCAI.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _entropy(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _class_info_entropy(y_left: np.ndarray, y_right: np.ndarray) -> float:
    n = y_left.size + y_right.size
    if n == 0:
        return 0.0
    return (y_left.size / n) * _entropy(y_left) + (y_right.size / n) * _entropy(y_right)


def _mdlpc_accept(y: np.ndarray, y_left: np.ndarray, y_right: np.ndarray) -> bool:
    """Criterio MDLPC: ¿merece la pena añadir este corte?"""
    n = y.size
    if n <= 1 or y_left.size == 0 or y_right.size == 0:
        return False

    ent_s = _entropy(y)
    ent_split = _class_info_entropy(y_left, y_right)
    gain = ent_s - ent_split
    if gain <= 0:
        return False

    k = np.unique(y).size
    k1 = np.unique(y_left).size
    k2 = np.unique(y_right).size
    delta = np.log2(3 ** k - 2) - (k * ent_s - k1 * _entropy(y_left) - k2 * _entropy(y_right))
    threshold = (np.log2(n - 1) + delta) / n
    return gain > threshold


def _best_cut(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float]:
    """Encuentra el punto de corte con mayor ganancia de información."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]

    # Candidatos: puntos medios donde cambia la clase entre vecinos consecutivos
    boundary = (ys[:-1] != ys[1:]) & (xs[:-1] != xs[1:])
    if not boundary.any():
        return None, 0.0

    candidates = (xs[:-1] + xs[1:]) / 2.0
    cuts = np.unique(candidates[boundary])

    base = _entropy(ys)
    best_cut, best_gain = None, -np.inf
    for c in cuts:
        mask = xs <= c
        if not mask.any() or mask.all():
            continue
        gain = base - _class_info_entropy(ys[mask], ys[~mask])
        if gain > best_gain:
            best_gain, best_cut = gain, c
    return best_cut, max(best_gain, 0.0)


def _recursive_cuts(x: np.ndarray, y: np.ndarray, cuts: list[float]) -> None:
    cut, _ = _best_cut(x, y)
    if cut is None:
        return
    mask = x <= cut
    y_left, y_right = y[mask], y[~mask]
    if not _mdlpc_accept(y, y_left, y_right):
        return
    cuts.append(float(cut))
    _recursive_cuts(x[mask], y_left, cuts)
    _recursive_cuts(x[~mask], y_right, cuts)


class MDLPDiscretizer(BaseEstimator, TransformerMixin):
    """Discretizador supervisado al estilo Fayyad-Irani.

    Aprende los puntos de corte usando la etiqueta y devuelve el índice de bin
    de cada feature (0, 1, 2, ...). Si una feature no admite ningún corte
    válido, queda asignada a un único bin (todo ceros).
    """

    def __init__(self):
        self.cut_points_: list[np.ndarray] = []
        self.n_bins_: list[int] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("MDLPDiscretizer espera X 2D.")

        self.cut_points_ = []
        self.n_bins_ = []
        for j in range(X.shape[1]):
            cuts: list[float] = []
            _recursive_cuts(X[:, j], y, cuts)
            cuts_sorted = np.array(sorted(cuts), dtype=float)
            self.cut_points_.append(cuts_sorted)
            self.n_bins_.append(len(cuts_sorted) + 1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "cut_points_")
        X = np.asarray(X, dtype=float)
        out = np.zeros_like(X, dtype=float)
        for j in range(X.shape[1]):
            cuts = self.cut_points_[j]
            if cuts.size == 0:
                out[:, j] = 0.0
            else:
                out[:, j] = np.searchsorted(cuts, X[:, j], side="right").astype(float)
        return out

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y).transform(X)
