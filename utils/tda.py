"""Homología persistente: ripser si está disponible; si no, H0 vía árbol de expansión mínima."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

try:
    from ripser import ripser
    HAS_RIPSER = True
except Exception:  # pragma: no cover
    HAS_RIPSER = False


def persistence(X, maxdim=1):
    X = np.asarray(X, float)
    if HAS_RIPSER:
        return ripser(X, maxdim=maxdim)["dgms"]
    D = squareform(pdist(X))
    w = np.sort(minimum_spanning_tree(D).data)
    h0 = np.column_stack([np.zeros(len(w) + 1), np.append(w, np.inf)])
    return [h0]


def takens(x, dim=3, delay=1):
    x = np.asarray(x, float)
    n = len(x) - (dim - 1) * delay
    return np.column_stack([x[i * delay:i * delay + n] for i in range(dim)])


def persistence_entropy(dgm):
    d = dgm[np.isfinite(dgm[:, 1])]
    if len(d) == 0:
        return 0.0
    life = d[:, 1] - d[:, 0]
    life = life[life > 0]
    p = life / life.sum()
    return float(-(p * np.log(p)).sum())
