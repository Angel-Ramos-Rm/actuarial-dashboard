"""Cópulas bivariadas: Gaussiana, t y Clayton."""
from __future__ import annotations

import numpy as np
from scipy import stats


def pseudo_obs(x):
    return stats.rankdata(x) / (len(x) + 1)


def params_from_tau(tau, kind):
    if kind in ("Gaussiana", "t"):
        return float(np.sin(np.pi * tau / 2))
    if kind == "Clayton":
        return float(max(2 * tau / (1 - tau), 1e-3))
    raise ValueError(kind)


def sample(kind, theta, n, rng, df=4):
    if kind in ("Gaussiana", "t"):
        z = rng.multivariate_normal([0, 0], [[1, theta], [theta, 1]], n)
        if kind == "Gaussiana":
            return stats.norm.cdf(z)
        w = rng.chisquare(df, n) / df
        return stats.t.cdf(z / np.sqrt(w)[:, None], df)
    if kind == "Clayton":
        v = rng.gamma(1 / theta, 1, n)
        e = rng.exponential(1, (n, 2))
        return (1 + e / v[:, None]) ** (-1 / theta)
    raise ValueError(kind)


def tail_dependence(kind, theta, df=4):
    """(inferior, superior) teórica."""
    if kind == "Gaussiana":
        return 0.0, 0.0
    if kind == "t":
        l = 2 * stats.t.cdf(-np.sqrt((df + 1) * (1 - theta) / (1 + theta)), df + 1)
        return float(l), float(l)
    return float(2 ** (-1 / theta)), 0.0


def empirical_tail(u, q=0.95):
    up = np.mean((u[:, 0] > q) & (u[:, 1] > q)) / (1 - q)
    lo = np.mean((u[:, 0] < 1 - q) & (u[:, 1] < 1 - q)) / (1 - q)
    return float(lo), float(up)
