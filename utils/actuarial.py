"""Funciones actuariales puras (sin Streamlit) — fáciles de probar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

SEV_DISTS = {
    "Lognormal": "lognorm",
    "Gamma": "gamma",
    "Weibull": "weibull_min",
    "Exponencial": "expon",
    "Pareto (Lomax)": "lomax",
    "Pareto generalizada": "genpareto",
}


# ---------------------------------------------------------------- severidad
def fit_severity(x, labels=None):
    """Ajusta distribuciones (loc=0) por MV. Devuelve (tabla, dict de ajustes)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    rows, fits = [], {}
    for label in (labels or SEV_DISTS):
        name = SEV_DISTS[label]
        d = getattr(stats, name)
        try:
            params = d.fit(x, floc=0)
            ll = float(np.sum(d.logpdf(x, *params)))
            if not np.isfinite(ll):
                continue
            k = len(params) - 1
            ks = stats.kstest(x, name, args=params)
            rows.append({"distribución": label, "parámetros": ", ".join(f"{p:.4g}" for p in params),
                         "log-verosimilitud": ll, "AIC": 2 * k - 2 * ll,
                         "BIC": k * np.log(len(x)) - 2 * ll, "KS": ks.statistic, "p-valor KS": ks.pvalue})
            fits[label] = (name, params)
        except Exception:
            continue
    tab = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True) if rows else pd.DataFrame()
    return tab, fits


def var_tvar_empirical(x, alpha):
    x = np.sort(np.asarray(x, float))
    var = float(np.quantile(x, alpha))
    return var, float(x[x >= var].mean())


def var_tvar_dist(name, params, alpha):
    d = getattr(stats, name)
    var = float(d.ppf(alpha, *params))
    tv = integrate.quad(lambda u: d.ppf(u, *params), alpha, 1 - 1e-10, limit=200)[0] / (1 - alpha)
    return var, float(tv)


def manual_severity(kind, mean, shape):
    """Parámetros scipy (loc=0) a partir de media y un parámetro de forma.
    shape = CV (lognormal/gamma) o índice de cola alfa>1 (Pareto)."""
    if kind == "Lognormal":
        s2 = np.log(1 + shape ** 2)
        return "lognorm", (np.sqrt(s2), 0, np.exp(np.log(mean) - s2 / 2))
    if kind == "Gamma":
        return "gamma", (1 / shape ** 2, 0, mean * shape ** 2)
    if kind == "Exponencial":
        return "expon", (0, mean)
    if kind == "Pareto (Lomax)":
        return "lomax", (shape, 0, mean * (shape - 1))
    raise ValueError(kind)


def make_sampler(name=None, params=None, data=None):
    if data is not None:
        data = np.asarray(data, float)
        return lambda rng, n: rng.choice(data, size=n, replace=True)
    frozen = getattr(stats, name)(*params)
    return lambda rng, n: frozen.rvs(size=n, random_state=rng)


def freq_sampler(kind, mean, r=5.0):
    if kind == "Poisson":
        return lambda rng, n: rng.poisson(mean, n)
    p = r / (r + mean)  # binomial negativa con media `mean` y varianza mean + mean²/r
    return lambda rng, n: rng.negative_binomial(r, p, n)


def simulate_aggregate(freq, sev, n_sims, seed=0, deductible=0.0, limit=np.inf, progress=None, chunks=10):
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n_sims / chunks))
    out = []
    done = 0
    for ci in range(chunks):
        m = min(per, n_sims - done)
        if m <= 0:
            break
        N = freq(rng, m)
        x = sev(rng, int(N.sum()))
        x = np.minimum(np.maximum(x - deductible, 0.0), limit)
        out.append(np.bincount(np.repeat(np.arange(m), N), weights=x, minlength=m))
        done += m
        if progress:
            progress(done / n_sims)
    return np.concatenate(out)


# --------------------------------------------------------------------- EVT
def pot_fit(x, threshold):
    x = np.asarray(x, float)
    exc = x[x > threshold] - threshold
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    return xi, beta, exc


def pot_var_es(x, threshold, xi, beta, p):
    n, nu = len(x), int((np.asarray(x) > threshold).sum())
    var = threshold + beta / xi * (((n / nu) * (1 - p)) ** (-xi) - 1) if abs(xi) > 1e-9 \
        else threshold - beta * np.log((n / nu) * (1 - p))
    es = var / (1 - xi) + (beta - xi * threshold) / (1 - xi) if xi < 1 else np.inf
    return float(var), float(es)


def mean_excess(x, n_points=60):
    x = np.sort(np.asarray(x, float))
    us = np.quantile(x, np.linspace(.5, .99, n_points))
    return us, np.array([(x[x > u] - u).mean() for u in us])


# -------------------------------------------------------------------- ruina
def simulate_ruin(u, c, lam, sev, T, n_paths, seed=0, n_plot=30, grid=200):
    rng = np.random.default_rng(seed)
    tg = np.linspace(0, T, grid)
    ruin_t = np.full(n_paths, np.inf)
    paths = []
    for p in range(n_paths):
        n = rng.poisson(lam * T)
        if n == 0:
            if p < n_plot:
                paths.append(u + c * tg)
            continue
        t = np.sort(rng.uniform(0, T, n))
        x = sev(rng, n)
        s = u + c * t - np.cumsum(x)
        neg = np.nonzero(s < 0)[0]
        if neg.size:
            ruin_t[p] = t[neg[0]]
        if p < n_plot:
            k = np.searchsorted(t, tg, side="right")
            cx = np.concatenate([[0.0], np.cumsum(x)])
            paths.append(u + c * tg - cx[k])
    return ruin_t, np.array(paths), tg


def psi_exponential(u, lam, c, mu):
    theta = c / (lam * mu) - 1
    return np.exp(-theta * np.asarray(u) / ((1 + theta) * mu)) / (1 + theta)


def lundberg_R(c, lam, shape, scale):
    """Coeficiente de ajuste para siniestros Gamma(shape, scale) (shape=1 → exponencial)."""
    mu = shape * scale
    if c <= lam * mu:
        return np.nan
    f = lambda r: lam * ((1 - scale * r) ** (-shape) - 1) - c * r
    return float(optimize.brentq(f, 1e-9, 1 / scale - 1e-9))


# ------------------------------------------------------------- credibilidad
def buhlmann_straub(df, group, value, weight=None):
    cols = [group, value] + ([weight] if weight else [])
    d = df[cols].dropna().copy()
    d["_w"] = d[weight].astype(float) if weight else 1.0
    d = d[d["_w"] > 0]
    d["_wx"] = d[value] * d["_w"]
    g = d.groupby(group)
    wi = g["_w"].sum()
    xi = g["_wx"].sum() / wi
    ni = g.size()
    r, w = len(wi), wi.sum()
    if r < 2 or (ni - 1).sum() <= 0:
        raise ValueError("Se necesitan al menos 2 grupos y varias observaciones por grupo.")
    xbar = d["_wx"].sum() / w
    d["_dev"] = d["_w"] * (d[value] - d[group].map(xi)) ** 2
    v = d["_dev"].sum() / (ni - 1).sum()
    a = max(((wi * (xi - xbar) ** 2).sum() - (r - 1) * v) / (w - (wi ** 2).sum() / w), 0.0)
    k = v / a if a > 0 else np.inf
    Z = wi / (wi + k) if np.isfinite(k) else wi * 0.0
    tab = pd.DataFrame({"n": ni, "peso": wi, "media del grupo": xi, "Z": Z,
                        "prima de credibilidad": Z * xi + (1 - Z) * xbar})
    return {"mu": xbar, "v": v, "a": a, "k": k, "table": tab}


def bonus_malus_table(cv, max_claims=5, max_years=6):
    """Factor a posteriori Poisson-Gamma (prior con media 1 y coef. de variación cv)."""
    alpha = 1 / cv ** 2
    beta = alpha
    rows = {t: [(alpha + n) / (beta + t) for n in range(max_claims + 1)] for t in range(1, max_years + 1)}
    return pd.DataFrame(rows, index=[f"{n} sin." for n in range(max_claims + 1)]).T.rename_axis("años")


# ------------------------------------------------------------- Chain-Ladder
def chain_ladder(tri, tail=1.0):
    C = np.asarray(tri, float)
    n, m = C.shape
    last = np.array([np.nonzero(~np.isnan(C[i]))[0].max() for i in range(n)])
    f = np.ones(m - 1)
    for j in range(m - 1):
        rows = ~np.isnan(C[:, j + 1]) & ~np.isnan(C[:, j])
        if rows.any():
            f[j] = C[rows, j + 1].sum() / C[rows, j].sum()
    full = C.copy()
    for i in range(n):
        for j in range(last[i], m - 1):
            full[i, j + 1] = full[i, j] * f[j]
    ult = full[:, -1] * tail
    latest = C[np.arange(n), last]
    # Error estándar de Mack (sin factor de cola)
    sig2 = np.full(m - 1, np.nan)
    for k in range(m - 1):
        rows = ~np.isnan(C[:, k + 1]) & ~np.isnan(C[:, k])
        if rows.sum() >= 2:
            sig2[k] = (C[rows, k] * (C[rows, k + 1] / C[rows, k] - f[k]) ** 2).sum() / (rows.sum() - 1)
    for k in range(m - 1):
        if np.isnan(sig2[k]):
            if k >= 2 and sig2[k - 2] > 0:
                sig2[k] = min(sig2[k - 1] ** 2 / sig2[k - 2], min(sig2[k - 2], sig2[k - 1]))
            elif k >= 1:
                sig2[k] = sig2[k - 1]
            else:
                sig2[k] = 0.0
    se = np.zeros(n)
    for i in range(n):
        s = 0.0
        for k in range(last[i], m - 1):
            Sk = C[~np.isnan(C[:, k + 1]), k].sum()
            if Sk > 0 and full[i, k] > 0:
                s += sig2[k] / f[k] ** 2 * (1 / full[i, k] + 1 / Sk)
        se[i] = abs(full[i, -1]) * np.sqrt(s)
    return {"f": f, "full": full, "ultimate": ult, "latest": latest, "reserve": ult - latest, "se": se, "last": last}


def triangle_from_long(df, origin, dev, value, incremental=False):
    t = df.pivot_table(index=origin, columns=dev, values=value, aggfunc="sum").sort_index().sort_index(axis=1)
    if incremental:
        arr = t.to_numpy()
        cum = np.where(np.isnan(arr), np.nan, np.nancumsum(np.nan_to_num(arr), axis=1))
        t = pd.DataFrame(cum, index=t.index, columns=t.columns)
    return t


# ------------------------------------------------------------------- Markov
def estimate_transitions(df, id_col, time_col, state_col):
    d = df[[id_col, time_col, state_col]].dropna().copy()
    d[state_col] = d[state_col].astype(str)
    d = d.sort_values([id_col, time_col])
    nxt = d.groupby(id_col)[state_col].shift(-1)
    m = nxt.notna()
    states = sorted(d[state_col].unique())
    counts = pd.crosstab(d.loc[m, state_col], nxt[m]).reindex(index=states, columns=states, fill_value=0)
    rs = counts.sum(axis=1)
    P = counts.div(rs.replace(0, np.nan), axis=0)
    for s in states:
        if rs[s] == 0:
            P.loc[s] = 0.0
            P.loc[s, s] = 1.0
    return counts, P.fillna(0.0)


def stationary_distribution(P):
    P = np.asarray(P, float)
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    return pi / pi.sum()


def absorption_analysis(P: pd.DataFrame):
    Pm = P.to_numpy()
    ab = [i for i in range(len(Pm)) if np.isclose(Pm[i, i], 1.0)]
    tr = [i for i in range(len(Pm)) if i not in ab]
    if not ab or not tr:
        return None
    Q, R = Pm[np.ix_(tr, tr)], Pm[np.ix_(tr, ab)]
    N = np.linalg.inv(np.eye(len(tr)) - Q)
    names = P.index
    return {"tiempo": pd.Series(N @ np.ones(len(tr)), index=names[tr], name="pasos esperados hasta absorción"),
            "prob": pd.DataFrame(N @ R, index=names[tr], columns=names[ab])}


# ------------------------------------------------------------- supervivencia
def kaplan_meier(t, e):
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    n = len(t)
    S, var = 1.0, 0.0
    rows = [(0.0, n, 0, 1.0, 1.0, 1.0)]
    for ti in np.unique(t[e == 1]):
        at_risk = n - np.searchsorted(t, ti, "left")
        d = int(((t == ti) & (e == 1)).sum())
        S *= 1 - d / at_risk
        if at_risk > d:
            var += d / (at_risk * (at_risk - d))
        if 0 < S < 1 and var > 0:
            se = np.sqrt(var) / abs(np.log(S))
            lo, hi = S ** np.exp(1.96 * se), S ** np.exp(-1.96 * se)
        else:
            lo = hi = S
        rows.append((ti, at_risk, d, S, lo, hi))
    return pd.DataFrame(rows, columns=["tiempo", "en riesgo", "eventos", "S(t)", "IC inf", "IC sup"])


def km_median(km):
    below = km[km["S(t)"] <= 0.5]
    return float(below["tiempo"].iloc[0]) if len(below) else np.nan


def logrank(t1, e1, t2, e2):
    t1, e1, t2, e2 = map(np.asarray, (t1, e1, t2, e2))
    times = np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]]))
    O1 = E1 = V = 0.0
    for ti in times:
        n1, n2 = (t1 >= ti).sum(), (t2 >= ti).sum()
        d1, d2 = ((t1 == ti) & (e1 == 1)).sum(), ((t2 == ti) & (e2 == 1)).sum()
        n, d = n1 + n2, d1 + d2
        if n < 2:
            continue
        E1 += d * n1 / n
        O1 += d1
        V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi = (O1 - E1) ** 2 / V if V > 0 else np.nan
    return chi, float(stats.chi2.sf(chi, 1))


def gompertz_makeham_table(A=0.0005, B=0.00003, c=1.1, omega=110):
    ages = np.arange(0, omega + 1)
    lnc = np.log(c)
    p = np.exp(-A - B * c ** ages * (c - 1) / lnc)
    q = 1 - p
    q[-1] = 1.0
    l = np.empty(len(ages))
    l[0] = 100000.0
    for i in range(1, len(ages)):
        l[i] = l[i - 1] * (1 - q[i - 1])
    d = l * q
    return pd.DataFrame({"edad": ages, "qx": q, "lx": l, "dx": d})


def life_values(tab: pd.DataFrame, x: int, i: float):
    """Seguro de vida entera A_x, anualidad vitalicia anticipada ä_x y esperanza de vida curtate e_x."""
    v = 1 / (1 + i)
    l, d = tab["lx"].to_numpy(), tab["dx"].to_numpy()
    ks = np.arange(0, len(l) - x)
    Ax = float((v ** (ks + 1) * d[x:]).sum() / l[x])
    ax = float((v ** ks * l[x:]).sum() / l[x])
    ex = float(l[x + 1:].sum() / l[x])
    return Ax, ax, ex
