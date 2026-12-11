import numpy as np
import pandas as pd

from utils import actuarial as A
from utils import copulas as C


def test_chain_ladder_known_triangle():
    tri = np.array([[100, 150, 175], [110, 168, np.nan], [120, np.nan, np.nan]])
    r = A.chain_ladder(tri)
    assert np.allclose(r["f"], [318 / 210, 175 / 150])
    assert np.allclose(r["ultimate"], [175, 168 * 175 / 150, 120 * (318 / 210) * (175 / 150)])
    assert r["reserve"][0] == 0


def test_var_tvar_uniform():
    x = np.linspace(0, 1, 100001)
    v, t = A.var_tvar_empirical(x, .95)
    assert abs(v - .95) < 1e-3 and abs(t - .975) < 1e-3


def test_var_tvar_dist_exponential():
    v, t = A.var_tvar_dist("expon", (0, 1.0), .99)
    assert abs(v - np.log(100)) < 1e-6
    assert abs(t - (np.log(100) + 1)) < 1e-3  # TVaR exponencial = VaR + media


def test_ruin_matches_exponential_formula():
    sev = A.make_sampler("expon", (0, 1.0))
    rt, _, _ = A.simulate_ruin(5, 1.5, 1.0, sev, 200, 4000, seed=1, n_plot=0)
    assert abs(np.isfinite(rt).mean() - float(A.psi_exponential(5, 1.0, 1.5, 1.0))) < 0.03
    assert abs(A.lundberg_R(1.5, 1.0, 1.0, 1.0) - (1 - 1 / 1.5)) < 1e-6


def test_aggregate_mean():
    S = A.simulate_aggregate(A.freq_sampler("Poisson", 20), A.make_sampler("expon", (0, 100.0)), 20000, seed=2)
    assert abs(S.mean() - 2000) / 2000 < 0.03


def test_buhlmann_straub_shrinks():
    rng = np.random.default_rng(0)
    rows = [(g, rng.normal(10 + eff, 2), 1.0) for g, eff in zip(range(20), rng.normal(0, 2, 20)) for _ in range(10)]
    df = pd.DataFrame(rows, columns=["g", "x", "w"])
    r = A.buhlmann_straub(df, "g", "x", "w")
    assert r["a"] > 0 and (r["table"]["Z"].between(0, 1)).all()


def test_markov_and_stationary():
    P = np.array([[.9, .1], [.2, .8]])
    pi = A.stationary_distribution(P)
    assert np.allclose(pi, [2 / 3, 1 / 3], atol=1e-6)


def test_kaplan_meier_no_censoring():
    km = A.kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert np.allclose(km["S(t)"], [1, .75, .5, .25, 0])


def test_life_table():
    t = A.gompertz_makeham_table()
    assert t["lx"].is_monotonic_decreasing and t["qx"].iloc[-1] == 1
    Ax, ax, ex = A.life_values(t, 40, .05)
    d = .05 / 1.05
    assert abs(d * ax + Ax - 1) < 1e-9


def test_copula_tail_dependence():
    rng = np.random.default_rng(0)
    u = C.sample("Clayton", 2.0, 50000, rng)
    lo, _ = C.empirical_tail(u, .99)
    assert abs(lo - C.tail_dependence("Clayton", 2.0)[0]) < 0.15
