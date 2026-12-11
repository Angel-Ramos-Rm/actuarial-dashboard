import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from utils import actuarial as A
from utils import ui

ui.setup("Riesgo y Monte Carlo", "🎲", "VaR/TVaR, valor extremo (EVT) y simulación de pérdidas agregadas (frecuencia × severidad)")
df = ui.require_data()
nums = ui.num_cols(df)
if not nums:
    st.warning("No hay variables numéricas.")
    st.stop()
default = "monto" if "monto" in nums else ("monto_total" if "monto_total" in nums else nums[0])

t_var, t_evt, t_mc = st.tabs(["VaR / TVaR", "Valor extremo (EVT)", "Monte Carlo agregado"])

with t_var:
    col = st.selectbox("Variable de pérdida", nums, index=nums.index(default), key="varcol")
    pos = st.checkbox("Usar solo valores > 0", True)
    x = df[col].dropna().to_numpy()
    x = x[x > 0] if pos else x
    alphas = st.multiselect("Niveles de confianza", [.90, .95, .975, .99, .995], default=[.95, .99, .995])
    rows = [{"nivel": a, "VaR empírico": A.var_tvar_empirical(x, a)[0], "TVaR empírico": A.var_tvar_empirical(x, a)[1]} for a in alphas]
    dist = None
    if pos and len(x) >= 30:
        tab, fits = A.fit_severity(x)
        if len(tab):
            dist = st.selectbox("Distribución paramétrica", list(fits), index=0)
            nm, pr = fits[dist]
            for r in rows:
                v, t = A.var_tvar_dist(nm, pr, r["nivel"])
                r[f"VaR {dist}"], r[f"TVaR {dist}"] = v, t
    ui.show_df(pd.DataFrame(rows), "VaR y TVaR", "var_tab", index=False)
    if rows:
        fig = px.histogram(x=x, nbins=80, log_y=True, title="Distribución de pérdidas con VaR empírico")
        for r in rows:
            fig.add_vline(x=r["VaR empírico"], line_dash="dash", annotation_text=f"VaR {r['nivel']:.1%}")
        ui.show_fig(fig, "VaR sobre la distribución", "var_fig")
    st.caption("TVaR (CTE) = pérdida esperada dado que se excede el VaR; es una medida coherente, el VaR no.")

with t_evt:
    col = st.selectbox("Variable", nums, index=nums.index(default), key="evtcol")
    x = df[col].dropna().to_numpy()
    x = x[x > 0]
    if len(x) < 100:
        st.warning("Se necesitan al menos 100 observaciones positivas.")
    else:
        q = st.slider("Umbral (cuantil)", .50, .98, .90, .01)
        u = float(np.quantile(x, q))
        xi, beta, exc = A.pot_fit(x, u)
        m = st.columns(4)
        m[0].metric("Umbral u", f"{u:,.4g}")
        m[1].metric("Excesos", f"{len(exc):,}")
        m[2].metric("ξ (forma)", f"{xi:.3f}")
        m[3].metric("β (escala)", f"{beta:,.4g}")
        st.caption("ξ > 0 → cola pesada (Pareto); ξ ≥ 1 → media infinita. Busca un umbral donde el gráfico de exceso medio sea aproximadamente lineal.")
        us, me = A.mean_excess(x)
        ui.show_fig(px.line(x=us, y=me, markers=True, labels={"x": "Umbral u", "y": "e(u)"}, title="Gráfico de exceso medio"),
                    "Exceso medio", "evt_me")
        ps = st.multiselect("Niveles", [.95, .99, .995, .999], default=[.99, .995, .999], key="evtp")
        out = pd.DataFrame([{"nivel": p, **dict(zip(["VaR (EVT)", "ES (EVT)"], A.pot_var_es(x, u, xi, beta, p))),
                             "VaR empírico": float(np.quantile(x, p))} for p in ps])
        ui.show_df(out, "VaR/ES por EVT", "evt_tab", index=False)
        g = np.linspace(0, exc.max(), 200)
        fig = go.Figure([go.Histogram(x=exc, histnorm="probability density", nbinsx=40, opacity=.5, name="excesos"),
                         go.Scatter(x=g, y=stats.genpareto.pdf(g, xi, 0, beta), name="GPD ajustada")])
        ui.show_fig(fig, "Excesos y GPD ajustada", "evt_fig")

with t_mc:
    st.markdown("**Frecuencia**")
    c1, c2, c3 = st.columns(3)
    fk = c1.selectbox("Distribución de N", ["Poisson", "Binomial Negativa"])
    lam_default = float(df["num_siniestros"].mean()) if "num_siniestros" in df else 100.0
    fm = c2.number_input("Número esperado de siniestros E[N]", 0.1, 1e6, max(lam_default * 100 if "num_siniestros" in df else lam_default, 1.0))
    r = c3.number_input("r (Binomial Negativa; menor = más dispersión)", 0.5, 1000.0, 10.0) if fk != "Poisson" else 10.0

    st.markdown("**Severidad**")
    mode = st.radio("Origen", ["Ajustar a una columna", "Empírica (bootstrap de una columna)", "Manual"], horizontal=True)
    sampler = None
    if mode == "Manual":
        d1, d2, d3 = st.columns(3)
        kind = d1.selectbox("Distribución", ["Lognormal", "Gamma", "Exponencial", "Pareto (Lomax)"])
        mean = d2.number_input("Media de la severidad", 1.0, 1e9, 10000.0)
        sh = d3.number_input("CV (o α>1 si Pareto)", 0.05, 20.0, 2.5 if kind.startswith("Pareto") else 1.0)
        if kind.startswith("Pareto") and sh <= 1:
            st.error("Para Pareto (Lomax) α debe ser > 1.")
        else:
            nm, pr = A.manual_severity(kind, mean, sh)
            sampler = A.make_sampler(nm, pr)
    else:
        sc = st.selectbox("Columna", nums, index=nums.index("monto") if "monto" in nums else nums.index(default), key="mccol")
        data = df[sc].dropna().to_numpy()
        data = data[data > 0]
        if len(data) < 30:
            st.warning("Pocos datos positivos.")
        elif mode.startswith("Ajustar"):
            tab, fits = A.fit_severity(data)
            if len(tab):
                pick = st.selectbox("Distribución", list(fits))
                nm, pr = fits[pick]
                sampler = A.make_sampler(nm, pr)
        else:
            sampler = A.make_sampler(data=data)

    st.markdown("**Reaseguro por siniestro (opcional)**")
    e1, e2, e3 = st.columns(3)
    ded = e1.number_input("Deducible por siniestro", 0.0, 1e12, 0.0)
    lim = e2.number_input("Límite por siniestro (0 = sin límite)", 0.0, 1e12, 0.0)
    nsim = e3.select_slider("Simulaciones", [1000, 5000, 10000, 50000, 100000], value=10000)

    if sampler is not None and st.button("▶️ Simular", type="primary"):
        bar = st.progress(0.0)
        S = A.simulate_aggregate(A.freq_sampler(fk, fm, r), sampler, nsim, seed=1, deductible=ded,
                                 limit=lim if lim > 0 else np.inf, progress=bar.progress)
        st.session_state["mc"] = S
    if "mc" in st.session_state:
        S = st.session_state["mc"]
        m = st.columns(4)
        m[0].metric("E[S]", f"{S.mean():,.4g}")
        m[1].metric("Desv. est.", f"{S.std():,.4g}")
        m[2].metric("VaR 99%", f"{np.quantile(S, .99):,.4g}")
        m[3].metric("TVaR 99%", f"{S[S >= np.quantile(S, .99)].mean():,.4g}")
        fig = px.histogram(x=S, nbins=100, title="Distribución simulada de la pérdida agregada S")
        for a in (.95, .99):
            fig.add_vline(x=np.quantile(S, a), line_dash="dash", annotation_text=f"VaR {a:.0%}")
        ui.show_fig(fig, "Pérdida agregada simulada", "mc_hist")
        tab = pd.DataFrame({"nivel": [.9, .95, .99, .995], "VaR": np.quantile(S, [.9, .95, .99, .995]),
                            "TVaR": [S[S >= np.quantile(S, a)].mean() for a in (.9, .95, .99, .995)]})
        ui.show_df(tab, "VaR/TVaR de la pérdida agregada", "mc_tab", index=False)
        thr = st.number_input("Probabilidad de que S supere…", 0.0, float(S.max() * 2), float(np.quantile(S, .95)))
        st.write(f"P(S > {thr:,.4g}) ≈ **{(S > thr).mean():.3%}**")
