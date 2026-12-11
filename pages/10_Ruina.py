import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import actuarial as A
from utils import ui

ui.setup("Teoría de la ruina", "🏚️", "Proceso de reserva de Cramér-Lundberg: U(t) = u + c·t − S(t)")
ui.init_state()
st.latex(r"U(t)=u+ct-\sum_{i=1}^{N(t)}X_i,\qquad c=(1+\theta)\,\lambda\,E[X]")

c1, c2, c3 = st.columns(3)
u = c1.number_input("Capital inicial u", 0.0, 1e9, 10.0)
lam = c2.number_input("Intensidad λ (siniestros por unidad de tiempo)", 0.01, 1e5, 1.0)
theta = c3.number_input("Recargo de seguridad θ", 0.01, 5.0, 0.3, .05)
d1, d2, d3 = st.columns(3)
kind = d1.selectbox("Severidad", ["Exponencial", "Gamma", "Lognormal", "Pareto (Lomax)"])
mean = d2.number_input("E[X]", 0.01, 1e9, 1.0)
if kind == "Exponencial":
    shape = 1.0
else:
    shape = d3.number_input("CV (o α>1 si Pareto)", 0.1, 20.0, 2.5 if kind.startswith("Pareto") else 1.0)
if kind.startswith("Pareto") and shape <= 1:
    st.error("α debe ser > 1.")
    st.stop()
e1, e2, e3 = st.columns(3)
T = e1.number_input("Horizonte T", 1.0, 1e5, 100.0)
n_paths = e2.select_slider("Trayectorias", [500, 1000, 2000, 5000, 10000], value=2000)
seed = e3.number_input("Semilla", 0, 10 ** 6, 1)

c = (1 + theta) * lam * mean
nm, pr = A.manual_severity(kind, mean, shape)
sev = A.make_sampler(nm, pr)
st.caption(f"Prima por unidad de tiempo c = {c:,.4g}")

if st.button("▶️ Simular", type="primary"):
    with st.spinner("Simulando trayectorias…"):
        rt, paths, tg = A.simulate_ruin(u, c, lam, sev, T, n_paths, seed=int(seed))
    st.session_state["ruin"] = (rt, paths, tg, u, T, n_paths)
if "ruin" in st.session_state:
    rt, paths, tg, u_, T_, n_ = st.session_state["ruin"]
    ruined = np.isfinite(rt)
    p = ruined.mean()
    se = np.sqrt(p * (1 - p) / n_)
    m = st.columns(3)
    m[0].metric(f"ψ(u, T={T_:g}) simulada", f"{p:.4f}")
    m[1].metric("IC 95%", f"[{max(p - 1.96 * se, 0):.4f}, {min(p + 1.96 * se, 1):.4f}]")
    m[2].metric("Tiempo medio a la ruina (si ocurre)", f"{rt[ruined].mean():.2f}" if ruined.any() else "—")

    fig = go.Figure()
    for i, pth in enumerate(paths):
        fig.add_trace(go.Scatter(x=tg, y=pth, mode="lines", line=dict(width=1), showlegend=False, opacity=.6))
    fig.add_hline(y=0, line_color="red", line_dash="dash")
    fig.update_layout(title=f"Trayectorias del excedente (u = {u_:g})", xaxis_title="t", yaxis_title="U(t)")
    ui.show_fig(fig, "Trayectorias de Cramér-Lundberg", "ruin_paths")

    if ruined.any():
        ui.show_fig(px.histogram(x=rt[ruined], nbins=40, title="Distribución del tiempo de ruina"), "Tiempo de ruina", "ruin_hist")

    st.markdown("#### ψ(u) en función del capital inicial")
    if st.checkbox("Calcular curva (tarda unos segundos)"):
        us = np.linspace(0, max(u_ * 2, 1), 8)
        vals = []
        for uu in us:
            r_, _, _ = A.simulate_ruin(uu, c, lam, sev, T_, min(n_, 2000), seed=3, n_plot=0)
            vals.append(np.isfinite(r_).mean())
        fig = go.Figure(go.Scatter(x=us, y=vals, mode="lines+markers", name="simulada"))
        if kind == "Exponencial":
            fig.add_trace(go.Scatter(x=us, y=A.psi_exponential(us, lam, c, mean), mode="lines", name="exacta (T=∞)", line=dict(dash="dash")))
        fig.update_layout(title="Probabilidad de ruina vs u", xaxis_title="u", yaxis_title="ψ(u)")
        ui.show_fig(fig, "Probabilidad de ruina vs u", "ruin_curve")

    if kind in ("Exponencial", "Gamma"):
        k_, s_ = (1.0, mean) if kind == "Exponencial" else (1 / shape ** 2, mean * shape ** 2)
        R = A.lundberg_R(c, lam, k_, s_)
        st.info(f"Coeficiente de ajuste **R = {R:.5f}** → cota de Lundberg: ψ({u_:g}) ≤ e^(−R·u) = **{np.exp(-R * u_):.4f}**")
    if kind == "Exponencial":
        st.info(f"Fórmula exacta (horizonte infinito): ψ({u_:g}) = **{float(A.psi_exponential(u_, lam, c, mean)):.4f}**")
