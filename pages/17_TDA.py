import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

from utils import tda
from utils import ui

ui.setup("TDA — Homología persistente", "🕸️", "Diagramas de persistencia y códigos de barras de una nube de puntos o de una serie (embebido de Takens)")
df = ui.require_data()
nums = ui.num_cols(df)
if not tda.HAS_RIPSER:
    st.warning("`ripser` no está instalado: solo se calcula H₀ (componentes conexas). Instala con `pip install ripser` para obtener H₁.")

mode = st.radio("Entrada", ["Nube de puntos (varias variables)", "Serie → embebido de Takens"], horizontal=True)
maxdim = 1 if tda.HAS_RIPSER else 0
if mode.startswith("Nube"):
    if len(nums) < 2:
        st.warning("Se necesitan al menos 2 variables numéricas.")
        st.stop()
    feats = st.multiselect("Variables", nums, default=nums[:3])
    npts = st.slider("Puntos a muestrear", 50, 600, 300)
    if len(feats) < 2:
        st.stop()
    X = df[feats].dropna()
    X = X.sample(min(len(X), npts), random_state=0)
    P = StandardScaler().fit_transform(X)
else:
    col = st.selectbox("Serie", nums)
    c1, c2 = st.columns(2)
    dim = c1.slider("Dimensión de embebido", 2, 6, 3)
    delay = c2.slider("Retardo τ", 1, 24, 3)
    x = df[col].dropna().to_numpy()
    if len(x) < 60:
        st.warning("Serie demasiado corta.")
        st.stop()
    P = tda.takens(x, dim, delay)
    if len(P) > 500:
        P = P[np.linspace(0, len(P) - 1, 500).astype(int)]
    P = StandardScaler().fit_transform(P)
    ui.show_fig(px.scatter(x=P[:, 0], y=P[:, 1], title="Embebido (primeras 2 coordenadas)", opacity=.6), "Embebido de Takens", "tda_emb")

with st.spinner("Calculando homología persistente…"):
    dgms = tda.persistence(P, maxdim=maxdim)

allfinite = np.concatenate([d[np.isfinite(d[:, 1])] for d in dgms]) if any(np.isfinite(d[:, 1]).any() for d in dgms) else np.zeros((0, 2))
top = float(allfinite.max()) * 1.1 if len(allfinite) else 1.0
fig = go.Figure(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False))
for k, d in enumerate(dgms):
    dd = d.copy()
    dd[~np.isfinite(dd[:, 1]), 1] = top
    fig.add_trace(go.Scatter(x=dd[:, 0], y=dd[:, 1], mode="markers", name=f"H{k}", opacity=.7))
fig.update_layout(title="Diagrama de persistencia (∞ se dibuja en el borde superior)", xaxis_title="Nacimiento", yaxis_title="Muerte")
ui.show_fig(fig, "Diagrama de persistencia", "tda_pd")

k = st.selectbox("Código de barras de", [f"H{i}" for i in range(len(dgms))])
d = dgms[int(k[1:])].copy()
d[~np.isfinite(d[:, 1]), 1] = top
order = np.argsort(-(d[:, 1] - d[:, 0]))[:40]
bar = go.Figure()
for rank, i in enumerate(order[::-1]):
    bar.add_trace(go.Scatter(x=[d[i, 0], d[i, 1]], y=[rank, rank], mode="lines", line=dict(width=3), showlegend=False))
bar.update_layout(title=f"Código de barras {k} (40 intervalos más largos)", xaxis_title="ε", yaxis_visible=False)
ui.show_fig(bar, f"Código de barras {k}", "tda_bar")

eps = st.slider("Escala ε para números de Betti", 0.0, float(top), float(top) / 4)
rows = []
for i, dg in enumerate(dgms):
    life = dg[:, 1] - dg[:, 0]
    rows.append({"dimensión": f"H{i}", "intervalos": len(dg), f"β{i}(ε={eps:.2f})": int(((dg[:, 0] <= eps) & (dg[:, 1] > eps)).sum()),
                 "persistencia máx (finita)": float(np.max(life[np.isfinite(life)])) if np.isfinite(life).any() else 0.0,
                 "entropía de persistencia": tda.persistence_entropy(dg)})
ui.show_df(pd.DataFrame(rows), "Resumen topológico", "tda_sum", index=False)
st.caption("Intervalos largos = rasgos topológicos robustos (H₀: clústeres, H₁: ciclos/agujeros). En series, un H₁ largo sugiere comportamiento cuasi-periódico.")
