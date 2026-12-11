import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import actuarial as A
from utils import ui

ui.setup("Cadenas de Markov", "🔁", "Matriz de transición estimada, distribución estacionaria, absorción y simulación")
df = ui.require_data()
ui.offer_sample("Estados de crédito (Markov)", "Este módulo espera datos longitudinales: id, periodo, estado.")
cols = list(df.columns)
c1, c2, c3 = st.columns(3)
i = c1.selectbox("Identificador", cols, index=cols.index("id") if "id" in cols else 0)
t = c2.selectbox("Tiempo / periodo", cols, index=cols.index("periodo") if "periodo" in cols else min(1, len(cols) - 1))
s = c3.selectbox("Estado", cols, index=cols.index("estado") if "estado" in cols else len(cols) - 1)
if len({i, t, s}) < 3:
    st.warning("Elige tres columnas distintas.")
    st.stop()
if df[s].nunique() > 30:
    st.error("La columna de estado tiene demasiados valores distintos (> 30).")
    st.stop()

counts, P = A.estimate_transitions(df, i, t, s)
if counts.values.sum() == 0:
    st.error("No se observaron transiciones (¿cada id tiene un solo registro?).")
    st.stop()
a, b = st.columns(2)
with a:
    st.markdown("**Conteos de transición**")
    ui.show_df(counts, "Conteos de transición", "mk_counts")
with b:
    st.markdown("**Matriz de transición estimada P**")
    ui.show_df(P.round(4), "Matriz de transición P", "mk_P")
ui.show_fig(px.imshow(P, text_auto=".3f", color_continuous_scale="Blues", zmin=0, zmax=1, labels=dict(x="Hacia", y="Desde"),
                      title="Probabilidades de transición"), "Mapa de calor de P", "mk_heat")

ab = A.absorption_analysis(P)
if ab:
    st.markdown("#### Estados absorbentes")
    x1, x2 = st.columns(2)
    with x1:
        ui.show_df(ab["tiempo"].to_frame(), "Tiempo esperado hasta absorción", "mk_t")
    with x2:
        ui.show_df(ab["prob"], "Probabilidad de absorción por estado", "mk_b")
else:
    st.markdown("#### Distribución estacionaria")
    pi = pd.Series(A.stationary_distribution(P.to_numpy()), index=P.index, name="π")
    ui.show_df(pi.to_frame(), "Distribución estacionaria", "mk_pi")
    ui.show_fig(px.bar(pi, title="π"), "Distribución estacionaria", "mk_pibar")

st.markdown("#### Evolución de la distribución")
states = list(P.index)
init = st.selectbox("Estado inicial", states)
steps = st.slider("Pasos", 1, 50, 10)
v = np.zeros(len(states))
v[states.index(init)] = 1
rows = [v]
Pm = P.to_numpy()
for _ in range(steps):
    v = v @ Pm
    rows.append(v)
ev = pd.DataFrame(rows, columns=states)
ev.index.name = "paso"
fig = px.area(ev.reset_index().melt("paso", var_name="estado", value_name="prob"), x="paso", y="prob", color="estado",
              title=f"P(estado en el paso n | inicio en {init})")
ui.show_fig(fig, f"Evolución desde {init}", "mk_evo")
