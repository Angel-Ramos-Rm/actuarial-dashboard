import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from utils import copulas as C
from utils import ui

ui.setup("Cópulas", "🔗", "Dependencia entre dos riesgos: Gaussiana, t y Clayton")
df = ui.require_data()
nums = ui.num_cols(df)
if len(nums) < 2:
    st.warning("Se necesitan al menos 2 variables numéricas.")
    st.stop()

a, b = st.columns(2)
x1 = a.selectbox("Riesgo 1", nums, index=nums.index("edad_conductor") if "edad_conductor" in nums else 0)
x2 = b.selectbox("Riesgo 2", nums, index=1 if len(nums) > 1 else 0)
d = df[[x1, x2]].dropna()
if x1 == x2 or len(d) < 50:
    st.warning("Elige dos variables distintas con al menos 50 observaciones.")
    st.stop()
if len(d) > 20000:
    d = d.sample(20000, random_state=0)

tau, _ = stats.kendalltau(d[x1], d[x2])
rho_s, _ = stats.spearmanr(d[x1], d[x2])
m = st.columns(3)
m[0].metric("τ de Kendall", f"{tau:.3f}")
m[1].metric("ρ de Spearman", f"{rho_s:.3f}")
m[2].metric("n", f"{len(d):,}")

U = np.column_stack([C.pseudo_obs(d[x1]), C.pseudo_obs(d[x2])])
kinds = ["Gaussiana", "t", "Clayton"]
if tau <= 0:
    st.info("Con τ ≤ 0 la cópula de Clayton no aplica (solo dependencia positiva); se omite.")
    kinds.remove("Clayton")
kind = st.selectbox("Cópula", kinds)
dfree = st.slider("Grados de libertad (t)", 2, 30, 4) if kind == "t" else 4
theta = C.params_from_tau(tau, kind)
n_sim = st.select_slider("Muestras simuladas", [1000, 5000, 10000, 20000], value=5000)
Us = C.sample(kind, theta, n_sim, np.random.default_rng(0), df=dfree)

st.write(f"Parámetro estimado por τ: **θ = {theta:.4f}**")
lo_t, up_t = C.tail_dependence(kind, theta, dfree)
lo_e, up_e = C.empirical_tail(U, .95)
lo_s, up_s = C.empirical_tail(Us, .95)
ui.show_df(pd.DataFrame({"": ["Dependencia en cola inferior", "Dependencia en cola superior"],
                         "teórica (cópula)": [lo_t, up_t], "simulada (q=95%)": [lo_s, up_s], "empírica (datos, q=95%)": [lo_e, up_e]}),
           "Dependencia en colas", "cop_tail", index=False)

c1, c2 = st.columns(2)
with c1:
    ui.show_fig(px.scatter(x=U[:, 0], y=U[:, 1], opacity=.4, title="Datos (pseudo-observaciones)", labels={"x": x1, "y": x2}), "Cópula empírica", "cop_emp")
with c2:
    ui.show_fig(px.scatter(x=Us[:, 0], y=Us[:, 1], opacity=.4, title=f"Cópula {kind} simulada", labels={"x": x1, "y": x2}), f"Cópula {kind}", "cop_sim")

st.markdown("#### Efecto en el riesgo agregado S = X₁ + X₂")
q1, q2 = np.quantile(d[x1], Us[:, 0]), np.quantile(d[x2], Us[:, 1])
rng = np.random.default_rng(1)
ind = np.quantile(d[x1], rng.random(n_sim)) + np.quantile(d[x2], rng.random(n_sim))
emp = (d[x1] + d[x2]).to_numpy()
rows = []
for a_ in (.95, .99, .995):
    S = q1 + q2
    rows.append({"nivel": a_, "VaR independencia": np.quantile(ind, a_), f"VaR cópula {kind}": np.quantile(S, a_),
                 "VaR empírico (datos)": np.quantile(emp, a_)})
ui.show_df(pd.DataFrame(rows), "VaR de la suma bajo distintas dependencias", "cop_var", index=False)
st.caption("Si la dependencia en la cola es alta, el VaR de la suma es mayor que bajo independencia: la diversificación se reduce justo cuando más se necesita.")
