import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.duration.hazard_regression import PHReg

from utils import actuarial as A
from utils import ui

ui.setup("Supervivencia y tablas de vida", "⏳", "Kaplan-Meier, log-rank, regresión de Cox y valores actuariales")
df = ui.require_data()
t_km, t_cox, t_life = st.tabs(["Kaplan-Meier", "Cox", "Tabla de vida"])
nums = ui.num_cols(df)

with t_km:
    ui.offer_sample("Supervivencia (tiempo y evento)", "Este módulo espera una columna de tiempo y una de evento (1 = ocurrió, 0 = censurado).")
    cols = list(df.columns)
    c1, c2, c3 = st.columns(3)
    tc = c1.selectbox("Tiempo", nums, index=nums.index("tiempo") if "tiempo" in nums else 0)
    ec = c2.selectbox("Evento (1/0)", nums, index=nums.index("evento") if "evento" in nums else min(1, len(nums) - 1))
    gc = c3.selectbox("Comparar por grupo", [None] + ui.cat_like(df, 8), index=([None] + ui.cat_like(df, 8)).index("grupo") if "grupo" in df else 0)
    d = df[[tc, ec] + ([gc] if gc else [])].dropna()
    if not set(d[ec].unique()) <= {0, 1}:
        st.error("La columna de evento debe contener solo 0 y 1.")
    elif (d[tc] < 0).any():
        st.error("Hay tiempos negativos.")
    else:
        fig, meds, kms = go.Figure(), [], {}
        for name, sub in (d.groupby(gc) if gc else [("Todos", d)]):
            km = A.kaplan_meier(sub[tc], sub[ec])
            kms[name] = km
            meds.append({"grupo": name, "n": len(sub), "eventos": int(sub[ec].sum()), "mediana": A.km_median(km)})
            fig.add_trace(go.Scatter(x=km["tiempo"], y=km["S(t)"], mode="lines", line_shape="hv", name=str(name)))
            fig.add_trace(go.Scatter(x=np.concatenate([km["tiempo"], km["tiempo"][::-1]]), y=np.concatenate([km["IC sup"], km["IC inf"][::-1]]),
                                     fill="toself", opacity=.15, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.update_layout(title="Curvas de Kaplan-Meier (IC 95%, log-log)", xaxis_title="Tiempo", yaxis_title="S(t)", yaxis_range=[0, 1.02])
        ui.show_fig(fig, "Kaplan-Meier", "km_fig")
        ui.show_df(pd.DataFrame(meds), "Supervivencia mediana", "km_med", index=False)
        if gc and d[gc].nunique() == 2:
            g1, g2 = [x for _, x in d.groupby(gc)]
            chi, p = A.logrank(g1[tc], g1[ec], g2[tc], g2[ec])
            (st.success if p >= .05 else st.warning)(f"Log-rank: χ² = {chi:.3f}, p = {p:.4g} → " + ("sin diferencia significativa." if p >= .05 else "**diferencia significativa** entre grupos."))
        name0 = st.selectbox("Tabla de riesgo de", list(kms))
        ui.show_df(kms[name0].head(50), f"Tabla KM ({name0})", "km_tab", index=False)

with t_cox:
    cols = list(df.columns)
    if len(nums) < 2:
        st.info("Se necesitan columnas de tiempo y evento.")
    else:
        c1, c2 = st.columns(2)
        tc = c1.selectbox("Tiempo", nums, index=nums.index("tiempo") if "tiempo" in nums else 0, key="ctc")
        ec = c2.selectbox("Evento", nums, index=nums.index("evento") if "evento" in nums else 1, key="cec")
        covs = st.multiselect("Covariables", [c for c in cols if c not in (tc, ec)], default=[c for c in ("grupo", "edad", "fumador") if c in df.columns])
        if covs and st.button("Ajustar modelo de Cox", type="primary"):
            d = df[[tc, ec] + covs].dropna()
            X = pd.get_dummies(d[covs], drop_first=True, dtype=float)
            try:
                res = PHReg(d[tc].to_numpy(), X.to_numpy(), status=d[ec].to_numpy()).fit()
                ci = np.exp(res.conf_int())
                out = pd.DataFrame({"coef": res.params, "HR = exp(coef)": np.exp(res.params), "IC inf": ci[:, 0], "IC sup": ci[:, 1], "p-valor": res.pvalues}, index=X.columns)
                ui.show_df(out, "Razones de riesgo (Cox)", "cox_tab")
                st.caption("HR > 1 → mayor riesgo del evento; HR < 1 → efecto protector.")
                fig = go.Figure(go.Scatter(x=out["HR = exp(coef)"], y=out.index, mode="markers",
                                           error_x=dict(type="data", symmetric=False, array=out["IC sup"] - out["HR = exp(coef)"], arrayminus=out["HR = exp(coef)"] - out["IC inf"])))
                fig.add_vline(x=1, line_dash="dash")
                fig.update_layout(title="Forest plot de razones de riesgo", xaxis_type="log")
                ui.show_fig(fig, "Forest plot (Cox)", "cox_fig")
            except Exception as e:
                st.error(f"No se pudo ajustar Cox: {e}")

with t_life:
    st.markdown("Tabla de vida **Gompertz-Makeham**: μₓ = A + B·cˣ (o sube tu propia tabla con columnas `edad,qx`).")
    up = st.file_uploader("Tabla propia (CSV: edad,qx)", type=["csv"])
    if up is not None:
        raw = pd.read_csv(up)
        raw.columns = [c.lower() for c in raw.columns]
        q = raw.sort_values("edad")["qx"].to_numpy()
        l = np.empty(len(q))
        l[0] = 100000
        for k in range(1, len(q)):
            l[k] = l[k - 1] * (1 - q[k - 1])
        tab = pd.DataFrame({"edad": np.sort(raw["edad"].to_numpy()), "qx": q, "lx": l, "dx": l * q})
    else:
        c1, c2, c3 = st.columns(3)
        Ap = c1.number_input("A", 0.0, 0.01, 0.0005, 0.0001, format="%.5f")
        Bp = c2.number_input("B", 0.0, 0.001, 0.00003, 0.00001, format="%.6f")
        cp = c3.number_input("c", 1.01, 1.5, 1.10, 0.01)
        tab = A.gompertz_makeham_table(Ap, Bp, cp)
    tab["edad"] = tab["edad"].astype(int)
    tab = tab.reset_index(drop=True)
    tab["edad_idx"] = np.arange(len(tab))
    x = st.slider("Edad x", 0, int(tab["edad"].max()) - 1, 40)
    i = st.slider("Tasa de interés i", 0.0, 0.15, 0.05, .005)
    Ax, ax, ex = A.life_values(tab, x, i)
    m = st.columns(3)
    m[0].metric(f"Aₓ  (seguro de vida entera, x={x})", f"{Ax:.5f}")
    m[1].metric(f"äₓ  (anualidad vitalicia anticipada)", f"{ax:.4f}")
    m[2].metric("eₓ (esperanza de vida curtate)", f"{ex:.2f} años")
    st.caption(f"Verificación: 1 = d·ä + A → {(i / (1 + i)) * ax + Ax:.5f}")
    a, b = st.columns(2)
    with a:
        ui.show_fig(px.line(tab, x="edad", y="lx", title="Supervivientes lₓ"), "lx", "life_lx")
    with b:
        ui.show_fig(px.line(tab, x="edad", y="qx", log_y=True, title="Probabilidad de muerte qₓ (escala log)"), "qx", "life_qx")
    ui.show_df(tab[["edad", "qx", "lx", "dx"]].round(5).iloc[::5], "Tabla de vida (cada 5 años)", "life_tab", index=False)
