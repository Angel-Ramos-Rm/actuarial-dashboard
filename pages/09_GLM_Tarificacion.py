import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st

from utils import ui

ui.setup("GLM y tarificación", "🏷️", "Modelos de frecuencia (Poisson / Binomial Negativa) y severidad (Gamma) → prima pura")
df = ui.require_data()
nums, allc = ui.num_cols(df), list(df.columns)


def term(c):
    return f"C(Q('{c}'))" if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 6 else f"Q('{c}')"


def relativities(res):
    ci = res.conf_int()
    out = pd.DataFrame({"coef": res.params, "relatividad exp(coef)": np.exp(res.params), "IC inf": np.exp(ci[0]),
                        "IC sup": np.exp(ci[1]), "p-valor": res.pvalues})
    return out


t_f, t_s, t_p = st.tabs(["Frecuencia", "Severidad", "Prima pura"])
cand_pred = [c for c in allc if not pd.api.types.is_datetime64_any_dtype(df[c])]

with t_f:
    c1, c2, c3 = st.columns(3)
    y = c1.selectbox("Número de siniestros", nums, index=nums.index("num_siniestros") if "num_siniestros" in nums else 0, key="gy")
    expo = c2.selectbox("Exposición (offset)", ["(ninguna)"] + nums, index=(nums.index("exposicion") + 1) if "exposicion" in nums else 0)
    fam = c3.selectbox("Familia", ["Poisson", "Binomial Negativa"])
    alpha_nb = st.slider("α de la Binomial Negativa", 0.05, 3.0, 0.5, .05) if fam != "Poisson" else None
    preds = st.multiselect("Variables de tarifa", [c for c in cand_pred if c not in (y, expo)],
                           default=[c for c in ("region", "tipo_vehiculo", "edad_conductor", "antiguedad_vehiculo") if c in df.columns], key="gp")
    if preds and st.button("Ajustar frecuencia", type="primary"):
        d = df[[y] + preds + ([] if expo == "(ninguna)" else [expo])].dropna()
        if expo != "(ninguna)":
            d = d[d[expo] > 0]
        formula = f"Q('{y}') ~ " + " + ".join(term(c) for c in preds)
        famobj = sm.families.Poisson() if fam == "Poisson" else sm.families.NegativeBinomial(alpha=alpha_nb)
        res = smf.glm(formula, d, family=famobj, offset=None if expo == "(ninguna)" else np.log(d[expo])).fit()
        st.session_state["glm_f"] = dict(res=res, preds=preds, expo=expo, y=y, data=d)
    F = st.session_state.get("glm_f")
    if F:
        res = F["res"]
        m = st.columns(4)
        m[0].metric("Devianza", f"{res.deviance:,.1f}")
        m[1].metric("AIC", f"{res.aic:,.1f}" if np.isfinite(res.aic) else "—")
        m[2].metric("Dispersión (Pearson χ²/gl)", f"{res.pearson_chi2 / res.df_resid:.3f}")
        m[3].metric("n", f"{int(res.nobs):,}")
        if res.pearson_chi2 / res.df_resid > 1.3:
            st.warning("Hay sobredispersión: considera Binomial Negativa.")
        ui.show_df(relativities(res), "Relatividades de frecuencia", "glm_f_tab")
        d = F["data"].copy()
        d["pred"] = res.predict(d, offset=None if F["expo"] == "(ninguna)" else np.log(d[F["expo"]]))
        v = st.selectbox("Real vs esperado por variable", F["preds"], key="avev")
        d["_g"] = pd.qcut(d[v], 8, duplicates="drop").astype(str) if pd.api.types.is_numeric_dtype(d[v]) and d[v].nunique() > 8 else d[v].astype(str)
        ave = d.groupby("_g").agg(real=(F["y"], "sum"), esperado=("pred", "sum")).reset_index()
        fig = go.Figure([go.Bar(x=ave["_g"], y=ave["real"], name="real"), go.Bar(x=ave["_g"], y=ave["esperado"], name="esperado")])
        fig.update_layout(barmode="group", title=f"Actual vs esperado — {v}")
        ui.show_fig(fig, f"Actual vs esperado ({v})", "glm_ave")

with t_s:
    c1, c2 = st.columns(2)
    ym = c1.selectbox("Monto total del siniestro", nums, index=nums.index("monto_total") if "monto_total" in nums else 0, key="sm")
    nc = c2.selectbox("Número de siniestros (peso)", ["(ninguno)"] + nums, index=(nums.index("num_siniestros") + 1) if "num_siniestros" in nums else 0, key="sn")
    preds_s = st.multiselect("Variables de tarifa", [c for c in cand_pred if c not in (ym, nc)],
                             default=[c for c in ("tipo_vehiculo", "region") if c in df.columns], key="sp")
    if preds_s and st.button("Ajustar severidad", type="primary"):
        d = df[[ym] + preds_s + ([] if nc == "(ninguno)" else [nc])].dropna()
        d = d[d[ym] > 0]
        if nc != "(ninguno)":
            d = d[d[nc] > 0]
            d["_sev"] = d[ym] / d[nc]
            w = d[nc]
        else:
            d["_sev"], w = d[ym], None
        formula = "_sev ~ " + " + ".join(term(c) for c in preds_s)
        res = smf.glm(formula, d, family=sm.families.Gamma(sm.families.links.Log()), freq_weights=w).fit()
        st.session_state["glm_s"] = dict(res=res, preds=preds_s)
    S = st.session_state.get("glm_s")
    if S:
        res = S["res"]
        st.metric("Dispersión (φ)", f"{res.scale:.3f}")
        ui.show_df(relativities(res), "Relatividades de severidad", "glm_s_tab")

with t_p:
    F, S = st.session_state.get("glm_f"), st.session_state.get("glm_s")
    if not (F and S):
        st.info("Ajusta primero los modelos de **Frecuencia** y **Severidad**.")
    else:
        d = df.copy()
        try:
            exp_ = d[F["expo"]] if F["expo"] != "(ninguna)" else 1.0
            fq = F["res"].predict(d, offset=None if F["expo"] == "(ninguna)" else np.log(d[F["expo"]])) / exp_
            sv = S["res"].predict(d)
            d["frecuencia_anual"], d["severidad_media"] = fq, sv
            d["prima_pura_anual"] = fq * sv
            st.metric("Prima pura media (por unidad de exposición)", f"{d['prima_pura_anual'].mean():,.2f}")
            g = st.selectbox("Segmentar por", [c for c in allc if d[c].nunique() <= 15 and c not in d.columns[-3:]] or allc[:1])
            seg = d.groupby(g)[["frecuencia_anual", "severidad_media", "prima_pura_anual"]].mean().reset_index()
            ui.show_df(seg, f"Prima pura por {g}", "glm_pp", index=False)
            ui.show_fig(px.bar(seg, x=g, y="prima_pura_anual", title=f"Prima pura por {g}"), f"Prima pura por {g}", "glm_ppfig")
            st.download_button("⬇️ Descargar dataset con primas", d.to_csv(index=False).encode(), "primas.csv")
        except Exception as e:
            st.error(f"No se pudo calcular la prima pura: {e}")
