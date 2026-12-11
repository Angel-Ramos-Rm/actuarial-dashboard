import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import actuarial as A
from utils import ui

ui.setup("Credibilidad y bonus-malus", "⚖️", "Bühlmann-Straub y tarificación a posteriori Poisson-Gamma")
df = ui.require_data()
nums = ui.num_cols(df)
t_bs, t_bm = st.tabs(["Bühlmann-Straub", "Bonus-malus (Poisson-Gamma)"])

with t_bs:
    st.latex(r"P_i = Z_i\,\bar X_i + (1-Z_i)\,\mu,\qquad Z_i=\frac{w_i}{w_i+k},\quad k=\frac{v}{a}")
    c1, c2, c3 = st.columns(3)
    groups = [c for c in df.columns if df[c].nunique() <= 500 and c not in nums[:0]]
    g = c1.selectbox("Grupo (p. ej. agente, región)", groups, index=groups.index("agente") if "agente" in groups else 0)
    val = c2.selectbox("Variable a tarificar (por unidad de peso)", nums, index=0, key="bsval")
    wt = c3.selectbox("Peso (exposición)", ["(ninguno → Bühlmann simple)"] + nums,
                      index=(nums.index("exposicion") + 1) if "exposicion" in nums else 0)
    use = df.copy()
    if "num_siniestros" in nums and "exposicion" in nums and st.checkbox("Usar frecuencia = num_siniestros / exposición", True):
        use["frecuencia"] = use["num_siniestros"] / use["exposicion"]
        val = "frecuencia"
    try:
        r = A.buhlmann_straub(use, g, val, None if wt.startswith("(") else wt)
        m = st.columns(4)
        m[0].metric("μ (media colectiva)", f"{r['mu']:.4g}")
        m[1].metric("v (varianza proceso)", f"{r['v']:.4g}")
        m[2].metric("a (varianza entre grupos)", f"{r['a']:.4g}")
        m[3].metric("k = v/a", f"{r['k']:.4g}" if np.isfinite(r["k"]) else "∞")
        if r["a"] == 0:
            st.warning("â = 0: los grupos no difieren más de lo esperado por azar → Z = 0 (usar la media colectiva).")
        tab = r["table"].sort_values("Z", ascending=False)
        ui.show_df(tab, "Credibilidad por grupo", "bs_tab")
        fig = go.Figure([go.Scatter(x=tab["media del grupo"], y=tab["prima de credibilidad"], mode="markers", text=tab.index.astype(str),
                                    marker=dict(size=8 + 20 * tab["Z"], color=tab["Z"], colorscale="Viridis", showscale=True, colorbar=dict(title="Z")))])
        lim = [tab["media del grupo"].min(), tab["media del grupo"].max()]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash"), name="sin credibilidad parcial"))
        fig.add_hline(y=r["mu"], line_dash="dot", annotation_text="μ")
        fig.update_layout(title="Contracción hacia la media colectiva", xaxis_title="Media observada del grupo", yaxis_title="Prima de credibilidad")
        ui.show_fig(fig, "Contracción de credibilidad", "bs_fig")
    except Exception as e:
        st.error(f"No se pudo calcular: {e}")

with t_bm:
    st.markdown("Modelo: λᵢ ~ Gamma(α, β) a priori, siniestros ~ Poisson(λᵢ·t). El factor a posteriori es **E[λ | n, t] / E[λ]**.")
    cv = st.slider("Coeficiente de variación del riesgo a priori (heterogeneidad)", 0.1, 2.0, 0.5, .05)
    tab = A.bonus_malus_table(cv)
    fig = px.imshow(tab, text_auto=".2f", color_continuous_scale="RdYlGn_r", aspect="auto",
                    labels=dict(x="Siniestros acumulados", y="Años de observación", color="Factor"),
                    title="Factor de prima a posteriori (1.00 = prima base)")
    ui.show_fig(fig, "Matriz bonus-malus", "bm_fig")
    st.caption("Más heterogeneidad (CV alto) → la experiencia individual pesa más. Sin siniestros el factor baja (bonus); con siniestros sube (malus).")
    if "num_siniestros" in nums and "exposicion" in nums:
        a_hat = None
        try:
            r = A.buhlmann_straub(df.assign(freq=df["num_siniestros"] / df["exposicion"]), "agente" if "agente" in df else df.columns[0], "freq", "exposicion")
            if r["a"] > 0:
                st.info(f"Con los datos del dataset activo (agentes), el CV del riesgo a priori estimado es ≈ **{np.sqrt(r['a']) / r['mu']:.2f}**.")
        except Exception:
            pass
