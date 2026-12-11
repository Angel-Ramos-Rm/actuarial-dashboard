import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from utils import ui

ui.setup("Correlación y regresión", "📈", "Mapa de calor de correlación y regresión lineal (OLS) con diagnóstico")
df = ui.require_data()
nums = ui.num_cols(df)
tab_c, tab_r = st.tabs(["Mapa de calor", "Regresión OLS"])

with tab_c:
    if len(nums) < 2:
        st.warning("Se necesitan al menos 2 variables numéricas.")
    else:
        c1, c2 = st.columns([3, 1])
        sel = c1.multiselect("Variables", nums, default=nums[:12])
        method = c2.selectbox("Método", ["pearson", "spearman", "kendall"])
        if len(sel) >= 2:
            corr = df[sel].corr(method=method)
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
            ui.show_fig(fig, f"Correlación ({method})", "corr_heat")
            pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().reset_index()
            pairs.columns = ["var 1", "var 2", "correlación"]
            pairs = pairs.reindex(pairs["correlación"].abs().sort_values(ascending=False).index).head(10)
            st.markdown("**Top 10 pares por |correlación|**")
            ui.show_df(pairs, "Pares más correlacionados", "corr_pairs", index=False)

with tab_r:
    if len(nums) < 2:
        st.warning("Se necesitan variables numéricas.")
    else:
        y = st.selectbox("Variable respuesta (Y)", nums, key="oy")
        cand = [c for c in df.columns if c != y and not pd.api.types.is_datetime64_any_dtype(df[c])]
        xs = st.multiselect("Predictoras (X)", cand, default=[c for c in nums if c != y][:3])
        c1, c2 = st.columns(2)
        logy = c1.checkbox("Aplicar log(Y)  (requiere Y > 0)")
        robust = c2.checkbox("Errores robustos (HC3)")
        if xs:
            d = df[[y] + xs].dropna()
            Y = np.log(d[y]) if logy and (d[y] > 0).all() else d[y]
            X = pd.get_dummies(d[xs], drop_first=True, dtype=float)
            X = X.loc[:, X.nunique() > 1]
            Xc = sm.add_constant(X)
            res = sm.OLS(Y, Xc).fit(cov_type="HC3" if robust else "nonrobust")
            m = st.columns(5)
            m[0].metric("R²", f"{res.rsquared:.4f}")
            m[1].metric("R² ajustado", f"{res.rsquared_adj:.4f}")
            m[2].metric("p-valor F", f"{res.f_pvalue:.3g}")
            m[3].metric("AIC", f"{res.aic:,.1f}")
            m[4].metric("n", f"{int(res.nobs):,}")
            ci = res.conf_int()
            coef = pd.DataFrame({"coef": res.params, "error est.": res.bse, "t": res.tvalues, "p-valor": res.pvalues,
                                 "IC 95% inf": ci[0], "IC 95% sup": ci[1]})
            ui.show_df(coef, "Coeficientes OLS", "ols_coef")
            with st.expander("Resumen completo de statsmodels"):
                st.code(str(res.summary()))

            st.markdown("#### Diagnóstico")
            resid, fitted = res.resid, res.fittedvalues
            a, b = st.columns(2)
            with a:
                ui.show_fig(px.scatter(x=fitted, y=resid, labels={"x": "Ajustados", "y": "Residuos"}, opacity=.5,
                                       title="Residuos vs ajustados").add_hline(y=0), "Residuos vs ajustados", "ols_res")
            with b:
                (osm, osr), (slope, inter, _) = stats.probplot(resid, dist="norm")
                fq = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", name="residuos"),
                                go.Scatter(x=osm, y=slope * np.array(osm) + inter, mode="lines", name="normal")])
                fq.update_layout(title="QQ-plot de residuos", xaxis_title="Cuantiles teóricos", yaxis_title="Cuantiles muestrales")
                ui.show_fig(fq, "QQ-plot de residuos", "ols_qq")
            bp = het_breuschpagan(res.resid, Xc)[1]
            sh = stats.shapiro(resid.sample(min(len(resid), 5000), random_state=0))[1]
            st.dataframe(pd.DataFrame({"prueba": ["Breusch-Pagan (homocedasticidad)", "Shapiro (normalidad residuos)", "Durbin-Watson"],
                                       "resultado": [f"p = {bp:.4g}", f"p = {sh:.4g}", f"{durbin_watson(resid):.3f}"]}), hide_index=True)
            if X.shape[1] > 1:
                try:
                    vif = pd.DataFrame({"variable": X.columns, "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])]})
                    st.markdown("**Multicolinealidad (VIF > 5-10 es señal de alerta)**")
                    ui.show_df(vif, "VIF", "ols_vif", index=False)
                except Exception:
                    pass
