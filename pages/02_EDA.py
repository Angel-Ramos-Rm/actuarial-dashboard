import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

from utils import ui

ui.setup("Análisis exploratorio", "🔎", "Estadística descriptiva, gráficas y pruebas de hipótesis")
df = ui.require_data()
nums, cats = ui.num_cols(df), ui.cat_like(df)

t1, t2, t3, t4, t5 = st.tabs(["Resumen", "Distribuciones", "Relaciones", "Categóricas", "Pruebas de hipótesis"])

with t1:
    if nums:
        d = df[nums].describe().T
        d["asimetría"], d["curtosis"] = df[nums].skew(), df[nums].kurt()
        d["CV"] = df[nums].std() / df[nums].mean().abs()
        ui.show_df(d, "Resumen estadístico (numéricas)", "eda_desc")
    oc = ui.cat_cols(df)
    if oc:
        cat = pd.DataFrame({"únicos": df[oc].nunique(), "moda": [str(df[c].mode().iloc[0]) if df[c].notna().any() else "" for c in oc],
                            "frecuencia moda": [int(df[c].value_counts().iloc[0]) if df[c].notna().any() else 0 for c in oc]})
        ui.show_df(cat, "Resumen (categóricas)", "eda_cat")
    na = df.isna().sum()
    na = na[na > 0]
    st.markdown("**Nulos:** " + (", ".join(f"{k} ({v})" for k, v in na.items()) if len(na) else "ninguno ✅"))

with t2:
    if not nums:
        st.warning("No hay variables numéricas.")
    else:
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Variable", nums, key="hc")
        bins = c2.slider("Intervalos", 5, 150, 40)
        color = c3.selectbox("Segmentar por", [None] + cats, key="hcol")
        logx = st.checkbox("Escala logarítmica en X")
        fig = px.histogram(df, x=col, nbins=bins, color=color, marginal="box", log_x=logx, barmode="overlay", opacity=.75)
        ui.show_fig(fig, f"Histograma de {col}", "eda_hist")
        s = df[col].dropna()
        m = st.columns(5)
        m[0].metric("Media", f"{s.mean():,.4g}")
        m[1].metric("Mediana", f"{s.median():,.4g}")
        m[2].metric("Desv. est.", f"{s.std():,.4g}")
        m[3].metric("Asimetría", f"{s.skew():.3f}")
        m[4].metric("Curtosis", f"{s.kurt():.3f}")

with t3:
    if len(nums) < 2:
        st.warning("Se necesitan al menos 2 variables numéricas.")
    else:
        sel = st.multiselect("Matriz de dispersión", nums, default=nums[:4])
        colr = st.selectbox("Color", [None] + cats, key="smcol")
        if len(sel) >= 2:
            sm = df.sample(min(len(df), 2000), random_state=0)
            ui.show_fig(px.scatter_matrix(sm, dimensions=sel, color=colr, opacity=.5), "Matriz de dispersión", "eda_sm")
        a, b, c = st.columns(3)
        x = a.selectbox("X", nums, key="sx")
        y = b.selectbox("Y", nums, index=min(1, len(nums) - 1), key="sy")
        trend = c.checkbox("Línea de tendencia OLS", True)
        ui.show_fig(px.scatter(df.dropna(subset=[x, y]), x=x, y=y, color=colr, opacity=.6,
                               trendline="ols" if trend else None), f"{y} vs {x}", "eda_sc")

with t4:
    if not cats:
        st.warning("No hay variables categóricas.")
    else:
        c = st.selectbox("Categórica", cats, key="cc")
        vc = df[c].value_counts().reset_index()
        vc.columns = [c, "conteo"]
        ui.show_fig(px.bar(vc, x=c, y="conteo", text="conteo"), f"Frecuencias de {c}", "eda_bar")
        if nums:
            v = st.selectbox("Numérica por categoría", nums, key="cv")
            ui.show_fig(px.box(df, x=c, y=v, points="outliers"), f"{v} por {c}", "eda_box")
            ui.show_df(df.groupby(c)[v].agg(["count", "mean", "median", "std", "min", "max"]), f"{v} por {c} (tabla)", "eda_grp")

with t5:
    alpha = st.slider("Nivel de significancia α", .001, .10, .05, .001, format="%.3f")
    test = st.selectbox("Prueba", ["Normalidad", "t de Student / Welch (2 grupos)", "Mann-Whitney (2 grupos)",
                                   "ANOVA (≥2 grupos)", "Kruskal-Wallis (≥2 grupos)", "Chi-cuadrada de independencia",
                                   "Correlación Pearson/Spearman"])

    def verdict(p, h0):
        (st.success if p >= alpha else st.warning)(
            f"p = {p:.4g} → " + (f"no se rechaza H₀ ({h0})." if p >= alpha else f"se **rechaza** H₀ ({h0})."))

    try:
        if test == "Normalidad":
            v = st.selectbox("Variable", nums, key="nv")
            s = df[v].dropna()
            samp = s.sample(5000, random_state=0) if len(s) > 5000 else s
            w, p1 = stats.shapiro(samp)
            k2, p2 = stats.normaltest(s) if len(s) >= 8 else (np.nan, np.nan)
            st.dataframe(pd.DataFrame({"prueba": ["Shapiro-Wilk", "D'Agostino-Pearson"], "estadístico": [w, k2], "p-valor": [p1, p2]}),
                         hide_index=True)
            verdict(p1, "los datos siguen una distribución normal")
        elif test.startswith(("t de", "Mann", "ANOVA", "Kruskal")):
            g = st.selectbox("Variable de grupo", cats, key="tg")
            v = st.selectbox("Variable numérica", nums, key="tv")
            levels = df[g].dropna().unique().tolist()
            if test.startswith(("t de", "Mann")):
                lv = st.multiselect("Elige exactamente 2 grupos", levels, default=levels[:2], max_selections=2)
                if len(lv) == 2:
                    a = df.loc[df[g] == lv[0], v].dropna()
                    b = df.loc[df[g] == lv[1], v].dropna()
                    if test.startswith("t de"):
                        r = stats.ttest_ind(a, b, equal_var=False)
                        st.write(f"t = {r.statistic:.4f}, gl ≈ {r.df:.1f}")
                    else:
                        r = stats.mannwhitneyu(a, b)
                        st.write(f"U = {r.statistic:.1f}")
                    st.write(f"Medias: {lv[0]} = {a.mean():.4g}, {lv[1]} = {b.mean():.4g}")
                    verdict(r.pvalue, "las medias/distribuciones son iguales")
            else:
                groups = [x.dropna().values for _, x in df.groupby(g)[v] if x.notna().sum() > 1]
                if len(groups) >= 2:
                    r = stats.f_oneway(*groups) if test.startswith("ANOVA") else stats.kruskal(*groups)
                    st.write(f"Estadístico = {r.statistic:.4f}")
                    verdict(r.pvalue, "todos los grupos tienen la misma media/distribución")
        elif test.startswith("Chi"):
            a = st.selectbox("Variable 1", cats, key="c1")
            b = st.selectbox("Variable 2", cats, index=min(1, len(cats) - 1), key="c2")
            ct = pd.crosstab(df[a], df[b])
            chi, p, dof, _ = stats.chi2_contingency(ct)
            st.dataframe(ct)
            n = ct.values.sum()
            cv = np.sqrt(chi / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
            st.write(f"χ² = {chi:.4f}, gl = {dof}, V de Cramér = {cv:.3f}")
            verdict(p, "las variables son independientes")
        else:
            a = st.selectbox("Variable 1", nums, key="r1")
            b = st.selectbox("Variable 2", nums, index=min(1, len(nums) - 1), key="r2")
            d = df[[a, b]].dropna()
            pr, pp = stats.pearsonr(d[a], d[b])
            sr, sp = stats.spearmanr(d[a], d[b])
            st.dataframe(pd.DataFrame({"coeficiente": ["Pearson", "Spearman"], "r": [pr, sr], "p-valor": [pp, sp]}), hide_index=True)
            verdict(pp, "no hay correlación lineal")
    except Exception as e:
        st.error(f"No se pudo ejecutar la prueba con estas columnas: {e}")
