import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from utils import ui

ui.setup("PCA y clustering", "🧩", "Reducción de dimensión y agrupamiento (K-Means, jerárquico, DBSCAN, mezclas gaussianas)")
df = ui.require_data()
nums = ui.num_cols(df)
if len(nums) < 2:
    st.warning("Se necesitan al menos 2 variables numéricas.")
    st.stop()

feats = st.multiselect("Variables numéricas", nums, default=nums[:6])
if len(feats) < 2:
    st.stop()
X = df[feats].dropna()
if len(X) > 20000:
    X = X.sample(20000, random_state=0)
Xs = StandardScaler().fit_transform(X)
pca = PCA().fit(Xs)
Z = pca.transform(Xs)

t_pca, t_cl = st.tabs(["PCA", "Clustering"])
with t_pca:
    ev = pca.explained_variance_ratio_
    f = go.Figure([go.Bar(x=[f"PC{i+1}" for i in range(len(ev))], y=ev, name="varianza"),
                   go.Scatter(x=[f"PC{i+1}" for i in range(len(ev))], y=np.cumsum(ev), name="acumulada")])
    f.update_layout(title="Varianza explicada", yaxis_tickformat=".0%")
    ui.show_fig(f, "Varianza explicada (PCA)", "pca_scree")
    load = pd.DataFrame(pca.components_[:min(4, len(feats))].T, index=feats, columns=[f"PC{i+1}" for i in range(min(4, len(feats)))])
    ui.show_fig(px.imshow(load, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Cargas (loadings)"),
                "Cargas del PCA", "pca_load")
    col = st.selectbox("Colorear por", [None] + ui.cat_like(df), key="pcacol")
    colors = df.loc[X.index, col].astype(str) if col else None
    ui.show_fig(px.scatter(x=Z[:, 0], y=Z[:, 1], color=colors, opacity=.6, labels={"x": "PC1", "y": "PC2"}, title="Proyección PC1-PC2"),
                "Proyección PCA", "pca_sc")

with t_cl:
    algo = st.radio("Algoritmo", ["K-Means", "Jerárquico (Ward)", "DBSCAN", "Mezcla gaussiana"], horizontal=True)
    if algo in ("K-Means", "Jerárquico (Ward)", "Mezcla gaussiana"):
        k = st.slider("Número de clusters (k)", 2, 12, 3)
    elif algo == "DBSCAN":
        eps = st.slider("eps", 0.1, 5.0, 1.0, .1)
        ms = st.slider("min_samples", 3, 50, 10)
    if algo == "K-Means":
        with st.expander("Método del codo y silueta"):
            ss = Xs[np.random.default_rng(0).choice(len(Xs), min(len(Xs), 3000), replace=False)]
            rows = []
            for kk in range(2, 11):
                km = KMeans(kk, n_init=5, random_state=0).fit(ss)
                rows.append((kk, km.inertia_, silhouette_score(ss, km.labels_)))
            ev = pd.DataFrame(rows, columns=["k", "inercia", "silueta"])
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.line(ev, x="k", y="inercia", markers=True, title="Codo"), width="stretch")
            c2.plotly_chart(px.line(ev, x="k", y="silueta", markers=True, title="Silueta"), width="stretch")

    if algo == "K-Means": labels = KMeans(k, n_init=10, random_state=0).fit_predict(Xs)
    elif algo.startswith("Jerár"): labels = AgglomerativeClustering(k, linkage="ward").fit_predict(Xs[:5000] if len(Xs) > 5000 else Xs)
    elif algo == "DBSCAN": labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
    else: labels = GaussianMixture(k, random_state=0).fit(Xs).predict(Xs)
    n = len(labels)
    Zp, Xp = Z[:n], X.iloc[:n]
    lab = pd.Series(labels, index=Xp.index).astype(str)

    valid = len(set(labels)) > 1 and (labels != -1).sum() > len(set(labels))
    m = st.columns(4)
    m[0].metric("Clusters", len(set(labels)) - (1 if -1 in labels else 0))
    if valid:
        mask = labels != -1
        m[1].metric("Silueta", f"{silhouette_score(Xs[:n][mask], labels[mask], sample_size=min(5000, mask.sum()), random_state=0):.3f}")
        m[2].metric("Davies-Bouldin ↓", f"{davies_bouldin_score(Xs[:n][mask], labels[mask]):.3f}")
        m[3].metric("Calinski-Harabasz ↑", f"{calinski_harabasz_score(Xs[:n][mask], labels[mask]):,.0f}")
    if algo == "DBSCAN":
        st.caption(f"Puntos de ruido (−1): {(labels == -1).sum()}")

    dim3 = st.checkbox("Ver en 3D") and Z.shape[1] >= 3
    if dim3:
        fig = px.scatter_3d(x=Zp[:, 0], y=Zp[:, 1], z=Zp[:, 2], color=lab, opacity=.7, labels={"x": "PC1", "y": "PC2", "z": "PC3"})
    else:
        fig = px.scatter(x=Zp[:, 0], y=Zp[:, 1], color=lab, opacity=.7, labels={"x": "PC1", "y": "PC2"})
    fig.update_layout(title=f"{algo} sobre componentes principales")
    ui.show_fig(fig, f"Clusters ({algo})", "cl_sc")

    prof = Xp.assign(cluster=lab).groupby("cluster").agg(["mean"]).droplevel(1, axis=1)
    prof.insert(0, "tamaño", lab.value_counts().sort_index())
    ui.show_df(prof, "Perfil de clusters (medias)", "cl_prof")

    if algo.startswith("Jerár"):
        samp = Xs[np.random.default_rng(0).choice(len(Xs), min(len(Xs), 120), replace=False)]
        dend = ff.create_dendrogram(samp, linkagefun=lambda x: linkage(x, "ward"))
        dend.update_layout(title="Dendrograma (muestra de 120 puntos)")
        ui.show_fig(dend, "Dendrograma", "cl_dend")
    if st.button("💾 Guardar etiquetas como columna «cluster» del dataset"):
        new = st.session_state.df.copy()
        new["cluster"] = np.nan
        new.loc[Xp.index, "cluster"] = labels
        st.session_state.df = new
        st.success("Columna «cluster» añadida al dataset activo.")
