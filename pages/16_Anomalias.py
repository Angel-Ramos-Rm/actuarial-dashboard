import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from utils import ui

ui.setup("Detección de anomalías", "🚨", "Isolation Forest y Local Outlier Factor para detectar registros atípicos / posible fraude")
df = ui.require_data()
nums = ui.num_cols(df)
if len(nums) < 2:
    st.warning("Se necesitan al menos 2 variables numéricas.")
    st.stop()
feats = st.multiselect("Variables", nums, default=nums[:5])
c1, c2 = st.columns(2)
method = c1.radio("Método", ["Isolation Forest", "Local Outlier Factor"], horizontal=True)
cont = c2.slider("Proporción esperada de anomalías", .005, .20, .03, .005)
if len(feats) < 2:
    st.stop()
X = df[feats].dropna()
if len(X) > 20000:
    X = X.sample(20000, random_state=0)
Xs = StandardScaler().fit_transform(X)
if method == "Isolation Forest":
    mod = IsolationForest(contamination=cont, random_state=0, n_jobs=-1).fit(Xs)
    flag, score = mod.predict(Xs) == -1, -mod.score_samples(Xs)
else:
    lof = LocalOutlierFactor(n_neighbors=20, contamination=cont)
    flag, score = lof.fit_predict(Xs) == -1, -lof.negative_outlier_factor_
Z = PCA(2).fit_transform(Xs)
res = X.assign(puntaje_anomalia=score, anomalia=flag)
m = st.columns(2)
m[0].metric("Anomalías detectadas", f"{int(flag.sum()):,}")
m[1].metric("% del total", f"{flag.mean():.2%}")
ui.show_fig(px.scatter(x=Z[:, 0], y=Z[:, 1], color=np.where(flag, "anomalía", "normal"), opacity=.6,
                       color_discrete_map={"anomalía": "red", "normal": "lightblue"}, labels={"x": "PC1", "y": "PC2"},
                       title="Anomalías sobre componentes principales"), "Anomalías (PCA)", "an_sc")
ui.show_fig(px.histogram(res, x="puntaje_anomalia", color="anomalia", nbins=60, barmode="overlay", title="Distribución del puntaje"), "Puntaje de anomalía", "an_hist")
top = res[res["anomalia"]].sort_values("puntaje_anomalia", ascending=False).head(50)
ui.show_df(top, "Top 50 registros más anómalos", "an_top")
if st.button("💾 Guardar bandera como columna «anomalia» del dataset"):
    new = st.session_state.df.copy()
    new["anomalia"] = 0
    new.loc[res.index, "anomalia"] = res["anomalia"].astype(int)
    st.session_state.df = new
    st.success("Columna «anomalia» añadida.")
