import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

from utils import ui

ui.setup("Series de tiempo", "📅", "Descomposición, estacionariedad, ACF/PACF y pronóstico con intervalos")
df = ui.require_data()
ui.offer_sample("Serie de tiempo mensual", "Este módulo necesita una columna de fecha y una numérica.")
dc, nums = ui.date_cols(df), ui.num_cols(df)
if not dc:
    guess = [c for c in df.columns if "fecha" in c.lower() or "date" in c.lower()]
    if guess:
        st.info(f"No hay columna datetime; puedes convertir **{guess[0]}** en la página Datos → Limpiar → Cambiar tipo.")
    st.warning("No se encontró ninguna columna de fecha.")
    st.stop()
c1, c2 = st.columns(2)
dcol = c1.selectbox("Fecha", dc)
vcol = c2.selectbox("Serie", nums)
d = df[[dcol, vcol]].dropna().sort_values(dcol)
freq = pd.infer_freq(d[dcol]) if len(d) > 3 else None
c3, c4 = st.columns(2)
rule = c3.selectbox("Agregar a", ["(sin cambio)", "Diario", "Semanal", "Mensual", "Trimestral", "Anual"],
                    index=0 if freq else 3)
agg = c4.selectbox("Agregación", ["suma", "media"])
s = d.set_index(dcol)[vcol]
if rule != "(sin cambio)":
    code = {"Diario": "D", "Semanal": "W", "Mensual": "MS", "Trimestral": "QS", "Anual": "YS"}[rule]
    s = getattr(s.resample(code), "sum" if agg == "suma" else "mean")()
else:
    s = s.asfreq(freq) if freq else s
s = s.dropna()
if len(s) < 24:
    st.warning("Se necesitan al menos 24 observaciones.")
    st.stop()
ui.show_fig(px.line(s, title=f"{vcol}"), f"Serie {vcol}", "ts_line")
default_p = {"MS": 12, "M": 12, "QS": 4, "Q": 4, "D": 7, "W": 52}.get(s.index.freqstr if s.index.freq else "", 12)
period = st.number_input("Periodo estacional", 2, 60, default_p)

t1, t2, t3 = st.tabs(["Descomposición y estacionariedad", "ACF / PACF", "Pronóstico"])
with t1:
    model = st.radio("Modelo", ["additive", "multiplicative"], horizontal=True)
    if len(s) >= 2 * period:
        try:
            dec = seasonal_decompose(s, model=model, period=int(period))
            fig = go.Figure()
            for nm, ser in [("Tendencia", dec.trend), ("Estacionalidad", dec.seasonal), ("Residuo", dec.resid)]:
                fig.add_trace(go.Scatter(x=ser.index, y=ser, name=nm))
            fig.update_layout(title="Componentes")
            ui.show_fig(fig, "Descomposición", "ts_dec")
        except Exception as e:
            st.warning(f"No se pudo descomponer: {e}")
    stat, p = adfuller(s)[:2]
    (st.success if p < .05 else st.warning)(f"ADF: estadístico = {stat:.3f}, p = {p:.4f} → " + ("**estacionaria**." if p < .05 else "no se rechaza raíz unitaria (diferenciar, d ≥ 1)."))
with t2:
    nl = st.slider("Rezagos", 5, min(60, len(s) // 2 - 1), min(24, len(s) // 2 - 1))
    d1 = st.checkbox("Diferenciar una vez")
    z = s.diff().dropna() if d1 else s
    a, p_ = acf(z, nlags=nl), pacf(z, nlags=nl)
    band = 1.96 / np.sqrt(len(z))
    for nm, vals in (("ACF", a), ("PACF", p_)):
        fig = go.Figure(go.Bar(x=list(range(len(vals))), y=vals))
        fig.add_hline(y=band, line_dash="dash")
        fig.add_hline(y=-band, line_dash="dash")
        fig.update_layout(title=nm)
        ui.show_fig(fig, nm, f"ts_{nm}")
with t3:
    meth = st.radio("Método", ["SARIMA", "Holt-Winters"], horizontal=True)
    h = st.slider("Horizonte de pronóstico", 3, 60, 12)
    hold = st.slider("Periodos de validación (hold-out)", 0, min(36, len(s) // 3), 12)
    if meth == "SARIMA":
        o = st.columns(6)
        p_, d_, q_ = [o[i].number_input(l, 0, 5, v, key=f"o{l}") for i, (l, v) in enumerate([("p", 1), ("d", 1), ("q", 1)])]
        P_, D_, Q_ = [o[3 + i].number_input(l, 0, 3, v, key=f"s{l}") for i, (l, v) in enumerate([("P", 0), ("D", 1), ("Q", 1)])]
    if st.button("Ajustar y pronosticar", type="primary"):
        train = s.iloc[:-hold] if hold else s
        try:
            def fit(y):
                if meth == "SARIMA":
                    return SARIMAX(y, order=(p_, d_, q_), seasonal_order=(P_, D_, Q_, int(period)), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                return ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=int(period)).fit()

            def forecast(res, n):
                if meth == "SARIMA":
                    fc = res.get_forecast(n)
                    return fc.predicted_mean, fc.conf_int()
                return res.forecast(n), None

            msg = ""
            if hold:
                pred, _ = forecast(fit(train), hold)
                err = s.iloc[-hold:] - pred.to_numpy()
                msg = f"Validación hold-out ({hold}): RMSE = {np.sqrt((err ** 2).mean()):,.4g}, MAPE = {(err.abs() / s.iloc[-hold:].abs()).mean():.2%}"
            res = fit(s)
            mean, ci = forecast(res, h)
            fig = go.Figure([go.Scatter(x=s.index, y=s, name="observado"), go.Scatter(x=mean.index, y=mean, name="pronóstico")])
            if ci is not None:
                fig.add_trace(go.Scatter(x=list(ci.index) + list(ci.index[::-1]), y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
                                         fill="toself", opacity=.2, line=dict(width=0), name="IC 95%"))
            fig.update_layout(title=f"Pronóstico {meth}")
            st.session_state["ts_fc"] = (fig, msg, mean)
        except Exception as e:
            st.error(f"No se pudo ajustar el modelo: {e}")
    if "ts_fc" in st.session_state:
        fig, msg, mean = st.session_state["ts_fc"]
        if msg:
            st.info(msg)
        ui.show_fig(fig, "Pronóstico de serie de tiempo", "ts_fc")
        st.download_button("⬇️ Descargar pronóstico (CSV)", mean.rename("pronostico").to_csv().encode(), "pronostico.csv")
