import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.neighbors import KernelDensity

from utils import actuarial as A
from utils import ui

ui.setup("Distribuciones y KDE", "📐", "Ajuste de severidad y frecuencia, QQ-plot, AIC/BIC y estimación de densidad por kernel")
df = ui.require_data()
nums = ui.num_cols(df)
if not nums:
    st.warning("No hay variables numéricas.")
    st.stop()

t_sev, t_kde, t_freq = st.tabs(["Severidad", "KDE", "Frecuencia"])

with t_sev:
    default = "monto" if "monto" in nums else ("monto_total" if "monto_total" in nums else nums[0])
    col = st.selectbox("Variable de severidad (valores > 0)", nums, index=nums.index(default), key="sevcol")
    x = df[col].dropna()
    x = x[x > 0].to_numpy()
    if len(x) < 30:
        st.warning("Muy pocos valores positivos para ajustar.")
    else:
        labels = st.multiselect("Distribuciones candidatas", list(A.SEV_DISTS), default=list(A.SEV_DISTS))
        tab, fits = A.fit_severity(x, labels)
        if tab.empty:
            st.error("No se pudo ajustar ninguna distribución.")
        else:
            ui.show_df(tab, "Ajuste de distribuciones de severidad", "dist_tab", index=False)
            st.success(f"Mejor por AIC: **{tab.loc[0, 'distribución']}** · mejor por BIC: **{tab.sort_values('BIC').iloc[0]['distribución']}**")
            c1, c2 = st.columns(2)
            logx = c1.checkbox("Eje X logarítmico", key="dlog")
            show = c2.multiselect("Superponer", list(fits), default=list(fits)[:3])
            grid = np.logspace(np.log10(x.min()), np.log10(np.quantile(x, .995)), 300) if logx else np.linspace(0, np.quantile(x, .995), 300)
            fig = go.Figure(go.Histogram(x=x, histnorm="probability density", nbinsx=80, name="datos", opacity=.5))
            for lb in show:
                nm, pr = fits[lb]
                fig.add_trace(go.Scatter(x=grid, y=getattr(stats, nm).pdf(grid, *pr), mode="lines", name=lb))
            fig.update_layout(title="Histograma y densidades ajustadas")
            if logx:
                fig.update_xaxes(type="log")
            else:
                fig.update_xaxes(range=[0, grid.max()])
            ui.show_fig(fig, "Densidades ajustadas", "dist_pdf")
            qlab = st.selectbox("QQ-plot de", list(fits), key="qqsel")
            nm, pr = fits[qlab]
            xs = np.sort(x)
            th = getattr(stats, nm).ppf((np.arange(1, len(xs) + 1) - .5) / len(xs), *pr)
            q = go.Figure([go.Scatter(x=th, y=xs, mode="markers", name="datos"),
                           go.Scatter(x=[th.min(), th.max()], y=[th.min(), th.max()], mode="lines", name="y = x")])
            q.update_layout(title=f"QQ-plot — {qlab}", xaxis_title="Cuantiles teóricos", yaxis_title="Cuantiles empíricos")
            ui.show_fig(q, f"QQ-plot {qlab}", "dist_qq")
            st.session_state["sev_fits"] = (col, fits)

with t_kde:
    col = st.selectbox("Variable", nums, key="kdecol")
    s = df[col].dropna().to_numpy()
    if len(s) > 20000:
        s = np.random.default_rng(0).choice(s, 20000, replace=False)
    if len(s) < 5 or s.std() == 0:
        st.warning("Datos insuficientes o constantes.")
    else:
        silverman = 0.9 * min(s.std(), stats.iqr(s) / 1.34) * len(s) ** (-1 / 5)
        c1, c2 = st.columns(2)
        bw = c1.slider("Ancho de banda (h)", float(silverman / 10), float(silverman * 5), float(silverman), float(silverman / 50), format="%.4g")
        kern = c2.selectbox("Kernel", ["gaussian", "epanechnikov", "tophat", "exponential"])
        c1.caption(f"Regla de Silverman: h = {silverman:.4g}")
        grid = np.linspace(s.min(), s.max(), 500)
        dens = np.exp(KernelDensity(bandwidth=bw, kernel=kern).fit(s[:, None]).score_samples(grid[:, None]))
        fig = go.Figure([go.Histogram(x=s, histnorm="probability density", nbinsx=60, opacity=.4, name="histograma"),
                         go.Scatter(x=grid, y=dens, mode="lines", name=f"KDE (h={bw:.3g})")])
        ui.show_fig(fig, f"KDE de {col}", "kde")
        peaks = grid[1:-1][(dens[1:-1] > dens[:-2]) & (dens[1:-1] > dens[2:])]
        st.caption(f"Modas locales detectadas: {', '.join(f'{p:,.4g}' for p in peaks[:8]) or 'ninguna'}")

with t_freq:
    cnt = [c for c in nums if (df[c].dropna() % 1 == 0).all() and df[c].min() >= 0 and df[c].max() < 200]
    if not cnt:
        st.info("No se detectaron columnas de conteo (enteros ≥ 0).")
    else:
        col = st.selectbox("Variable de conteo", cnt, index=cnt.index("num_siniestros") if "num_siniestros" in cnt else 0)
        k = df[col].dropna().astype(int).to_numpy()
        m, v = k.mean(), k.var(ddof=1)
        st.metric("Índice de dispersión (var/media)", f"{v / m:.3f}" if m > 0 else "—")
        st.caption("≈1 → Poisson; >1 → sobredispersión (Binomial Negativa); <1 → subdispersión (Binomial).")
        ks_ = np.arange(0, k.max() + 1)
        obs = np.bincount(k, minlength=len(ks_)) / len(k)
        rows, pmfs = [], {"Poisson": stats.poisson.pmf(ks_, m)}
        ll = lambda p: float(np.sum(np.log(np.clip(p[k], 1e-300, None))))
        rows.append(("Poisson", 1, ll(pmfs["Poisson"])))
        if v > m:
            r = m ** 2 / (v - m)
            pmfs["Binomial Negativa"] = stats.nbinom.pmf(ks_, r, r / (r + m))
            rows.append(("Binomial Negativa", 2, ll(pmfs["Binomial Negativa"])))
        n_ = max(int(k.max()), 1)
        pmfs["Binomial"] = stats.binom.pmf(ks_, n_, min(m / n_, 1))
        rows.append(("Binomial", 2, ll(pmfs["Binomial"])))
        tab = pd.DataFrame(rows, columns=["distribución", "parámetros", "log-verosimilitud"])
        tab["AIC"] = 2 * tab["parámetros"] - 2 * tab["log-verosimilitud"]
        tab["BIC"] = tab["parámetros"] * np.log(len(k)) - 2 * tab["log-verosimilitud"]
        ui.show_df(tab.sort_values("AIC"), "Ajuste de frecuencia", "freq_tab", index=False)
        fig = go.Figure([go.Bar(x=ks_, y=obs, name="observado")] + [go.Scatter(x=ks_, y=p, mode="lines+markers", name=nm) for nm, p in pmfs.items()])
        fig.update_layout(title="Frecuencia observada vs ajustada", xaxis_title=col)
        ui.show_fig(fig, "Frecuencia observada vs ajustada", "freq_bar")
