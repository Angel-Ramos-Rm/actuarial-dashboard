"""Carga de datos, datasets de ejemplo y utilidades de limpieza."""
from __future__ import annotations

import io
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

REGIONES = ["Centro", "Norte", "Sur", "Occidente", "Bajío"]
VEHICULOS = ["Sedán", "SUV", "Pickup", "Compacto"]


# --------------------------------------------------------------------------
# Datasets de ejemplo
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def sample_polizas(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    edad = rng.integers(18, 76, n)
    sexo = rng.choice(["F", "M"], n)
    region = rng.choice(REGIONES, n, p=[.3, .2, .15, .15, .2])
    veh = rng.choice(VEHICULOS, n, p=[.35, .3, .15, .2])
    valor = np.round(rng.lognormal(12.6, .35, n), -2)
    antig = rng.integers(0, 15, n)
    expo = np.round(rng.uniform(.1, 1, n), 2)
    ag = rng.integers(0, 60, n)
    efecto_ag = rng.normal(0, .25, 60)
    lam = 0.08 * np.exp(
        -0.015 * (edad - 18) * (edad < 45) + 0.012 * (edad - 60) * (edad > 60)
        + .25 * (veh == "Pickup") + .15 * (region == "Norte") - .03 * antig + efecto_ag[ag]
    )
    nsin = rng.poisson(lam * expo * 3)
    mu = 9.2 + 0.1 * (veh == "SUV") + 0.2 * (veh == "Pickup")
    monto = np.array([rng.lognormal(m, 1.0, k).sum() if k else 0.0 for k, m in zip(nsin, mu)])
    return pd.DataFrame({
        "id_poliza": np.arange(1, n + 1),
        "agente": [f"AG-{a:02d}" for a in ag],
        "region": region, "sexo": sexo, "tipo_vehiculo": veh,
        "edad_conductor": edad, "valor_vehiculo": valor, "antiguedad_vehiculo": antig,
        "exposicion": expo, "num_siniestros": nsin,
        "monto_total": np.round(monto, 2), "hubo_siniestro": (nsin > 0).astype(int),
    })


@st.cache_data(show_spinner=False)
def sample_severidad(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.lognormal(9, .8, n)
    tail = rng.random(n) < .08
    x[tail] = 20000 * (1 + rng.pareto(2.2, tail.sum()))
    return pd.DataFrame({
        "monto": np.round(x, 2),
        "cobertura": rng.choice(["Daños materiales", "Responsabilidad civil", "Robo"], n, p=[.5, .3, .2]),
        "anio": rng.integers(2019, 2025, n),
    })


@st.cache_data(show_spinner=False)
def sample_triangulo(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 10
    f = np.array([2.2, 1.5, 1.25, 1.12, 1.07, 1.04, 1.02, 1.01, 1.005])
    to_ult = np.append(np.cumprod(f[::-1])[::-1], 1.0)
    base = rng.uniform(.9e6, 1.3e6, n) * 1.05 ** np.arange(n)
    rows = []
    for i in range(n):
        for j in range(n - i):
            rows.append((2015 + i, j, round(base[i] / to_ult[j] * rng.lognormal(0, .03), 2)))
    return pd.DataFrame(rows, columns=["origen", "desarrollo", "pagos_acumulados"])


@st.cache_data(show_spinner=False)
def sample_supervivencia(n: int = 1200, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    grupo = rng.choice(["Plan A", "Plan B"], n)
    edad = rng.integers(30, 80, n)
    fum = rng.choice([0, 1], n, p=[.7, .3])
    scale = 60 * np.exp(-0.02 * (edad - 50) - .5 * fum + .3 * (grupo == "Plan B"))
    t = scale * rng.weibull(1.5, n)
    cens = rng.uniform(5, 80, n)
    return pd.DataFrame({
        "tiempo": np.round(np.minimum(t, cens), 2), "evento": (t <= cens).astype(int),
        "grupo": grupo, "edad": edad, "fumador": fum,
    })


@st.cache_data(show_spinner=False)
def sample_serie(n: int = 120, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    primas = 100 + .8 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, n)
    sin = rng.poisson(40 + .2 * t + 6 * np.cos(2 * np.pi * t / 12))
    return pd.DataFrame({"fecha": pd.date_range("2014-01-01", periods=n, freq="MS"),
                         "primas": np.round(primas, 2), "siniestros": sin})


@st.cache_data(show_spinner=False)
def sample_markov(n: int = 1500, T: int = 9, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    S = ["A", "B", "C", "D"]
    P = np.array([[.90, .07, .025, .005], [.08, .82, .08, .02], [.03, .12, .75, .10], [0, 0, 0, 1]])
    rows = []
    for i in range(n):
        s = rng.choice(4, p=[.5, .3, .2, 0])
        for t in range(T):
            rows.append((i, t, S[s]))
            s = rng.choice(4, p=P[s])
    return pd.DataFrame(rows, columns=["id", "periodo", "estado"])


SAMPLES = {
    "Pólizas de auto (frecuencia/severidad)": sample_polizas,
    "Siniestros individuales (cola pesada)": sample_severidad,
    "Triángulo de siniestros (Chain-Ladder)": sample_triangulo,
    "Supervivencia (tiempo y evento)": sample_supervivencia,
    "Serie de tiempo mensual": sample_serie,
    "Estados de crédito (Markov)": sample_markov,
}
DEFAULT_SAMPLE = "Pólizas de auto (frecuencia/severidad)"


# --------------------------------------------------------------------------
# Lectura de archivos y bases de datos
# --------------------------------------------------------------------------
def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    if name.endswith(".json"):
        return pd.read_json(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    raw = file.getvalue()
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el archivo (codificación desconocida).")


def _check_select(query: str):
    if not query.strip().lower().startswith(("select", "with")):
        raise ValueError("Solo se permiten consultas SELECT / WITH.")


def sqlite_tables(raw: bytes) -> list[str]:
    import sqlite3
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        f.write(raw)
        path = f.name
    try:
        con = sqlite3.connect(path)
        t = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)["name"].tolist()
        con.close()
        return t
    finally:
        os.unlink(path)


def read_sqlite(raw: bytes, query: str) -> pd.DataFrame:
    import sqlite3
    _check_select(query)
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        f.write(raw)
        path = f.name
    try:
        con = sqlite3.connect(path)
        df = pd.read_sql(query, con)
        con.close()
        return df
    finally:
        os.unlink(path)


def read_sql_url(url: str, query: str) -> pd.DataFrame:
    from sqlalchemy import create_engine, text
    _check_select(query)
    eng = create_engine(url)
    with eng.connect() as con:
        return pd.read_sql(text(query), con)


# --------------------------------------------------------------------------
# Limpieza
# --------------------------------------------------------------------------
def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "nulos": df.isna().sum(),
        "% nulos": (df.isna().mean() * 100).round(2),
        "únicos": df.nunique(),
    })


def outlier_mask(s: pd.Series, method: str = "IQR", k: float = 1.5) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if method == "IQR":
        q1, q3 = s.quantile(.25), s.quantile(.75)
        i = q3 - q1
        return (s < q1 - k * i) | (s > q3 + k * i)
    sd = s.std()
    if not sd or np.isnan(sd):
        return pd.Series(False, index=s.index)
    return ((s - s.mean()) / sd).abs() > k


def suggest_analyses(df: pd.DataFrame) -> list[str]:
    tips = []
    nums = df.select_dtypes("number").columns.tolist()
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    cats = [c for c in df.columns if c not in nums and c not in dates]
    low = [c.lower() for c in df.columns]
    if dates:
        tips.append(f"📅 Hay columna de fecha (**{dates[0]}**) → *Series de tiempo*.")
    for c in nums:
        s = df[c].dropna()
        if len(s) > 50 and (s > 0).all() and s.skew() > 1 and s.nunique() > 50:
            tips.append(f"💰 **{c}** es positiva y asimétrica → *Distribuciones*, *Riesgo/VaR* y *Monte Carlo* (severidad).")
            break
    for c in nums:
        s = df[c].dropna()
        if len(s) and (s % 1 == 0).all() and s.min() >= 0 and s.max() < 30 and 2 < s.nunique() < 15:
            tips.append(f"🔢 **{c}** parece un conteo → frecuencia Poisson/Binomial Negativa y *GLM*.")
            break
    for c in df.columns:
        if df[c].nunique() == 2 and c not in dates:
            tips.append(f"🎯 **{c}** es binaria → candidata a objetivo de *clasificación* (ML supervisado).")
            break
    if any(k in low for k in ("tiempo", "duracion", "duración")) and any(k in low for k in ("evento", "censura")):
        tips.append("⏳ Hay tiempo + evento → *Supervivencia* (Kaplan-Meier, Cox).")
    if "origen" in low and "desarrollo" in low:
        tips.append("🔺 Columnas origen/desarrollo → *Chain-Ladder*.")
    if "estado" in low and "id" in low:
        tips.append("🔁 Columnas id/estado → *Cadenas de Markov*.")
    if cats and nums:
        tips.append("🏷️ Hay variables categóricas → ANOVA/chi² en *EDA*, *Credibilidad* por grupo y *GLM*.")
    if len(nums) >= 3:
        tips.append("🧩 Varias numéricas → *Correlación*, *PCA/Clustering*, *Anomalías* y *TDA*.")
    if len(nums) >= 2:
        tips.append("🔗 Dos numéricas con dependencia → *Cópulas*.")
    return tips
