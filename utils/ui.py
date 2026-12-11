"""Helpers de interfaz compartidos por todas las páginas."""
from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from . import data as D


def setup(title: str, icon: str = "📊", subtitle: str | None = None):
    st.set_page_config(page_title=f"{title} · Actuarial Dashboard", page_icon=icon, layout="wide")
    init_state()
    st.title(f"{icon} {title}")
    if subtitle:
        st.caption(subtitle)


def init_state():
    for k, v in {"df": None, "df_orig": None, "df_name": None, "report": []}.items():
        st.session_state.setdefault(k, v)


def set_dataset(df: pd.DataFrame, name: str):
    st.session_state.df = df.copy()
    st.session_state.df_orig = df.copy()
    st.session_state.df_name = name


def require_data() -> pd.DataFrame:
    init_state()
    if st.session_state.df is None:
        set_dataset(D.SAMPLES[D.DEFAULT_SAMPLE](), D.DEFAULT_SAMPLE)
    df = st.session_state.df
    with st.sidebar:
        st.markdown("### Dataset activo")
        st.write(f"**{st.session_state.df_name}**")
        st.caption(f"{df.shape[0]:,} filas × {df.shape[1]} columnas")
    return df


def offer_sample(name: str, msg: str):
    """Si el dataset activo no es el ejemplo adecuado, ofrece cargarlo."""
    if st.session_state.get("df_name") != name:
        st.info(msg)
        if st.button(f"Cargar ejemplo: {name}", key=f"load_{name}"):
            set_dataset(D.SAMPLES[name](), name)
            st.rerun()


def num_cols(df): return df.select_dtypes("number").columns.tolist()


def date_cols(df): return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def cat_cols(df):
    return [c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]


def cat_like(df, max_unique: int = 15):
    """Categóricas + numéricas con pocos valores distintos."""
    extra = [c for c in num_cols(df) if df[c].nunique() <= max_unique]
    return cat_cols(df) + extra


# ---- Reporte -------------------------------------------------------------
def _report_btn(title: str, html: str, key: str):
    if st.button("➕ Añadir al reporte", key=f"rep_{key}"):
        st.session_state.report.append({"title": title, "html": html})
        st.toast(f"Añadido al reporte: {title}")


def show_fig(fig, title: str, key: str):
    st.plotly_chart(fig, width="stretch", key=f"fig_{key}")
    _report_btn(title, fig.to_html(full_html=False, include_plotlyjs=False), key)


def show_df(df: pd.DataFrame, title: str, key: str, index: bool = True):
    st.dataframe(df, width="stretch", hide_index=not index)
    _report_btn(title, df.to_html(border=0, classes="tbl", index=index), key)


def add_text(title: str, text: str, key: str):
    _report_btn(title, "<p>" + text.replace("\n", "<br>") + "</p>", key)


# ---- Sesión --------------------------------------------------------------
def session_to_json() -> str:
    s = st.session_state
    return json.dumps({
        "name": s.df_name,
        "df": s.df.to_json(orient="split", date_format="iso"),
        "report": s.report,
    })


def session_from_json(txt: str):
    obj = json.loads(txt)
    df = pd.read_json(io.StringIO(obj["df"]), orient="split")
    set_dataset(df, obj.get("name") or "sesión cargada")
    st.session_state.report = obj.get("report", [])
