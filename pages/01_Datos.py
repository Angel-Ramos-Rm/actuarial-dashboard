import numpy as np
import pandas as pd
import streamlit as st

from utils import data as D
from utils import ui

ui.setup("Datos", "📂", "Carga, limpieza y sugerencias automáticas de análisis")
ui.init_state()
tab_load, tab_clean, tab_sess = st.tabs(["Cargar", "Limpiar", "Sesión"])

with tab_load:
    src = st.radio(
        "Origen",
        [
            "Dataset de ejemplo",
            "Archivo (CSV / Excel / JSON / Parquet)",
            "Base SQLite",
            "Base SQL (URL SQLAlchemy)",
        ],
        horizontal=True,
    )
    if src == "Dataset de ejemplo":
        name = st.selectbox("Ejemplo", list(D.SAMPLES))
        if st.button("Cargar ejemplo", type="primary"):
            ui.set_dataset(D.SAMPLES[name](), name)
            st.rerun()
    elif src.startswith("Archivo"):
        f = st.file_uploader(
            "Sube tu archivo", type=["csv", "txt", "xlsx", "xls", "json", "parquet"]
        )
        if f is not None:
            try:
                df_up = D.read_upload(f)
                st.success(f"Leído: {df_up.shape[0]:,} × {df_up.shape[1]}")
                if st.button("Usar este archivo", type="primary"):
                    ui.set_dataset(df_up, f.name)
                    st.rerun()
            except Exception as e:
                st.error(f"No se pudo leer el archivo: {e}")
    elif src == "Base SQLite":
        f = st.file_uploader(
            "Sube un archivo .db / .sqlite", type=["db", "sqlite", "sqlite3"]
        )
        if f is not None:
            raw = f.getvalue()
            tables = D.sqlite_tables(raw)
            st.write("Tablas:", ", ".join(tables) or "(ninguna)")
            q = st.text_area(
                "Consulta SELECT",
                f"SELECT * FROM {tables[0]} LIMIT 5000" if tables else "SELECT 1",
            )
            if st.button("Ejecutar y usar", type="primary"):
                try:
                    ui.set_dataset(D.read_sqlite(raw, q), f"{f.name} · consulta")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
    else:
        st.caption(
            "Ejemplos: `mysql+pymysql://user:pass@host/db`, `postgresql+psycopg2://...` (instala el driver correspondiente)."
        )
        url = st.text_input("URL de conexión", type="password")
        q = st.text_area("Consulta SELECT", "SELECT * FROM tabla LIMIT 5000")
        if st.button("Conectar y ejecutar", type="primary") and url:
            try:
                ui.set_dataset(D.read_sql_url(url, q), "consulta SQL")
                st.rerun()
            except Exception as e:
                st.error(str(e))

df = ui.require_data()

st.subheader("Vista previa")
st.dataframe(df.head(200), width="stretch")
st.markdown("#### 💡 Sugerencias automáticas")
tips = D.suggest_analyses(df)
for t in tips or [
    "Sube datos con variables numéricas/categóricas para recibir sugerencias."
]:
    st.markdown(f"- {t}")

with tab_clean:
    st.markdown("**Calidad de datos**")
    st.dataframe(D.quality_table(df), width="stretch")
    st.caption(f"Filas duplicadas: **{int(df.duplicated().sum())}**")
    a, b = st.columns(2)

    with a:
        st.markdown("##### Duplicados y columnas")
        if st.button("Eliminar duplicados"):
            st.session_state.df = df.drop_duplicates().reset_index(drop=True)
            st.rerun()
        drop = st.multiselect("Eliminar columnas", df.columns)
        if drop and st.button("Eliminar columnas seleccionadas"):
            st.session_state.df = df.drop(columns=drop)
            st.rerun()

        st.markdown("##### Cambiar tipo")
        c = st.selectbox("Columna", df.columns, key="tcol")
        to = st.selectbox("Convertir a", ["numérico", "texto", "categoría", "fecha"])
        if st.button("Convertir"):
            new = df.copy()
            if to == "numérico":
                new[c] = pd.to_numeric(new[c], errors="coerce")
            elif to == "texto":
                new[c] = new[c].astype(str)
            elif to == "categoría":
                new[c] = new[c].astype("category")
            else:
                new[c] = pd.to_datetime(new[c], errors="coerce")
            st.session_state.df = new
            st.rerun()

    with b:
        st.markdown("##### Valores nulos")
        cols = st.multiselect(
            "Columnas", df.columns[df.isna().any()].tolist(), key="nacols"
        )
        method = st.selectbox(
            "Método",
            [
                "Eliminar filas",
                "Media",
                "Mediana",
                "Moda",
                "Constante",
                "Propagar hacia adelante",
            ],
        )
        const = st.text_input("Constante", "0") if method == "Constante" else None
        if cols and st.button("Aplicar a nulos"):
            new = df.copy()
            if method == "Eliminar filas":
                new = new.dropna(subset=cols)
            for c in cols:
                if method == "Media" and pd.api.types.is_numeric_dtype(new[c]):
                    new[c] = new[c].fillna(new[c].mean())
                elif method == "Mediana" and pd.api.types.is_numeric_dtype(new[c]):
                    new[c] = new[c].fillna(new[c].median())
                elif method == "Moda":
                    new[c] = new[c].fillna(new[c].mode().iloc[0])
                elif method == "Constante":
                    new[c] = new[c].fillna(
                        float(const) if pd.api.types.is_numeric_dtype(new[c]) else const
                    )
                elif method == "Propagar hacia adelante":
                    new[c] = new[c].ffill()
            st.session_state.df = new.reset_index(drop=True)
            st.rerun()

        st.markdown("##### Outliers")
        nums = ui.num_cols(df)
        if nums:
            oc = st.selectbox("Variable", nums, key="ocol")
            om = st.radio("Método", ["IQR", "z-score"], horizontal=True)
            k = st.slider("Umbral", 1.0, 5.0, 1.5 if om == "IQR" else 3.0, 0.1)
            mask = D.outlier_mask(df[oc], om, k)
            st.caption(
                f"Outliers detectados: **{int(mask.sum())}** ({mask.mean():.1%})"
            )
            act = st.radio(
                "Acción",
                ["Eliminar filas", "Winsorizar (recortar a los límites)"],
                horizontal=True,
            )
            if mask.any() and st.button("Aplicar a outliers"):
                new = df.copy()
                if act.startswith("Eliminar"):
                    new = new[~mask].reset_index(drop=True)
                else:
                    s = df[oc]
                    if om == "IQR":
                        q1, q3 = s.quantile(0.25), s.quantile(0.75)
                        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
                    else:
                        lo, hi = s.mean() - k * s.std(), s.mean() + k * s.std()
                    new[oc] = s.clip(lo, hi)
                st.session_state.df = new
                st.rerun()

    st.divider()
    if st.button("↩️ Restaurar dataset original"):
        st.session_state.df = st.session_state.df_orig.copy()
        st.rerun()
    st.download_button(
        "⬇️ Descargar dataset limpio (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        "dataset_limpio.csv",
        "text/csv",
    )

with tab_sess:
    st.caption(
        "Guarda tu dataset actual y el reporte en un archivo JSON para continuar después."
    )
    st.download_button(
        "💾 Guardar sesión",
        ui.session_to_json(),
        "sesion_dashboard.json",
        "application/json",
    )
    up = st.file_uploader("Cargar sesión (.json)", type=["json"], key="sess")
    if up is not None and st.button("Restaurar sesión"):
        try:
            ui.session_from_json(up.getvalue().decode("utf-8"))
            st.rerun()
        except Exception as e:
            st.error(f"Archivo de sesión inválido: {e}")
