import streamlit as st

from utils import ui

st.set_page_config(page_title="Actuarial Dashboard", page_icon="📊", layout="wide")
ui.init_state()

st.title("📊 Actuarial Dashboard")
st.markdown(
    "Plataforma en **Streamlit** para analizar datos con estadística, *machine learning* y "
    "técnicas de **ciencia actuarial**. Sube tu archivo (o usa un dataset de ejemplo) y navega por los "
    "módulos del menú lateral."
)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("1 · Datos y estadística")
    st.markdown("- **Datos**: CSV/Excel/SQL, limpieza, sugerencias automáticas\n"
                "- **EDA** y pruebas de hipótesis\n- **Correlación** y **regresión** OLS")
with c2:
    st.subheader("2 · Ciencia de datos")
    st.markdown("- **ML supervisado** (RF, GB, XGBoost, …) + AutoML\n- **PCA y clustering**\n"
                "- **Anomalías** y **TDA** (homología persistente)\n- **Series de tiempo**")
with c3:
    st.subheader("3 · Actuarial")
    st.markdown("- Distribuciones, **VaR/TVaR**, EVT, **Monte Carlo**\n- **Cópulas** y **GLM** de tarificación\n"
                "- **Ruina**, **credibilidad**, **Chain-Ladder**\n- **Markov**, **supervivencia** y tablas de vida")

st.divider()
st.page_link("pages/01_Datos.py", label="Empezar: cargar datos →", icon="📂")
if st.session_state.df is not None:
    st.success(f"Dataset activo: **{st.session_state.df_name}** "
               f"({st.session_state.df.shape[0]:,} × {st.session_state.df.shape[1]})")
else:
    st.info("Aún no hay datos: al abrir cualquier módulo se cargará un dataset de ejemplo de pólizas de auto.")
st.caption("Consejo: cada gráfica y tabla tiene un botón «Añadir al reporte»; al final descarga todo en la página *Reporte*.")
