import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import actuarial as A
from utils import ui

ui.setup("Chain-Ladder", "🔺", "Reservas de siniestros no vida con triángulos de desarrollo y error de Mack")
df = ui.require_data()
ui.offer_sample("Triángulo de siniestros (Chain-Ladder)", "Este módulo espera un triángulo en formato largo (origen, desarrollo, monto).")

cols = list(df.columns)
c1, c2, c3, c4 = st.columns(4)
o = c1.selectbox("Año de origen", cols, index=cols.index("origen") if "origen" in cols else 0)
dv = c2.selectbox("Periodo de desarrollo", cols, index=cols.index("desarrollo") if "desarrollo" in cols else min(1, len(cols) - 1))
nums = ui.num_cols(df)
v = c3.selectbox("Monto", nums, index=nums.index("pagos_acumulados") if "pagos_acumulados" in nums else 0)
inc = c4.checkbox("Los montos son incrementales")
tail = st.number_input("Factor de cola", 1.0, 2.0, 1.0, .005)

try:
    tri = A.triangle_from_long(df, o, dv, v, inc)
    if tri.shape[0] < 3 or tri.shape[1] < 3:
        raise ValueError("El triángulo debe tener al menos 3 orígenes y 3 periodos de desarrollo.")
    r = A.chain_ladder(tri.to_numpy(), tail)
except Exception as e:
    st.error(f"No se pudo construir el triángulo: {e}")
    st.stop()

st.markdown("**Triángulo acumulado**")
ui.show_df(tri.round(0), "Triángulo acumulado", "cl_tri")
ui.show_fig(px.imshow(tri, text_auto=".3s", color_continuous_scale="Blues", aspect="auto", title="Mapa de calor del triángulo"),
            "Mapa de calor del triángulo", "cl_heat")

f = pd.DataFrame({"factor": r["f"]}, index=[f"{a}→{b}" for a, b in zip(tri.columns[:-1], tri.columns[1:])])
ui.show_df(f.T, "Factores de desarrollo", "cl_f")

res = pd.DataFrame({"último pagado": r["latest"], "ultimate": r["ultimate"], "reserva": r["reserve"], "error est. (Mack)": r["se"]}, index=tri.index)
res["CV"] = res["error est. (Mack)"] / res["reserva"].replace(0, np.nan)
tot = res[["último pagado", "ultimate", "reserva"]].sum()
ui.show_df(res, "Reservas por año de origen", "cl_res")
m = st.columns(3)
m[0].metric("Reserva total", f"{tot['reserva']:,.0f}")
m[1].metric("Ultimate total", f"{tot['ultimate']:,.0f}")
m[2].metric("Σ errores Mack (cota simple)", f"{res['error est. (Mack)'].sum():,.0f}")
st.caption("El error de Mack por origen es válido; el total exacto requiere la covarianza entre orígenes (aquí se muestra la suma como cota superior).")

fig = go.Figure([go.Bar(x=res.index.astype(str), y=res["último pagado"], name="pagado"),
                 go.Bar(x=res.index.astype(str), y=res["reserva"], name="reserva", error_y=dict(type="data", array=res["error est. (Mack)"]))])
fig.update_layout(barmode="stack", title="Pagado + reserva por año de origen")
ui.show_fig(fig, "Pagado + reserva", "cl_bar")

full = pd.DataFrame(r["full"], index=tri.index, columns=tri.columns)
fg = go.Figure()
for idx, row in full.iterrows():
    fg.add_trace(go.Scatter(x=full.columns.astype(str), y=row, mode="lines", name=str(idx)))
fg.update_layout(title="Desarrollo proyectado por año de origen", xaxis_title="Desarrollo", yaxis_title="Acumulado")
ui.show_fig(fg, "Desarrollo proyectado", "cl_dev")
