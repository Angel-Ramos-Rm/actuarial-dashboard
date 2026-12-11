import html

import streamlit as st

from utils import ui

ui.setup("Reporte", "🧾", "Reúne gráficas y tablas que añadiste y descárgalas en un solo archivo")
ui.init_state()
rep = st.session_state.report
name = st.session_state.df_name or "—"
if not rep:
    st.info("Aún no hay elementos. En cada módulo usa **➕ Añadir al reporte** debajo de las gráficas y tablas.")
    st.stop()

title = st.text_input("Título del reporte", "Reporte de análisis")
author = st.text_input("Autor", "")
for i, item in enumerate(rep):
    c1, c2 = st.columns([8, 1])
    c1.markdown(f"**{i + 1}. {item['title']}**")
    if c2.button("🗑️", key=f"del{i}"):
        rep.pop(i)
        st.rerun()

css = "body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}h1{border-bottom:3px solid #1f77b4}" \
      "h2{margin-top:2rem;color:#1f77b4}table{border-collapse:collapse;font-size:.85rem}td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}" \
      "th{background:#f0f4f8}.meta{color:#666}@media print{h2{page-break-before:auto}}"
body = "".join(f"<h2>{i + 1}. {html.escape(it['title'])}</h2>{it['html']}" for i, it in enumerate(rep))
doc = (f"<!doctype html><html lang='es'><meta charset='utf-8'><title>{html.escape(title)}</title>"
       f"<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>{css}</style>"
       f"<h1>{html.escape(title)}</h1><p class='meta'>Dataset: {html.escape(str(name))}"
       f"{' · Autor: ' + html.escape(author) if author else ''}</p>{body}</html>")
st.download_button("⬇️ Descargar reporte HTML", doc.encode("utf-8"), "reporte.html", "text/html", type="primary")
st.caption("Para PDF: abre el HTML en el navegador → Imprimir → Guardar como PDF. Las gráficas son interactivas (requiere internet para cargar Plotly).")
if st.button("Vaciar reporte"):
    st.session_state.report = []
    st.rerun()
