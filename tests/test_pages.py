"""Smoke tests: cada página debe ejecutarse sin excepciones con su dataset de ejemplo."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from utils import data as D

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p.name for p in (ROOT / "pages").glob("*.py"))
SAMPLE_FOR = {
    "12_Chain_Ladder.py": "Triángulo de siniestros (Chain-Ladder)",
    "13_Markov.py": "Estados de crédito (Markov)",
    "14_Supervivencia.py": "Supervivencia (tiempo y evento)",
    "15_Series_Tiempo.py": "Serie de tiempo mensual",
}


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=120)
    name = SAMPLE_FOR.get(page, D.DEFAULT_SAMPLE)
    at.session_state["df"] = D.SAMPLES[name]()
    at.session_state["df_orig"] = D.SAMPLES[name]()
    at.session_state["df_name"] = name
    at.session_state["report"] = []
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_home():
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not at.exception
