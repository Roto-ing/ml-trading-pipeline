# Este archivo: pruebas de la pagina de busqueda de senal.
"""Página de búsqueda de señal: mensaje de no-edge, nunca verde sin VALIDATED, y esquema de las tablas BI alpha."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend" / "pages" / "4_Busqueda_de_Senal.py"
NO_EDGE = "Sin edge neto validado. El sistema continúa investigando y no abre operaciones."


def _run(reports: Path, monkeypatch):
    monkeypatch.setenv("ML_TRADING_REPORTS_DIR", str(reports))
    at = AppTest.from_file(str(PAGE), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    return at, " ".join(m.value for m in at.markdown)


def test_alpha_page_without_run_shows_command(tmp_path, monkeypatch):
    _, html = _run(tmp_path / "reports", monkeypatch)
    assert "ml_trading_pipeline.alpha_research" in html


@pytest.mark.skipif(not (ROOT / "reports" / "ALPHA_LATEST.json").exists(), reason="no hay corrida alpha local")
def test_alpha_page_abstain_message_and_never_green(monkeypatch):
    latest = json.loads((ROOT / "reports" / "ALPHA_LATEST.json").read_text(encoding="utf-8"))
    if latest["state"] == "VALIDATED":
        pytest.skip("la corrida local está VALIDATED; este test cubre el estado sin edge")
    _, html = _run(ROOT / "reports", monkeypatch)
    assert NO_EDGE in html
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert "mt-chip gain" not in body and "mt-banner gain" not in body and "color:var(--mt-emerald)" not in body
    assert "rentable" not in body.lower()


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "bi" / "fact_alpha_experiments.csv").exists(), reason="sin tablas BI alpha")
def test_alpha_bi_tables_are_consistent():
    bi = ROOT / "data" / "processed" / "bi"
    exp = pd.read_csv(bi / "fact_alpha_experiments.csv")
    kpi = pd.read_csv(bi / "fact_alpha_kpi.csv")
    assert exp["experiment_id"].is_unique and len(exp) > 0
    assert {"horizon", "tp_atr", "sl_atr", "target", "model", "feature_set", "decision", "oos_expectancy_r"} <= set(exp.columns)
    assert set(exp["decision"]) <= {"VALIDATED_DEV", "REJECTED", "ABSTAIN", "VALIDATED"}
    assert len(kpi) >= 3
    folds = pd.read_csv(bi / "fact_alpha_folds.csv")
    assert set(folds["experiment_id"]) <= set(exp["experiment_id"])
