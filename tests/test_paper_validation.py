# Este archivo: pruebas de las puertas de validacion PAPER.
"""Puertas de validación PAPER: lógica de cada puerta, nunca VALIDATED con RC/SPA desfavorable y la página de auditoría sin verde."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import paper_validation as pv

ROOT = Path(__file__).resolve().parents[1]
NO_EDGE = "Sin edge neto validado. El sistema continúa investigando y no abre operaciones."


def _cand(**kw):
    base = {"variant": "v", "source": "s", "n": 250, "mean_r": 0.08, "ci_lo": 0.01, "pf": 1.25, "pos_folds": 4, "best_fold_share": 0.4, "mean_r_x1_5": 0.03, "max_dd": -0.08}
    base.update(kw)
    return pd.DataFrame([base])


def _vars(psr=0.99, dsr=0.95):
    return pd.DataFrame([{"variant": "v", "psr_vs_0": psr, "dsr_n_eff": dsr}])


def test_a_clean_candidate_passes_all_nine_variant_gates():
    out = pv.apply_gates(_cand(), _vars())
    assert out["gates_passed"].iloc[0] == len(pv.GATES) and bool(out["all_gates"].iloc[0])


@pytest.mark.parametrize("override,failed", [
    ({"n": 99}, "G1_trades>=100"), ({"mean_r": -0.01}, "G2_expectancy>0"), ({"ci_lo": -0.02}, "G3_lcb95>0"), ({"pf": 1.05}, "G4_pf>=1.10"),
    ({"pos_folds": 2}, "G5_pos_folds>=3of4"), ({"best_fold_share": 0.8}, "G6_no_fold>50%"), ({"mean_r_x1_5": -0.01}, "G7_x1.5>0"), ({"max_dd": -0.2}, "G8_dd<=15%"),
])
def test_each_gate_blocks_independently(override, failed):
    out = pv.apply_gates(_cand(**override), _vars())
    assert not bool(out[failed].iloc[0]) and not bool(out["all_gates"].iloc[0])
    assert out["gates_passed"].iloc[0] == len(pv.GATES) - 1


def test_dsr_or_psr_failure_blocks_even_with_great_expectancy():
    assert not bool(pv.apply_gates(_cand(mean_r=0.9), _vars(psr=0.6, dsr=0.0))["all_gates"].iloc[0])
    assert not bool(pv.apply_gates(_cand(), _vars(psr=0.99, dsr=0.5))["all_gates"].iloc[0])


def test_nan_metrics_never_pass():
    out = pv.apply_gates(_cand(pf=np.nan, ci_lo=np.nan, max_dd=np.nan), _vars())
    assert not bool(out["all_gates"].iloc[0])


def test_every_future_hypothesis_row_has_evidence_and_next_step():
    assert len(pv.FUTURE) >= 5
    for row in pv.FUTURE:
        assert len(row) == 4 and all(isinstance(x, str) and x.strip() for x in row)


def test_validated_requires_rc_spa_and_parity_in_the_decision_code():
    src = (ROOT / "src" / "ml_trading_pipeline" / "paper_validation.py").read_text(encoding="utf-8")
    assert 'res["all_gates"] = res["all_gates"] & g10 & parity_ok' in src
    assert "g10 = bool(rc[\"rc_p\"] <= 0.10 and rc[\"spa_p\"] <= 0.10)" in src


@pytest.mark.skipif(not (ROOT / "reports" / "PAPER_VALIDATION_LATEST.json").exists(), reason="sin validación PAPER local")
def test_latest_decision_is_consistent_with_its_evidence():
    p = json.loads((ROOT / "reports" / "PAPER_VALIDATION_LATEST.json").read_text(encoding="utf-8"))
    d = ROOT / "reports" / "paper_validation" / p["run_id"]
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    gates = pd.read_csv(d / "gates_by_variant.csv")
    assert dec["holdout"] == "sealed_not_opened"
    if dec["state"] == "VALIDATED":
        assert dec["variants_passing_all_gates"] >= 1 and dec["rc_p"] <= 0.10 and dec["parity_passed"]
    else:
        assert dec["variants_passing_all_gates"] == 0 and not gates["all_gates"].any()
    assert len(gates) == dec["variants_evaluated"]


@pytest.mark.skipif(not (ROOT / "reports" / "PAPER_VALIDATION_LATEST.json").exists(), reason="sin validación PAPER local")
def test_audit_page_shows_no_edge_and_is_never_green(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    latest = json.loads((ROOT / "reports" / "PAPER_VALIDATION_LATEST.json").read_text(encoding="utf-8"))
    if latest["state"] == "VALIDATED":
        pytest.skip("la corrida local está VALIDATED")
    monkeypatch.setenv("ML_TRADING_REPORTS_DIR", str(ROOT / "reports"))
    monkeypatch.setenv("ML_TRADING_RUNTIME_DIR", str(ROOT / "runtime_does_not_exist"))
    at = AppTest.from_file(str(ROOT / "frontend" / "pages" / "5_Auditoria_Ejecucion.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert NO_EDGE in html
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert "mt-chip gain" not in body and "mt-banner gain" not in body
    assert "rentable" not in body.lower()


def test_audit_page_without_runs_shows_command(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ML_TRADING_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("ML_TRADING_RUNTIME_DIR", str(tmp_path / "runtime"))
    at = AppTest.from_file(str(ROOT / "frontend" / "pages" / "5_Auditoria_Ejecucion.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "ml_trading_pipeline.paper_validation" in " ".join(m.value for m in at.markdown)
