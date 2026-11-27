# Este archivo: pruebas de la pagina de experimentos.
"""Smoke test de la página de experimentos/datos/infraestructura y del esquema BI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ml_trading_pipeline import bi_validation  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "3_Experimentos_Datos_Infra.py"
RUN_ID = "20990101T000000Z"


def _stat(n, exp, lcb=None, pf=0.8, cost=100.0):
    return {"n_trades": n, "win_rate": 0.4, "payoff_ratio": 1.4, "breakeven_win_rate": 0.42, "expectancy_r": exp,
            "expectancy_lcb_r": lcb, "ci": {"expectancy_r": [exp - 0.1, exp + 0.1]}, "profit_factor": pf, "net_pnl": -50.0,
            "gross_pnl": 50.0, "total_cost": cost, "max_drawdown": 0.05}


def _write_reports(root: Path, state: str = "ABSTAIN") -> tuple[Path, Path]:
    reports = root / "reports"
    run = reports / "experiments" / RUN_ID
    run.mkdir(parents=True)
    (reports / "EXPERIMENTS_LATEST.json").write_text(json.dumps({"run_id": RUN_ID}), encoding="utf-8")
    holdout = {"period": {"start": "2026-01-01", "end": "2026-03-01"}, "deployed": {"threshold": None, "variant": "base_rate"},
               "strategy": _stat(0, 0.0, pf=0.0, cost=0.0), "primary_no_ml": _stat(120, -0.12, -0.2),
               "shadow_rejected_candidate": {"holdout": _stat(40, -0.05)}}
    decision = {"state": state, "reason": "motivo de prueba", "dev_state": state, "holdout_passed": False,
                "holdout_failures": ["holdout_expectancy<=0"]}
    summary = {"run_id": RUN_ID, "decision": decision, "holdout": holdout, "chosen": "M15_h8_tp1_sl1_base",
               "chosen_config_hash": "abc", "n_experiments": 2, "n_candidates_tested_total": 4, "dev_fraction": 0.8,
               "runtime_seconds": 1.0}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame({"exp_id": ["a", "b"], "horizon": [5, 8], "tp": [1.0, 1.5], "sl": [1.0, 1.0], "cross": [False, True],
                  "config_hash": ["x", "y"], "val_folds_accepted": [0, 1], "val_rank_lcb_r": [-0.2, -0.1],
                  "dev_state": ["ABSTAIN", "RESEARCH_ONLY"], "decision": ["ABSTAIN", "RESEARCH_ONLY"],
                  "selected_for_holdout": [False, True], "positive_rate_dev": [0.4, 0.41]}).to_csv(run / "registry.csv", index=False)
    pd.DataFrame({"exp_id": ["a", "a", "b", "b"], "fold": [1, 1, 1, 1], "variant": ["logreg", "baseline"] * 2,
                  "threshold": [0.5, 0.6, 0.5, 0.6], "n_trades": [30, 20, 40, 10], "expectancy_r": [-0.1, -0.2, 0.0, 0.1],
                  "expectancy_lcb_r": [-0.3, -0.4, -0.2, -0.1], "profit_factor": [0.8, 0.7, 1.0, 1.1],
                  "accepted": [False] * 4, "discard_reasons": ["min_trades<30|expectancy_lcb<=0", "expectancy_lcb<=0", "", "min_trades<30"]}
                 ).to_csv(run / "threshold_candidates_all.csv", index=False)
    pd.DataFrame({"exp_id": ["a", "b"], "fold": [1, 1], "variant": ["logreg", "logreg"], "threshold_accepted": [False, True],
                  "val_best_lcb_r": [-0.2, -0.1]}).to_csv(run / "experiment_folds.csv", index=False)
    manifest = {"files": {"eurusd_m15_mt5.csv": {
        "alias": "eurusd", "timeframe": "M15", "rows": 99999, "bytes": 7_000_000, "first_timestamp": "2021-01-04", "last_timestamp": "2026-03-01",
        "sha256": "f" * 64, "source": "MT5", "license": "demo, solo académico",
        "audit": {"duplicates": 0, "invalid_ohlc_bars": 0, "unexpected_intraweek_gaps": 3, "flat_bars_high_eq_low": 0,
                  "spread_field": {"zero_share": 0.0}, "tz_verdict": "UTC consistente", "coverage_vs_calendar": 0.99}}}}
    manifest_path = root / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return reports, manifest_path


def _run(reports, manifest, monkeypatch):
    monkeypatch.setenv("ML_TRADING_REPORTS_DIR", str(reports))
    monkeypatch.setenv("ML_TRADING_MANIFEST", str(manifest))
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at, " ".join(m.value for m in at.markdown)


def test_experiments_page_without_run_shows_command(tmp_path, monkeypatch):
    _, html = _run(tmp_path / "reports", tmp_path / "none.json", monkeypatch)
    assert "ml_trading_pipeline.experiments" in html


def test_experiments_page_abstain_shows_reason_and_is_never_green(tmp_path, monkeypatch):
    reports, manifest = _write_reports(tmp_path)
    at, html = _run(reports, manifest, monkeypatch)
    assert "ABSTAIN" in html and "NO opera" in html and "motivo de prueba" in html
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert "mt-chip gain" not in body and "mt-banner gain" not in body and "color:var(--mt-emerald)" not in body
    assert "rentable" not in body.lower()
    assert any("99,999" in m.value for m in at.metric)  # registros reales visibles


def test_bi_tables_validate_against_required_schema(tmp_path, monkeypatch):
    reports, _ = _write_reports(tmp_path)
    monkeypatch.setattr(bi_validation, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    (tmp_path / "data" / "raw" / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    tables = bi_validation.build_validation_tables(reports)
    assert bi_validation.validate_schema(tables) == []
    state = tables["fact_strategy_state"].iloc[0]
    assert state["state"] == "ABSTAIN" and "holdout_expectancy<=0" in state["holdout_failures"]
    kpi = tables["fact_kpi"].set_index("kpi")
    assert kpi.loc["Estado de la estrategia", "status"] == "alert"
    # Un esquema roto se detecta (no se silencia).
    broken = {k: v.drop(columns=v.columns[0]) for k, v in tables.items()}
    assert bi_validation.validate_schema(broken)
