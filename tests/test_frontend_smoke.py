# Este archivo: prueba rapida de que el dashboard abre sin errores.
"""Smoke test del dashboard: debe renderizar con runtime vacío, parcial o corrupto."""

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ml_trading_pipeline.artifacts import ModelArtifact  # noqa: E402
from ml_trading_pipeline.config import SessionConfig  # noqa: E402
from ml_trading_pipeline.live import LiveTradingSystem  # noqa: E402
from ml_trading_pipeline.market import MockMarketDataProvider  # noqa: E402
from ml_trading_pipeline.runtime import RuntimeStore  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def _run(runtime_dir, monkeypatch):
    monkeypatch.setenv("ML_TRADING_RUNTIME_DIR", str(runtime_dir))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "No se pudo renderizar" not in html
    return at, html


def test_dashboard_renders_with_missing_runtime(tmp_path, monkeypatch):
    _, html = _run(tmp_path / "does_not_exist", monkeypatch)
    assert "ML Trading Terminal" in html
    assert "Servicio sin iniciar" in html
    assert "PAPER" in html.upper()


def test_dashboard_tolerates_corrupt_files(tmp_path, monkeypatch):
    (tmp_path / "state.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "trades.csv").write_text("a,b\n1\n2,3,4\n", encoding="utf-8")
    (tmp_path / "status.json").write_text("", encoding="utf-8")
    _run(tmp_path, monkeypatch)


def test_dashboard_shows_abstain_state_inf_threshold_and_no_secrets(artifact_dir, live_candles, tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    artifact = ModelArtifact.load(artifact_dir)
    artifact.threshold = float("inf")
    system = LiveTradingSystem(
        MockMarketDataProvider(live_candles, visible_count=4900), artifact, RuntimeStore(runtime, 10_000.0),
        session_config=SessionConfig(enabled=False), signal_policy="always-on", forced_paper_confirmed=True,
    )
    assert system.run_once() is True
    _, html = _run(runtime, monkeypatch)
    assert "ABSTAIN" in html and "NO se abren operaciones" in html
    assert "FORCED PAPER SIGNALS" not in html
    assert "+inf" in html
    assert "Telegram" in html


PAGE = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "2_Validacion_Estrategia.py"


def _write_edge_run(reports, state="ABSTAIN", threshold=None, n_trades=0):
    import json

    run_id = "20990101T000000Z"
    run_dir = reports / "edge" / run_id
    run_dir.mkdir(parents=True)
    (reports / "EDGE_LATEST.json").write_text(json.dumps({"run_id": run_id, "state": state}), encoding="utf-8")
    pooled = {"n_trades": float(n_trades), "win_rate": 0.0, "expectancy_r": 0.0, "profit_factor": 0.0,
              "net_pnl": 0.0, "gross_pnl": 0.0, "total_cost": 0.0}
    activation = {
        "state": state, "reason": "motivo de prueba", "criteria": [
            {"criterion": "oos_trades", "value": 0.0, "rule": ">= 100", "passed": False},
            {"criterion": "expectancy_lcb_r", "value": None, "rule": "> 0", "passed": False}],
        "pooled": pooled, "ci": {}, "ci_level": 0.9, "n_folds": 6, "threshold": threshold, "session": None,
        "frozen_at": "2026-03-03 08:00:00+00:00", "cost_sensitivity": {}, "deployed_variant": "base_rate",
        "deployed_fold": 6, "max_drawdown": 0.0, "n_trials": 10}
    (run_dir / "strategy_validation.json").write_text(json.dumps({"activation": activation}), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"activation": activation}), encoding="utf-8")
    (run_dir / "oos_trades_auto.csv").write_text("pnl,return_pct,commission\n", encoding="utf-8")  # vacío
    (run_dir / "cost_sensitivity.csv").write_text("", encoding="utf-8")  # 0 bytes: no debe tumbar la página
    return run_dir


def _run_page(reports, runtime, monkeypatch):
    monkeypatch.setenv("ML_TRADING_REPORTS_DIR", str(reports))
    monkeypatch.setenv("ML_TRADING_RUNTIME_DIR", str(runtime))
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at, " ".join(m.value for m in at.markdown)


def test_validation_page_without_run_shows_how_to_generate(tmp_path, monkeypatch):
    _, html = _run_page(tmp_path / "reports", tmp_path / "runtime", monkeypatch)
    assert "edge_research" in html


def test_validation_page_abstain_is_never_green(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    _write_edge_run(reports)
    _, html = _run_page(reports, tmp_path / "runtime", monkeypatch)
    assert "ABSTAIN" in html and "NO opera" in html and "motivo de prueba" in html
    assert "Umbral +inf" in html
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)  # el CSS define el verde; solo importa el uso
    assert "mt-chip gain" not in body and "mt-banner gain" not in body
    # ninguna tarjeta en tono verde mientras no haya edge validado
    assert "color:var(--mt-emerald)" not in body
