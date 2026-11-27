# Este archivo: pruebas de la pagina del paper forward.
"""Página «Paper forward» del dashboard: solo lectura, nunca verde sin VALIDATED, estados vacíos, ledger real y convención horaria sospechosa."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pf_helpers import RULE_H4, add_addendum

from ml_trading_pipeline import forward_engine as FE
from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_reports as R
from ml_trading_pipeline.paper_health import EventLog

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend" / "pages" / "6_Paper_Forward.py"
NO_EDGE = "Sin edge neto validado. El sistema continúa investigando y no abre operaciones."
RULE_H1 = {"id": "H1|MOM16_mom|h16_tp1.5_sl1|F0.9", "kind": "rule", "tf": "H1", "rule": "MOM16_mom", "barrier": {"horizon": 16, "tp": 1.5, "sl": 1.0}, "gate": 0.9, "role": "test",
           "post_hoc": False, "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 10, "conf_mean_r": 0.1}}
NOW = pd.Timestamp("2026-12-30", tz="UTC")


def _random_m15(start: str, days: float, seed: int = 0) -> pd.DataFrame:
    n = int(days * 96)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    c = 1.10 + np.cumsum(rng.normal(0, 4e-4, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0, 2e-4, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 2e-4, n))
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": 100.0}, index=idx)


def _registry(candidates: list[dict]) -> dict:
    reg = {"schema": PF.SCHEMA, "engine_version": FE.ENGINE_VERSION, "frozen_utc": "2026-11-08T12:00:00+00:00", "forward_after": PF.FORWARD_AFTER.isoformat(), "code": PF.code_hashes(),
           "warmup": {"policy": "forward_only", "bars": {"H1": FE.warmup_bars("H1"), "H4": FE.warmup_bars("H4")}}, "candidates": candidates, "state_policy": PF.STATE_POLICY,
           "costs": {"spread_pips": 0.8, "round_trip_commission_usd_per_lot": 7.0}, "tolerance": {},
           "evidence_protocol": {"min_trades": PF.MIN_TRADES, "divergence": PF.DIVERGENCE_PROTOCOL}, "global_state": "ABSTAIN"}
    reg["registry_sha256"] = PF.sha256_text(PF.canonical(reg))
    return reg


def _write_registry(root: Path, reg: dict) -> None:
    import json

    root.mkdir(parents=True, exist_ok=True)
    (root / "REGISTRY.json").write_text(json.dumps(PF.jsonable(reg), indent=1), encoding="utf-8")


def _with_quotes(led: PF.Ledger, bars: pd.DataFrame, spread_pips: float = 1.0) -> None:
    """Un quote por hora (2 s después de la apertura de la hora), con el spread dado."""
    hours = bars.index[bars.index.minute == 0]
    op = bars.loc[hours, "Open"].to_numpy()
    half = spread_pips * 1e-4 / 2
    frame = pd.DataFrame({"time": [(t + pd.Timedelta(seconds=2)).isoformat() for t in hours], "bid": op - half, "ask": op + half, "source": "test", "ingested_utc": NOW.isoformat()})
    led.append_raw("quotes", frame)


def _page(monkeypatch, root: Path):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ML_TRADING_PAPER_FORWARD_DIR", str(root))
    return AppTest.from_file(str(PAGE), default_timeout=90).run()


def _body(at) -> str:
    return re.sub(r"<style>.*?</style>", "", " ".join(m.value for m in at.markdown), flags=re.S)


def _captions(at) -> str:
    return " ".join(c.value for c in at.caption)


def test_page_without_a_frozen_registry_shows_the_freeze_command(tmp_path, monkeypatch):
    at = _page(monkeypatch, tmp_path / "nada")
    assert not at.exception, [e.value for e in at.exception]
    assert "ml_trading_pipeline.paper_forward freeze" in _body(at)


@pytest.mark.skipif(not (ROOT / "reports" / "paper_forward" / "REGISTRY.json").exists(), reason="el registro aún no se ha congelado")
def test_page_with_the_real_frozen_registry_is_never_green_and_says_no_edge(monkeypatch):
    at = _page(monkeypatch, ROOT / "reports" / "paper_forward")
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert NO_EDGE in body and "mt-chip gain" not in body and "mt-banner gain" not in body
    assert "ABSTAIN" in body and "rentable" not in body.lower()
    reg = PF.load_registry()
    assert reg["registry_sha256"][:10] in body


def test_page_renders_a_loaded_ledger_with_observed_costs_and_stays_read_only(tmp_path, monkeypatch):
    root = tmp_path / "pf"
    led = PF.Ledger(root)
    bars = _random_m15("2026-11-09 00:00", 14, 1)
    PF.ingest_candles(led, bars, "test", now=NOW)
    _with_quotes(led, bars)
    reg = _registry([RULE_H1])
    _write_registry(root, reg)
    st = PF.process(led, reg, now=NOW, n_boot=100)
    assert st["candidates"][0]["n"] > 0 and not audit_is_empty(led)
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert NO_EDGE in body and "mt-chip gain" not in body and "mt-banner gain" not in body
    assert "Coste asumido vs observado" in body and "R acumulado forward por candidato" in body and "Integridad del ledger" in body
    assert len(at.dataframe) >= 2 and len(at.metric) >= 3                                          # tabla de candidatos, tablas de ejecución y métricas de coste observado
    assert any(RULE_H1["id"] in str(df.value.to_string()) for df in at.dataframe)
    after = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after                                                                       # la página no escribe nada


def audit_is_empty(led: PF.Ledger) -> bool:
    return led.read("execution_audit").empty


def _scenario(tmp_path: Path, *, spread_pips: float = 1.0, addendum: bool = True, hb_age_s: float | None = 30.0, alerts: tuple[str, ...] = ("SPREAD_ANOMALY",), reports: bool = True) -> Path:
    """Ledger procesado con quotes + estado vivo del servicio (latido, alertas, Telegram, eventos) + informes, como los deja el servicio PAPER."""
    root = tmp_path / "pf"
    led = PF.Ledger(root)
    bars = _random_m15("2026-11-09 00:00", 14, 1)
    PF.ingest_candles(led, bars, "test", now=NOW)
    _with_quotes(led, bars, spread_pips)
    reg = _registry([RULE_H1, RULE_H4])
    _write_registry(root, reg)
    if addendum:
        add_addendum(led, reg)
    now = pd.Timestamp.now(tz="UTC")
    rt = root / "runtime"
    rt.mkdir(parents=True, exist_ok=True)
    if hb_age_s is not None:
        (rt / "heartbeat.json").write_text(json.dumps({"time_utc": (now - pd.Timedelta(seconds=hb_age_s)).isoformat(), "state": "RUNNING", "pid": 4242, "service": "paper_service/test", "symbol": "EURUSDz",
                                                       "cycles": 42, "last_bar_open": "2026-11-22T23:45:00+00:00", "last_quote_utc": "2026-11-22T23:45:02+00:00", "market_open": True}), encoding="utf-8")
    (rt / "health_state.json").write_text(json.dumps({"active": {k: {"since": "2026-11-22T10:00:00+00:00", "last_alert": "2026-11-22T10:00:00+00:00", "count": 2, "detail": "detalle de prueba"} for k in alerts},
                                                      "seen": [], "first_run": False}), encoding="utf-8")
    (rt / "notifications.json").write_text(json.dumps({"channel": "telegram", "status": "unconfigured", "enabled": True, "configured": False, "pending_count": 0}), encoding="utf-8")
    log = EventLog(root)
    log.append("SERVICE_STARTED", "INFO", "arranque de prueba", now=now - pd.Timedelta(hours=1))
    for k in alerts:
        log.append(k, "WARNING", "detalle de prueba", now=now - pd.Timedelta(minutes=10))
    PF.process(led, reg, now=NOW, n_boot=100)
    if reports:
        R.write_daily(led, reg, "2026-11-12", root / "reports", 100)
        R.write_final(led, reg, root / "reports" / "FINAL_STATUS.md", 100)
    return root


def _dataframes(at) -> list[pd.DataFrame]:
    return [df.value for df in at.dataframe]


def test_page_shows_health_evidence_classes_gates_eta_explorer_and_reports_without_writing_anything(tmp_path, monkeypatch):
    root = _scenario(tmp_path)
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert NO_EDGE in body and "mt-chip gain" not in body and "mt-banner gain" not in body and "mt-banner gain" not in body.lower()
    # salud del servicio
    assert "Salud del servicio" in body and "Servicio: En marcha" in body and re.search(r"latido hace \d+ s · ciclos 42 · PID 4242 · símbolo EURUSDz", body)
    assert "SPREAD_ANOMALY (desde 2026-11-22 10:00)" in body and "Telegram (solo HEALTH)" in body and "unconfigured" in body and "íntegro" in body
    assert "Servicio PAPER con problemas" not in body and "sin recomendaciones de compra/venta" in body
    # tablas: candidatos, clases de evidencia, puertas P1-P12 y plazo
    frames = _dataframes(at)
    cand = next(f for f in frames if "n válidas" in f.columns)
    assert set(cand["candidato"]) == {RULE_H1["id"], RULE_H4["id"]} and (cand["puertas"].str.endswith("/12")).all() and set(cand["revisión humana"]) == {"no"}
    classes = next(f for f in frames if "4A válida" in f.columns)
    assert classes.loc[classes["candidato"] == RULE_H1["id"], "4A válida"].iloc[0] > 0                                   # hay quotes de spread real: operaciones VALID_FORWARD
    gates = next(f for f in frames if "P12" in f.columns)
    assert list(gates.columns)[1:13] == [f"P{i}" for i in range(1, 13)] and {"✓", "✗"} <= set(gates.iloc[:, 1:13].to_numpy().ravel()) and set(gates["elegible"]) == {"no"}
    caps = _captions(at)
    assert "Puertas de promoción P1–P12" in body and "Ningún candidato es elegible para revisión" in body and "Adenda 1: presente" in caps and "P12 (costes reales atestados): sin COST_ATTESTATION.json" in caps
    assert "P12: costes reales atestados (spread y comisión)" in caps and "✓ cumple · ✗ falla · — no aplicable o sin evaluar." in caps
    eta = next(f for f in frames if "operaciones/año" in f.columns)
    assert set(eta["base"]) == {"contrato", "VALID_FORWARD"} and set(eta["ritmo usado"]) == {"research"}
    assert "Clases de evidencia" in body and "Plazo para 100 operaciones por candidato" in body and "Explorador del ledger" in body and "Informes" in body
    # explorador del ledger: cambia de tabla y de partición; muestra el sello de la partición
    at.selectbox(key="ledger_table").set_value("execution_audit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("stage" in f.columns for f in _dataframes(at))
    at.selectbox(key="ledger_day").set_value("2026-11-10").run()
    assert not at.exception, [e.value for e in at.exception]
    assert re.search(r"Partición 2026-11-10: SELLADA el .* UTC · sello `[0-9a-f]{16}…` · \d+ archivos", _captions(at))
    # visor de informes
    pick = at.selectbox(key="report_pick")
    assert pick.options == ["Estado final (fase 2)", "Diario 2026-11-12"]
    pick.set_value("Diario 2026-11-12").run()
    assert "Informe diario PAPER forward — 2026-11-12" in _body(at) and "**Decisión vigente: ABSTAIN.**" in _body(at)
    after = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after                                                                       # la página no escribe nada


def test_page_marks_a_stale_heartbeat_and_critical_alerts_in_red_but_never_in_green(tmp_path, monkeypatch):
    root = _scenario(tmp_path, hb_age_s=7200.0, alerts=("MT5_DISCONNECTED",))
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert "SIN LATIDO: el servicio parece detenido" in body and "Servicio PAPER con problemas." in body and "mt-banner loss" in body and "mt-chip loss" in body
    assert "MT5_DISCONNECTED (desde 2026-11-22 10:00)" in body and "mt-chip gain" not in body and "mt-banner gain" not in body
    none = _page(monkeypatch, _scenario(tmp_path / "otro", hb_age_s=None, alerts=()))
    assert not none.exception, [e.value for e in none.exception]
    nb = _body(none)
    assert "Nunca iniciado" in nb and "arranque: python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz" in nb and "ninguna" in nb and "Servicio PAPER con problemas" not in nb


def test_page_explains_a_zero_spread_demo_and_a_missing_addendum_and_nothing_can_be_eligible(tmp_path, monkeypatch):
    root = _scenario(tmp_path, spread_pips=0.0, addendum=False, reports=False)
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert "Spread observado ≈ 0 (típico de una cuenta demo)." in body and "Adenda 1 del protocolo no escrita." in body and "mt-banner warn" in body
    classes = next(f for f in _dataframes(at) if "4A válida" in f.columns)
    h1 = classes[classes["candidato"] == RULE_H1["id"]].iloc[0]
    assert h1["4A válida"] == 0 and h1["4B spread ≈ 0"] > 0                                                   # con spread cero nada es evidencia válida
    cand = next(f for f in _dataframes(at) if "n válidas" in f.columns)
    assert (cand["n válidas"] == 0).all() and set(cand["revisión humana"]) == {"no"}
    assert "Aún no hay informes generados." in body and "NOT_PROMOTABLE" not in body.upper().replace("INFORMATIVE", "")


def test_page_explains_an_attested_commission_only_account_and_never_turns_green(tmp_path, monkeypatch):
    from ml_trading_pipeline import paper_protocol as P

    root = _scenario(tmp_path, spread_pips=0.0, reports=False)                                                # mismo ledger de spread cero, ahora con la adenda 2 y el atestado registrado
    reg = _registry([RULE_H1, RULE_H4])
    P.write_addendum_2(root, reg["registry_sha256"], "2026-11-23T00:00:00+00:00", {"decided_by": "titular (test)"}, {})
    (root / P.ATTESTATION_FILE).write_text(json.dumps({"registry_sha256": reg["registry_sha256"], "account_type": "zero_spread_commission_only", "period_start": "2026-11-09", "period_end": "2026-12-31",
                                                       "avg_spread_pips": 0.0, "round_trip_commission_usd_per_lot": 10.0, "total_cost_pips_equivalent": 1.0, "source": "especificación del broker",
                                                       "attested_by": "titular"}), encoding="utf-8")
    P.record_cost_attestation(root, reg["registry_sha256"], "2026-11-23T00:05:00+00:00", "test")
    st = PF.process(PF.Ledger(root), reg, now=NOW, n_boot=100)
    assert st["ledger"]["ok"] and st["ledger"]["replay_mismatches"] == 0                                         # registrar el atestado no altera las particiones selladas
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert "Cuenta commission-only atestada (adenda 2 del protocolo)." in body and "Spread observado ≈ 0 (típico de una cuenta demo)." not in body
    assert "Las puertas se siguen calculando con el coste del contrato" in body and NO_EDGE in body and "mt-chip gain" not in body and "mt-banner gain" not in body
    frames = _dataframes(at)
    classes = next(f for f in frames if "4A válida" in f.columns)
    h1 = classes[classes["candidato"] == RULE_H1["id"]].iloc[0]
    assert h1["4A por atestado (adenda 2)"] > 0 and h1["4A válida"] == h1["4A por atestado (adenda 2)"] and h1["4B spread ≈ 0"] == 0
    gates = next(f for f in frames if "P12" in f.columns)
    assert set(gates["P12"]) == {"✓"} and set(gates["elegible"]) == {"no"}                                      # P12 se cumple por atestado; faltan operaciones: nadie es elegible
    caps = _captions(at)
    assert "Adenda 2 (commission-only): presente" in caps and "P12 (costes reales atestados): atestado válido (zero_spread_commission_only" in caps
    assert "solo dentro de su periodo (2026-11-09 a 2026-12-31)" in caps and "«4A por atestado» son entradas observadas con spread ≈ 0" in caps


def test_page_flags_a_suspect_time_convention_in_red(tmp_path, monkeypatch):
    root = tmp_path / "pf"
    led = PF.Ledger(root)
    frames = []
    for w in range(3):                                                                             # semanas con la apertura desplazada +2 h (hora de servidor)
        start = pd.Timestamp("2026-11-08 22:00", tz="UTC") + pd.Timedelta(weeks=w) + pd.Timedelta(hours=2)
        frames.append(_random_m15(start.strftime("%Y-%m-%d %H:%M"), 5.0, w))
    PF.ingest_candles(led, pd.concat(frames), "test", now=NOW)
    reg = _registry([RULE_H1])
    _write_registry(root, reg)
    st = PF.process(led, reg, now=NOW, n_boot=100)
    assert st["time_convention"]["ok"] is False
    at = _page(monkeypatch, root)
    assert not at.exception, [e.value for e in at.exception]
    body = _body(at)
    assert "Convención horaria sospechosa" in body and "mt-banner loss" in body and "mt-chip gain" not in body
    assert "DATA_QUALITY_SUSPECT" in " ".join(str(df.value.to_string()) for df in at.dataframe)
