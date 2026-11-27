# Este archivo: pruebas del protocolo del paper forward.
"""Adenda 1 al registro congelado (escritura única, deriva), calendario FX, sesiones y atestado de costes (P12)."""

from __future__ import annotations

import json
import os
import stat

import numpy as np
import pandas as pd
import pytest
from pf_helpers import NOW_FAR, add_addendum, loaded_ledger, make_registry, RULE_H1

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_protocol as P

REG_SHA = "a" * 64


def unlock(path) -> None:
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)


# ---------------------------------------------------------------------------
# Calendario FX y sesiones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ts,expected", [
    ("2026-11-13 21:59", True), ("2026-11-13 22:00", False),                       # viernes 17:00 Nueva York = 22:00 UTC en invierno
    ("2026-11-08 21:59", False), ("2026-11-08 22:00", True),                       # domingo 17:00 NY: apertura semanal
    ("2026-07-10 20:59", True), ("2026-07-10 21:00", False),                       # verano: el cierre es a las 21:00 UTC
    ("2026-07-05 20:59", False), ("2026-07-05 21:00", True),
    ("2026-11-14 12:00", False), ("2026-11-11 03:00", True), ("2026-11-09 00:00", True)])
def test_fx_market_calendar_matches_the_new_york_week_in_winter_and_summer(ts, expected):
    assert P.fx_market_open(pd.Timestamp(ts, tz="UTC")) is expected
    assert P.fx_market_open(ts) is expected                                         # sin zona horaria se interpreta como UTC


def test_the_vectorised_calendar_equals_the_scalar_one_over_two_weeks_including_the_dst_change():
    idx = pd.date_range("2026-10-25", "2026-11-12", freq="15min", tz="UTC")           # incluye el fin del horario de verano de EE. UU. (1 de noviembre de 2026)
    mask = P.market_open_mask(idx)
    assert mask.tolist() == [P.fx_market_open(t) for t in idx]


def test_expected_bars_per_week_are_480_in_winter_and_summer_and_zero_over_the_weekend():
    assert P.expected_m15_bars("2026-11-08 22:00", "2026-11-13 22:00") == 480
    assert P.expected_m15_bars("2026-07-05 21:00", "2026-07-10 21:00") == 480
    assert P.expected_m15_bars("2026-11-14 00:00", "2026-11-15 22:00") == 0
    assert P.expected_m15_bars("2026-11-09 10:00", "2026-11-09 10:00") == 0 and P.expected_m15_bars("2026-11-09 11:00", "2026-11-09 10:00") == 0
    assert P.expected_m15_bars("2026-11-09 10:00", "2026-11-09 11:00") == 4


@pytest.mark.parametrize("hour,name", [(0, "ASIA"), (6, "ASIA"), (7, "LONDON"), (12, "LONDON"), (13, "NEWYORK"), (20, "NEWYORK"), (21, "LATE"), (23, "LATE")])
def test_sessions_use_the_entry_hour_utc_with_half_open_intervals(hour, name):
    assert P.session_of(hour) == name


# ---------------------------------------------------------------------------
# Adenda: escritura única, hash, solo lectura y deriva
# ---------------------------------------------------------------------------

def test_the_addendum_is_deterministic_and_carries_every_interpretation_rule():
    a1 = P.build_addendum(REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")
    a2 = P.build_addendum(REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")
    assert a1 == a2 and len(a1["addendum_sha256"]) == 64 and a1["registry_sha256"] == REG_SHA
    p = a1["protocol"]
    assert p["min_trades"] == 100 and p["report_min_n"] == 30 and p["cost_observation"]["zero_spread_eps_pips"] == 0.05 and set(p["evidence_classes"]) == set(P.EVIDENCE_CLASSES)
    assert set(p["promotion_gates"]) >= {"P1_min_valid_trades", "P4_min_profit_factor", "P8_max_drawdown_abs", "P9_n_trials", "P11_max_invalidating_incidents", "P12_cost_attestation"}
    assert "nunca automática" in p["state_transition"] and "ADDENDUM_DRIFT" in p["invalidating_events"]
    assert "Solo endurece" in a1["purpose"]


def test_the_addendum_is_written_once_read_only_and_never_overwritten(tmp_path):
    first = P.write_addendum(tmp_path, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")
    p = tmp_path / P.ADDENDUM_FILE
    with pytest.raises(PermissionError):
        p.write_text("{}", encoding="utf-8")
    second = P.write_addendum(tmp_path, "b" * 64, {**PF.DIVERGENCE_PROTOCOL, "min_fill_rate": 0.5}, 50, "2030-01-01T00:00:00+00:00")           # un segundo intento no cambia nada
    assert second == first and P.load_addendum(tmp_path) == first and P.load_addendum(tmp_path / "otra") is None


def test_an_edited_addendum_is_detected_by_its_hash(tmp_path):
    P.write_addendum(tmp_path, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")
    p = tmp_path / P.ADDENDUM_FILE
    unlock(p)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["protocol"]["promotion_gates"]["P4_min_profit_factor"] = 1.0                 # «suavizar» una puerta a mano
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="modificado"):
        P.load_addendum(tmp_path)


def test_addendum_drift_names_every_constant_that_changed_after_it_was_fixed(tmp_path, monkeypatch):
    written = P.write_addendum(tmp_path, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")
    assert written["protocol"]["promotion_gates"] is not P.PROMOTION_GATES                          # la adenda nunca es un alias de las constantes vivas
    add = P.load_addendum(tmp_path)                                                                 # lo que ve ``process``: la copia del disco
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == [] and P.addendum_drift(None, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == []
    assert P.addendum_drift(written, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == []
    assert P.addendum_drift(add, "c" * 64, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["registry_sha256"]
    assert P.addendum_drift(add, REG_SHA, {**PF.DIVERGENCE_PROTOCOL, "min_fill_rate": 0.5}, PF.MIN_TRADES) == ["divergence"]
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, 50) == ["min_trades"]
    monkeypatch.setitem(P.PROMOTION_GATES, "P4_min_profit_factor", 1.0)
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["promotion_gates"] and P.addendum_drift(written, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["promotion_gates"]
    monkeypatch.setitem(P.PROMOTION_GATES, "P4_min_profit_factor", 1.10)
    monkeypatch.setattr(P, "MIN_REPORT_N", 10)
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["report_min_n"]
    monkeypatch.setattr(P, "MIN_REPORT_N", 30)
    monkeypatch.setattr(P, "ZERO_SPREAD_EPS_PIPS", 0.5)                               # alguien «afloja» qué es un spread cero
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["cost_observation"]
    monkeypatch.setattr(P, "ZERO_SPREAD_EPS_PIPS", 0.05)
    monkeypatch.setattr(P, "INVALIDATING_EVENTS", P.INVALIDATING_EVENTS[:-1])
    assert P.addendum_drift(add, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == ["invalidating_events"]


def test_process_refuses_to_run_when_the_addendum_no_longer_matches_the_module(tmp_path, monkeypatch):
    led, reg = loaded_ledger(tmp_path, days=6)
    add_addendum(led, reg)
    PF.process(led, reg, now=NOW_FAR, n_boot=50)                                       # coincide: procesa
    monkeypatch.setitem(P.PROMOTION_GATES, "P1_min_valid_trades", 50)                # bajar el mínimo de operaciones válidas después de fijarlo
    with pytest.raises(PF.DriftError) as exc:
        PF.process(led, reg, now=NOW_FAR, n_boot=50)
    assert exc.value.kind == "ADDENDUM_DRIFT" and "promotion_gates" in str(exc.value)
    assert isinstance(exc.value, RuntimeError) and "ADDENDUM_DRIFT" in P.INVALIDATING_EVENTS


def test_process_without_an_addendum_still_works_but_can_never_make_a_candidate_eligible(tmp_path):
    led, reg = loaded_ledger(tmp_path, days=6)
    st = PF.process(led, reg, now=NOW_FAR, n_boot=50)
    assert st["protocol_addendum"]["present"] is False and not any(c["eligible_for_review"] for c in st["candidates"])
    assert all("ADENDA" in c["promotion_blockers"] for c in st["candidates"])


# ---------------------------------------------------------------------------
# Atestado de costes reales (P12)
# ---------------------------------------------------------------------------

def attest(tmp_path, **over):
    doc = {"registry_sha256": REG_SHA, "account_type": "real", "period_start": "2026-11-09", "period_end": "2026-12-09", "avg_spread_pips": 0.7, "round_trip_commission_usd_per_lot": 7.0,
           "source": "extracto del broker", "attested_by": "titular de la cuenta", **over}
    (tmp_path / P.ATTESTATION_FILE).write_text(json.dumps(doc), encoding="utf-8")


def test_without_an_attestation_the_real_costs_are_unverified(tmp_path):
    ok, why = P.load_cost_attestation(tmp_path, REG_SHA)
    assert ok is False and "sin COST_ATTESTATION.json" in why


def test_a_complete_attestation_with_costs_not_worse_than_assumed_is_accepted(tmp_path):
    attest(tmp_path)
    ok, why = P.load_cost_attestation(tmp_path, REG_SHA)
    assert ok is True and "atestado válido" in why
    attest(tmp_path, account_type="demo_with_real_costs")
    assert P.load_cost_attestation(tmp_path, REG_SHA)[0] is True


@pytest.mark.parametrize("over,fragment", [
    ({"registry_sha256": "z" * 64}, "otro registro"), ({"avg_spread_pips": 0.0}, "spread cero"), ({"avg_spread_pips": 1.2}, "superan los asumidos"),
    ({"round_trip_commission_usd_per_lot": 9.0}, "superan los asumidos"), ({"account_type": "demo"}, "account_type"), ({"attested_by": ""}, "attested_by"),
    ({"source": None}, "source"), ({"avg_spread_pips": "abc"}, "ilegible")])
def test_an_attestation_that_is_incomplete_foreign_or_optimistic_is_rejected(tmp_path, over, fragment):
    attest(tmp_path, **over)
    ok, why = P.load_cost_attestation(tmp_path, REG_SHA)
    assert ok is False and fragment in why


def test_an_unreadable_attestation_is_rejected_without_crashing(tmp_path):
    (tmp_path / P.ATTESTATION_FILE).write_text("{no es json", encoding="utf-8")
    ok, why = P.load_cost_attestation(tmp_path, REG_SHA)
    assert ok is False and "ilegible" in why


# ---------------------------------------------------------------------------
# El registro congelado real no se ha tocado
# ---------------------------------------------------------------------------

def test_verify_report_confirms_the_frozen_registry_and_the_decision_code_are_intact(tmp_path):
    rep = PF.verify_report(PF.Ledger(tmp_path / "ledger_vacio"))                      # ledger vacío en tmp: no toca el ledger real
    assert rep["registry_ok"] is True and rep["registry_sha256"].startswith("7e1fe85d") and rep["code_drift"] == [] and rep["protocol_drift"] == []
    assert rep["addendum"]["present"] is False and rep["cost_attestation"]["ok"] is False and rep["ledger"]["ok"] is True and rep["events"]["ok"] is True


def test_the_frozen_registry_still_holds_five_research_only_candidates_with_one_post_hoc_marked():
    reg = PF.load_registry()
    assert len(reg["candidates"]) == 5 and all(c["state"] == "RESEARCH_ONLY" for c in reg["candidates"]) and reg["global_state"] == "ABSTAIN"
    assert [c["id"] for c in reg["candidates"] if c["post_hoc"]] and sum(1 for c in reg["candidates"] if c["post_hoc"]) == 1
    assert reg["evidence_protocol"]["min_trades"] == 100 and reg["forward_after"] == PF.FORWARD_AFTER.isoformat()


def test_a_test_registry_built_from_the_current_code_has_no_drift():
    reg = make_registry([RULE_H1])
    assert PF.code_drift(reg) == [] and PF.protocol_drift(reg) == []
    assert np.isfinite(len(reg["candidates"]))
