# Este archivo: pruebas de la adenda 2 (cuenta con spread cero y comision).
"""Adenda 2 del protocolo (cuentas de spread cero con comisión conocida, «commission-only»): escritura única encadenada a la adenda 1, atestado registrado en una cadena de hashes,
clasificación por atestado SOLO dentro del periodo atestado, P12 por coste total, divergencia con el exceso de comisión, ledger que no se reescribe y umbrales P1-P11 intactos."""

from __future__ import annotations

import dataclasses
import json
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pf_helpers import FWD, NOW_FAR, RULE_H1, RULE_H4, add_addendum, audit_rows, fx_m15, loaded_ledger, make_registry, random_m15, service_env, trades_table

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_health as H
from ml_trading_pipeline import paper_promotion as PP
from ml_trading_pipeline import paper_protocol as P
from ml_trading_pipeline import paper_reports as R
from ml_trading_pipeline import paper_service as S

REG_SHA = "a" * 64
T1 = "2026-11-08T12:00:00+00:00"                       # adenda 1
T2 = "2026-11-12T12:00:00+00:00"                       # adenda 2
T3 = "2026-11-12T13:00:00+00:00"                       # registro del atestado
HOLDER = {"account_type": "zero_spread_commission_only", "period_start": "2026-11-09", "period_end": "2026-12-31", "avg_spread_pips": 0.0, "round_trip_commission_usd_per_lot": 10.0,
          "total_cost_pips_equivalent": 1.0, "source": "Exness Zero Spread account specification (EURUSDz), verified by account holder", "attested_by": "Account holder"}
OK = (True, "atestado válido (real, 2026-11-09 → 2026-12-09)")
CANDS = [{"id": "H1|a", "post_hoc": False, "tf": "H1", "role": "test", "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 300}},
         {"id": "H4|b", "post_hoc": True, "tf": "H4", "role": "test", "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 100}}]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def unlock(path: Path) -> None:
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)


def enable(root: Path, reg_sha: str = REG_SHA) -> dict:
    """Adenda 1 + adenda 2 (decisión humana) en ``root``."""
    P.write_addendum(root, reg_sha, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, T1)
    return P.write_addendum_2(root, reg_sha, T2, {"decided_by": "titular de la cuenta (test)"}, {"closed_trades_x1": 0})


def attest(root: Path, reg_sha: str = REG_SHA, record: bool = True, when: str = T3, **over: Any) -> dict | None:
    (root / P.ATTESTATION_FILE).write_text(json.dumps({"registry_sha256": reg_sha, **HOLDER, **over}), encoding="utf-8")
    return P.record_cost_attestation(root, reg_sha, when, "test") if record else None


def ctx_for(root: Path, **over: Any) -> dict:
    """Contexto de costes REAL (archivos en disco): adendas 1 y 2 + atestado del titular registrado."""
    root.mkdir(parents=True, exist_ok=True)
    enable(root)
    attest(root, **over)
    return P.cost_context(root, REG_SHA)


def zero(cid: str, seed: int, n: int = 150, slip: float = -0.4, **over: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Operaciones con ventaja clara cuya entrada se observó con spread 0 (cuenta commission-only): la entrada observada es 0.4 pip MEJOR que la del contrato (no hay medio spread)."""
    t = trades_table(n, cid=cid, seed=seed, klass="INFORMATIVE_ZERO_SPREAD", slip=slip, **over)
    n_t = int((t["cost_mult"] == 1.0).sum())
    return t, audit_rows(n_t, n_t, cid=cid, spread=0.0, slip=slip, start=over.get("start", "2026-11-09"), step_hours=over.get("step_hours", 8.0))


def prom(*pairs: tuple[pd.DataFrame, pd.DataFrame], **kw: Any) -> pd.DataFrame:
    trades = pd.concat([p[0] for p in pairs], ignore_index=True)
    audit = pd.concat([p[1] for p in pairs], ignore_index=True)
    kw.setdefault("n_boot", 300)
    return PP.promotion_table([c for c in CANDS if c["id"] in set(trades["candidate_id"])], trades, audit, **kw).set_index("candidate_id")


def failing(row: pd.Series) -> list[str]:
    return [g for g in PP.GATE_IDS if row[g] is False or (not pd.isna(row[g]) and not bool(row[g]))]


def F(x: Any) -> bool:
    return (not pd.isna(x)) and not bool(x)


def kinds(root: Path) -> list[str]:
    return [e["kind"] for e in H.EventLog(root).read()]


# ---------------------------------------------------------------------------
# Adenda 2: escritura única, encadenado, deriva; la adenda 1 no cambia
# ---------------------------------------------------------------------------

def test_without_addendum_2_a_commission_only_attestation_is_rejected_and_the_original_rule_stands(tmp_path):
    P.write_addendum(tmp_path, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, T1)
    attest(tmp_path, record=False)
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] is False and ctx["commission_only"] is False and "adenda 2" in ctx["detail"] and P.load_cost_attestation(tmp_path, REG_SHA)[0] is False
    with pytest.raises(ValueError, match="adenda 2"):
        P.record_cost_attestation(tmp_path, REG_SHA, T3, "test")
    assert P.attestation_log(tmp_path) == [] and P.commission_only_enabled(tmp_path, REG_SHA)[0] is False
    t1 = trades_table(1, cid="c", klass="INFORMATIVE_ZERO_SPREAD")[lambda d: d["cost_mult"] == 1.0]
    assert list(PP.classify_trades(t1, ctx)) == ["INFORMATIVE_ZERO_SPREAD"]                          # sin adenda 2 el spread cero sigue siendo solo informativo


def test_addendum_2_is_written_once_read_only_chained_to_addendum_1_and_says_what_it_relaxes(tmp_path):
    add2 = enable(tmp_path)
    add1 = P.load_addendum(tmp_path)
    with pytest.raises(PermissionError):
        (tmp_path / P.ADDENDUM_2_FILE).write_text("{}", encoding="utf-8")
    again = P.write_addendum_2(tmp_path, REG_SHA, "2030-01-01T00:00:00+00:00", {"decided_by": "otra persona"}, {"closed_trades_x1": 999})        # un segundo intento no cambia nada
    assert again == add2 == P.load_addendum_2(tmp_path) and P.load_addendum_2(tmp_path / "otra") is None
    assert add2["addendum"] == 2 and add2["prev_addendum_sha256"] == add1["addendum_sha256"] and add2["registry_sha256"] == REG_SHA and len(add2["addendum_sha256"]) == 64
    assert add2["protocol"] == P.commission_only_protocol_dict() and add2["protocol"] is not P.COMMISSION_ONLY_PROTOCOL
    assert "NO se limita a endurecer" in add2["purpose"] and len(add2["relaxes_addendum_1"]) == 3 and add2["decision"]["decided_by"].startswith("titular")
    assert any("P12" in x and "coste total" in x for x in add2["relaxes_addendum_1"]) and any("P1-P11" in x for x in add2["unchanged"]) and add2["ledger_state_at_creation"] == {"closed_trades_x1": 0}
    assert any("no envía órdenes" in x for x in add2["known_limits"]) and any("cadena de hashes" in x for x in add2["safeguards"])
    assert P.addendum_2_drift(add2, add1, REG_SHA) == [] and P.addendum_2_drift(None, add1, REG_SHA) == [] and P.commission_only_enabled(tmp_path, REG_SHA) == (True, "")


def test_addendum_2_requires_addendum_1_and_a_named_human_decision(tmp_path):
    with pytest.raises(RuntimeError, match="adenda 1"):
        P.write_addendum_2(tmp_path, REG_SHA, T2, {"decided_by": "titular"}, {})
    P.write_addendum(tmp_path, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, T1)
    with pytest.raises(ValueError, match="decided_by"):
        P.write_addendum_2(tmp_path, REG_SHA, T2, {"decided_by": "   "}, {})
    with pytest.raises(RuntimeError, match="otro registro"):
        P.write_addendum_2(tmp_path, "b" * 64, T2, {"decided_by": "titular"}, {})
    assert not (tmp_path / P.ADDENDUM_2_FILE).exists()


def test_an_edited_addendum_2_is_detected_by_its_hash_and_disables_the_extension(tmp_path):
    enable(tmp_path)
    p = tmp_path / P.ADDENDUM_2_FILE
    unlock(p)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["protocol"]["max_total_cost_pips"] = 3.0                                    # «ampliar» a mano el coste total admitido
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="modificado"):
        P.load_addendum_2(tmp_path)
    assert P.commission_only_enabled(tmp_path, REG_SHA)[0] is False
    attest(tmp_path, record=False)
    assert P.cost_context(tmp_path, REG_SHA)["ok"] is False


def test_addendum_2_drift_names_a_changed_constant_a_broken_chain_and_a_foreign_registry(tmp_path, monkeypatch):
    add2 = enable(tmp_path)
    add1 = P.load_addendum(tmp_path)
    assert P.addendum_2_drift(add2, add1, "c" * 64) == ["registry_sha256"]
    assert P.addendum_2_drift(add2, None, REG_SHA) == ["prev_addendum_sha256"] and P.addendum_2_drift(add2, {**add1, "addendum_sha256": "0" * 64}, REG_SHA) == ["prev_addendum_sha256"]
    monkeypatch.setitem(P.COMMISSION_ONLY_PROTOCOL, "max_total_cost_pips", 3.0)
    assert P.addendum_2_drift(add2, add1, REG_SHA) == ["commission_only.max_total_cost_pips"] and P.commission_only_enabled(tmp_path, REG_SHA)[0] is False
    monkeypatch.setitem(P.COMMISSION_ONLY_PROTOCOL, "max_total_cost_pips", 1.5)
    monkeypatch.setitem(P.COMMISSION_ONLY_PROTOCOL, "requires_recorded_attestation", False)
    assert P.addendum_2_drift(add2, add1, REG_SHA) == ["commission_only.requires_recorded_attestation"]


def test_addendum_1_its_constants_and_its_drift_check_are_untouched_by_addendum_2(tmp_path):
    enable(tmp_path)
    add1 = P.load_addendum(tmp_path)
    assert P.addendum_drift(add1, REG_SHA, PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == []
    assert add1["protocol"] == json.loads(P._canonical(P.protocol_dict(PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES)))
    g = P.PROMOTION_GATES
    assert g["P1_min_valid_trades"] == 100 and g["P4_min_profit_factor"] == 1.10 and g["P8_max_drawdown_abs"] == 0.15 and g["P9_min_psr"] == 0.95 and g["P9_min_dsr"] == 0.90
    assert g["P12_cost_attestation"]["max_avg_spread_pips"] == 0.8 and g["P12_cost_attestation"]["max_round_trip_commission_usd_per_lot"] == 7.0
    assert P.ZERO_SPREAD_EPS_PIPS == 0.05 and P.ZERO_SPREAD_MAX_SHARE == 0.50 and P.ASSUMED_COSTS == {"spread_pips": 0.8, "round_trip_commission_usd_per_lot": 7.0, "round_trip_commission_pips": 0.7}
    assert P.CONTRACT_TOTAL_COST_PIPS == 1.5 and P.COMMISSION_ONLY_PROTOCOL["max_total_cost_pips"] == 1.5 and P.EVIDENCE_CLASSES == ("VALID_FORWARD", "INFORMATIVE_NO_OBSERVED_QUOTE", "INFORMATIVE_ZERO_SPREAD", "EXCLUDED_NOT_EXECUTABLE")


def test_the_real_addenda_on_disk_match_the_module_and_are_chained():
    reg = PF.load_registry()
    add1 = P.load_addendum(PF.ROOT)
    if add1 is None:
        pytest.skip("la adenda 1 real aún no se ha escrito")
    assert P.addendum_drift(add1, reg["registry_sha256"], PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES) == []          # la extensión commission-only no ha tocado ninguna constante de la adenda 1
    add2 = P.load_addendum_2(PF.ROOT)
    if add2 is not None:
        assert P.addendum_2_drift(add2, add1, reg["registry_sha256"]) == [] and add2["prev_addendum_sha256"] == add1["addendum_sha256"] and add2["decision"]["decided_by"]
        assert P.verify_attestation_log(PF.ROOT)["ok"]


# ---------------------------------------------------------------------------
# Atestado commission-only: validación, registro encadenado, vigencia en el tiempo
# ---------------------------------------------------------------------------

def test_the_account_holders_attestation_takes_effect_only_once_it_is_recorded_in_the_chain(tmp_path):
    enable(tmp_path)
    attest(tmp_path, record=False)
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] is False and ctx["commission_only"] is False and "attest-costs" in ctx["detail"]              # válido en contenido, pero sin registrar no surte efecto
    entry = P.record_cost_attestation(tmp_path, REG_SHA, T3, "asistente (transcripción literal)", note="valores entregados por el titular")
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] and ctx["commission_only"] and ctx["recorded"] and ctx["account_type"] == "zero_spread_commission_only" and (ctx["period_start"], ctx["period_end"]) == ("2026-11-09", "2026-12-31")
    assert ctx["avg_spread_pips"] == 0.0 and ctx["commission_usd_per_lot"] == 10.0 and ctx["commission_pips"] == pytest.approx(1.0) and ctx["total_cost_pips"] == pytest.approx(1.0)
    assert ctx["commission_excess_pips"] == pytest.approx(0.3) and "1.00 pip ≤ 1.5 pip" in ctx["detail"] and P.load_cost_attestation(tmp_path, REG_SHA) == (True, ctx["detail"])
    assert entry["n"] == 1 and entry["prev"] == "GENESIS" and entry["attestation"]["attested_by"] == "Account holder" and entry["recorded_by"].startswith("asistente")
    assert entry["attestation_sha256"] == ctx["attestation_sha256"] == P.attestation_sha256({"registry_sha256": REG_SHA, **HOLDER}) and entry["note"].startswith("valores")


@pytest.mark.parametrize("over,fragment", [
    ({"avg_spread_pips": 0.05}, "[0, 0.05)"), ({"avg_spread_pips": -0.1}, "[0, 0.05)"), ({"round_trip_commission_usd_per_lot": 0.0}, "debe ser > 0"),
    ({"round_trip_commission_usd_per_lot": 16.0, "total_cost_pips_equivalent": 1.6}, "supera el del contrato"), ({"total_cost_pips_equivalent": 0.5}, "no coincide"),
    ({"registry_sha256": "z" * 64}, "otro registro"), ({"period_start": "2027-01-01"}, "posterior"), ({"attested_by": ""}, "attested_by"), ({"source": None}, "source"),
    ({"round_trip_commission_usd_per_lot": "abc"}, "ilegible"), ({"period_end": "no-es-fecha"}, "ilegible")])
def test_a_commission_only_attestation_that_is_incoherent_optimistic_or_incomplete_is_rejected(tmp_path, over, fragment):
    enable(tmp_path)
    attest(tmp_path, record=False, **over)
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] is False and ctx["commission_only"] is False and fragment in ctx["detail"], ctx["detail"]
    with pytest.raises(ValueError):
        P.record_cost_attestation(tmp_path, REG_SHA, T3, "test")
    assert P.attestation_log(tmp_path) == []


def test_the_total_cost_limit_is_the_contract_total_and_a_zero_commission_account_is_not_a_real_cost(tmp_path):
    enable(tmp_path)
    attest(tmp_path, round_trip_commission_usd_per_lot=15.0, total_cost_pips_equivalent=1.5)                    # justo el coste total del contrato: admisible
    edge = P.cost_context(tmp_path, REG_SHA)
    assert edge["ok"] and edge["total_cost_pips"] == pytest.approx(1.5) and edge["commission_excess_pips"] == pytest.approx(0.8)
    attest(tmp_path, record=False, round_trip_commission_usd_per_lot=15.1, total_cost_pips_equivalent=1.51)
    assert "supera el del contrato" in P.cost_context(tmp_path, REG_SHA)["detail"]
    attest(tmp_path, record=False, avg_spread_pips=0.04, round_trip_commission_usd_per_lot=14.7, total_cost_pips_equivalent=1.51)
    assert "supera el del contrato" in P.cost_context(tmp_path, REG_SHA)["detail"]                               # el spread medio declarado también suma al total
    attest(tmp_path, record=False, total_cost_pips_equivalent=None)                                              # el total declarado es opcional: se calcula
    assert "sin efecto" in P.cost_context(tmp_path, REG_SHA)["detail"] and P.record_cost_attestation(tmp_path, REG_SHA, "2026-11-13T00:00:00+00:00", "test")["n"] == 2


def test_the_account_types_of_addendum_1_keep_their_component_limits_even_with_addendum_2(tmp_path):
    enable(tmp_path)
    attest(tmp_path, record=False, account_type="real", avg_spread_pips=0.7, round_trip_commission_usd_per_lot=7.0)
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] and not ctx["commission_only"] and not ctx["recorded"] and "atestado válido (real" in ctx["detail"]          # sin registro obligatorio: regla original
    attest(tmp_path, record=False, account_type="real", avg_spread_pips=0.7, round_trip_commission_usd_per_lot=10.0)
    assert "superan los asumidos" in P.cost_context(tmp_path, REG_SHA)["detail"]                                 # 10 USD/lote > 7: solo la vía commission-only admite el límite por coste total
    attest(tmp_path, record=False, account_type="demo_with_real_costs", avg_spread_pips=0.0, round_trip_commission_usd_per_lot=7.0)
    assert "spread cero" in P.cost_context(tmp_path, REG_SHA)["detail"]
    attest(tmp_path, record=False, account_type="demo")
    assert "account_type" in P.cost_context(tmp_path, REG_SHA)["detail"] and "zero_spread_commission_only" in P.cost_context(tmp_path, REG_SHA)["detail"]


def test_recording_is_idempotent_an_edit_voids_it_until_re_recorded_and_past_reports_keep_the_attestation_of_their_date(tmp_path):
    enable(tmp_path)
    e1 = attest(tmp_path)
    assert P.record_cost_attestation(tmp_path, REG_SHA, "2026-11-12T14:00:00+00:00", "test") == e1 and len(P.attestation_log(tmp_path)) == 1
    attest(tmp_path, record=False, period_end="2027-03-31")                                                      # el titular edita el archivo y aún no lo registra
    edited = P.cost_context(tmp_path, REG_SHA)
    assert not edited["ok"] and not edited["commission_only"] and "se editó" in edited["detail"]                # a prueba de fallos: vuelve a regir la adenda 1
    e2 = P.record_cost_attestation(tmp_path, REG_SHA, "2027-01-05T00:00:00+00:00", "titular")
    log = P.verify_attestation_log(tmp_path)
    assert log["ok"] and log["n"] == 2 and e2["n"] == 2 and e2["prev"] == e1["entry_sha256"] and log["head"]["entry_sha256"] == e2["entry_sha256"]
    assert P.cost_context(tmp_path, REG_SHA)["period_end"] == "2027-03-31"
    assert P.cost_context(tmp_path, REG_SHA, as_of="2026-12-15")["period_end"] == "2026-12-31"                   # un informe de diciembre no cambia por la renovación de enero
    assert P.cost_context(tmp_path, REG_SHA, as_of="2026-11-12T12:30:00+00:00")["ok"] is False                   # antes de registrarse (13:00) no existía
    assert P.cost_context(tmp_path, REG_SHA, as_of="2026-11-10")["detail"] == P.NO_ATTESTATION


def test_a_tampered_attestation_log_is_detected_and_voids_the_attestation(tmp_path):
    enable(tmp_path)
    attest(tmp_path)
    p = tmp_path / P.ATTESTATION_LOG_FILE
    doc = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    doc["attestation"]["round_trip_commission_usd_per_lot"] = 1.0                    # abaratar la comisión registrada
    p.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    bad = P.verify_attestation_log(tmp_path)
    assert not bad["ok"] and any("entrada 1" in x for x in bad["problems"])
    ctx = P.cost_context(tmp_path, REG_SHA)
    assert ctx["ok"] is False and "no verifica" in ctx["detail"]
    with pytest.raises(RuntimeError, match="no verifica"):
        P.record_cost_attestation(tmp_path, REG_SHA, T3, "test")
    p.write_text("{no es json\n", encoding="utf-8")
    assert not P.verify_attestation_log(tmp_path)["ok"] and P.cost_context(tmp_path, REG_SHA)["ok"] is False
    (tmp_path / P.ATTESTATION_FILE).unlink()
    assert P.cost_context(tmp_path, REG_SHA)["detail"] == P.NO_ATTESTATION


# ---------------------------------------------------------------------------
# Clasificador y puertas: el spread ≈ 0 cuenta SOLO por atestado y dentro de su periodo; ningún umbral cambia
# ---------------------------------------------------------------------------

def test_the_classifier_recognises_attested_zero_spread_entries_only_inside_the_attested_period(tmp_path):
    ctx = ctx_for(tmp_path)
    spec = [("2026-11-09T00:00:00+00:00", "FILLED", 0.0, True), ("2026-12-31T23:45:00+00:00", "FILLED", 0.0, True), ("2027-01-01T00:00:00+00:00", "FILLED", 0.0, True),
            ("2026-11-08T23:45:00+00:00", "FILLED", 0.049, True), ("2026-11-20T10:00:00+00:00", None, np.nan, None), ("2026-11-20T11:00:00+00:00", "NOT_EXECUTABLE", np.nan, None),
            ("2026-11-20T12:00:00+00:00", "FILLED", 0.0, False), ("2027-02-01T10:00:00+00:00", "FILLED", 0.9, True)]
    t1 = pd.DataFrame([{"entry_time": e, "obs_status": s, "obs_spread_pips": sp, "obs_candle_matches_plan": m} for e, s, sp, m in spec])
    observed = ["INFORMATIVE_ZERO_SPREAD"] * 4 + ["INFORMATIVE_NO_OBSERVED_QUOTE", "EXCLUDED_NOT_EXECUTABLE", "EXCLUDED_NOT_EXECUTABLE", "VALID_FORWARD"]
    assert list(PP.classify_trades(t1)) == observed                                                              # adenda 1: lo que se guarda en el ledger
    assert list(PP.classify_trades(t1, ctx)) == ["VALID_FORWARD", "VALID_FORWARD", "INFORMATIVE_ZERO_SPREAD", "INFORMATIVE_ZERO_SPREAD"] + observed[4:]
    assert list(PP.valid_basis(t1, ctx)) == ["COMMISSION_ONLY_ATTESTED", "COMMISSION_ONLY_ATTESTED", "", "", "", "", "", "OBSERVED_SPREAD"]
    assert list(PP.valid_basis(t1)) == [""] * 7 + ["OBSERVED_SPREAD"]
    assert PP.class_counts(t1, ctx) == {"VALID_FORWARD": 3, "INFORMATIVE_NO_OBSERVED_QUOTE": 1, "INFORMATIVE_ZERO_SPREAD": 2, "EXCLUDED_NOT_EXECUTABLE": 2}
    for void in (dict(ctx, ok=False), dict(ctx, commission_only=False), dict(ctx, period_end=None), {}, None):   # sin atestado vigente nada cambia
        assert list(PP.classify_trades(t1, void)) == observed and not PP.commission_only_active(void)
    assert PP.commission_only_active(ctx) and PP.classify_trades(t1.iloc[0:0], ctx).empty and PP.valid_basis(None, ctx).empty


def test_an_attested_commission_only_account_can_meet_all_twelve_gates_but_only_as_eligible_for_human_review(tmp_path):
    ctx = ctx_for(tmp_path)
    rows = prom(zero("H1|a", 1), zero("H4|b", 2), cost_context=ctx)
    a = rows.loc["H1|a"]
    assert failing(a) == [] and a["gates_passed"] == 12 and a["eligible_for_review"] and a["n_valid"] == 150 and a["n_valid_by_commission_only_attestation"] == 150
    assert a["n_valid_forward"] == 150 and a["n_informative_zero_spread"] == 0 and a["cost_observation"] == "COMMISSION_ONLY_ATTESTED" and a["promotion_blockers"] == ""
    assert rows.loc["H4|b"]["review_note"].startswith("POST HOC")                                               # elegible para revisión HUMANA: nada se promueve solo
    b = prom(zero("H1|a", 1), zero("H4|b", 2), attestation=OK).loc["H1|a"]                                      # los mismos datos sin la adenda 2
    assert b["n_valid"] == 0 and b["n_valid_by_commission_only_attestation"] == 0 and F(b["P1"]) and F(b["P10"]) and not b["eligible_for_review"] and b["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD"


@pytest.mark.parametrize("name,kwargs,gates", [("n=99", {"n": 99}, {"P1", "P7"}), ("expectativa negativa", {"mean": -0.10}, {"P2", "P3", "P4", "P7"}),
                                                ("LCB95 <= 0", {"mean": 0.03, "sd": 0.6}, {"P3"}), ("x1.5 negativa", {"x15_shift": -0.60}, {"P7"})])
def test_the_gate_thresholds_are_exactly_the_same_for_an_attested_account(tmp_path, name, kwargs, gates):
    ctx = ctx_for(tmp_path)
    a = prom(zero("H1|a", 1, **kwargs), zero("H4|b", 2), cost_context=ctx).loc["H1|a"]
    assert gates <= set(failing(a)) and not a["eligible_for_review"], (name, failing(a))
    assert prom(zero("H1|a", 1, n=100), zero("H4|b", 2), cost_context=ctx).loc["H1|a"]["P1"]                   # 100 sigue siendo el mínimo: ni 99 ni un umbral nuevo


def test_zero_spread_entries_outside_the_attested_period_stay_informative_and_keep_blocking_promotion(tmp_path):
    ctx = ctx_for(tmp_path, period_end="2026-11-20")                                                             # 12 días atestados: 36 de las 150 entradas (una cada 8 h)
    a = prom(zero("H1|a", 1), zero("H4|b", 2), cost_context=ctx).loc["H1|a"]
    assert a["n_valid"] == 36 and a["n_informative_zero_spread"] == 114 and F(a["P1"]) and F(a["P10"]) and not a["eligible_for_review"]
    assert a["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD" and "n_valid=36<100" in a["promotion_blockers"]   # ≥ 50 % de fills de spread cero SIN cubrir: sigue la regla de la adenda 1


def test_the_attested_commission_excess_is_charged_in_the_divergence_and_a_cheaper_commission_never_improves_it(tmp_path):
    ctx = ctx_for(tmp_path / "a")
    t, a = zero("c", 1)                                                                                          # entrada observada 0.4 pip mejor que el contrato; stop de 10 pip
    t1 = t[t["cost_mult"] == 1.0]
    dv = PF.divergence(t1, a, 200, ctx)
    assert dv["commission_excess_pips"] == pytest.approx(0.3) and dv["mean_delta_r"] == pytest.approx(0.04 - 0.03) and dv["divergence_ok"] is True
    assert dv["filled_zero_spread"] == 150 and dv["filled_zero_spread_attested"] == 150 and dv["cost_observation"] == "COMMISSION_ONLY_ATTESTED"
    raw = PF.divergence(t1, a, 200)                                                                              # adenda 1: sin atestado la divergencia ni se evalúa
    assert raw["mean_delta_r"] == pytest.approx(0.04) and raw["divergence_ok"] is None and raw["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD" and raw["commission_excess_pips"] == 0.0
    t_bad, a_bad = zero("c", 1, slip=0.3)                                                                        # entrada observada PEOR que el contrato y además comisión mayor
    bad = PF.divergence(t_bad[t_bad["cost_mult"] == 1.0], a_bad, 200, ctx)
    assert bad["mean_delta_r"] == pytest.approx(-0.03 - 0.03) and bad["divergence_ok"] is False
    assert F(prom(zero("H1|a", 1, slip=0.3), zero("H4|b", 2), cost_context=ctx).loc["H1|a"]["P10"])
    cheap = ctx_for(tmp_path / "b", round_trip_commission_usd_per_lot=5.0, total_cost_pips_equivalent=0.5)       # 0.5 pip < 0.7 asumido
    assert cheap["ok"] and cheap["commission_excess_pips"] == 0.0 and PF.divergence(t1, a, 200, cheap)["mean_delta_r"] == pytest.approx(0.04)


def test_without_a_valid_recorded_attestation_p12_and_p1_fail_even_with_the_addendum_written(tmp_path):
    ctx = ctx_for(tmp_path)
    void = dict(ctx, ok=False, commission_only=False, detail="atestado commission-only sin efecto: no está registrado en la cadena")
    a = prom(zero("H1|a", 1), zero("H4|b", 2), cost_context=void).loc["H1|a"]
    assert F(a["P12"]) and F(a["P1"]) and a["n_valid"] == 0 and "sin efecto" in a["promotion_blockers"] and not a["eligible_for_review"]


# ---------------------------------------------------------------------------
# process / verify: el ledger no se reescribe, las particiones selladas siguen reproduciéndose y toda deriva se detecta
# ---------------------------------------------------------------------------

def zero_spread_ledger(root: Path, reg: dict) -> tuple[PF.Ledger, pd.DataFrame]:
    """Ledger de 14 días en el que TODAS las entradas se observaron con spread 0 (un quote bid = ask 2 s después de cada apertura de entrada)."""
    bars = random_m15(FWD, 14, 1)
    probe = PF.Ledger(root / "probe")
    PF.ingest_candles(probe, bars, "t", now=NOW_FAR)
    PF.process(probe, reg, now=NOW_FAR, n_boot=50)
    tr = probe.read("trades")
    led = PF.Ledger(root / "led")
    PF.ingest_candles(led, bars, "t", now=NOW_FAR)
    for e in sorted(set(tr[tr["cost_mult"] == 1.0]["entry_time"])):
        t0 = pd.Timestamp(e)
        op = float(bars.loc[t0, "Open"])
        PF.ingest_quote(led, op, op, t0 + pd.Timedelta(seconds=2), "t", NOW_FAR)
    return led, bars


def test_process_counts_attested_zero_spread_trades_without_rewriting_the_ledger_and_sealed_days_still_replay(tmp_path):
    reg = make_registry([RULE_H1, RULE_H4])
    led, _ = zero_spread_ledger(tmp_path, reg)
    add_addendum(led, reg)
    before = PF.process(led, reg, now=NOW_FAR, n_boot=50)
    h1 = next(c for c in before["candidates"] if c["id"] == RULE_H1["id"])
    assert h1["n"] >= 30 and h1["n_valid"] == 0 and h1["evidence_classes"]["INFORMATIVE_ZERO_SPREAD"] == h1["n"] and before["ledger"]["n_sealed"] > 0      # adenda 1: todo informativo
    assert before["protocol_addendum"]["addendum_2"] == {"present": False, "addendum_sha256": None, "prev_addendum_sha256": None, "drift": []}
    files = {p.relative_to(led.root).as_posix(): p.read_bytes() for p in led.root.glob("2026-*/*.csv")}

    P.write_addendum_2(led.root, reg["registry_sha256"], "2026-11-23T00:00:00+00:00", {"decided_by": "titular (test)"}, S.ledger_state(led))
    attest(led.root, reg["registry_sha256"], when="2026-11-23T00:05:00+00:00", period_end="2026-11-18")            # el atestado cubre solo hasta el 18: parte de las entradas queda fuera
    after = PF.process(led, reg, now=NOW_FAR, n_boot=50)
    t = led.read("trades")
    t1 = t[(t["cost_mult"] == 1.0) & (t["candidate_id"] == RULE_H1["id"])]
    inside = int((pd.to_datetime(t1["entry_time"], utc=True).dt.strftime("%Y-%m-%d") <= "2026-11-18").sum())
    h1 = next(c for c in after["candidates"] if c["id"] == RULE_H1["id"])
    assert 0 < inside < len(t1) and h1["n_valid"] == inside == h1["n_valid_by_commission_only_attestation"] and h1["evidence_classes"]["INFORMATIVE_ZERO_SPREAD"] == len(t1) - inside
    assert h1["evidence_classes"]["VALID_FORWARD"] == inside and not h1["eligible_for_review"] and f"n_valid={inside}<100" in h1["promotion_blockers"]
    assert set(t1["evidence_class"]) == {"INFORMATIVE_ZERO_SPREAD"}                                              # el ledger conserva la clase OBSERVADA
    assert {p.relative_to(led.root).as_posix(): p.read_bytes() for p in led.root.glob("2026-*/*.csv")} == files  # ni un byte del ledger cambia al registrar el atestado
    assert after["ledger"]["ok"] and after["ledger"]["replay_mismatches"] == 0 and after["ledger"]["n_sealed"] == before["ledger"]["n_sealed"]
    pa = after["protocol_addendum"]
    assert pa["addendum_2"]["present"] and pa["addendum_2"]["drift"] == [] and pa["addendum_2"]["prev_addendum_sha256"] == pa["addendum_sha256"]
    assert pa["cost_attestation"]["ok"] and pa["cost_attestation"]["commission_only"] and pa["cost_attestation"]["period_end"] == "2026-11-18" and pa["cost_attestation"]["total_cost_pips"] == pytest.approx(1.0)
    saved = json.loads((led.root / "STATUS_LATEST.json").read_text(encoding="utf-8"))
    assert saved["protocol_addendum"]["cost_attestation"]["recorded"] is True and saved["global_state"] == "ABSTAIN"
    assert "n_valid_by_commission_only_attestation" in pd.read_csv(led.root / "PROMOTION_LATEST.csv").columns
    assert json.loads((led.root / P.ADDENDUM_2_FILE).read_text(encoding="utf-8"))["ledger_state_at_creation"]["closed_trades_x1"] > 0      # queda constancia de cuántas operaciones existían

    attest(led.root, reg["registry_sha256"], record=False, round_trip_commission_usd_per_lot=3.0, total_cost_pips_equivalent=0.3)          # edición sin registrar
    voided = PF.process(led, reg, now=NOW_FAR, n_boot=50)
    h1 = next(c for c in voided["candidates"] if c["id"] == RULE_H1["id"])
    assert h1["n_valid"] == 0 and not voided["protocol_addendum"]["cost_attestation"]["ok"] and voided["ledger"]["ok"]


def test_process_refuses_when_addendum_2_drifts_or_is_edited(tmp_path, monkeypatch):
    led, reg = loaded_ledger(tmp_path, days=6)
    add_addendum(led, reg)
    P.write_addendum_2(led.root, reg["registry_sha256"], T2, {"decided_by": "titular (test)"}, {})
    PF.process(led, reg, now=NOW_FAR, n_boot=50)
    monkeypatch.setitem(P.COMMISSION_ONLY_PROTOCOL, "max_total_cost_pips", 5.0)                                  # ampliar el coste total admitido después de fijarlo
    with pytest.raises(PF.DriftError) as exc:
        PF.process(led, reg, now=NOW_FAR, n_boot=50)
    assert exc.value.kind == "ADDENDUM_DRIFT" and "adenda 2" in str(exc.value) and "max_total_cost_pips" in str(exc.value)
    monkeypatch.setitem(P.COMMISSION_ONLY_PROTOCOL, "max_total_cost_pips", 1.5)
    PF.process(led, reg, now=NOW_FAR, n_boot=50)
    p = led.root / P.ADDENDUM_2_FILE
    unlock(p)
    p.write_text(p.read_text(encoding="utf-8").replace("titular (test)", "otra persona"), encoding="utf-8")
    with pytest.raises(PF.DriftError, match="modificado"):
        PF.process(led, reg, now=NOW_FAR, n_boot=50)


def test_verify_reports_the_chain_of_addenda_the_attestation_log_and_every_tampering(tmp_path, monkeypatch):
    led, reg = loaded_ledger(tmp_path, days=6)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: reg)
    add_addendum(led, reg)
    rep = PF.verify_report(led)
    assert rep["ok"] and rep["problems"] == [] and rep["addendum_2"]["present"] is False and rep["cost_attestation"]["log"] == {"ok": True, "n": 0, "problems": [], "head_entry_sha256": None, "head_recorded_utc": None, "file_matches_head": None}
    P.write_addendum_2(led.root, reg["registry_sha256"], T2, {"decided_by": "titular (test)"}, {})
    attest(led.root, reg["registry_sha256"])
    rep = PF.verify_report(led)
    assert rep["ok"] and rep["addendum_2"]["present"] and rep["addendum_2"]["chained_to_addendum_1"] and rep["addendum_2"]["prev_addendum_sha256"] == rep["addendum"]["addendum_sha256"]
    assert rep["cost_attestation"]["ok"] and rep["cost_attestation"]["commission_only"] and rep["cost_attestation"]["log"]["n"] == 1 and rep["cost_attestation"]["log"]["file_matches_head"] is True
    attest(led.root, reg["registry_sha256"], record=False, period_end="2027-06-30")                             # 1) atestado editado sin registrar
    rep = PF.verify_report(led)
    assert not rep["ok"] and any("COST_ATTESTATION.json no coincide" in x for x in rep["problems"]) and rep["cost_attestation"]["ok"] is False
    attest(led.root, reg["registry_sha256"], record=False)                                                       # restaurado: vuelve a coincidir con el registrado
    assert PF.verify_report(led)["ok"]
    log = led.root / P.ATTESTATION_LOG_FILE                                                                      # 2) registro de atestados manipulado
    original = log.read_text(encoding="utf-8")
    log.write_text(original.replace('"recorded_by": "test"', '"recorded_by": "nadie"'), encoding="utf-8")
    rep = PF.verify_report(led)
    assert not rep["ok"] and any(x.startswith("registro de atestados") for x in rep["problems"])
    log.write_text(original, encoding="utf-8")
    p = led.root / P.ADDENDUM_2_FILE                                                                             # 3) adenda 2 manipulada
    unlock(p)
    p.write_text(p.read_text(encoding="utf-8").replace("titular (test)", "otra persona"), encoding="utf-8")
    rep = PF.verify_report(led)
    assert not rep["ok"] and any(x.startswith("adenda 2") and "modificado" in x for x in rep["problems"]) and rep["cost_attestation"]["ok"] is False


# ---------------------------------------------------------------------------
# CLI, preflight y servicio (nunca tocan el ledger real ni el terminal real)
# ---------------------------------------------------------------------------

@pytest.fixture()
def cli(tmp_path, monkeypatch):
    env = service_env(tmp_path, with_addendum=False, spread_pips=0.0)                # terminal simulado de spread cero
    monkeypatch.chdir(tmp_path)
    root = env.ledger.root

    class TmpLedger(PF.Ledger):
        def __init__(self, r: Any = None) -> None:
            super().__init__(root)

    monkeypatch.setattr(PF, "Ledger", TmpLedger)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    monkeypatch.setattr(S, "import_mt5", lambda: env.fake)
    return env


def test_cli_addendum_2_needs_a_named_decision_and_addendum_1_then_is_written_once_and_logged(cli, capsys):
    assert PF.main(["amend-protocol", "--addendum", "2"]) == 2 and "--decided-by" in capsys.readouterr().out
    assert PF.main(["amend-protocol", "--addendum", "2", "--decided-by", "Titular de la cuenta"]) == 2 and "adenda 1" in capsys.readouterr().out
    assert PF.main(["amend-protocol"]) == 0                                                                      # la adenda 1 sigue siendo la opción por defecto
    capsys.readouterr()
    assert PF.main(["amend-protocol", "--addendum", "2", "--decided-by", "Titular de la cuenta", "--note", "cuenta Zero"]) == 0
    out = json.loads(capsys.readouterr().out)
    add1, add2 = P.load_addendum(cli.ledger.root), P.load_addendum_2(cli.ledger.root)
    assert out["addendum_sha256"] == add2["addendum_sha256"] and out["prev_addendum_sha256"] == add1["addendum_sha256"] and out["decided_by"] == "Titular de la cuenta"
    assert out["ledger_state_at_creation"]["closed_trades_x1"] == 0 and add2["decision"]["note"] == "cuenta Zero" and "P1-P11 no cambian" in out["note"]
    assert PF.main(["amend-protocol", "--addendum", "2", "--decided-by", "otro"]) == 0 and "ya existe" in capsys.readouterr().out
    assert kinds(cli.ledger.root) == ["ADDENDUM_WRITTEN", "ADDENDUM_2_WRITTEN"] and H.EventLog(cli.ledger.root).verify()["ok"]


def test_cli_attest_costs_records_the_holders_file_once_and_refuses_an_invalid_one(cli, capsys):
    assert PF.main(["attest-costs", "--recorded-by", "asistente"]) == 2 and "sin COST_ATTESTATION.json" in capsys.readouterr().out
    add_addendum(cli.ledger, cli.reg)
    P.write_addendum_2(cli.ledger.root, cli.reg["registry_sha256"], T2, {"decided_by": "titular"}, {})
    attest(cli.ledger.root, cli.reg["registry_sha256"], record=False, round_trip_commission_usd_per_lot=16.0, total_cost_pips_equivalent=1.6)
    assert PF.main(["attest-costs", "--recorded-by", "asistente"]) == 2 and "supera el del contrato" in capsys.readouterr().out and P.attestation_log(cli.ledger.root) == []
    attest(cli.ledger.root, cli.reg["registry_sha256"], record=False)
    assert PF.main(["attest-costs", "--recorded-by", "asistente (transcripción)", "--note", "valores del titular"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["new_entry"] is True and out["n"] == 1 and out["p12_ok"] is True and out["commission_only"] is True and "1.00 pip" in out["validation"] and out["recorded_by"].startswith("asistente")
    assert PF.main(["attest-costs", "--recorded-by", "otra vez"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["new_entry"] is False and again["n"] == 1 and again["entry_sha256"] == out["entry_sha256"]
    assert kinds(cli.ledger.root).count("COST_ATTESTATION_RECORDED") == 1 and len(P.attestation_log(cli.ledger.root)) == 1


def test_preflight_treats_zero_spread_as_expected_only_for_an_attested_account(cli):
    by = lambda: {c["id"]: c for c in S.preflight_all("EURUSDz", cli.ledger, cli.clock, module=cli.fake, env={})["checks"]}          # noqa: E731
    add_addendum(cli.ledger, cli.reg)
    c = by()
    assert c["spread_realism"]["status"] == "WARN" and "INFORMATIVE_ZERO_SPREAD" in c["spread_realism"]["detail"] and "addendum_2" not in c and "cost_attestation" not in c
    P.write_addendum_2(cli.ledger.root, cli.reg["registry_sha256"], T2, {"decided_by": "titular"}, {})
    attest(cli.ledger.root, cli.reg["registry_sha256"], record=False)
    c = by()
    assert c["addendum_2"]["status"] == "PASS" and c["cost_attestation"]["status"] == "WARN" and "attest-costs" in c["cost_attestation"]["fix"] and c["spread_realism"]["status"] == "WARN"
    P.record_cost_attestation(cli.ledger.root, cli.reg["registry_sha256"], T3, "test")
    rep = S.preflight_all("EURUSDz", cli.ledger, cli.clock, module=cli.fake, env={})
    c = {x["id"]: x for x in rep["checks"]}
    assert rep["ok"] and c["cost_attestation"]["status"] == "PASS" and c["spread_realism"]["status"] == "PASS" and "commission-only" in c["spread_realism"]["title"]
    assert "10 USD/lote = 1.00 pip" in c["spread_realism"]["detail"] and "las puertas siguen usando 1.5 pip" in c["spread_realism"]["detail"]
    assert "commission-only atestada" in S.format_preflight(rep)
    cli.fake.spread_pips = 1.0                                                                                  # la cuenta atestada amplía el spread (rollover): se dice cuánto cuesta de verdad
    c = by()
    assert c["spread_realism"]["status"] == "WARN" and "1.00 pip + comisión atestada 1.00 pip = 2.00 pip" in c["spread_realism"]["detail"] and "por encima de los 1.5 pip del contrato" in c["spread_realism"]["detail"]
    cli.fake.spread_pips = 0.3
    c = by()
    assert c["spread_realism"]["status"] == "PASS" and "= 1.30 pip de coste real ahora (dentro de los 1.5 pip del contrato)" in c["spread_realism"]["detail"]
    cli.fake.spread_pips = 0.0
    monkey = cli.ledger.root / P.ADDENDUM_2_FILE
    unlock(monkey)
    monkey.write_text(monkey.read_text(encoding="utf-8").replace('"titular"', '"otro"'), encoding="utf-8")
    c = by()
    assert c["addendum_2"]["status"] == "FAIL" and c["spread_realism"]["status"] == "WARN"                      # adenda 2 manipulada: bloquea el arranque y vuelve la regla original


def test_the_service_stops_flagging_zero_spread_once_the_account_is_attested(tmp_path):
    env = service_env(tmp_path, spread_pips=0.0)
    now = env.clock()
    assert S._commission_only_attested(env.ledger, env.reg) is False
    state = S.ServiceState(started_utc="x")
    state.last_spread_pips = 0.0
    S._spread_health(env.monitor, env.cfg, state, now, True, S._commission_only_attested(env.ledger, env.reg))
    assert kinds(env.ledger.root) == ["SPREAD_ZERO_DEMO"]                                                       # sin atestado: aviso de demo de spread cero
    P.write_addendum_2(env.ledger.root, env.reg["registry_sha256"], T2, {"decided_by": "titular"}, {})
    attest(env.ledger.root, env.reg["registry_sha256"])
    assert S._commission_only_attested(env.ledger, env.reg) is True
    env2 = service_env(tmp_path / "b", spread_pips=0.0)
    S._spread_health(env2.monitor, env2.cfg, state, now, True, True)
    assert kinds(env2.ledger.root) == []                                                                         # atestada: el spread ≈ 0 es lo esperado y no se avisa
    state.last_spread_pips = 5.0
    S._spread_health(env2.monitor, env2.cfg, state, now, True, True)
    S._spread_health(env2.monitor, env2.cfg, state, now, True, True)
    assert kinds(env2.ledger.root) == ["SPREAD_ANOMALY"]                                                         # un spread anómalo se sigue avisando igual


# ---------------------------------------------------------------------------
# Informes: explican la adenda 2, cuentan «por atestado» y respetan la fecha de corte
# ---------------------------------------------------------------------------

def test_reports_explain_the_attested_account_count_by_attestation_and_respect_the_cutoff_date(tmp_path):
    reg = make_registry([RULE_H1, RULE_H4])
    led = PF.Ledger(tmp_path / "l")
    now = pd.Timestamp("2026-12-30", tz="UTC")
    PF.ingest_candles(led, fx_m15(FWD, 6, 1), "t", now=now)
    add_addendum(led, reg)
    P.write_addendum_2(led.root, reg["registry_sha256"], T2, {"decided_by": "titular (test)"}, {})
    attest(led.root, reg["registry_sha256"])
    PF.process(led, reg, now=now, n_boot=50)
    c = R.build_context(led, reg, None, 100)
    assert c.cost["ok"] and c.cost["commission_only"] and c.addendum_2 is not None
    pairs = [zero(RULE_H1["id"], 1), zero(RULE_H4["id"], 2)]
    trades, audit = pd.concat([p[0] for p in pairs], ignore_index=True), pd.concat([p[1] for p in pairs], ignore_index=True)
    ev = PF.evidence_table(reg["candidates"], trades, audit, 100, c.cost)
    pr = PP.promotion_table(reg["candidates"], trades, audit, ledger_ok=True, replay_mismatches=0, invalidating=0, addendum_ok=True, n_boot=100, cost_context=c.cost)
    full = dataclasses.replace(c, trades=trades, audit=audit, ev=ev, prom=pr, attestation=(True, c.cost["detail"]))
    for text in (R.daily_markdown(full, "2026-12-04"), R.weekly_markdown(full, "2026-11-29"), R.final_markdown(full)):
        assert "Adenda 2 — cuenta commission-only atestada" in text and "de ellas, por atestado (adenda 2)" in text and "adendas 1 y 2; nunca automáticas" in text
        assert "todas las puertas se siguen calculando con el coste del contrato" in text and "1.00 pip** de coste total atestado" in text and "Atestado commission-only (10 USD/lote; no observado)" in text
        assert "- Adenda 2 (commission-only, decisión humana de 2026-11-12; encadenada a la adenda 1): `" in text and "- Atestado de costes registrado en la cadena" in text
        assert "solo dentro de su periodo (2026-11-09 a 2026-12-31)" in text and "se le resta el exceso de la comisión atestada" in text and "COMMISSION_ONLY_ATTESTED" in text
        assert "no aptas para promoción**; el coste pre-registrado es solo una referencia" not in text and "**Decisión vigente: ABSTAIN.**" in text
        assert not H.contains_trade_advice(text.replace("compra/venta automática", ""))                         # la única mención es la negación explícita de la cabecera
        row = next(ln for ln in text.splitlines() if ln.startswith("| " + R._cid(RULE_H1["id"])) and "INITIAL_EVIDENCE_MET" in ln)
        assert [x.strip() for x in row.split(" | ")[1:6]] == ["150", "150", "0", "0", "0"]                      # 150 válidas, las 150 por atestado
    assert "sí (revisión humana)" in R.final_markdown(full) and "Cuenta commission-only atestada (adenda 2):" in R.final_markdown(full) and "no una observación" in R.final_markdown(full)
    costs = R._section_costs(full)
    assert "Fills del periodo atestado: 300 · spread observado medio 0.00 pip · con spread ≥ 0.05 pip: 0 (0%)" in costs and "= **1.00 pip** (contrato: 1.5 pip)" in costs and "no es coherente" not in costs
    widened = audit.copy()                                                                                       # 30 de los 300 fills con el spread ampliado a 1 pip (p. ej. rollover)
    idx = widened.index[(widened["stage"] == "EXECUTION") & (widened["status"] == "FILLED")][:30]
    widened.loc[idx, "spread_observed_pips"] = 1.0
    costs = R._section_costs(dataclasses.replace(full, audit=widened))
    assert "spread observado medio 0.10 pip · con spread ≥ 0.05 pip: 30 (10%)" in costs and "= **1.10 pip**" in costs and "no es coherente con el spread medio atestado (0 pip)" in costs
    early = R.build_context(led, reg, pd.Timestamp("2026-11-12T12:30", tz="UTC"), 100)                           # adenda 2 escrita (12:00) pero atestado aún sin registrar (13:00)
    assert early.addendum_2 is not None and early.cost["ok"] is False and not R._attested(early)
    before = R.build_context(led, reg, pd.Timestamp("2026-11-11", tz="UTC"), 100)                                # antes de la adenda 2: el informe es el de la adenda 1
    old = R.daily_markdown(before, "2026-11-10")
    assert before.addendum_2 is None and "(adenda 1; nunca automáticas)" in old and "Adenda 2" not in old and "sin COST_ATTESTATION.json" in old
