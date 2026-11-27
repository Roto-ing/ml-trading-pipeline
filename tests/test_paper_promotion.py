# Este archivo: pruebas de las reglas de promocion del paper forward.
"""Clases de evidencia, puertas de promoción P1-P12, presentación de muestras pequeñas y plazo hacia 100 operaciones."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from pf_helpers import FWD, NOW_FAR, RULE_H1, RULE_H4, audit_rows, make_registry, random_m15, trades_table

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_promotion as PP
from ml_trading_pipeline import paper_protocol as P

OK = (True, "atestado válido (real, 2026-11-09 → 2026-12-09)")
CANDS = [{"id": "H1|a", "post_hoc": False, "tf": "H1", "role": "test", "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 300}},
         {"id": "H4|b", "post_hoc": True, "tf": "H4", "role": "test", "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 100}}]


def T(x) -> bool:
    """Verdadero explícito (las celdas de un DataFrame son ``np.bool_``, no ``bool``; NaN/None = no aplicable)."""
    return (not pd.isna(x)) and bool(x)


def F(x) -> bool:
    """Falso explícito: distinto de «no aplicable»."""
    return (not pd.isna(x)) and not bool(x)


def strong(cid: str, seed: int, n: int = 150, **over):
    """Operaciones + auditoría de un candidato con ventaja clara y ejecución observada sana; ``over`` modifica la serie (media, r, spread...) o la auditoría (n_filled, mismatch...)."""
    a_kw = {k: over.pop(k) for k in ("n_orders", "n_filled", "mismatch") if k in over}
    a_spread = over.pop("a_spread", 0.9)
    t = trades_table(n, cid=cid, seed=seed, **over)
    n_t = int(t[t["cost_mult"] == 1.0].shape[0])
    a = audit_rows(a_kw.get("n_orders", n_t), a_kw.get("n_filled", n_t), cid=cid, spread=a_spread, mismatch=a_kw.get("mismatch", 0), step_hours=over.get("step_hours", 8.0))
    return t, a


def prom(*pairs, **kw) -> pd.DataFrame:
    trades = pd.concat([p[0] for p in pairs], ignore_index=True)
    audit = pd.concat([p[1] for p in pairs], ignore_index=True)
    cands = [c for c in CANDS if c["id"] in set(trades["candidate_id"])]
    kw.setdefault("n_boot", 300)
    return PP.promotion_table(cands, trades, audit, **kw).set_index("candidate_id")


def failing(row: pd.Series) -> list[str]:
    return [g for g in PP.GATE_IDS if row[g] is False or (not pd.isna(row[g]) and not bool(row[g]))]


# ---------------------------------------------------------------------------
# Clases de evidencia
# ---------------------------------------------------------------------------

def test_every_trade_is_classified_into_exactly_one_evidence_class_by_its_observed_execution():
    base = trades_table(4, cid="c")
    t1 = base[base["cost_mult"] == 1.0].reset_index(drop=True)
    t1.loc[0, ["obs_status", "obs_spread_pips"]] = ["FILLED", 0.9]                                       # válida
    t1.loc[1, ["obs_status", "obs_spread_pips"]] = ["FILLED", 0.0]                                       # spread cero de la demo
    t1.loc[2, ["obs_status", "obs_spread_pips"]] = [None, np.nan]                                         # sin quote observado
    t1.loc[3, ["obs_status", "obs_spread_pips"]] = ["NOT_EXECUTABLE", np.nan]                             # cancelada / tardía
    assert list(PP.classify_trades(t1)) == ["VALID_FORWARD", "INFORMATIVE_ZERO_SPREAD", "INFORMATIVE_NO_OBSERVED_QUOTE", "EXCLUDED_NOT_EXECUTABLE"]
    assert PP.class_counts(t1) == {"VALID_FORWARD": 1, "INFORMATIVE_NO_OBSERVED_QUOTE": 1, "INFORMATIVE_ZERO_SPREAD": 1, "EXCLUDED_NOT_EXECUTABLE": 1}
    assert PP.classify_trades(t1.iloc[0:0]).empty and PP.classify_trades(None).empty


@pytest.mark.parametrize("spread,expected", [(0.0, "INFORMATIVE_ZERO_SPREAD"), (0.049, "INFORMATIVE_ZERO_SPREAD"), (0.05, "VALID_FORWARD"), (0.8, "VALID_FORWARD")])
def test_the_zero_spread_boundary_is_half_a_point(spread, expected):
    t1 = trades_table(1, cid="c", klass="VALID_FORWARD", spread=spread)
    t1 = t1[t1["cost_mult"] == 1.0]
    assert PP.classify_trades(t1).iloc[0] == expected


def test_a_filled_order_whose_effective_candle_differs_from_the_plan_is_not_valid_evidence():
    t1 = trades_table(2, cid="c")
    t1 = t1[t1["cost_mult"] == 1.0].reset_index(drop=True)
    t1.loc[0, "obs_candle_matches_plan"] = False
    assert list(PP.classify_trades(t1)) == ["EXCLUDED_NOT_EXECUTABLE", "VALID_FORWARD"]


def test_a_zero_spread_demo_produces_only_informative_data_and_a_candidate_that_can_never_be_promoted():
    rows = prom(strong("H1|a", 1, klass="INFORMATIVE_ZERO_SPREAD", a_spread=0.0), strong("H4|b", 2, klass="INFORMATIVE_ZERO_SPREAD", a_spread=0.0), attestation=OK)
    a = rows.loc["H1|a"]
    assert a["n_valid_forward"] == 0 and a["n_informative_zero_spread"] == 150 and a["n_valid"] == 0 and a["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD"
    assert F(a["P1"]) and F(a["P10"]) and not a["eligible_for_review"] and a["gates_passed"] < 12
    assert "n_valid=0<100" in a["promotion_blockers"] and "spread observado ≈ 0" in a["promotion_blockers"]
    ev = PF.evidence_table([CANDS[0]], trades_table(150, cid="H1|a", klass="INFORMATIVE_ZERO_SPREAD"), audit_rows(150, 150, cid="H1|a", spread=0.0), 300).iloc[0]
    assert ev["evidence_status"] == "PENDING_LIVE_COSTS" and ev["div_cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD"          # jamás INITIAL_EVIDENCE_MET con spread cero


def test_half_zero_spread_fills_already_make_the_cost_observation_unpromotable_but_a_minority_does_not():
    half = PF.divergence(trades_table(150, cid="c")[lambda d: d["cost_mult"] == 1.0], pd.concat([audit_rows(75, 75, "c", 0.0), audit_rows(75, 75, "c", 0.9).assign(order_id=lambda d: "x" + d["order_id"])]), 200)
    assert half["zero_spread_share"] == pytest.approx(0.5) and half["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD" and half["divergence_ok"] is None
    minority = PF.divergence(trades_table(150, cid="c")[lambda d: d["cost_mult"] == 1.0], pd.concat([audit_rows(40, 40, "c", 0.0), audit_rows(110, 110, "c", 0.9).assign(order_id=lambda d: "x" + d["order_id"])]), 200)
    assert minority["cost_observation"] == "OBSERVED" and minority["divergence_ok"] is True


# ---------------------------------------------------------------------------
# Puertas P1-P12
# ---------------------------------------------------------------------------

def test_a_clear_edge_with_healthy_execution_passes_all_twelve_gates_and_is_only_eligible_for_human_review():
    rows = prom(strong("H1|a", 1), strong("H4|b", 2), attestation=OK)
    a = rows.loc["H1|a"]
    assert failing(a) == [] and a["gates_passed"] == 12 and a["eligible_for_review"] and a["promotion_blockers"] == "" and a["n_valid"] == 150 and a["cost_observation"] == "OBSERVED"
    assert a["review_note"] == "" and rows.loc["H4|b"]["review_note"].startswith("POST HOC") and bool(rows.loc["H4|b"]["post_hoc"])


def test_without_the_cost_attestation_even_a_perfect_candidate_cannot_be_eligible():
    a = prom(strong("H1|a", 1), strong("H4|b", 2)).loc["H1|a"]                                           # atestado por defecto: no hay
    assert failing(a) == ["P12"] and not a["eligible_for_review"] and "P12" in a["promotion_blockers"] and a["gates_passed"] == 11


def test_a_single_candidate_cannot_pass_the_multiplicity_gate_because_the_deflated_sharpe_is_undefined():
    a = prom(strong("H1|a", 1), attestation=OK).loc["H1|a"]
    assert np.isnan(a["dsr"]) and F(a["P9"]) and not a["eligible_for_review"]


@pytest.mark.parametrize("name,kwargs,gates", [
    ("n=99", {"n": 99}, {"P1", "P7"}),
    ("negative edge", {"mean": -0.10}, {"P2", "P3", "P4", "P7"}),
    ("weak edge (LCB95 <= 0)", {"mean": 0.03, "sd": 0.6}, {"P3"}),
    ("x1.5 turns negative", {"x15_shift": -0.60}, {"P7"}),
])
def test_each_failing_condition_blocks_eligibility_and_names_the_gate(name, kwargs, gates):
    a = prom(strong("H1|a", 1, **kwargs), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    assert gates <= set(failing(a)) and not a["eligible_for_review"] and all(g in a["promotion_blockers"] for g in gates if g != "P2"), (name, failing(a))


def test_exactly_one_hundred_valid_operations_satisfy_the_minimum_and_ninety_nine_do_not():
    a100 = prom(strong("H1|a", 1, n=100), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    a99 = prom(strong("H1|a", 1, n=99), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    assert T(a100["P1"]) and T(a100["P7"]) and a100["eligible_for_review"] and F(a99["P1"]) and "n_valid=99<100" in a99["promotion_blockers"] and not a99["eligible_for_review"]


def test_time_instability_is_caught_by_the_block_gate():
    r = np.r_[np.full(40, 0.8), np.full(40, -0.2), np.full(40, -0.2), np.full(40, 0.2)] + np.random.default_rng(0).normal(0, 0.01, 160)       # solo 2 de 4 bloques positivos y uno aporta > 100 % del R
    a = prom(strong("H1|a", 1, r=r), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    assert a["blocks_positive"] == 2 and a["best_block_share"] > 0.5 and F(a["P5"]) and T(a["P2"]) and not a["eligible_for_review"]


def test_an_edge_that_lives_in_a_single_session_fails_the_leave_best_session_out_gate():
    rng = np.random.default_rng(3)
    r = np.array([0.9 if i % 3 == 0 else -0.2 for i in range(150)]) + rng.normal(0, 0.3, 150)           # entradas 00/08/16 h UTC: solo ASIA gana
    a = prom(strong("H1|a", 1, r=r), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    assert T(a["P2"]) and F(a["P6"]) and not a["eligible_for_review"] and set(a["sessions"]) == {"ASIA", "LONDON", "NEWYORK"} and "P6" in a["promotion_blockers"]


def test_a_single_session_makes_the_session_gate_not_applicable_without_blocking_it():
    a = prom(strong("H1|a", 1, step_hours=24.0), strong("H4|b", 2, step_hours=24.0), attestation=OK).loc["H1|a"]
    assert pd.isna(a["P6"]) and a["gates_passed"] == 11 and a["eligible_for_review"]


def test_a_deep_drawdown_fails_the_drawdown_gate_even_if_the_average_is_positive():
    r = np.r_[np.full(20, -1.0), np.full(130, 0.5)] + np.random.default_rng(1).normal(0, 0.05, 150)       # 20 pérdidas de 1 R seguidas con 1 % de riesgo = −20 %
    a = prom(strong("H1|a", 1, r=r), strong("H4|b", 2), attestation=OK).loc["H1|a"]
    assert T(a["P2"]) and F(a["P8"]) and a["valid_max_dd"] < -0.15 and not a["eligible_for_review"]


@pytest.mark.parametrize("kwargs", [{"n_filled": 90}, {"mismatch": 1}])
def test_execution_divergence_fails_the_parity_gate(kwargs):
    a = prom(strong("H1|a", 1, **kwargs), strong("H4|b", 2), attestation=OK).loc["H1|a"]               # 60 % de órdenes ejecutadas, o una vela efectiva distinta de la planificada
    assert failing(a) == ["P10"] and not a["eligible_for_review"] and "P10: la ejecución observada se aleja del contrato" in a["promotion_blockers"]


def test_a_corrupt_ledger_a_replay_mismatch_or_one_invalidating_incident_each_block_promotion():
    pairs = (strong("H1|a", 1), strong("H4|b", 2))
    assert failing(prom(*pairs, attestation=OK, ledger_ok=False).loc["H1|a"]) == ["P10"]
    assert failing(prom(*pairs, attestation=OK, replay_mismatches=1).loc["H1|a"]) == ["P10"]
    a = prom(*pairs, attestation=OK, invalidating=1).loc["H1|a"]
    assert failing(a) == ["P11"] and not a["eligible_for_review"]


def test_without_a_valid_addendum_nothing_is_eligible_even_if_every_gate_holds():
    a = prom(strong("H1|a", 1), strong("H4|b", 2), attestation=OK, addendum_ok=False).loc["H1|a"]
    assert failing(a) == [] and not a["eligible_for_review"] and a["promotion_blockers"].startswith("ADENDA")


def test_informative_or_excluded_operations_never_count_toward_the_hundred():
    t_valid, a_valid = strong("H1|a", 1, n=60)
    t_inf, _ = strong("H1|a", 5, n=60, klass="INFORMATIVE_NO_OBSERVED_QUOTE")
    t_inf["trade_id"] = "inf" + t_inf["trade_id"]
    t_exc, _ = strong("H1|a", 6, n=40, klass="EXCLUDED_NOT_EXECUTABLE")
    t_exc["trade_id"] = "exc" + t_exc["trade_id"]
    ref = strong("H4|b", 2)
    row = prom((pd.concat([t_valid, t_inf, t_exc], ignore_index=True), a_valid), ref, attestation=OK).loc["H1|a"]
    assert (row["n_valid_forward"], row["n_informative_no_observed_quote"], row["n_excluded_not_executable"], row["n_valid"]) == (60, 60, 40, 60)
    assert F(row["P1"]) and not row["eligible_for_review"] and "n_valid=60<100" in row["promotion_blockers"]


# ---------------------------------------------------------------------------
# Presentación: sin resultados con muestras pequeñas
# ---------------------------------------------------------------------------

def test_estimates_are_withheld_below_thirty_operations_but_counts_and_status_remain():
    ev = PF.evidence_table(CANDS, pd.concat([trades_table(29, cid="H1|a", seed=1), trades_table(30, cid="H4|b", seed=2)], ignore_index=True), pd.DataFrame(), 200).set_index("candidate_id")
    pub = PP.withhold_small_samples(ev.reset_index()).set_index("candidate_id")
    small, ok = pub.loc["H1|a"], pub.loc["H4|b"]
    assert bool(small["estimates_withheld"]) and not bool(ok["estimates_withheld"])
    assert all(np.isnan(small[c]) for c in ("mean_r", "lcb95", "ucb95", "lcb99", "pf", "win", "max_dd", "mean_r_x1_5")) and small["n"] == 29 and small["evidence_status"] == "INSUFFICIENT_DATA"
    assert np.isfinite(ok["mean_r"]) and np.isfinite(ok["lcb95"]) and ok["n"] == 30
    assert np.isfinite(ev.loc["H1|a", "mean_r"])                                                          # la tabla interna conserva el cálculo; solo la copia publicada se recorta


def test_process_publishes_only_counts_for_small_samples_and_estimates_once_thirty_trades_exist(tmp_path):
    led = PF.Ledger(tmp_path / "l")
    PF.ingest_candles(led, random_m15(FWD, 14, 1), "t", now=NOW_FAR)
    st = PF.process(led, make_registry([RULE_H1, RULE_H4]), now=NOW_FAR, n_boot=100)
    h1 = next(c for c in st["candidates"] if c["id"] == RULE_H1["id"])
    h4 = next(c for c in st["candidates"] if c["id"] == RULE_H4["id"])
    assert h1["n"] >= 30 and h1["estimates_withheld"] is False and np.isfinite(h1["mean_r"])
    assert h4["n"] < 30 and h4["estimates_withheld"] is True and np.isnan(h4["mean_r"]) and np.isnan(h4["lcb95"]) and np.isnan(h4["pf"])
    saved = json.loads((led.root / "STATUS_LATEST.json").read_text(encoding="utf-8"))["candidates"]
    saved_h4 = next(c for c in saved if c["id"] == RULE_H4["id"])
    assert saved_h4["estimates_withheld"] is True and saved_h4["mean_r"] is None and saved_h4["n"] == h4["n"]                  # en el JSON publicado: nulo, nunca un número de una muestra pequeña
    csv = pd.read_csv(led.root / "EVIDENCE_LATEST.csv").set_index("candidate_id")
    assert bool(csv.loc[RULE_H4["id"], "estimates_withheld"]) and pd.isna(csv.loc[RULE_H4["id"], "mean_r"]) and csv.loc[RULE_H4["id"], "n"] == h4["n"]
    assert not any(c["eligible_for_review"] for c in st["candidates"]) and st["global_state"] == "ABSTAIN"


# ---------------------------------------------------------------------------
# Bloques y sesiones
# ---------------------------------------------------------------------------

def test_time_blocks_need_eight_operations_and_report_the_best_block_share():
    assert all(np.isnan(x) for x in PP._blocks(np.arange(7.0)))
    pos, share = PP._blocks(np.r_[np.full(10, 1.0), np.full(10, 1.0), np.full(10, 1.0), np.full(10, 1.0)])
    assert pos == 4 and share == pytest.approx(0.25)
    pos, share = PP._blocks(np.r_[np.full(10, 3.0), np.full(10, -1.0), np.full(10, 1.0), np.full(10, 1.0)])
    assert pos == 3 and share == pytest.approx(30 / 40)


def test_session_tables_hide_statistics_for_cells_with_fewer_than_ten_operations():
    t = trades_table(60, cid="c", step_hours=1.0)                                                         # entradas cada hora desde las 00:00 UTC: 21 ASIA, 17 LONDON, 16 NEWYORK, 6 LATE
    s = PP.sessions_table(t[t["cost_mult"] == 1.0]).set_index("session")
    assert s["n"].to_dict() == {"ASIA": 21, "LONDON": 17, "NEWYORK": 16, "LATE": 6}
    assert np.isnan(s.loc["LATE", "mean_r"]) and np.isnan(s.loc["LATE", "pf"]) and np.isnan(s.loc["LATE", "win"])
    assert np.isfinite(s.loc["ASIA", "mean_r"]) and np.isfinite(s.loc["NEWYORK", "pf"]) and PP.sessions_table(pd.DataFrame()).empty and PP.sessions_table(None).empty


# ---------------------------------------------------------------------------
# Plazo hacia 100 operaciones
# ---------------------------------------------------------------------------

def test_early_eta_uses_the_research_pace_and_says_so():
    e = PP.eta_to_target(n_now=3, target=100, days_post_warmup=10.0, research_rate=0.5, warmup_remaining_days=0.0)
    assert e["pace_source"] == "research" and e["pace_modified"] is None and e["rate_used_per_day"] == 0.5 and e["eta_days"] == pytest.approx(194.0) and e["rate_obs_per_day"] == pytest.approx(0.3)
    assert "no concluyente" in PP.pace_explanation(e) and "ritmo de investigación" in PP.pace_explanation(e)


def test_the_observed_pace_takes_over_after_thirty_days_and_ten_trades_and_flags_whether_it_changes_the_estimate():
    same = PP.eta_to_target(n_now=24, target=100, days_post_warmup=60.0, research_rate=0.4, warmup_remaining_days=0.0)
    assert same["pace_source"] == "observed" and same["rate_used_per_day"] == pytest.approx(0.4) and same["eta_days"] == pytest.approx(190.0) and same["pace_modified"] is False
    assert same["rate_lo80"] < 0.4 < same["rate_hi80"] and "no cambia" in PP.pace_explanation(same)
    diff = PP.eta_to_target(n_now=24, target=100, days_post_warmup=60.0, research_rate=1.0, warmup_remaining_days=5.0)
    assert diff["pace_modified"] is True and diff["eta_days"] == pytest.approx(195.0) and " cambia " in PP.pace_explanation(diff)
    assert PP.eta_to_target(n_now=9, target=100, days_post_warmup=90.0, research_rate=0.4, warmup_remaining_days=0.0)["pace_source"] == "research"          # < 10 operaciones
    assert PP.eta_to_target(n_now=40, target=100, days_post_warmup=20.0, research_rate=0.4, warmup_remaining_days=0.0)["pace_source"] == "research"         # < 30 días


def test_eta_edge_cases_target_reached_unknown_pace_and_warmup_still_pending():
    assert PP.eta_to_target(120, 100, 90.0, 0.4, 0.0)["eta_days"] == 0.0 and PP.eta_to_target(120, 100, 90.0, 0.4, 3.0)["eta_days"] == 3.0
    assert PP.eta_to_target(0, 100, 0.0, float("nan"), 2.0)["eta_days"] == float("inf")
    assert PP.eta_to_target(0, 100, 0.0, 0.5, 2.0)["eta_days"] == pytest.approx(202.0)


def test_research_pace_comes_from_the_confirmation_window():
    assert PP.research_rate_per_day({"research_stats": {"conf_n": 589}}) == pytest.approx(1.0)
    assert np.isnan(PP.research_rate_per_day({})) and np.isnan(PP.research_rate_per_day({"research_stats": {}}))


def test_eta_table_has_one_row_per_candidate_and_basis_and_accounts_for_the_forward_warmup():
    warm = {"H1": {"remaining": 20, "warm_now": False}, "H4": {"remaining": 0, "warm_now": True}}
    htf = pd.DataFrame({"tf": ["H4", "H4"], "warm": [True, True], "bar_close": ["2026-11-20T00:00:00+00:00", "2026-11-20T04:00:00+00:00"]})
    counts = {"H1|a": {"n_total": 12, "n_valid": 0}, "H4|b": {"n_total": 3, "n_valid": 0}}
    t = PP.eta_table(CANDS, counts, warm, htf, pd.Timestamp("2026-12-01", tz="UTC")).set_index(["candidate_id", "basis"])
    assert list(t.index) == [("H1|a", "n_total"), ("H1|a", "n_valid"), ("H4|b", "n_total"), ("H4|b", "n_valid")]
    h1 = t.loc[("H1|a", "n_total")]
    assert h1["warmup_remaining_days"] == pytest.approx(20 * 1 / 24 * 7 / 5) and h1["days_post_warmup"] == 0.0 and h1["pace_source"] == "research" and h1["eta_date"] is not None
    assert t.loc[("H4|b", "n_total"), "days_post_warmup"] == pytest.approx(11.0) and t.loc[("H4|b", "n_valid"), "n"] == 0 and "explanation" in t.columns
    none = PP.eta_table(CANDS, counts, warm, htf, None)
    assert none["eta_date"].isna().all()


# ---------------------------------------------------------------------------
# Regresión: operaciones cuya orden no tuvo quote utilizable y campos de auditoría del ledger
# ---------------------------------------------------------------------------

def test_process_survives_cancelled_orders_and_records_the_four_evidence_classes_with_full_audit_fields(tmp_path):
    reg = make_registry([RULE_H1, RULE_H4])
    bars = random_m15(FWD, 14, 1)
    probe = PF.Ledger(tmp_path / "probe")
    PF.ingest_candles(probe, bars, "t", now=NOW_FAR)
    PF.process(probe, reg, now=NOW_FAR, n_boot=50)
    tr = probe.read("trades")
    t1p = tr[(tr["cost_mult"] == 1.0) & (tr["candidate_id"] == RULE_H1["id"])].sort_values("entry_time").reset_index(drop=True)
    pick = t1p.iloc[[10, 11, 12]]
    late_only = PF.Ledger(tmp_path / "late")
    PF.ingest_candles(late_only, bars, "t", now=NOW_FAR)
    for r in pick.itertuples():
        t0 = pd.Timestamp(r.entry_time)
        op = float(bars.loc[t0, "Open"])
        assert PF.ingest_quote(late_only, op - 4e-5, op + 4e-5, t0 + pd.Timedelta(seconds=40), "t", NOW_FAR)         # quote TARDÍO (> 30 s): la orden no es ejecutable
    PF.process(late_only, reg, now=NOW_FAR, n_boot=50)                                                          # antes: TypeError al volcar una auditoría con todos los bid/ask vacíos
    only = late_only.read("trades")
    assert only[only["cost_mult"] == 1.0]["evidence_class"].value_counts().to_dict() == {"INFORMATIVE_NO_OBSERVED_QUOTE": len(t1p) - 3, "EXCLUDED_NOT_EXECUTABLE": 3}

    led = PF.Ledger(tmp_path / "mixed")
    PF.ingest_candles(led, bars, "t", now=NOW_FAR)
    kinds = ("valid", "zero", "late")
    for kind, r in zip(kinds, pick.itertuples()):
        t0 = pd.Timestamp(r.entry_time)
        op = float(bars.loc[t0, "Open"])
        if kind == "valid":
            assert PF.ingest_quote(led, op - 4e-5, op + 4e-5, t0 + pd.Timedelta(seconds=2), "t", NOW_FAR)         # spread 0.8 pip
        elif kind == "zero":
            assert PF.ingest_quote(led, op, op, t0 + pd.Timedelta(seconds=2), "t", NOW_FAR)                       # spread 0 (demo)
        else:
            assert PF.ingest_quote(led, op - 4e-5, op + 4e-5, t0 + pd.Timedelta(seconds=40), "t", NOW_FAR)
    st = PF.process(led, reg, now=NOW_FAR, n_boot=50)
    t = led.read("trades")
    t1 = t[t["cost_mult"] == 1.0]
    counts = t1[t1["candidate_id"] == RULE_H1["id"]]["evidence_class"].value_counts().to_dict()
    assert counts == {"INFORMATIVE_NO_OBSERVED_QUOTE": len(t1p) - 3, "VALID_FORWARD": 1, "INFORMATIVE_ZERO_SPREAD": 1, "EXCLUDED_NOT_EXECUTABLE": 1}
    assert (t[t["cost_mult"] != 1.0]["evidence_class"] == "CONTRACT_STRESS_X").all()
    for col in ("registry_sha256", "engine_version", "code_bundle_sha256", "data_sha256", "cost_pips", "gross_pips", "gross_r", "spread_assumed_pips", "commission_assumed_pips", "commission_observed_usd",
                "pnl_usd_notional", "obs_quote_time", "obs_bid", "obs_ask", "obs_delay_s", "obs_candle_matches_plan", "evidence_class", "obs_spread_pips", "entry_slip_vs_contract_pips"):
        assert col in t.columns, col
    assert (t["registry_sha256"] == reg["registry_sha256"]).all() and t["data_sha256"].str.len().eq(64).all() and t["commission_observed_usd"].isna().all()
    assert np.allclose(t["pnl_usd_notional"], t["r_net"] * P.NOTIONAL_RISK_USD) and np.allclose(t["gross_r"], t["r_net"] + t["cost_r"]) and np.allclose(t["cost_pips"], t["cost_r"] * t["stop_pips"])
    valid = t1[t1["evidence_class"] == "VALID_FORWARD"].iloc[0]
    assert valid["obs_status"] == "FILLED" and valid["obs_delay_s"] == pytest.approx(2.0) and np.isfinite(valid["obs_bid"]) and np.isfinite(valid["obs_ask"]) and valid["obs_spread_pips"] == pytest.approx(0.8, abs=0.01)
    a = led.read("execution_audit")
    ex = a[a["stage"] == "EXECUTION"]
    for col in ("registry_sha256", "engine_version", "code_bundle_sha256", "data_sha256", "quote_sha256", "ingest_latency_s", "spread_zero_flag", "cost_basis", "commission_assumed_pips", "commission_observed_usd"):
        assert col in a.columns, col
    assert ex["spread_zero_flag"].astype(str).str.lower().eq("true").sum() == 1 and set(ex["cost_basis"]) == {"observed_spread+assumed_commission", "preregistered_reference_zero_spread"}
    assert ex[ex["status"] == "FILLED"]["quote_sha256"].str.len().eq(64).all() and ex["commission_observed_usd"].isna().all() and (ex["commission_assumed_pips"] == 0.7).all()
    h1 = next(c for c in st["candidates"] if c["id"] == RULE_H1["id"])
    assert h1["evidence_classes"]["VALID_FORWARD"] == 1 and h1["n_valid"] == 1 and not h1["eligible_for_review"] and "n_valid=1<100" in h1["promotion_blockers"]
    prom_row = pd.read_csv(led.root / "PROMOTION_LATEST.csv").set_index("candidate_id").loc[RULE_H1["id"]]
    assert prom_row["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD"                                         # 1 de los 2 fills tiene spread cero: 50 % → observaciones de coste no promocionables
