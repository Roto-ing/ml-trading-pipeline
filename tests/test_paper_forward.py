# Este archivo: pruebas del paper forward.
"""Paper forward: motor causal (equivalencia con la investigación, causalidad, operaciones calculadas a mano), ejecución observada, registro congelado, ledger sellado,
ingestión forward-only, evidencia y garantías de seguridad (sin órdenes, sin leer desarrollo/holdout, nunca promueve)."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import forward_engine as FE
from ml_trading_pipeline import htf_research as H
from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline.alpha_data import Barrier, trade_spec
from ml_trading_pipeline.labeling import default_costs
from ml_trading_pipeline.market import MockMarketDataProvider, Quote
from ml_trading_pipeline.pending_orders import ExecutionTolerance

PIP = 1e-4
RULE_H1 = {"id": "H1|MOM16_mom|h16_tp1.5_sl1|F0.9", "kind": "rule", "tf": "H1", "rule": "MOM16_mom", "barrier": {"horizon": 16, "tp": 1.5, "sl": 1.0}, "gate": 0.9, "role": "test",
           "post_hoc": False, "state": "RESEARCH_ONLY"}
RULE_H4 = {"id": "H4|MOM16_rev|h16_tp99_sl2|F0.9", "kind": "rule", "tf": "H4", "rule": "MOM16_rev", "barrier": {"horizon": 16, "tp": 99.0, "sl": 2.0}, "gate": 0.9, "role": "test",
           "post_hoc": False, "state": "RESEARCH_ONLY"}


# ---------------------------------------------------------------------------
# Datos sintéticos
# ---------------------------------------------------------------------------

def random_m15(start: str, days: float, seed: int = 0, drop: list[str] | None = None) -> pd.DataFrame:
    n = int(days * 96)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    c = 1.10 + np.cumsum(rng.normal(0, 4e-4, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0, 2e-4, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 2e-4, n))
    df = pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": rng.integers(100, 1000, n).astype(float)}, index=idx)
    return df.drop(index=pd.DatetimeIndex(drop, tz="UTC")) if drop else df


def hourly_to_m15(start: str, bars: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Una barra H1 por tupla (O, H, L, C) construida con 4 velas M15 coherentes (la agregación devuelve exactamente O/H/L/C)."""
    rows = []
    for o, h, lo, c in bars:
        rows += [(o, h, o, h), (h, h, lo, lo), (lo, c, lo, c), (c, c, c, c)]
    idx = pd.date_range(start, periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx).assign(Volume=1.0)


def flat_bar(o: float = 1.1000) -> tuple[float, float, float, float]:
    return (o, o + 0.0003, o - 0.0002, o + 0.0001)


def make_view(bars: list[tuple[float, float, float, float]], atr: float = 0.001, start: str = "2030-01-07 00:00") -> FE.TfView:
    v = FE.tf_view(hourly_to_m15(start, bars), "H1")
    v.mt.feats["atr"] = atr
    return v


def chain_for(view: FE.TfView, signals: dict[int, int], barrier: Barrier = Barrier(16, 1.5, 1.0), mult: float = 1.0) -> dict:
    sig = np.zeros(view.mt.n, np.int8)
    for t, d in signals.items():
        sig[t] = d
    cand = {"id": "H1|test", "kind": "rule", "tf": "H1", "barrier": {"horizon": barrier.horizon, "tp": barrier.tp, "sl": barrier.sl}}
    return FE.simulate_chain(view, cand, sig, np.ones(view.mt.n, bool), mult)


def make_registry(candidates: list[dict]) -> dict:
    reg = {"schema": PF.SCHEMA, "engine_version": FE.ENGINE_VERSION, "frozen_utc": "2026-11-08T12:00:00+00:00", "forward_after": PF.FORWARD_AFTER.isoformat(), "code": PF.code_hashes(),
           "warmup": {"policy": "forward_only", "bars": {"H1": FE.warmup_bars("H1"), "H4": FE.warmup_bars("H4")}}, "candidates": candidates, "state_policy": PF.STATE_POLICY,
           "evidence_protocol": {"min_trades": PF.MIN_TRADES, "divergence": PF.DIVERGENCE_PROTOCOL}, "global_state": "ABSTAIN"}
    reg["registry_sha256"] = PF.sha256_text(PF.canonical(reg))
    return reg


FWD = "2026-11-09 00:00"          # lunes posterior a FORWARD_AFTER


# ---------------------------------------------------------------------------
# Barras, finalización, calentamiento
# ---------------------------------------------------------------------------

def test_warmup_is_measured_and_equal_for_both_timeframes():
    w1, w4 = FE.warmup_bars("H1"), FE.warmup_bars("H4")
    assert w1 == w4 and 100 < w1 < 130                      # ATR(14) + ventana de 100 ATR para el ratio de volatilidad


def test_last_bar_is_final_only_when_complete_and_partial_bars_never_signal():
    full = random_m15(FWD, 3)
    v = FE.tf_view(full, "H1")
    assert v.n_final == v.mt.n
    cut = full.iloc[:-2]                                     # la última barra H1 queda con 2 de 4 velas
    v2 = FE.tf_view(cut, "H1")
    assert v2.n_final == v2.mt.n - 1 and not v2.final[-1] and v2.final[:-1].all()
    gap = random_m15(FWD, 3, drop=["2026-11-09 05:15"])      # barra parcial en mitad de la serie: ya hay barra posterior → finalizada, pero sin señal
    v3 = FE.tf_view(gap, "H1")
    k = int(np.flatnonzero(v3.mt.index == pd.Timestamp("2026-11-09 05:00", tz="UTC"))[0])
    assert v3.final[k] and v3.mt.feats["complete"].iloc[k] == 0.0 and not FE.decision_mask(v3, 0.9)[k]


def test_signals_are_causal_when_future_bars_are_appended_or_perturbed():
    full = random_m15(FWD, 16, seed=3)
    cut = 8 * 96                                             # múltiplo de 16 velas: todas las barras H1/H4 anteriores están completas
    perturbed = full.copy()
    rng = np.random.default_rng(9)
    perturbed.iloc[cut:, :4] = perturbed.iloc[cut:, :4].to_numpy() * (1 + rng.normal(0, 0.01, (len(full) - cut, 4)))
    model = {"features": list(H.H2_FEATURES), "mean": [0.0] * 7, "scale": [1.0] * 7, "coef": [0.3, -0.2, 0.1, 0.2, -0.1, 0.05, 0.1], "intercept": 0.0}
    cands = [RULE_H1, RULE_H4, {"id": "H2|H1|h16", "kind": "h2", "tf": "H1", "barrier": {"horizon": 16, "tp": 99.0, "sl": 2.0}, "gate": 0.9, "threshold": 0.52, "model": model}]
    for c in cands:
        a = FE.candidate_arrays(FE.tf_view(full.iloc[:cut], c["tf"]), c)
        for alt in (full, perturbed):
            b = FE.candidate_arrays(FE.tf_view(alt, c["tf"]), c)
            n = len(a[0])
            for x, y in zip(a, b):
                assert np.array_equal(np.nan_to_num(x[:n], nan=-9.0), np.nan_to_num(y[:n], nan=-9.0)), c["id"]
    t_cut = FE.run_candidates(full.iloc[:cut], [RULE_H1])["trades"]       # el calendario de operaciones cerradas es un prefijo del calendario con más datos
    t_all = FE.run_candidates(full, [RULE_H1])["trades"]
    assert len(t_cut) > 20
    for mult, g in t_cut.groupby("cost_mult"):
        h = t_all[t_all["cost_mult"] == mult]
        assert h.iloc[: len(g)][["trade_id", "r_net", "exit_time"]].reset_index(drop=True).equals(g[["trade_id", "r_net", "exit_time"]].reset_index(drop=True)), mult


# ---------------------------------------------------------------------------
# Operaciones calculadas a mano (contrato único: spread 0.8 pip, comisión 0.7 pip, SL antes que TP, salida TIME)
# ---------------------------------------------------------------------------

def bars_with(entry_idx: int, entry_bars: list[tuple[float, float, float, float]], n: int = 40) -> list[tuple[float, float, float, float]]:
    out = [flat_bar() for _ in range(n)]
    for k, b in enumerate(entry_bars):
        out[entry_idx + k] = b
    return out


def test_long_take_profit_hand_computed_at_cost_1_and_1_5():
    # entrada en la barra 21 (Open 1.1000), ATR 10 pips, h16/TP 1.5/SL 1
    bars = bars_with(21, [(1.1000, 1.1005, 1.0999, 1.1003), (1.1003, 1.1016, 1.0999, 1.1010)])
    v = make_view(bars)
    t = chain_for(v, {20: 1}, mult=1.0)["trades"][0]
    assert (t["t"], t["e"], t["exit_idx"], t["reason"], t["bars_held"]) == (20, 21, 22, "TP", 2)
    assert t["filled"] == pytest.approx(1.10004) and t["take_profit"] == pytest.approx(1.10154) and t["stop"] == pytest.approx(1.09904) and t["stop_pips"] == pytest.approx(10.0)
    assert t["net_pips"] == pytest.approx(13.9) and t["r"] == pytest.approx(1.39)             # (1.10150 − 1.10004)/1e-4 − 0.7 = 13.9
    t15 = chain_for(v, {20: 1}, mult=1.5)["trades"][0]
    assert t15["filled"] == pytest.approx(1.10006) and t15["r"] == pytest.approx(1.335)       # spread 1.2, comisión 1.05: (1.10150 − 1.10006)/1e-4 − 1.05 = 13.35


def test_short_stop_loss_and_sl_first_on_tie_hand_computed():
    bars = bars_with(21, [(1.1000, 1.1012, 1.0999, 1.1008)])
    v = make_view(bars)
    t = chain_for(v, {20: -1})["trades"][0]
    assert (t["reason"], t["bars_held"]) == ("SL", 1)
    assert t["filled"] == pytest.approx(1.09996) and t["stop"] == pytest.approx(1.10096) and t["r"] == pytest.approx(-1.11)     # −(1.10100 − 1.09996)/1e-4 − 0.7 = −11.1
    both = bars_with(21, [(1.1000, 1.1020, 1.0980, 1.1000)])                                 # toca SL y TP en la misma barra → SL
    t2 = chain_for(make_view(both), {20: 1})["trades"][0]
    assert t2["reason"] == "SL" and t2["r"] == pytest.approx(-1.11)


def test_time_exit_at_close_of_the_horizon_bar_and_open_trade_blocks_until_closed():
    v = make_view([flat_bar() for _ in range(60)])
    ch = chain_for(v, {20: 1, 25: 1, 36: 1})
    t = ch["trades"][0]
    assert (t["reason"], t["bars_held"], t["exit_idx"]) == ("TIME", 16, 36)                  # entrada en 21, salida al cierre de la barra 21 + 16 − 1
    assert t["r"] == pytest.approx(-0.05)                                                     # (1.10006 − 1.10004)/1e-4 − 0.7 = −0.5 pips → −0.05 R
    assert ch["decisions"][25] == (False, "open_trade")
    assert ch["decisions"][36][0] and len(ch["trades"]) == 2                                   # la señal de la barra de salida SÍ se acepta (la salida se procesa antes)
    assert ch["trades"][1]["t"] == 36 and ch["open_trade"] is None


def test_trade_still_open_at_the_tail_is_not_closed_and_blocks_later_signals():
    v = make_view([flat_bar() for _ in range(30)])
    ch = chain_for(v, {20: 1, 27: 1})
    assert ch["trades"] == [] and ch["open_trade"]["t"] == 20 and ch["decisions"][27] == (False, "open_trade")


def test_pending_order_when_next_bar_does_not_exist_yet_and_non_contiguous_next_bar_is_cancelled():
    v = make_view([flat_bar() for _ in range(25)])
    last = chain_for(v, {24: 1})
    assert last["orders"][0]["status"] == "PENDING_NEXT_BAR" and last["trades"] == []
    full = hourly_to_m15("2030-01-07 00:00", [flat_bar() for _ in range(40)])
    gapped = full.drop(index=full.index[(full.index >= pd.Timestamp("2030-01-07 21:00", tz="UTC")) & (full.index < pd.Timestamp("2030-01-07 22:00", tz="UTC"))])   # falta la barra 21 completa
    vg = FE.tf_view(gapped, "H1")
    vg.mt.feats["atr"] = 0.001
    ch = chain_for(vg, {20: 1})
    assert ch["orders"][0]["status"] == "NOT_EXECUTABLE" and ch["orders"][0]["reason"] == "next_bar_not_contiguous" and ch["trades"] == []
    ch2 = chain_for(vg, {20: 1, 21: 1})                                                       # la cancelada no bloquea la siguiente señal
    assert ch2["decisions"][20] == (True, "") and ch2["decisions"].get(21, (None,))[0] is not False


# ---------------------------------------------------------------------------
# Ejecución observada (misma capa de órdenes pendientes que el live)
# ---------------------------------------------------------------------------

def _observed(quote_rows: list[dict] | None, clock_extra_minutes: int = 120, signals: dict[int, int] | None = None, bars: list | None = None, clock: str | None = None):
    """La señal está en la barra 20 (20:00); la entrada esperada es la apertura de la barra 21 (21:00). ``clock`` fija el reloj de datos absoluto (UTC)."""
    bars = bars or bars_with(21, [(1.1000, 1.1005, 1.0999, 1.1003), (1.1003, 1.1016, 1.0999, 1.1010)])
    v = make_view(bars)
    ch = chain_for(v, signals or {20: 1})
    q = pd.DataFrame(quote_rows) if quote_rows else None
    if q is not None:
        q["time"] = pd.to_datetime(q["time"], utc=True)
    now = pd.Timestamp(clock, tz="UTC") if clock is not None else v.mt.index[-1] + v.tf_delta + pd.Timedelta(minutes=clock_extra_minutes)
    rows, detail = FE.observe_orders(ch, {"id": "H1|test", "tf": "H1"}, v, q, now, ExecutionTolerance(), "sha", np.full(v.mt.n, np.nan))
    return v, ch, rows, detail


def test_observed_fill_reconciles_with_open_and_measures_entry_slippage_in_pips():
    expected = "2030-01-07 21:00"
    v, ch, rows, detail = _observed([{"time": f"{expected}:02", "bid": 1.09995, "ask": 1.10010}])
    ex, rec = rows[0], rows[1]
    assert ex["stage"] == "EXECUTION" and ex["status"] == "FILLED" and rec["stage"] == "RECONCILED"
    assert ex["spread_observed_pips"] == pytest.approx(1.5) and ex["entry_fill"] == pytest.approx(1.10010)                      # LONG: ask
    assert rec["open_hist"] == pytest.approx(1.1000) and rec["adverse_mid_vs_open_pips"] == pytest.approx(0.25)                    # mid 1.100025 vs open 1.1000
    assert rec["entry_slippage_vs_contract_pips"] == pytest.approx(0.6)                                                           # (1.10010 − 1.10004)/1e-4
    assert detail[20]["entry_slip_vs_contract_pips"] == pytest.approx(0.6) and ex["candidate_id"] == "H1|test"


def test_late_stale_wide_or_missing_quotes_cancel_without_inventing_a_fill():
    base = "2030-01-07 21:00"
    far = [{"time": f"{base}:45", "bid": 1.0999, "ask": 1.1000}]                                       # llega a los 45 s: fuera de la ventana de 30 s
    assert _observed(far)[2][0]["reason"] == "late_quote"
    wide = [{"time": f"{base}:03", "bid": 1.0990, "ask": 1.1000}]                                       # spread 10 pips > 3
    assert _observed(wide)[2][0]["reason"] == "spread_exceeds_tolerance"
    stale = [{"time": "2030-01-07 20:59:59", "bid": 1.0999, "ask": 1.1000}]                             # el único quote es de la vela anterior
    assert _observed(stale)[2][0]["reason"] == "stale_quote_no_new_bar_quote"
    other_hour = [{"time": "2030-01-07 05:00:00", "bid": 1.0999, "ask": 1.1000}]                        # el grabador no estaba activo alrededor de la entrada: sin fila (no se inventa nada)
    assert _observed(other_hour)[2] == [] and _observed(None)[2] == []
    near = [{"time": "2030-01-07 20:30:00", "bid": 1.0999, "ask": 1.1000}]                              # grabador vivo pero sin quote en la ventana de ejecución
    assert _observed(near, clock_extra_minutes=120)[2][0]["reason"] in ("no_valid_quote_in_window", "stale_quote_no_new_bar_quote")


def test_order_inside_the_execution_window_is_not_cancelled_before_its_deadline():
    stale = [{"time": "2030-01-07 20:59:59", "bid": 1.0999, "ask": 1.1000}]                           # único quote registrado: pertenece a la vela anterior
    assert _observed(stale, clock="2030-01-07 21:00:10")[2] == []                                      # plazo = 21:00:30: aún puede llegar el primer quote de la nueva vela → sin fila
    expired = _observed(stale, clock="2030-01-07 21:00:31")[2]                                         # reloj de datos pasado el plazo → se cancela, sin inventar fill
    assert len(expired) == 1 and expired[0]["status"] == "NOT_EXECUTABLE" and expired[0]["reason"] == "stale_quote_no_new_bar_quote" and expired[0]["entry_fill"] is None
    nothing = [{"time": "2030-01-07 20:30:00", "bid": 1.0999, "ask": 1.1000}]                          # grabador vivo pero sin quote en la ventana de ejecución
    assert _observed(nothing, clock="2030-01-07 21:00:10")[2] == []
    late = _observed(nothing, clock="2030-01-07 21:00:31")[2]
    assert len(late) == 1 and late[0]["reason"] == "no_valid_quote_in_window" and late[0]["status"] == "NOT_EXECUTABLE"


def test_non_contiguous_order_is_recorded_as_cancelled_in_the_audit():
    full = hourly_to_m15("2030-01-07 00:00", [flat_bar() for _ in range(40)])
    gapped = full.drop(index=full.index[(full.index >= pd.Timestamp("2030-01-07 21:00", tz="UTC")) & (full.index < pd.Timestamp("2030-01-07 22:00", tz="UTC"))])
    v = FE.tf_view(gapped, "H1")
    v.mt.feats["atr"] = 0.001
    ch = chain_for(v, {20: 1})
    rows, detail = FE.observe_orders(ch, {"id": "H1|test", "tf": "H1"}, v, None, v.mt.index[-1] + pd.Timedelta(hours=3), ExecutionTolerance(), "sha", np.full(v.mt.n, np.nan))
    assert len(rows) == 1 and rows[0]["status"] == "NOT_EXECUTABLE" and rows[0]["reason"] == "next_bar_not_contiguous" and detail[20]["obs_status"] == "NOT_EXECUTABLE"


def test_observed_entry_adjusts_r_in_the_trade_table_without_changing_the_contract_series():
    m15 = random_m15(FWD, 14, seed=5)
    base = FE.run_candidates(m15, [RULE_H1])
    t0 = base["trades"][base["trades"]["cost_mult"] == 1.0]
    assert t0["r_obs_entry"].isna().all() and base["execution_audit"].empty
    first = pd.Timestamp(t0.iloc[0]["entry_time"])
    q = pd.DataFrame({"time": [first + pd.Timedelta(seconds=2)], "bid": [m15.loc[first, "Open"] - 0.00005], "ask": [m15.loc[first, "Open"] + 0.00020]})   # spread 2.5 pips
    obs = FE.run_candidates(m15, [RULE_H1], q)
    t1 = obs["trades"][obs["trades"]["cost_mult"] == 1.0]
    assert t1[["trade_id", "r_net"]].equals(t0[["trade_id", "r_net"]])                                  # la serie contrato no cambia
    row = t1.iloc[0]
    assert row["obs_status"] == "FILLED" and row["obs_spread_pips"] == pytest.approx(2.5)
    d = 1 if row["side"] == "LONG" else -1
    slip = d * ((row["obs_entry_fill"]) - (row["entry_raw"] + d * 0.4 * PIP)) / PIP
    assert row["entry_slip_vs_contract_pips"] == pytest.approx(slip, abs=1e-6)
    assert row["r_obs_entry"] == pytest.approx(row["r_net"] - slip / row["stop_pips"], abs=1e-9)


# ---------------------------------------------------------------------------
# Registro congelado, deriva de código, estado
# ---------------------------------------------------------------------------

def test_registry_hash_detects_tampering_and_code_drift_is_reported(tmp_path):
    reg = make_registry([RULE_H1])
    p = tmp_path / "REGISTRY.json"
    p.write_text(json.dumps(PF.jsonable(reg)), encoding="utf-8")
    assert PF.load_registry(p)["registry_sha256"] == reg["registry_sha256"] and PF.code_drift(reg) == []
    tampered = json.loads(p.read_text(encoding="utf-8"))
    tampered["candidates"][0]["gate"] = 0.5
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="modificado"):
        PF.load_registry(p)
    drifted = dict(reg, code={**reg["code"], "forward_engine.py": "0" * 64})
    assert PF.code_drift(drifted) == ["forward_engine.py"]
    with pytest.raises(FileNotFoundError):
        PF.load_registry(tmp_path / "nope.json")


def test_freeze_never_overwrites_an_existing_registry(tmp_path):
    reg = make_registry([RULE_H1])
    p = tmp_path / "REGISTRY.json"
    p.write_text(json.dumps(PF.jsonable(reg)), encoding="utf-8")
    again = PF.freeze(p)
    assert again["registry_sha256"] == reg["registry_sha256"]


def test_all_candidates_are_research_only_and_never_open_positions():
    from ml_trading_pipeline.strategy_state import may_open_positions

    reg = make_registry([RULE_H1, RULE_H4])
    assert reg["global_state"] == "ABSTAIN" and all(c["state"] == "RESEARCH_ONLY" and not may_open_positions(c["state"], 0.5) for c in reg["candidates"])


def test_modules_contain_no_order_sending_or_real_mode_code():
    """Ni el motor ni el ledger pueden enviar órdenes ni habilitar el modo real: solo APIs de lectura (el texto explicativo puede mencionar ``--mode real`` para prohibirlo)."""
    for name in ("forward_engine.py", "paper_forward.py"):
        src = (Path(PF.__file__).parent / name).read_text(encoding="utf-8")
        code = re.sub(r'""".*?"""', "", src, flags=re.S)
        for forbidden in ("order_send", "order_check", "positions_get", "orders_get", "mt5.Buy", "mt5.Sell", "TRADE_ACTION", "import MetaTrader5", 'add_argument("--mode"', "add_argument('--mode'",
                          'mode="real"', "mode='real'", "RealBroker", "place_order"):
            assert forbidden not in code, (name, forbidden)
    parser_src = (Path(PF.__file__).parent / "paper_forward.py").read_text(encoding="utf-8")
    assert "run --mode real" not in parser_src and 'choices=("mt5",)' in parser_src                  # el único proveedor es el de datos de mercado (solo lectura)


# ---------------------------------------------------------------------------
# Ingestión forward-only, particiones por fecha, sellos y verificación
# ---------------------------------------------------------------------------

NOW_FAR = pd.Timestamp("2026-12-30 00:00", tz="UTC")


def test_ingest_is_forward_only_idempotent_and_never_overwrites(tmp_path):
    led = PF.Ledger(tmp_path)
    pre = random_m15("2026-11-06 19:00", 1).iloc[:20]                           # 19:00 … 23:45 del 6-nov (incluida): pertenece a esa fecha, no es forward
    assert pre.index[-1] == PF.FORWARD_AFTER
    new = random_m15(FWD, 2)
    both = pd.concat([pre, new])
    res = PF.ingest_candles(led, both, "test", now="2026-11-12")
    assert res["added"] == len(new) and res["ignored_pre_forward"] == len(pre) and led.bars().index.min() > PF.FORWARD_AFTER
    again = PF.ingest_candles(led, both, "test", now="2026-11-12")
    assert again["added"] == 0 and again["already_present"] == len(new) and len(led.bars()) == len(new)
    changed = new.iloc[:3].copy()
    changed["Close"] = changed["Close"] + 0.0005
    changed["High"] = changed["High"] + 0.0006
    res3 = PF.ingest_candles(led, changed, "test", now="2026-11-12")
    assert res3["conflicts"] == 3 and led.anomalies()[-1]["kind"] == "bar_conflict" and np.allclose(led.bars().iloc[:3]["Close"], new.iloc[:3]["Close"])
    bad = new.iloc[:2].copy()
    bad.index = bad.index + pd.Timedelta(days=30)
    bad.iloc[0, bad.columns.get_loc("High")] = bad.iloc[0]["Low"] - 1e-3                          # OHLC incoherente
    assert PF.ingest_candles(led, bad, "test", now="2027-01-30")["invalid"] == 1
    future = random_m15("2026-11-20", 0.2)
    assert PF.ingest_candles(led, future, "test", now="2026-11-12")["added"] == 0                 # velas aún no cerradas respecto al reloj


def test_forward_starts_with_the_first_candle_of_a_date_after_2026_11_06(tmp_path):
    """Lectura literal de "barras posteriores a 2026-11-06": la vela del viernes 21:45 (no exportada) queda fuera; la apertura del domingo 22:00 UTC es la primera forward."""
    led = PF.Ledger(tmp_path)
    friday = random_m15("2026-11-06 21:45", 1).iloc[:1]
    week = random_m15("2026-11-08 22:00", 1).iloc[:4]                            # 4 velas: 22:00 … 22:45
    res = PF.ingest_candles(led, pd.concat([friday, week]), "test", now="2026-11-09")
    assert res["ignored_pre_forward"] == 1 and res["added"] == len(week) == 4
    assert led.bars().index.min() == pd.Timestamp("2026-11-08 22:00", tz="UTC") and led.dates() == ["2026-11-08"]


def test_capture_mode_is_live_when_ingested_promptly_and_backfill_otherwise(tmp_path):
    led = PF.Ledger(tmp_path)
    c = random_m15(FWD, 1)
    PF.ingest_candles(led, c.iloc[:8], "t", now=pd.Timestamp("2026-11-09 02:00", tz="UTC"))     # la vela de las 01:45 cierra a las 02:00: viva; las anteriores, de hace más de 1 h
    modes = led.read("bars_m15").set_index("time")["capture_mode"]
    assert modes.iloc[-1] == "live" and modes.iloc[0] == "backfill"


def _loaded_ledger(tmp_path: Path, days: float = 14, seed: int = 1, now: pd.Timestamp = NOW_FAR) -> tuple[PF.Ledger, dict]:
    led = PF.Ledger(tmp_path)
    PF.ingest_candles(led, random_m15(FWD, days, seed), "test", now=now)
    return led, make_registry([RULE_H1, RULE_H4])


def test_process_partitions_by_event_date_seals_old_days_and_verifies(tmp_path):
    led, reg = _loaded_ledger(tmp_path)
    st = PF.process(led, reg, now=NOW_FAR, n_boot=200)
    dates = led.dates()
    assert dates[0] == "2026-11-09" and dates[-1] == "2026-11-23" and st["ledger"]["ok"] and st["global_state"] == "ABSTAIN"
    # reloj de datos = 2026-11-23 00:00: se sellan las fechas con fecha + 1 + 1 días ≤ 23-nov (hasta el 21); el 22 y el 23 siguen abiertos hasta que avance el reloj
    assert led.sealed_dates() == {d for d in dates if d <= "2026-11-21"} and "2026-11-22" in dates and "2026-11-22" not in led.sealed_dates() and st["code_drift"] == []
    assert {"bars_m15.csv", "htf_bars.csv", "signals.csv"} <= {p.name for p in (tmp_path / "2026-11-10").iterdir()}          # aún en calentamiento: hay barras y filas de señal, pero ninguna operación
    assert not (tmp_path / "2026-11-10" / "trades.csv").exists()
    trades = led.read("trades")
    assert len(trades) > 0
    exit_days = pd.to_datetime(trades["exit_time"], utc=True).dt.strftime("%Y-%m-%d")
    assert all((tmp_path / d / "trades.csv").exists() for d in exit_days.unique())              # cada evento va a la partición de su propia hora, nunca a una fecha anterior
    sig_days = pd.to_datetime(led.read("signals")["decision_time"], utc=True).dt.strftime("%Y-%m-%d")
    assert sig_days.min() == "2026-11-09" and sig_days.max() <= "2026-11-23"


def test_seals_only_dates_older_than_the_lag_and_chain_hashes(tmp_path):
    led, reg = _loaded_ledger(tmp_path, days=6, now=pd.Timestamp("2026-11-15 00:00", tz="UTC"))
    PF.process(led, reg, now=pd.Timestamp("2026-11-15 00:00", tz="UTC"), n_boot=100)
    # reloj de datos = 2026-11-15 00:00 → se sellan las fechas con fecha + 2 días ≤ 2026-11-15 (hasta el 13)
    assert led.sealed_dates() == {"2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"}.intersection(set(led.dates())) and "2026-11-14" not in led.sealed_dates()
    seals = led.seals()
    assert seals[0]["prev"] == "GENESIS" and all(b["prev"] == a["seal_sha256"] for a, b in zip(seals, seals[1:]))


def _unlock(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def test_sealed_partitions_are_read_only_on_disk(tmp_path):
    led, reg = _loaded_ledger(tmp_path)
    PF.process(led, reg, now=NOW_FAR, n_boot=100)
    sealed = [p for d in sorted(led.sealed_dates()) for p in (tmp_path / d).glob("*.csv")]
    open_ = [p for d in led.dates() if d not in led.sealed_dates() for p in (tmp_path / d).glob("*.csv")]
    assert sealed and open_
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    assert is_root or all(not os.access(p, os.W_OK) for p in sealed)                                # los sellados quedan en solo lectura
    assert all(os.access(p, os.W_OK) for p in open_)                                                  # las fechas abiertas siguen siendo reescribibles por el re-cálculo
    if not is_root:
        with pytest.raises(PermissionError):
            (tmp_path / "2026-11-10" / "bars_m15.csv").write_bytes(b"x")


def test_tampering_with_sealed_partitions_is_detected(tmp_path):
    led, reg = _loaded_ledger(tmp_path)
    PF.process(led, reg, now=NOW_FAR, n_boot=100)
    assert led.verify()["ok"]
    assert "2026-11-10" in led.sealed_dates()
    bars = tmp_path / "2026-11-10" / "bars_m15.csv"
    raw = bars.read_bytes()
    edited = raw.replace(b",", b";", 1)                                                           # un solo byte distinto en la primera fila
    assert edited != raw
    _unlock(bars)
    bars.write_bytes(edited)
    v1 = led.verify()
    assert not v1["ok"] and any("bars_m15.csv: contenido modificado" in p for p in v1["problems"])
    bars.write_bytes(raw)
    (tmp_path / "2026-11-10" / "extra.csv").write_text("x\n1\n", encoding="utf-8")
    assert any("extra.csv: archivo añadido" in p for p in led.verify()["problems"])
    (tmp_path / "2026-11-10" / "extra.csv").unlink()
    victim = tmp_path / "2026-11-10" / "signals.csv"
    original = victim.read_bytes()
    _unlock(victim)
    victim.unlink()
    assert any("signals.csv: archivo sellado eliminado" in p for p in led.verify()["problems"])
    victim.write_bytes(original)
    assert led.verify()["ok"]
    lines = led.seals_path.read_text(encoding="utf-8").splitlines()
    forged = json.loads(lines[1])
    forged["prev"] = "0" * 64
    led.seals_path.write_text("\n".join([lines[0], json.dumps(forged)] + lines[2:]) + "\n", encoding="utf-8")
    assert not led.verify()["ok"]


def test_late_data_for_a_sealed_partition_is_rejected_and_logged(tmp_path):
    full = random_m15(FWD, 14, 1)
    hole = pd.Timestamp("2026-11-10 03:15", tz="UTC")
    led = PF.Ledger(tmp_path)
    PF.ingest_candles(led, full.drop(index=hole), "test", now=NOW_FAR)                           # el proveedor se dejó una vela dentro del 10-nov
    PF.process(led, make_registry([RULE_H1, RULE_H4]), now=NOW_FAR, n_boot=100)
    assert "2026-11-10" in led.sealed_dates() and led.verify()["ok"]
    path = tmp_path / "2026-11-10" / "bars_m15.csv"
    before = path.read_bytes()
    n_before = len(led.bars())
    res = PF.ingest_candles(led, full, "late", now=NOW_FAR)                                      # llega tarde, cuando esa fecha ya está sellada
    assert res["added"] == 0 and res["rejected_sealed"] == 1 and res["already_present"] == len(full) - 1
    assert path.read_bytes() == before and len(led.bars()) == n_before and hole not in led.bars().index
    assert any(a["kind"] == "late_bars_rejected" for a in led.anomalies()) and led.verify()["ok"]
    assert PF.ingest_quote(led, 1.0999, 1.1000, "2026-11-10 03:00:00", "late", NOW_FAR) is False  # el quote cae en una partición sellada: no se acepta


def test_process_is_deterministic_idempotent_and_refuses_drifted_code(tmp_path):
    led, reg = _loaded_ledger(tmp_path, days=10, now=pd.Timestamp("2026-11-30", tz="UTC"))
    now = pd.Timestamp("2026-11-30", tz="UTC")
    PF.process(led, reg, now=now, n_boot=100)
    snap = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*.csv")}
    st2 = PF.process(led, reg, now=now, n_boot=100)
    snap2 = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*.csv")}
    assert snap == snap2 and all(v["written"] == 0 and v["sealed_mismatch"] == 0 for v in st2["sync"].values())
    other = PF.Ledger(tmp_path / "again")
    PF.ingest_candles(other, random_m15(FWD, 10, 1), "test", now=now)
    PF.process(other, reg, now=now, n_boot=100)
    for t in ("htf_bars", "signals", "trades"):
        assert other.read(t).equals(led.read(t))                                                  # mismo resultado desde cero
    drifted = dict(reg, code={**reg["code"], "execution.py": "0" * 64})
    with pytest.raises(RuntimeError, match="código de decisión congelado"):
        PF.process(led, drifted, now=now)


def test_process_never_reads_development_or_holdout_data(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("el procesado forward no debe leer datos de desarrollo/holdout")

    monkeypatch.setattr(PF, "load_market", boom)
    monkeypatch.setattr(PF, "dev_market", boom)
    import ml_trading_pipeline.alpha_data as AD
    import ml_trading_pipeline.data_sources as DS

    monkeypatch.setattr(AD, "load_market", boom)
    monkeypatch.setattr(DS, "load_utc", boom)
    led, reg = _loaded_ledger(tmp_path, days=9, now=pd.Timestamp("2026-11-30", tz="UTC"))
    st = PF.process(led, reg, now=pd.Timestamp("2026-11-30", tz="UTC"), n_boot=100)
    assert st["data"]["n_m15"] == 9 * 96 and all(c["state"] == "RESEARCH_ONLY" and not c["may_open_positions"] for c in st["candidates"])


def test_process_never_retrains_and_the_frozen_model_is_applied_as_is(tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    def boom(*a, **k):
        raise AssertionError("el procesado forward no debe reentrenar ningún modelo")

    monkeypatch.setattr(LogisticRegression, "fit", boom)
    model = {"features": list(H.H2_FEATURES), "mean": [0.0] * 7, "scale": [1.0] * 7, "coef": [0.3, -0.2, 0.1, 0.2, -0.1, 0.05, 0.1], "intercept": 0.0}
    h2 = {"id": "H2|H1|h16", "kind": "h2", "tf": "H1", "horizon": 16, "barrier": {"horizon": 16, "tp": 99.0, "sl": 2.0}, "gate": 0.9, "threshold": 0.52, "model": model, "role": "test", "post_hoc": False,
          "state": "RESEARCH_ONLY"}
    led = PF.Ledger(tmp_path)
    PF.ingest_candles(led, random_m15(FWD, 12, 8), "test", now=pd.Timestamp("2026-12-30", tz="UTC"))
    reg = make_registry([RULE_H1, h2])
    st = PF.process(led, reg, now=pd.Timestamp("2026-12-30", tz="UTC"), n_boot=100)
    got = led.read("signals").query("candidate_id == 'H2|H1|h16'").sort_values("signal_bar_open")["p_up"].to_numpy(float)
    view = FE.tf_view(led.bars(), "H1")
    X = view.mt.feats[list(H.H2_FEATURES)].to_numpy(float)[: view.n_final]
    want = np.full(len(X), np.nan)
    fin = np.isfinite(X).all(axis=1)
    want[fin] = FE.predict_frozen(model, X[fin])
    assert fin.sum() > 50 and st["candidates"][1]["signals_nonzero"] > 0
    assert np.allclose(got, want, atol=1e-12, equal_nan=True)                                        # los parámetros del registro se aplican tal cual, sin ajuste alguno


def test_warmup_status_and_no_signal_before_warmup(tmp_path):
    led = PF.Ledger(tmp_path)
    PF.ingest_candles(led, random_m15(FWD, 2, 4), "t", now=NOW_FAR)
    st = PF.process(led, make_registry([RULE_H1, RULE_H4]), now=NOW_FAR, n_boot=100)
    assert st["warmup"]["H1"]["remaining"] > 0 and st["warmup"]["H1"]["warm_now"] is False and st["warmup"]["H4"]["remaining"] > 0
    sig = led.read("signals")
    assert (sig["taken"] == False).all() and sig["reason"].isin(["warmup"]).all()                   # noqa: E712 - sin variables completas no hay señal tomada
    empty = PF.Ledger(tmp_path / "vacio")
    s0 = PF.process(empty, make_registry([RULE_H1]), now=NOW_FAR, n_boot=100)
    assert s0["data"]["n_m15"] == 0 and s0["candidates"][0]["evidence_status"] == "INSUFFICIENT_DATA"


def weekly_m15(first_open: str, weeks: int, seed: int = 0, shift_hours: float = 0.0) -> pd.DataFrame:
    """Semanas FX sintéticas: de la apertura del domingo (17:00 Nueva York) a la última vela del viernes; ``shift_hours`` simula una zona horaria mal aplicada."""
    frames = []
    for w in range(weeks):
        start = pd.Timestamp(first_open, tz="UTC") + pd.Timedelta(weeks=w) + pd.Timedelta(hours=shift_hours)
        frames.append(random_m15(start.strftime("%Y-%m-%d %H:%M"), 5.0, seed + w))
    return pd.concat(frames)


def test_weekly_open_check_accepts_utc_and_flags_shifted_conventions():
    good = PF.weekly_open_check(weekly_m15("2026-11-08 22:00", 3))                              # invierno: apertura 22:00 UTC; dos aperturas posteriores a un cierre visto
    assert good["ok"] is True and good["weeks_checked"] == 2 and good["weeks_on_utc_open"] == 2
    assert PF.weekly_open_check(weekly_m15("2027-06-06 21:00", 3))["ok"] is True                # verano: 21:00 UTC
    for shift in (1.0, 2.0, 3.0):                                                                # horario de verano mal aplicado (±1 h) o hora de servidor EET (+2/+3 h)
        bad = PF.weekly_open_check(weekly_m15("2026-11-08 22:00", 3, shift_hours=shift))
        assert bad["ok"] is False and bad["weeks_on_utc_open"] == 0 and "SOSPECHOSO" in bad["detail"]
    assert PF.weekly_open_check(random_m15(FWD, 3))["ok"] is None                               # sin ningún cierre de fin de semana en el ledger: no evaluable
    assert PF.weekly_open_check(weekly_m15("2026-11-08 22:00", 1))["ok"] is None                # una sola semana: aún no hay una apertura posterior a un cierre visto
    wed = weekly_m15("2026-11-08 22:00", 1)
    holiday = pd.concat([wed[wed.index < pd.Timestamp("2026-11-11 00:00", tz="UTC")], wed[wed.index >= pd.Timestamp("2026-11-13 03:00", tz="UTC")]])
    assert PF.weekly_open_check(holiday)["ok"] is None                                           # un cierre entre semana no se confunde con la apertura semanal


def test_process_flags_a_shifted_time_convention_and_logs_it_once(tmp_path):
    led = PF.Ledger(tmp_path)
    PF.ingest_candles(led, weekly_m15("2026-11-08 22:00", 3, shift_hours=2.0), "test", now=NOW_FAR)
    reg = make_registry([RULE_H1])
    st = PF.process(led, reg, now=NOW_FAR, n_boot=100)
    assert st["time_convention"]["ok"] is False and st["candidates"][0]["evidence_status"] == "DATA_QUALITY_SUSPECT"
    PF.process(led, reg, now=NOW_FAR, n_boot=100)
    assert [a["kind"] for a in led.anomalies()].count("time_convention_suspect") == 1
    ok_led = PF.Ledger(tmp_path / "ok")
    PF.ingest_candles(ok_led, weekly_m15("2026-11-08 22:00", 3), "test", now=NOW_FAR)
    st_ok = PF.process(ok_led, reg, now=NOW_FAR, n_boot=100)
    assert st_ok["time_convention"]["ok"] is True and st_ok["candidates"][0]["evidence_status"] != "DATA_QUALITY_SUSPECT"


def test_process_refuses_when_the_frozen_evidence_protocol_no_longer_matches_the_module(tmp_path):
    led, reg = _loaded_ledger(tmp_path, days=3)
    changed = dict(reg, evidence_protocol={**reg["evidence_protocol"], "min_trades": 50})
    assert PF.protocol_drift(reg) == [] and PF.protocol_drift(changed) == ["min_trades"]
    with pytest.raises(RuntimeError, match="protocolo de evidencia"):
        PF.process(led, changed, now=NOW_FAR, n_boot=100)
    looser = dict(reg, evidence_protocol={**reg["evidence_protocol"], "divergence": {**PF.DIVERGENCE_PROTOCOL, "min_fill_rate": 0.5}})
    assert PF.protocol_drift(looser) == ["divergence"]


def test_capture_once_records_quotes_and_candles_with_a_mock_provider(tmp_path):
    led = PF.Ledger(tmp_path)
    cand = random_m15(FWD, 1)
    prov = MockMarketDataProvider(cand, visible_count=60, timeframe="M15", quote_delay_seconds=2.0)
    now = cand.index[59] + pd.Timedelta(minutes=15, seconds=2)
    res = PF.capture_once(prov, led, "mock", now_fn=lambda: now, sleep=lambda s: None)
    assert res["quotes_added"] == 1 and res["added"] == 60 and len(led.quotes()) == 1
    q = led.quotes().iloc[0]
    assert q["time"] == cand.index[59] + pd.Timedelta(minutes=15, seconds=2) and q["ask"] > q["bid"]
    assert PF.ingest_quote(led, 1.2, 1.1, now, "x") is False                                     # ask < bid: inválido


# ---------------------------------------------------------------------------
# Evidencia forward
# ---------------------------------------------------------------------------

def _trades(n: int, mean: float, sd: float = 0.5, seed: int = 0, cid: str = "H1|test", obs: bool = False, slip: float = 0.0, stop_pips: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-11-09", tz="UTC")
    rows = []
    for mult, shift in ((1.0, 0.0), (1.5, -0.02), (2.0, -0.04)):
        r = rng.normal(mean + shift, sd, n) if mult == 1.0 else None
        if mult == 1.0:
            base = r
        else:
            r = base + shift
        for i in range(n):
            rows.append({"trade_id": f"{cid}|x{mult:g}|{i}", "candidate_id": cid, "cost_mult": mult, "exit_time": (t0 + pd.Timedelta(hours=8 * i)).isoformat(), "r_net": float(r[i]),
                         "stop_pips": stop_pips, "r_obs_entry": float(r[i] - slip / stop_pips) if obs and mult == 1.0 else np.nan,
                         "entry_slip_vs_contract_pips": slip if obs and mult == 1.0 else np.nan})
    return pd.DataFrame(rows)


def _audit(n_orders: int, n_filled: int, cid: str = "H1|test", mismatch: int = 0) -> pd.DataFrame:
    rows = []
    for i in range(n_orders):
        ok = i < n_filled
        rows.append({"candidate_id": cid, "order_id": f"o{i}", "stage": "EXECUTION", "status": "FILLED" if ok else "NOT_EXECUTABLE", "spread_observed_pips": 0.9 if ok else np.nan,
                     "candle_matches_plan": (False if i < mismatch else True) if ok else None})
    return pd.DataFrame(rows)


CAND = [{"id": "H1|test", "role": "test", "state": "RESEARCH_ONLY"}]


@pytest.mark.parametrize("n,mean,expected", [(50, 0.20, "INSUFFICIENT_DATA"), (150, -0.10, "NOT_SUPPORTED"), (150, 0.25, "PENDING_LIVE_COSTS")])
def test_evidence_status_without_observed_costs(n, mean, expected):
    ev = PF.evidence_table(CAND, _trades(n, mean), pd.DataFrame(), n_boot=300).iloc[0]
    assert ev["evidence_status"] == expected and ev["state"] == "RESEARCH_ONLY"
    if expected == "PENDING_LIVE_COSTS":
        assert ev["F1_n_ge_100"] and ev["F2_mean_gt_0"] and ev["F3_lcb95_gt_0"] and ev["F4_x1_5_gt_0"] and _flag(ev["F5_divergence_ok"]) is None


def test_evidence_requires_positive_edge_at_cost_x1_5_and_a_lower_bound_above_zero():
    weak = _trades(150, 0.03, sd=0.6)                                                           # media positiva pero LCB95 ≤ 0
    assert PF.evidence_table(CAND, weak, pd.DataFrame(), 300).iloc[0]["evidence_status"] == "NOT_SUPPORTED"
    t = _trades(150, 0.25)
    t.loc[t["cost_mult"] == 1.5, "r_net"] -= 0.60                                              # el edge no sobrevive a ×1.5
    ev = PF.evidence_table(CAND, t, pd.DataFrame(), 300).iloc[0]
    assert not ev["F4_x1_5_gt_0"] and ev["evidence_status"] == "NOT_SUPPORTED"


def _flag(v) -> bool | None:
    """Booleano tri-estado de una celda de pandas (True/False/None), sea numpy.bool_, bool u object."""
    return None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else bool(v)


def test_divergence_protocol_decides_between_met_divergent_and_not_evaluated():
    t = _trades(150, 0.25, obs=True, slip=0.2)
    good = PF.evidence_table(CAND, t, _audit(150, 147), 300).iloc[0]
    assert good["evidence_status"] == "INITIAL_EVIDENCE_MET" and _flag(good["F5_divergence_ok"]) is True and good["div_coverage"] == pytest.approx(1.0)
    few_fills = PF.evidence_table(CAND, t, _audit(150, 90), 300).iloc[0]                       # tasa de fills 60 % < 90 %
    assert few_fills["evidence_status"] == "DIVERGENT" and _flag(few_fills["F5_divergence_ok"]) is False
    heavy_slip = PF.evidence_table(CAND, _trades(150, 0.25, obs=True, slip=3.0, stop_pips=10.0), _audit(150, 150), 300).iloc[0]    # ΔR = −0.30 R por operación
    assert _flag(heavy_slip["F5_divergence_ok"]) is False and heavy_slip["evidence_status"] == "DIVERGENT"
    mism = PF.evidence_table(CAND, t, _audit(150, 150, mismatch=1), 300).iloc[0]
    assert _flag(mism["F5_divergence_ok"]) is False and mism["div_candle_mismatches"] == 1
    tiny = PF.evidence_table(CAND, t, _audit(10, 10), 300).iloc[0]
    assert _flag(tiny["F5_divergence_ok"]) is None and tiny["evidence_status"] == "PENDING_LIVE_COSTS"


def test_multiplicity_flag_uses_the_99_percent_bound():
    t = _trades(150, 0.12, sd=0.6, seed=2)
    ev = PF.evidence_table(CAND, t, pd.DataFrame(), 500).iloc[0]
    assert ev["lcb99"] <= ev["lcb95"] and bool(ev["multiplicity_lcb99_gt_0"]) == bool(ev["lcb99"] > 0)


# ---------------------------------------------------------------------------
# Equivalencia con la investigación y estabilidad sobre barras reales de DESARROLLO (nunca holdout)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dev_m15():
    try:
        from ml_trading_pipeline.alpha_data import load_market
        from ml_trading_pipeline.execution_parity_audit import dev_market

        m = dev_market(load_market())
    except Exception as exc:                                                                   # noqa: BLE001
        pytest.skip(f"sin datos reales de desarrollo: {type(exc).__name__}")
    return m


def _research_candidates(dev) -> list[dict]:
    cands = [dict(RULE_H1, id="H1|ASIAN_cont|h16_tp99_sl2|F1.1", rule="ASIAN_cont", barrier={"horizon": 16, "tp": 99.0, "sl": 2.0}, gate=1.1),
             {"id": "H4|ASIAN_cont|h32_tp99_sl2|F1.1", "kind": "rule", "tf": "H4", "rule": "ASIAN_cont", "barrier": {"horizon": 32, "tp": 99.0, "sl": 2.0}, "gate": 1.1},
             {"id": "H4|MOM32_rev|h16_tp99_sl2|F0.9", "kind": "rule", "tf": "H4", "rule": "MOM32_rev", "barrier": {"horizon": 16, "tp": 99.0, "sl": 2.0}, "gate": 0.9},
             dict(RULE_H1, id="H1|RNGEXP1.5_fade|h16_tp1.5_sl1|F0.9", rule="RNGEXP1.5_fade")]
    mt = H.build_htf_market(dev, "H1")
    w = H.make_windows(dev, mt)
    for h, th in ((16, 0.54), (32, 0.56)):
        cands.append({"id": f"H2|H1|h{h}", "kind": "h2", "tf": "H1", "horizon": h, "barrier": {"horizon": h, "tp": H.NO_TP, "sl": 2.0}, "gate": 0.9, "threshold": th, "model": FE.fit_h2(mt, w, h)})
    return cands


def test_forward_engine_equals_the_research_batch_trade_by_trade_on_development_bars(dev_m15):
    from ml_trading_pipeline.alpha_data import compute_outcomes
    from ml_trading_pipeline.hypotheses import run_signal

    cands = _research_candidates(dev_m15)
    res = FE.run_candidates(dev_m15.data, cands, None, tables=False)
    for c in cands:
        mt = H.build_htf_market(dev_m15, c["tf"])
        b = FE.barrier_of(c)
        ov = H.outcomes_with_gate(compute_outcomes(mt, b, H.MULTS), mt, c["gate"])
        sig = FE.batch_h2_signal(mt, c["model"], c["horizon"], c["threshold"]) if c["kind"] == "h2" else H.make_signal(mt, H.Variant(c["tf"], c["rule"], b, c["gate"]), 0)[0]
        for mult in H.MULTS:
            rows, r = run_signal(ov, sig, 0, mt.n, mult)
            tr = res["chains"][c["id"]]["by_mult"][mult]["trades"]
            t_fw, r_fw = np.array([x["t"] for x in tr]), np.array([x["r"] for x in tr])
            margin = mt.n - 80                                                                  # la cola difiere por construcción (trades aún abiertos); el resto es idéntico
            assert np.array_equal(rows[rows < margin], t_fw[t_fw < margin]), (c["id"], mult)
            assert np.allclose(r[rows < margin], r_fw[t_fw < margin], rtol=0, atol=1e-12), (c["id"], mult)
            assert (rows < margin).sum() > 20 or c["id"].startswith(("H4|ASIAN", "H1|ASIAN"))


def test_closed_trades_are_a_prefix_when_more_real_bars_arrive(dev_m15):
    frame = dev_m15.data
    c1, c2 = 60_000, 70_000
    cands = [dict(RULE_H1, rule="RNGEXP1.5_fade"), RULE_H4]
    a = FE.run_candidates(frame.iloc[:c1], cands)["trades"]
    b = FE.run_candidates(frame.iloc[:c2], cands)["trades"]
    key = ["trade_id", "r_net", "exit_time", "entry_fill"]
    assert len(a) > 200
    a = a.sort_values(["candidate_id", "cost_mult", "signal_bar_open"]).reset_index(drop=True)
    for (cid, mult), g in a.groupby(["candidate_id", "cost_mult"]):
        h = b[(b["candidate_id"] == cid) & (b["cost_mult"] == mult)].sort_values("signal_bar_open").reset_index(drop=True)
        assert h.iloc[: len(g)][key].equals(g.sort_values("signal_bar_open").reset_index(drop=True)[key]), (cid, mult)


def test_build_registry_reproduces_stored_research_and_freezes_five_candidates(dev_m15):
    ptr = PF.PROJECT_ROOT / "reports" / "HTF_LATEST.json"
    if not ptr.exists():
        pytest.skip("sin corrida H1/H4 guardada")
    reg = PF.build_registry()
    ids = [c["id"] for c in reg["candidates"]]
    assert ids == ["H1|ASIAN_cont|h16_tp99_sl2|F1.1", "H4|ASIAN_cont|h32_tp99_sl2|F1.1", "H4|MOM32_rev|h16_tp99_sl2|F0.9", "H2|H1|h16", "H2|H1|h32"]
    roles = {c["id"]: c["role"] for c in reg["candidates"]}
    assert roles["H4|MOM32_rev|h16_tp99_sl2|F0.9"] == "post_hoc_confirmation_lcb_positive" and all(c["state"] == "RESEARCH_ONLY" for c in reg["candidates"])
    assert all(c["model"]["max_abs_diff_vs_sklearn"] < 1e-12 for c in reg["candidates"] if c["kind"] == "h2")
    assert reg["registry_sha256"] == PF.sha256_text(PF.canonical({k: v for k, v in reg.items() if k != "registry_sha256"})) and reg["warmup"]["policy"].startswith("forward_only")


def test_the_frozen_registry_on_disk_is_intact_and_the_decision_code_has_not_drifted():
    p = PF.ROOT / "REGISTRY.json"
    if not p.exists():
        pytest.skip("el registro aún no se ha congelado")
    reg = PF.load_registry(p)
    assert PF.code_drift(reg) == [] and reg["forward_after"] == PF.FORWARD_AFTER.isoformat() and reg["global_state"] == "ABSTAIN"
