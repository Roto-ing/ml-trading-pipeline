# Este archivo: pruebas de la auditoria de paridad v2.
"""Paridad V2: referencia independiente (con números calculados a mano), secuencias backtester ↔ referencia ↔ motor alpha y monitor de ejecución."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import execution_parity_v2 as v2
from ml_trading_pipeline.alpha_data import Barrier, Market, compute_outcomes
from ml_trading_pipeline.execution_monitor import (
    COLUMNS, daily_open_vs_fill, load_execution_audit, observed_vs_assumed, prepare, spread_by_hour,
)

PIP = 1e-4


# --- referencia: números calculados a mano -------------------------------------------------------------------------------

def _flat(n: int = 10, price: float = 1.1000, atr: float = 0.0010):
    o = np.full(n, price)
    return [o.copy(), o.copy(), o.copy(), o.copy(), np.full(n, atr), np.ones(n), np.zeros(n, dtype=int)]


def test_reference_long_take_profit_matches_hand_calculation():
    arr = _flat()
    arr[1][2] = 1.1020                                         # High de la barra 2 alcanza el TP
    t = v2.ref_trade(tuple(arr), 0, 1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0)
    # entrada 1.1000 + 0.4 pip; stop −10 pips; TP +15 pips; salida: TP − 0.4 pip
    assert t["entry"] == pytest.approx(1.10004) and t["stop"] == pytest.approx(1.09904) and t["take_profit"] == pytest.approx(1.10154)
    assert t["reason"] == "TP" and t["exit_idx"] == 2 and t["bars_held"] == 2 and t["exit"] == pytest.approx(1.10150)
    assert t["net_pips"] == pytest.approx(14.6 - 0.7) and t["stop_pips"] == pytest.approx(10.0) and t["r_multiple"] == pytest.approx(1.39)
    assert t["lots"] == pytest.approx(1.0) and t["pnl"] == pytest.approx(14.6 * 10 - 7.0) and not t["lot_capped"]
    assert t["cost_pips"] == pytest.approx(1.5) and t["cost_cash"] == pytest.approx(15.0) and t["commission"] == pytest.approx(7.0)


def test_reference_short_stop_loss_and_tie_goes_to_stop():
    arr = _flat()
    arr[1][1] = 1.1011                                         # High de la barra 1 supera el stop del SHORT (1.10096)
    t = v2.ref_trade(tuple(arr), 0, -1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0)
    assert t["reason"] == "SL" and t["exit_idx"] == 1 and t["exit"] == pytest.approx(1.10100)
    assert t["net_pips"] == pytest.approx(-10.4 - 0.7) and t["r_multiple"] == pytest.approx(-1.11) and t["pnl"] == pytest.approx(-10.4 * 10 - 7.0)
    tie = _flat()
    tie[1][1], tie[2][1] = 1.1030, 1.0970                      # la misma barra toca TP y SL de un LONG
    t2 = v2.ref_trade(tuple(tie), 0, 1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0)
    assert t2["reason"] == "SL" and t2["tie_sl_tp_same_bar"] is True


def test_reference_time_exit_uses_last_bar_close_and_unclosed_positions_return_none():
    arr = _flat()
    arr[3][3] = 1.1003                                         # Close de la barra 3 = i + horizonte
    t = v2.ref_trade(tuple(arr), 0, 1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0)
    assert t["reason"] == "TIME" and t["exit_idx"] == 3 and t["bars_held"] == 3 and t["exit_raw"] == pytest.approx(1.1003)
    assert v2.ref_trade(tuple(arr), 8, 1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0) is None        # no llega a cerrarse dentro de los datos
    assert v2.ref_trade(tuple(arr), 9, 1, Barrier(3, 1.5, 1.0), v2.Contract(), 10_000.0) is None        # sin barra de entrada


def test_reference_lot_cap_splits_planned_and_effective_risk():
    arr = _flat()
    t = v2.ref_trade(tuple(arr), 0, 1, Barrier(3, 1.5, 1.0), v2.Contract(capital=1_000_000.0), 1_000_000.0)
    assert t["lots"] == pytest.approx(5.0) and t["lot_capped"] is True
    assert t["planned_risk"] == pytest.approx(10_000.0) and t["effective_risk"] == pytest.approx(5.0 * 10.0 * 10.0)
    assert t["effective_risk"] / t["planned_risk"] == pytest.approx(0.05)
    # Barras planas: TIME con −0.8 pip de spread y −0.7 pip de comisión → R = −1.5 / 10 = −0.15; PnL = −0.8·10·5 − 7·5 = −75 USD
    assert t["r_multiple"] == pytest.approx(-0.15) and t["pnl"] == pytest.approx(-75.0)
    assert t["pnl"] == pytest.approx(t["r_multiple"] * t["effective_risk"])                  # R equivale a PnL / riesgo EFECTIVO …
    assert t["pnl"] / (t["r_multiple"] * t["planned_risk"]) == pytest.approx(0.05)           # … y NO a PnL / riesgo planeado con el tope activo


def test_reference_costs_scale_spread_slippage_and_commission_together():
    base, x2 = v2.Contract(mult=1.0), v2.Contract(mult=2.0)
    assert base.cost_pips == pytest.approx(0.8 + 0.7) and x2.cost_pips == pytest.approx(3.0)
    assert x2.half == pytest.approx(2 * base.half) and x2.commission_pips == pytest.approx(1.4)


def test_sequence_single_position_and_reentry_on_exit_bar():
    arr = _flat()
    arr[1][2] = 1.1020                                         # TP del primer trade en la barra 2
    side = np.zeros(10, dtype=np.int8)
    side[[0, 1, 2, 7]] = 1                                     # 1: ocupada; 2: reentrada en la barra de salida; 7: no llega a cerrarse
    seq = v2.ref_sequence(tuple(arr), side, Barrier(3, 1.5, 1.0), v2.Contract())
    assert list(seq["signal_idx"]) == [0, 2] and list(seq["exit_idx"]) == [2, 5] and list(seq["reason"]) == ["TP", "TIME"]
    assert seq["equity_before"].iloc[1] == pytest.approx(10_000.0 + seq["pnl"].iloc[0])          # el tamaño del segundo trade usa la equity tras el primero
    eq = v2.equity_curve(seq, 10, 10_000.0)
    assert eq[1] == 10_000.0 and eq[2] == pytest.approx(10_000.0 + seq["pnl"].iloc[0]) and eq[5] == pytest.approx(10_000.0 + seq["pnl"].sum())
    usd, frac = v2.max_dd(np.array([100.0, 120.0, 90.0, 130.0, 117.0]))
    assert usd == pytest.approx(-30.0) and frac == pytest.approx(90 / 120 - 1)
    assert v2.cum_r_dd(np.array([1.0, -2.0, 0.5, -1.0])) == pytest.approx(-2.5)


def test_sequence_gates_session_volatility_and_unknown_ratio():
    arr = _flat(40)
    arr[6] = np.arange(40) % 24                                # hora de cada barra
    side = np.zeros(40, dtype=np.int8)
    side[[3, 8, 14, 20, 30]] = 1
    b = Barrier(2, 1.5, 1.0)
    full = v2.ref_sequence(tuple(arr), side, b, v2.Contract())
    assert list(full["signal_idx"]) == [3, 8, 14, 20, 30]
    in_session = v2.ref_sequence(tuple(arr), side, b, v2.Contract(), session=(8, 15))
    assert list(in_session["signal_idx"]) == [8, 14]            # inicio incluido, fin excluido
    low = _flat(40)
    low[5][[8, 14]] = [0.85, np.nan]                           # ratio bajo y ratio desconocido (NaN)
    low[6] = arr[6]
    assert list(v2.ref_sequence(tuple(low), side, b, v2.Contract())["signal_idx"]) == [3, 20, 30]


# --- secuencias: backtester ↔ referencia ↔ motor alpha en un mercado sintético --------------------------------------------

def synthetic_market(n: int = 4000, seed: int = 3) -> Market:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    close = 1.10 + np.cumsum(rng.normal(0, 0.00025, n))
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, 0.00003, n)
    span = np.abs(rng.normal(0.0004, 0.0002, n))
    high, low = np.maximum(open_, close) + span * rng.random(n), np.minimum(open_, close) - span * rng.random(n)
    data = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1.0}, index=idx)
    atr = pd.Series(high - low, index=idx).rolling(14).mean().shift(1)
    feats = pd.DataFrame({"atr": atr, "atr_volatility_ratio": atr / atr.rolling(96).mean()}, index=idx)
    return Market(data=data, feats=feats, data_hashes={}, n=n, n_dev=n, hold_start=n, cut_time=idx[-1], primary=np.zeros(n, dtype=np.int8))


@pytest.fixture(scope="module")
def market() -> Market:
    return synthetic_market()


B = Barrier(6, 1.5, 1.0)


@pytest.mark.parametrize("kwargs", [
    dict(mult=1.0, density=0.30), dict(mult=1.5, density=0.60), dict(mult=2.0, density=0.99), dict(mult=1.0, density=0.40, session=(7, 16)),
    dict(mult=1.5, density=0.30, gate=4.0), dict(mult=1.0, density=0.20, side_mode="short"), dict(mult=1.0, density=0.30, capital=1_000_000.0),
])
def test_backtester_reference_and_alpha_engine_agree_on_sequences(market, kwargs):
    o = compute_outcomes(market, B)
    stats: dict = {}
    res = v2.run_sequence_case(market, o, B, stats, label="t", group="t", **kwargs)
    assert res["trades_bt"] > 15 and res["passed"], res
    assert res["equity_max_abs_diff"] < 1e-6 and res["alpha_r_max_abs_diff"] < 1e-9
    if kwargs.get("capital") == 1_000_000.0:
        assert res["lot_capped_trades_bt"] > 0 and res["mean_risk_ratio_bt"] < 1.0       # el tope recorta y el riesgo efectivo queda por debajo del planeado
    assert all(s["mismatch"] == 0 for s in stats.values())


@pytest.mark.parametrize("patch", [(0.10, float("nan")), (0.10, 0.5)])
def test_unknown_or_low_volatility_ratio_is_never_traded_by_the_backtester(market, patch):
    o = compute_outcomes(market, B)
    res = v2.run_sequence_case(market, o, B, {}, label="patched", group="t", density=0.40, ratio_patch=patch)
    assert res["passed"] and res["alpha_compared"] is False and res["trades_bt"] > 15
    clean = v2.run_sequence_case(market, o, B, {}, label="clean", group="t", density=0.40)
    assert res["trades_bt"] < clean["trades_bt"]                                          # el parche realmente bloqueó entradas


def test_the_comparison_has_power_it_detects_a_different_volatility_filter(market, monkeypatch):
    o = compute_outcomes(market, B)
    ok = v2.run_sequence_case(market, o, B, {}, label="ok", group="t", density=0.40, ratio_patch=(0.15, 0.5))
    assert ok["passed"]
    monkeypatch.setattr(v2, "MIN_VOL_RATIO", 0.40)                                        # la referencia deja de filtrar igual que el backtester
    bad = v2.run_sequence_case(market, o, B, {}, label="bad", group="t", density=0.40, ratio_patch=(0.15, 0.5))
    assert not bad["passed"] and not bad["same_trades_bt"]


def test_cost_multipliers_change_the_schedule_not_only_the_r(market):
    o = compute_outcomes(market, B)
    x1 = v2.run_sequence_case(market, o, B, {}, label="x1", group="t", mult=1.0, density=0.60)
    x2 = v2.run_sequence_case(market, o, B, {}, label="x2", group="t", mult=2.0, density=0.60)
    assert x1["passed"] and x2["passed"] and x1["final_equity_ref"] != x2["final_equity_ref"]


# --- contrato de código de la selección anidada ----------------------------------------------------------------------------

def _code_only(fn) -> str:
    """Código de la función sin comentarios ni docstring (para comprobar qué identificadores usa realmente)."""
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    node = tree.body[0]
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
        node.body = node.body[1:]                                              # quita el docstring
    return ast.unparse(node)


def test_nested_path_does_not_use_the_drift_table_or_the_holdout_boundary():
    from ml_trading_pipeline import alpha_research as ar
    from ml_trading_pipeline import signal_audit as sa

    for fn in (ar.nested_family_selection, ar.fit_predictor, ar.run_fold, ar.choose_candidate, ar._eligible_rows, sa.build_universe, sa.ablation_table, sa.family_verdicts):
        code = _code_only(fn)
        assert "drift_table" not in code and "psi(" not in code, f"{fn.__name__} usa el diagnóstico de deriva para elegir"
        assert "hold_start" not in code and "final_fold" not in code, f"{fn.__name__} toca la frontera del holdout"
    table = v2.nested_code_contract()
    assert {"componente", "datos que usa"} <= set(table.columns) and (table["datos que usa"] != "").all()


# --- monitor de ejecución observada ------------------------------------------------------------------------------------------

def _audit() -> pd.DataFrame:
    base = dict(spread_assumed_pips=0.8, signal_time="x", direction="LONG", reason="first_valid_quote_of_new_bar")
    rows = [
        dict(base, order_id="o1", stage="EXECUTION", expected_entry_time="2024-03-04T10:15:00+00:00", status="FILLED", spread_observed_pips=1.2, delay_seconds=3.0, candle_matches_plan=True),
        dict(base, order_id="o2", stage="EXECUTION", expected_entry_time="2024-03-04T14:00:00+00:00", status="NOT_EXECUTABLE", reason="late_quote", spread_observed_pips=0.9, delay_seconds=45.0),
        dict(base, order_id="o3", stage="EXECUTION", expected_entry_time="2024-03-05T08:00:00+00:00", status="FILLED", spread_observed_pips=0.6, delay_seconds=1.0, candle_matches_plan=True),
        dict(base, order_id="o1", stage="RECONCILED", expected_entry_time="2024-03-04T10:15:00+00:00", status="FILLED", adverse_mid_vs_open_pips=0.5, entry_slippage_vs_contract_pips=0.9),
        dict(base, order_id="o3", stage="RECONCILED", expected_entry_time="2024-03-05T08:00:00+00:00", status="FILLED", adverse_mid_vs_open_pips=-0.3, entry_slippage_vs_contract_pips=-0.1),
    ]
    return pd.DataFrame(rows)


def test_daily_open_vs_fill_counts_orders_reasons_and_deviation_in_pips():
    d = daily_open_vs_fill(_audit()).set_index("date")
    assert list(d.index) == ["2024-03-04", "2024-03-05"]
    day1 = d.loc["2024-03-04"]
    assert (day1["orders"], day1["filled"], day1["cancelled"]) == (2, 1, 1) and day1["fill_rate"] == pytest.approx(0.5) and day1["cancel_reasons"] == "late_quote=1"
    assert day1["mean_dev_pips"] == pytest.approx(0.5) and day1["max_abs_dev_pips"] == pytest.approx(0.5) and day1["mean_spread_observed"] == pytest.approx(1.2)
    assert d.loc["2024-03-05", "mean_dev_pips"] == pytest.approx(-0.3) and d["candle_mismatches"].sum() == 0


def test_candle_mismatches_are_counted():
    a = _audit()
    a.loc[a["order_id"].eq("o3") & a["stage"].eq("EXECUTION"), "candle_matches_plan"] = False
    assert daily_open_vs_fill(a).set_index("date").loc["2024-03-05", "candle_mismatches"] == 1


def test_spread_by_hour_and_observed_vs_assumed_cost():
    h = spread_by_hour(_audit()).set_index("hour_utc")
    assert set(h.index) == {8, 10, 14} and h.loc[10, "mean_excess_vs_assumed"] == pytest.approx(0.4) and h.loc[8, "mean_excess_vs_assumed"] == pytest.approx(-0.2)
    obs = observed_vs_assumed(_audit())
    assert obs["filled"] == 2 and obs["cancelled"] == 1 and obs["reconciled"] == 2
    assert obs["mean_entry_slippage_vs_contract_pips"] == pytest.approx(0.4) and obs["implied_round_trip_pips_estimate"] == pytest.approx(1.5 + 2 * 0.4)
    assert "estimación" in obs["note"]


def test_monitor_handles_missing_and_empty_ledgers(tmp_path):
    missing = load_execution_audit(tmp_path / "nope.csv")
    assert missing.empty and list(missing.columns) == COLUMNS
    assert daily_open_vs_fill(missing).empty and spread_by_hour(missing).empty
    obs = observed_vs_assumed(missing)
    assert obs["filled"] == 0 and np.isnan(obs["mean_spread_observed"]) and "sin fills" in obs["note"]
    old = tmp_path / "old.csv"
    pd.DataFrame([{"order_id": "a", "stage": "EXECUTION", "expected_entry_time": "2024-03-04T10:15:00+00:00", "status": "FILLED", "spread_observed_pips": 1.0}]).to_csv(old, index=False)
    loaded = load_execution_audit(old)                                   # archivo antiguo, sin las columnas nuevas
    assert set(COLUMNS) <= set(loaded.columns) and len(daily_open_vs_fill(loaded)) == 1
    assert prepare(pd.DataFrame({"stage": ["EXECUTION"], "expected_entry_time": ["2024-03-04T10:15:00+00:00"], "status": ["FILLED"], "adverse_mid_vs_open_pips": [None]}))["adverse_mid_vs_open_pips"].isna().all()


# --- datos reales (si existen) ---------------------------------------------------------------------------------------------------

def test_real_data_smoke_one_sequence_at_cost_x1_5():
    try:
        from ml_trading_pipeline.alpha_data import load_market
        from ml_trading_pipeline.execution_parity_audit import dev_market, AUDIT_BARRIERS

        m = dev_market(load_market())
    except Exception as exc:                                               # sin datos reales descargados
        pytest.skip(f"sin datos reales: {type(exc).__name__}")
    b = AUDIT_BARRIERS[1]
    o = compute_outcomes(m, b)
    res = v2.run_sequence_case(m, o, b, {}, label="real", group="real", mult=1.5, density=0.15, session=(7, 16))
    assert res["passed"] and res["trades_bt"] > 500, res
