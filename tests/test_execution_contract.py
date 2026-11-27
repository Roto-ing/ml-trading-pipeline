# Este archivo: pruebas del contrato de ejecucion (entrada, SL, TP, costes).
"""Contrato único de ejecución: etiquetas netas, TP/SL simultáneo, expiración y equivalencia backtest ↔ paper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.backtest import ForexBacktester
from ml_trading_pipeline.config import RiskConfig, SessionConfig, TradeSpecification
from ml_trading_pipeline.execution import ExecutionCosts, simulate_trade
from ml_trading_pipeline.labeling import LabelArrays, label_events_serial, triple_barrier_kernel
from ml_trading_pipeline.paper import PaperTradingEngine
from ml_trading_pipeline.risk import RiskManager
from ml_trading_pipeline.targets import TargetBuilder

PIP = 0.0001


def _frame(opens, highs, lows, closes, atr, start="2024-01-01T12:00:00Z", freq="h"):
    n = len(opens)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": 100,
         "atr": atr, "atr_volatility_ratio": 1.0},
        index=pd.date_range(start, periods=n, freq=freq),
    )


def _label(frame, side, trade, risk=None):
    sides = pd.Series(0, index=frame.index, dtype="int8")
    sides.iloc[0] = side
    costs = ExecutionCosts.from_config(trade, risk or RiskConfig())
    return label_events_serial(frame, sides, trade, costs).iloc[0]


# ---------------------------------------------------------------------------
# 1. Etiquetas netas de costes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", [1, -1])
def test_tp_touched_but_net_loss_is_labelled_zero(side):
    """TP tocado con TP < costes: la etiqueta antigua (bruta) sería 1; la neta es 0."""
    trade = TradeSpecification(tp_atr_mult=1.5, sl_atr_mult=1.0, max_holding_bars=3, spread_pips=0.8)
    atr = 0.6 * PIP  # TP a 0.9 pips: gross 0.9-0.4 = 0.5 pip < 0.7 pip de comisión
    entry = 1.1000
    tp_px = entry + side * (0.4 * PIP + 0.9 * PIP) * 1.0
    # La barra de entrada (índice 1) toca el TP pero NO el SL (SL a 0.2 pips del precio de referencia).
    highs = [1.1001, tp_px + PIP if side == 1 else entry, 1.1001, 1.1001]
    lows = [1.0999, entry if side == 1 else tp_px - PIP, 1.0999, 1.0999]
    frame = _frame([entry] * 4, highs, lows, [entry] * 4, [atr] * 4)
    row = _label(frame, side, trade)
    assert row["target"] == 0.0
    assert row["net_pips"] < 0  # el TP se alcanzó pero el PnL neto es negativo
    # sin costes la misma geometría sí es ganadora → la diferencia es exactamente el coste
    free = TradeSpecification(tp_atr_mult=1.5, sl_atr_mult=1.0, max_holding_bars=3, spread_pips=0.0,
                              one_way_commission_per_lot=0.0)
    assert _label(frame, side, free)["target"] == 1.0


@pytest.mark.parametrize("side", [1, -1])
def test_winning_trade_with_sufficient_edge_is_positive_after_costs(side):
    trade = TradeSpecification(tp_atr_mult=1.5, sl_atr_mult=1.0, max_holding_bars=3)
    atr = 10 * PIP
    entry = 1.1000
    hit = entry + side * 40 * PIP
    highs = [entry + PIP, max(hit, entry) + PIP, entry + PIP, entry + PIP]
    lows = [entry - PIP, min(hit, entry) - PIP, entry - PIP, entry - PIP]
    frame = _frame([entry] * 4, highs, lows, [entry] * 4, [atr] * 4)
    row = _label(frame, side, trade)
    assert row["target"] == 1.0 and row["net_pips"] > 0


@pytest.mark.parametrize("side", [1, -1])
def test_same_bar_tp_and_sl_is_conservatively_a_stop(side):
    trade = TradeSpecification(max_holding_bars=3)
    frame = _frame([1.1] * 4, [1.2] * 4, [1.0] * 4, [1.1] * 4, [0.0010] * 4)  # rango enorme: toca TP y SL
    row = _label(frame, side, trade)
    assert row["target"] == 0.0 and row["net_pips"] < 0
    out = simulate_trade(side, 1.1, 0.0010, frame["High"].to_numpy(), frame["Low"].to_numpy(),
                         frame["Close"].to_numpy(), trade, ExecutionCosts.from_config(trade, RiskConfig()))
    assert out["reason"] == "SL" and out["bars_held"] == 1


@pytest.mark.parametrize("side,drift,expected", [(1, +4, 1.0), (1, -1, 0.0), (-1, -4, 1.0), (-1, +1, 0.0)])
def test_time_exit_label_is_net_pnl_sign(side, drift, expected):
    """Sin toques SL/TP, la salida TIME es ganadora solo si el cierre supera los costes."""
    trade = TradeSpecification(tp_atr_mult=5.0, sl_atr_mult=5.0, max_holding_bars=3)
    entry = 1.1000
    final_close = entry + drift * PIP
    frame = _frame([entry] * 4, [entry + 5 * PIP] * 4, [entry - 5 * PIP] * 4,
                   [entry, entry, final_close, final_close], [0.0010] * 4)
    row = _label(frame, side, trade)
    assert row["target"] == expected
    assert row["net_pips"] > 0 if expected else row["net_pips"] <= 0


def test_label_and_backtest_share_net_pnl_on_the_same_events():
    """Cada operación del backtest coincide con la etiqueta de su vela de señal (mismo motor)."""
    rng = np.random.default_rng(3)
    n = 800
    close = 1.10 + np.cumsum(rng.normal(0, 4 * PIP, n))
    spread = rng.uniform(1, 6, n) * PIP
    frame = _frame(close + rng.normal(0, 1 * PIP, n), close + spread, close - spread, close, [8 * PIP] * n)
    sides = pd.Series(np.where(rng.random(n) < 0.15, rng.choice([-1, 1], n), 0), index=frame.index, dtype="int8")
    trade = TradeSpecification(max_holding_bars=5)
    risk = RiskConfig(slippage_pips=0.15)
    costs = ExecutionCosts.from_config(trade, risk)
    labels = label_events_serial(frame, sides, trade, costs)
    trades, _ = ForexBacktester(risk, SessionConfig(enabled=False), trade).run(
        frame, pd.Series(1.0, index=frame.index), sides=sides, threshold=0.5)
    assert len(trades) > 20
    for _, t in trades.iterrows():
        lab = labels.loc[t["signal_time"]]
        assert lab["net_pips"] == pytest.approx(t["net_pips"], abs=1e-9)
        assert (lab["target"] == 1.0) == (t["pnl"] > 0)
        assert frame.index[int(lab["exit_idx"])] == t["exit_time"]


def test_target_builder_uses_the_same_kernel_and_costs():
    rng = np.random.default_rng(5)
    n = 500
    close = 1.10 + np.cumsum(rng.normal(0, 4 * PIP, n))
    frame = _frame(close, close + 3 * PIP, close - 3 * PIP, close, [8 * PIP] * n)
    trade = TradeSpecification(max_holding_bars=4)
    builder = TargetBuilder(trade_specification=trade)
    target, events, _ = builder.build_meta_labels(frame, frame)
    sides = builder.primary_sides_
    kernel = label_events_serial(frame, sides, trade, ExecutionCosts.from_config(trade, RiskConfig()))
    pd.testing.assert_series_equal(kernel["target"], target, check_names=False)
    assert (events["trgt"] == (events["net_pips"] > 0).astype(int)).all()


# ---------------------------------------------------------------------------
# 2. Expiración temporal e idempotencia del motor paper
# ---------------------------------------------------------------------------
def _engine(trade=None, risk=None):
    risk = risk or RiskConfig()
    trade = trade or TradeSpecification(max_holding_bars=5)
    state = {"balance": risk.initial_capital, "equity": risk.initial_capital, "high_watermark": risk.initial_capital}
    return PaperTradingEngine(risk, state, trade), RiskManager(risk, trade, max_spread_pips=5.0)


def _open(engine, manager, signal_time, mid=1.1000, atr=0.0010, direction=1, spread=0.8, trade_id="t1"):
    filled = engine.fill_entry(direction, mid, spread)
    decision = manager.build(direction, filled, atr, engine.balance, engine.equity, engine.high_watermark, 0.0, spread)
    delta = pd.Timedelta("1h")
    return engine.open_position(direction, signal_time, filled, decision, spread, trade_id=trade_id,
                                entry_time=signal_time + delta, execution_time=signal_time + delta, entry_raw=mid,
                                bar_delta=delta)


def test_paper_position_records_signal_entry_execution_and_expiry():
    engine, manager = _engine()
    signal = pd.Timestamp("2024-01-01T12:00:00Z")
    pos = _open(engine, manager, signal)
    assert pos["signal_time"] == signal.isoformat()
    assert pos["entry_time"] == (signal + pd.Timedelta("1h")).isoformat()
    assert pos["execution_time"] == (signal + pd.Timedelta("1h")).isoformat()
    assert pos["expiry_bars"] == 5 and pos["max_holding_bars"] == 5
    assert pos["expiry_time"] == (signal + pd.Timedelta("5h")).isoformat()  # barra de entrada + 4 barras
    assert pos["entry"] == pytest.approx(1.1000 + 0.4 * PIP) and pos["entry_raw"] == 1.1000


def test_paper_closes_by_time_after_max_holding_bars_and_not_before():
    engine, manager = _engine()
    signal = pd.Timestamp("2024-01-01T12:00:00Z")
    _open(engine, manager, signal)
    flat = pd.Series({"Open": 1.1, "High": 1.1002, "Low": 1.0998, "Close": 1.1001})
    closed = []
    for k in range(1, 6):  # barras de entrada = k=1 (t+1) … k=5
        closed = engine.close_from_candle(flat, signal + pd.Timedelta(hours=k))
        if k < 5:
            assert closed == [] and engine.open_positions[0]["bars_held"] == k
    assert len(closed) == 1 and not engine.open_positions
    trade = closed[0]
    assert trade["result"] == "TIME" and trade["bars_held"] == 5
    assert trade["exit"] == pytest.approx(1.1001 - 0.4 * PIP)  # spread/2 de salida
    assert trade["exit_time"] == signal + pd.Timedelta(hours=5)


def test_paper_does_not_count_candles_before_entry_bar_or_twice():
    engine, manager = _engine()
    signal = pd.Timestamp("2024-01-01T12:00:00Z")
    _open(engine, manager, signal)
    flat = pd.Series({"Open": 1.1, "High": 1.1002, "Low": 1.0998, "Close": 1.1001})
    engine.close_from_candle(flat, signal)  # vela de señal: anterior a la entrada
    assert engine.open_positions[0]["bars_held"] == 0
    engine.close_from_candle(flat, signal + pd.Timedelta("1h"))
    engine.close_from_candle(flat, signal + pd.Timedelta("1h"))  # reproceso idempotente
    assert engine.open_positions[0]["bars_held"] == 1


def test_paper_open_is_idempotent_by_trade_id():
    engine, manager = _engine()
    signal = pd.Timestamp("2024-01-01T12:00:00Z")
    first = _open(engine, manager, signal, trade_id="same")
    again = _open(engine, manager, signal, trade_id="same")
    assert again is first and len(engine.open_positions) == 1


# ---------------------------------------------------------------------------
# 3. Equivalencia backtest ↔ paper sobre las mismas velas y señales
# ---------------------------------------------------------------------------
def _paper_replay(frame, probs, sides, threshold, risk, trade):
    """Reproduce el flujo de LiveTradingSystem.run_once con un cierre de vela por iteración."""
    engine, manager = _engine(trade, risk)
    manager.max_spread_pips = float("inf")
    delta = frame.index[1] - frame.index[0]
    closed_all = []
    for i in range(len(frame)):
        ts, bar = frame.index[i], frame.iloc[i]
        closed_all += engine.close_from_candle(bar, ts)
        side = int(sides.iloc[i])
        if side == 0 or np.isnan(probs.iloc[i]) or probs.iloc[i] < threshold:
            continue
        if bar["atr_volatility_ratio"] < trade.min_volatility_ratio or engine.open_positions:
            continue
        if i + 1 >= len(frame):
            continue
        mid = float(frame["Open"].iloc[i + 1])  # cotización ejecutable equivalente a la apertura de t+1
        filled = engine.fill_entry(side, mid, trade.spread_pips)
        decision = manager.build(side, filled, float(bar["atr"]), engine.balance, engine.equity,
                                 engine.high_watermark, engine.daily_realized_pnl, trade.spread_pips, float(probs.iloc[i]))
        if decision.allowed:
            engine.open_position(side, ts, filled, decision, trade.spread_pips, trade_id=f"{i}",
                                 entry_time=ts + delta, execution_time=ts + delta, entry_raw=mid, bar_delta=delta)
    return closed_all


def _random_market(seed, wide, n=700):
    rng = np.random.default_rng(seed)
    close = 1.10 + np.cumsum(rng.normal(0, 3 * PIP, n))
    rngs = rng.uniform(0.5, wide, n) * PIP
    frame = _frame(close + rng.normal(0, 1 * PIP, n), close + rngs, close - rngs, close, [4 * PIP] * n)
    sides = pd.Series(np.where(rng.random(n) < 0.25, rng.choice([-1, 1], n), 0), index=frame.index)
    probs = pd.Series(rng.random(n), index=frame.index)
    return frame, sides, probs


@pytest.mark.parametrize("seed,slippage,wide", [(1, 0.0, 4.0), (2, 0.2, 4.0), (4, 0.0, 1.5), (5, 0.1, 6.0)])
def test_backtest_and_paper_produce_identical_trades(seed, slippage, wide):
    frame, sides, probs = _random_market(seed, wide)
    trade = TradeSpecification(max_holding_bars=5)
    # Límites de riesgo holgados: el objetivo es comparar SL/TP/TIME y costes, no el kill-switch.
    risk = RiskConfig(slippage_pips=slippage, max_drawdown_pct=0.95, max_daily_loss_pct=0.5)
    threshold = 0.35

    bt, _ = ForexBacktester(risk, SessionConfig(enabled=False), trade, enforce_risk_limits=True).run(
        frame, probs, sides=sides, threshold=threshold)
    paper = pd.DataFrame(_paper_replay(frame, probs, sides, threshold, risk, trade))

    assert len(bt) > 25 and len(bt) == len(paper)
    assert {"TIME", "SL", "TP"} <= set(bt["result"])  # el escenario ejercita las tres salidas
    assert bt["result"].tolist() == paper["result"].tolist()
    assert bt["bars_held"].tolist() == paper["bars_held"].tolist()
    assert pd.to_datetime(bt["exit_time"]).tolist() == pd.to_datetime(paper["exit_time"]).tolist()
    assert pd.to_datetime(bt["entry_time"]).tolist() == pd.to_datetime(paper["entry_time"]).tolist()
    assert pd.to_datetime(bt["signal_time"]).tolist() == pd.to_datetime(paper["signal_time"]).tolist()
    np.testing.assert_allclose(bt["entry"], paper["entry"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(bt["exit"], paper["exit"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(bt["lots"], paper["lots"], rtol=1e-12)
    np.testing.assert_allclose(bt["pnl"], paper["pnl"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(bt["net_pips"], paper["net_pips"], atol=1e-9)
    np.testing.assert_allclose(bt["r_multiple"], paper["r_multiple"], atol=1e-9)


def test_backtest_and_paper_halt_identically_under_default_risk_limits():
    """Con los límites por defecto (drawdown 10 %, pérdida diaria 3 %) ambos motores dejan de operar a la vez."""
    frame, sides, probs = _random_market(3, 12.0)
    trade, risk = TradeSpecification(max_holding_bars=5), RiskConfig()
    bt, _ = ForexBacktester(risk, SessionConfig(enabled=False), trade, enforce_risk_limits=True).run(
        frame, probs, sides=sides, threshold=0.35)
    free, _ = ForexBacktester(risk, SessionConfig(enabled=False), trade, enforce_risk_limits=False).run(
        frame, probs, sides=sides, threshold=0.35)
    paper = pd.DataFrame(_paper_replay(frame, probs, sides, 0.35, risk, trade))
    assert len(bt) < len(free)  # el kill-switch recortó operaciones
    assert pd.to_datetime(bt["exit_time"]).tolist() == pd.to_datetime(paper["exit_time"]).tolist()
    np.testing.assert_allclose(bt["pnl"], paper["pnl"], rtol=1e-9, atol=1e-9)

