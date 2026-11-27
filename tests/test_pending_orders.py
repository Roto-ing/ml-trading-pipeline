# Este archivo: pruebas de las ordenes pendientes (paper).
"""Ejecución pendiente: señal al cierre de t → primer quote válido de t+1 → reconciliación con Open[t+1] histórico."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.config import SessionConfig
from ml_trading_pipeline.live import LiveTradingSystem
from ml_trading_pipeline.market import MockMarketDataProvider, Quote
from ml_trading_pipeline.pending_orders import (
    CANCELLED, FILLED, WAIT, ExecutionTolerance, PendingOrder, evaluate_quote, reconcile_execution,
)
from ml_trading_pipeline.runtime import RuntimeStore

PIP = 0.0001
T1 = pd.Timestamp("2024-03-04 10:15:00", tz="UTC")  # apertura esperada de t+1
TOL = ExecutionTolerance(max_delay_seconds=30.0, max_mid_deviation_pips=1.5, max_spread_pips=3.0)


def _order(direction: int = 1, close: float = 1.1000) -> PendingOrder:
    return PendingOrder("o1", "EURUSD", "M15", "2024-03-04T10:00:00+00:00", T1.isoformat(), direction, close, 0.0006, 0.6)


def _q(bid: float, ask: float, seconds_after_open: float) -> Quote:
    return Quote(bid, ask, T1 + pd.Timedelta(seconds=seconds_after_open))


def test_first_valid_quote_of_new_bar_fills_and_records_deviation():
    d = evaluate_quote(_order(), _q(1.10004, 1.10012, 2.0), TOL, T1 + pd.Timedelta(seconds=2))
    assert d.status == FILLED and d.delay_seconds == pytest.approx(2.0)
    assert d.raw_entry == pytest.approx(1.10008) and d.spread_pips == pytest.approx(0.8)
    assert d.deviation_vs_close_pips == pytest.approx(0.8)


@pytest.mark.parametrize("quote, now_s, status, reason", [
    (_q(1.1000, 1.1001, -5.0), 5.0, WAIT, "quote_before_new_bar"),                 # aún es el quote de la vela anterior
    (_q(1.1000, 1.1001, -5.0), 40.0, CANCELLED, "stale_quote_no_new_bar_quote"),     # y la ventana ya pasó
    (_q(1.1000, 1.1001, 45.0), 45.0, CANCELLED, "late_quote"),
    (_q(1.1000, 1.1005, 2.0), 2.0, CANCELLED, "spread_exceeds_tolerance"),           # 5 pips de spread
    (_q(1.1010, 1.1011, 2.0), 2.0, CANCELLED, "mid_deviation_exceeds_tolerance"),    # ~10 pips lejos del cierre de t
    (None, 5.0, WAIT, "no_valid_quote_yet"),
    (None, 40.0, CANCELLED, "no_valid_quote_in_window"),
    (_q(0.0, 0.0, 1.0), 40.0, CANCELLED, "no_valid_quote_in_window"),
])
def test_unexecutable_orders_are_cancelled_not_invented(quote, now_s, status, reason):
    d = evaluate_quote(_order(), quote, TOL, T1 + pd.Timedelta(seconds=now_s))
    assert d.status == status and d.reason == reason


@pytest.mark.parametrize("direction", [1, -1])
def test_reconciliation_separates_price_drift_from_spread_difference(direction):
    # Open[t+1] histórico = 1.1000; el primer mid live es 1.10020 (+2 pips) y el spread observado 1.4 (contrato: 0.8).
    mid, spread = 1.1002, 1.4
    fill = mid + direction * spread / 2 * PIP
    rec = {"first_mid": mid, "entry_fill": fill, "order_id": "o1", "stage": "EXECUTION"}
    out = reconcile_execution(rec, 1.1000, direction, 0.8, PIP)
    assert out["stage"] == "RECONCILED"
    assert out["adverse_mid_vs_open_pips"] == pytest.approx(direction * 2.0)
    # fill live − fill del contrato = deriva del mid + (spread observado − asumido)/2
    assert out["entry_slippage_vs_contract_pips"] == pytest.approx(direction * 2.0 + (1.4 - 0.8) / 2)


def _system(artifact_dir, live_candles, tmp_path, **provider_kwargs):
    provider = MockMarketDataProvider(live_candles, visible_count=4900, **provider_kwargs)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, session_config=SessionConfig(enabled=False),
                               max_spread_pips=5.0)
    return provider, store, system


def test_live_fill_uses_first_new_bar_quote_and_is_reconciled_against_historic_open(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path)
    close_t = float(live_candles.iloc[4899]["Close"])
    open_next = float(live_candles.iloc[4900]["Open"])
    # El quote live se aleja del cierre/open: bid/ask con 0.8 pip de spread, mid +0.6 pip sobre el cierre de t.
    provider.set_quote(close_t + 0.00006 - 0.00004, close_t + 0.00006 + 0.00004)
    assert system.run_once() is True

    ex = pd.read_csv(store.execution_path)
    first = ex[ex["stage"] == "EXECUTION"].iloc[0]
    assert first["status"] == FILLED and first["delay_seconds"] == pytest.approx(1.0)
    assert first["expected_entry_time"] == (live_candles.index[4899] + pd.Timedelta(minutes=15)).isoformat()
    trades = pd.read_csv(store.trades_path)
    opened = trades[trades["status"] == "OPEN"].iloc[0]
    assert opened["entry"] == pytest.approx(first["first_mid"] + 0.00004)       # LONG paga el ask
    assert opened["entry_time"] == first["expected_entry_time"]
    assert {"planned_risk", "effective_risk"} <= set(trades.columns)

    provider.advance()                                                           # t+1 ya está cerrada: aparece su Open histórico
    system.run_once()
    ex = pd.read_csv(store.execution_path)
    rec = ex[ex["stage"] == "RECONCILED"].iloc[0]
    assert rec["open_hist"] == pytest.approx(open_next)
    assert rec["adverse_mid_vs_open_pips"] == pytest.approx((first["first_mid"] - open_next) / PIP)
    assert rec["entry_slippage_vs_contract_pips"] == pytest.approx((first["entry_fill"] - (open_next + 0.4 * PIP)) / PIP)
    assert json.loads(store.state_path.read_text(encoding="utf-8"))["unreconciled_fills"] == []


def test_live_cancels_when_quote_drifts_beyond_tolerance_and_opens_nothing(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path)
    close_t = float(live_candles.iloc[4899]["Close"])
    provider.set_quote(close_t + 0.0012, close_t + 0.0013)   # ~12 pips lejos del cierre de t
    assert system.run_once() is True
    ex = pd.read_csv(store.execution_path)
    assert ex.iloc[0]["status"] == CANCELLED and ex.iloc[0]["reason"] == "mid_deviation_exceeds_tolerance"
    assert "OPEN" not in set(pd.read_csv(store.trades_path)["status"].dropna())
    sig = pd.read_csv(store.signals_path).iloc[0]
    assert sig["signal"] == "NO_TRADE" and str(sig["reason"]).startswith("not_executable")


def test_live_without_quote_waits_then_cancels_after_window(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path)
    provider.quote_available = False
    assert system.run_once() is True
    assert len(system.pending) == 1
    assert "OPEN" not in set(pd.read_csv(store.trades_path)["status"].dropna())
    provider.clock_offset_seconds = 60.0                  # el reloj supera la ventana de 30 s sin ningún quote válido
    assert system.run_once() is False                      # no hay vela nueva, pero la orden pendiente expira
    ex = pd.read_csv(store.execution_path)
    assert ex.iloc[0]["status"] == CANCELLED and ex.iloc[0]["reason"] == "no_valid_quote_in_window"
    assert system.pending == [] and "OPEN" not in set(pd.read_csv(store.trades_path)["status"].dropna())


def test_pending_orders_survive_restart(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path)
    provider.quote_available = False
    system.run_once()
    saved = json.loads(store.state_path.read_text(encoding="utf-8"))
    assert len(saved["pending_orders"]) == 1
    resumed = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, session_config=SessionConfig(enabled=False))
    assert len(resumed.pending) == 1
    provider.quote_available = True
    resumed.run_once()                                      # misma vela: la orden pendiente se ejecuta con el primer quote válido
    assert resumed.pending == [] and "OPEN" in set(pd.read_csv(store.trades_path)["status"].dropna())
