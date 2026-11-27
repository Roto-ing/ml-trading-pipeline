# Este archivo: pruebas de la vela en que se ejecuta una orden pendiente.
"""La entrada y la expiración parten de la vela EFECTIVAMENTE ejecutada; un fill fuera de t+1 nunca se registra como t+1."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.config import SessionConfig
from ml_trading_pipeline.live import LiveTradingSystem
from ml_trading_pipeline.market import MockMarketDataProvider, Quote
from ml_trading_pipeline.pending_orders import (
    CANCELLED, FILLED, WAIT, ExecutionTolerance, PendingOrder, bar_seconds, candle_open, evaluate_quote, execution_record,
)
from ml_trading_pipeline.runtime import RuntimeStore

T1 = pd.Timestamp("2024-03-04 10:15:00", tz="UTC")
WIDE = ExecutionTolerance(max_delay_seconds=5000.0, max_mid_deviation_pips=50.0, max_spread_pips=50.0)    # ventana mayor que una vela: aísla la regla de la vela


def _order(timeframe: str = "M15", expected: pd.Timestamp = T1) -> PendingOrder:
    return PendingOrder("o1", "EURUSD", timeframe, (expected - pd.Timedelta(minutes=15)).isoformat(), expected.isoformat(), 1, 1.1000, 0.0006, 0.6)


def _q(seconds_after_open: float, base: pd.Timestamp = T1) -> Quote:
    return Quote(1.10000, 1.10008, base + pd.Timedelta(seconds=seconds_after_open))


def test_bar_seconds_and_candle_open():
    assert bar_seconds("m15") == 900 and bar_seconds("H4") == 14400 and bar_seconds("W1") is None and bar_seconds(None) is None
    assert candle_open("2024-03-04 10:29:59.9", 900) == pd.Timestamp("2024-03-04 10:15:00", tz="UTC")
    assert candle_open(pd.Timestamp("2024-03-04 10:30:00", tz="UTC"), 900) == pd.Timestamp("2024-03-04 10:30:00", tz="UTC")
    assert candle_open(pd.Timestamp("2024-03-04 15:00:00", tz="Europe/Madrid"), 3600) == pd.Timestamp("2024-03-04 14:00:00", tz="UTC")


def test_fill_inside_the_planned_candle_records_it_as_the_executed_candle():
    d = evaluate_quote(_order(), _q(20.0), ExecutionTolerance(), T1 + pd.Timedelta(seconds=20))
    assert d.status == FILLED and d.executed_candle == T1.isoformat()
    rec = execution_record(_order(), d, "EXECUTION", fill=1.10008)
    assert rec["executed_candle"] == T1.isoformat() and rec["candle_matches_plan"] is True


@pytest.mark.parametrize("seconds", [900.0, 901.0, 1000.0, 1800.5])
def test_a_quote_from_a_later_candle_is_never_filled_as_t_plus_1(seconds):
    now = T1 + pd.Timedelta(seconds=seconds)
    d = evaluate_quote(_order(), _q(seconds), WIDE, now)         # aunque la tolerancia temporal lo permitiera
    assert d.status == CANCELLED and d.reason == "quote_in_later_candle"
    assert d.executed_candle == (T1 + pd.Timedelta(seconds=900 * int(seconds // 900))).isoformat() != T1.isoformat()


def test_last_second_of_the_candle_is_still_the_planned_candle_but_late_quote_rules_still_apply():
    d = evaluate_quote(_order(), _q(899.0), WIDE, T1 + pd.Timedelta(seconds=899))
    assert d.status == FILLED and d.executed_candle == T1.isoformat()                 # misma vela: la ventana de 5000 s lo permite
    tight = evaluate_quote(_order(), _q(899.0), ExecutionTolerance(), T1 + pd.Timedelta(seconds=899))
    assert tight.status == CANCELLED and tight.reason == "late_quote"                 # con la ventana de 30 s sigue siendo tardío


def test_quote_before_the_planned_candle_is_stale_not_an_entry_of_t_plus_1():
    d = evaluate_quote(_order(), _q(-3.0), ExecutionTolerance(), T1 + pd.Timedelta(seconds=5))
    assert d.status == WAIT and d.reason == "quote_before_new_bar"
    d2 = evaluate_quote(_order(), _q(-3.0), ExecutionTolerance(), T1 + pd.Timedelta(seconds=45))
    assert d2.status == CANCELLED and d2.reason == "stale_quote_no_new_bar_quote"


def test_h1_orders_use_hourly_candles():
    expected = pd.Timestamp("2024-03-04 11:00:00", tz="UTC")
    inside = evaluate_quote(_order("H1", expected), _q(3599.0, expected), WIDE, expected + pd.Timedelta(seconds=3599))
    assert inside.status == FILLED and inside.executed_candle == expected.isoformat()
    later = evaluate_quote(_order("H1", expected), _q(3600.0, expected), WIDE, expected + pd.Timedelta(seconds=3600))
    assert later.status == CANCELLED and later.reason == "quote_in_later_candle"


def test_unknown_timeframe_cannot_verify_the_candle_and_says_so():
    d = evaluate_quote(_order("W1"), _q(2.0), ExecutionTolerance(), T1 + pd.Timedelta(seconds=2))
    assert d.status == FILLED and d.executed_candle is None
    assert execution_record(_order("W1"), d, "EXECUTION", fill=1.1)["candle_matches_plan"] is None


def _system(artifact_dir, live_candles, tmp_path, tolerance=None, **provider_kwargs):
    provider = MockMarketDataProvider(live_candles, visible_count=4900, **provider_kwargs)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, session_config=SessionConfig(enabled=False), max_spread_pips=5.0,
                               execution_tolerance=tolerance)
    return provider, store, system


def test_live_expiry_is_computed_from_the_executed_candle(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, quote_delay_seconds=12.0)
    close_t = float(live_candles.iloc[4899]["Close"])
    provider.set_quote(close_t - 0.00004, close_t + 0.00004)
    assert system.run_once() is True
    ex = pd.read_csv(store.execution_path)
    first = ex[ex["stage"] == "EXECUTION"].iloc[0]
    expected = (live_candles.index[4899] + pd.Timedelta(minutes=15)).isoformat()
    assert first["status"] == FILLED and first["executed_candle"] == expected and bool(first["candle_matches_plan"]) is True
    opened = pd.read_csv(store.trades_path).query("status == 'OPEN'").iloc[0]
    horizon = int(opened["max_holding_bars"])
    assert opened["entry_time"] == first["executed_candle"] == expected
    assert pd.Timestamp(opened["expiry_time"]) == pd.Timestamp(expected) + (horizon - 1) * pd.Timedelta(minutes=15)


def test_live_never_opens_a_position_when_the_only_quote_belongs_to_a_later_candle(artifact_dir, live_candles, tmp_path):
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, tolerance=WIDE, quote_delay_seconds=1000.0)
    close_t = float(live_candles.iloc[4899]["Close"])
    provider.set_quote(close_t - 0.00004, close_t + 0.00004)
    assert system.run_once() is True
    ex = pd.read_csv(store.execution_path)
    row = ex.iloc[0]
    assert row["status"] == CANCELLED and row["reason"] == "quote_in_later_candle"
    assert row["executed_candle"] != row["expected_entry_time"]
    trades = pd.read_csv(store.trades_path)
    assert "OPEN" not in set(trades["status"].dropna())
    assert system.pending == []
