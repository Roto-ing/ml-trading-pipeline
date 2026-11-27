# Este archivo: motor del paper trading (todo simulado, sin ordenes reales).
"""Motor de paper trading; no contiene ninguna llamada de ejecución real.

Aplica el mismo contrato que el backtest (:mod:`ml_trading_pipeline.execution`):
rellenos con spread/slippage, SL antes que TP en empate, salida ``TIME`` tras
``max_holding_bars`` barras y comisión round-trip. Cada posición guarda la señal,
la hora de entrada prevista (apertura de la vela siguiente), la hora de ejecución
real, el precio de referencia y el precio rellenado.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pandas as pd

from .config import RiskConfig, TradeSpecification
from .execution import ExecutionCosts, check_exit, entry_fill, settle
from .risk import RiskDecision


def _ts(value: Any) -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


class PaperTradingEngine:
    """Motor paper con costes, expiración temporal y posición única alineados al backtest."""

    def __init__(
        self,
        config: RiskConfig,
        state: dict[str, Any],
        trade_specification: TradeSpecification | None = None,
    ) -> None:
        self.config = config
        self.trade = trade_specification or TradeSpecification()
        self.balance = float(state["balance"])
        self.equity = float(state["equity"])
        self.high_watermark = float(state["high_watermark"])
        self.daily_date = state.get("daily_date")
        self.daily_realized_pnl = float(state.get("daily_realized_pnl", 0.0))
        self.open_positions: list[dict[str, Any]] = list(state.get("open_positions", []))

    # -- contrato de ejecución -------------------------------------------------
    def costs_for(self, spread_pips: float) -> ExecutionCosts:
        return ExecutionCosts.from_config(self.trade, self.config, spread_pips=spread_pips)

    def fill_entry(self, direction: int, raw_entry: float, spread_pips: float) -> float:
        """Precio de entrada rellenado a partir del precio mid de referencia."""
        return entry_fill(direction, raw_entry, self.costs_for(spread_pips))

    def _roll_day(self, timestamp: pd.Timestamp) -> None:
        day = timestamp.date().isoformat()
        if self.daily_date != day:
            self.daily_date = day
            self.daily_realized_pnl = 0.0

    def open_position(
        self,
        direction: int,
        timestamp: pd.Timestamp,
        entry_price: float,
        decision: RiskDecision,
        spread_pips: float,
        trade_id: str | None = None,
        *,
        entry_time: pd.Timestamp | None = None,
        execution_time: pd.Timestamp | None = None,
        entry_raw: float | None = None,
        bar_delta: pd.Timedelta | None = None,
    ) -> dict[str, Any]:
        """Abre una posición.

        Args:
            timestamp: hora de la vela de **señal** (cierre de la vela ``t``).
            entry_price: precio de entrada ya **rellenado** (ver :meth:`fill_entry`).
            entry_time: apertura de la vela de entrada prevista (``t+1``); por defecto ``timestamp``.
            execution_time: instante real de la cotización usada para ejecutar.
            entry_raw: precio mid de referencia previo a spread/slippage.
            bar_delta: duración de la vela; permite registrar la hora nominal de expiración.
            trade_id: id determinista; si ya existe una posición abierta con ese id se devuelve
                la existente (idempotencia ante reprocesos).
        """
        self._roll_day(timestamp)
        if trade_id is not None:
            for existing in self.open_positions:
                if existing.get("trade_id") == trade_id:
                    return existing
        if len(self.open_positions) >= self.trade.max_open_trades:
            raise RuntimeError("max_open_trades alcanzado; no se abre nueva posición.")
        if not decision.allowed or decision.stop is None or decision.take_profit is None:
            raise ValueError("No se puede abrir una posición sin decisión de riesgo válida.")
        if direction not in (-1, 1):
            raise ValueError("direction debe ser +1 (LONG) o -1 (SHORT).")
        entry_bar = _ts(entry_time) or _ts(timestamp)
        horizon = int(self.trade.max_holding_bars)
        expiry = entry_bar + (horizon - 1) * bar_delta if bar_delta is not None else None
        stop_pips_open = abs(float(entry_price) - float(decision.stop)) / self.config.pip_size
        planned_risk = float(self.equity * decision.risk_pct)
        effective_risk = float(decision.lots * stop_pips_open * self.config.pip_value_per_standard_lot)
        position = {
            "trade_id": trade_id or uuid4().hex,
            "signal_time": _ts(timestamp).isoformat(),
            "entry_time": entry_bar.isoformat(),
            "execution_time": (_ts(execution_time) or _ts(timestamp)).isoformat(),
            "direction": "LONG" if direction == 1 else "SHORT",
            "entry": float(entry_price),
            "entry_raw": float(entry_raw) if entry_raw is not None else float(entry_price),
            "lots": float(decision.lots),
            "stop": float(decision.stop),
            "take_profit": float(decision.take_profit),
            "stop_pips": stop_pips_open,
            "planned_risk": planned_risk,
            "effective_risk": effective_risk,
            "spread_pips": float(spread_pips),
            "slippage_pips": float(self.config.slippage_pips),
            "commission": float(decision.lots * self.trade.round_trip_commission_per_lot),
            "max_holding_bars": horizon,
            "expiry_bars": horizon,
            "expiry_time": expiry.isoformat() if expiry is not None else None,
            "bars_held": 0,
            "last_bar_time": None,
        }
        self.open_positions.append(position)
        return position

    def open_long(self, timestamp: pd.Timestamp, entry_price: float, decision: RiskDecision, spread_pips: float) -> dict[str, Any]:
        return self.open_position(1, timestamp, entry_price, decision, spread_pips)

    def open_short(self, timestamp: pd.Timestamp, entry_price: float, decision: RiskDecision, spread_pips: float) -> dict[str, Any]:
        return self.open_position(-1, timestamp, entry_price, decision, spread_pips)

    def mark_to_market(self, mark_price: float) -> float:
        """Actualiza equity con PnL no realizado de posiciones abiertas."""
        unrealized = 0.0
        for position in self.open_positions:
            direction = 1 if position["direction"] == "LONG" else -1
            unrealized += (
                direction * (mark_price - position["entry"]) / self.config.pip_size
                * self.config.pip_value_per_standard_lot
                * position["lots"]
            ) - position["commission"]
        self.equity = self.balance + unrealized
        self.high_watermark = max(self.high_watermark, self.equity)
        return self.equity

    def close_from_candle(self, candle: pd.Series, timestamp: pd.Timestamp) -> list[dict[str, Any]]:
        """Evalúa una vela cerrada: SL → TP → expiración ``TIME`` (misma regla que el backtest).

        La barra de entrada cuenta como la barra 1 de ``max_holding_bars``. Una vela
        solo se contabiliza una vez por posición (idempotencia).
        """
        timestamp = _ts(timestamp)
        self._roll_day(timestamp)
        closed: list[dict[str, Any]] = []
        remaining: list[dict[str, Any]] = []
        for position in self.open_positions:
            entry_bar = _ts(position.get("entry_time"))
            last_bar = _ts(position.get("last_bar_time"))
            if entry_bar is not None and timestamp < entry_bar:
                remaining.append(position)  # aún no existe la vela de entrada
                continue
            if last_bar is not None and timestamp <= last_bar:
                remaining.append(position)  # vela ya contabilizada
                continue
            direction = 1 if position["direction"] == "LONG" else -1
            bars_held = int(position.get("bars_held", 0)) + 1
            position["bars_held"] = bars_held
            position["last_bar_time"] = timestamp.isoformat()
            horizon = int(position.get("max_holding_bars", self.trade.max_holding_bars))
            outcome = check_exit(
                direction, position["stop"], position["take_profit"],
                float(candle["High"]), float(candle["Low"]), float(candle["Close"]), bars_held, horizon,
            )
            if outcome is None:
                remaining.append(position)
                continue
            result, raw_exit = outcome
            costs = ExecutionCosts(
                spread_pips=float(position["spread_pips"]),
                slippage_pips=float(position.get("slippage_pips", self.config.slippage_pips)),
                round_trip_commission_per_lot=self.trade.round_trip_commission_per_lot,
                pip_size=self.config.pip_size,
                pip_value_per_lot=self.config.pip_value_per_standard_lot,
            )
            stop_pips = float(position.get("stop_pips") or abs(position["entry"] - position["stop"]) / self.config.pip_size)
            settled = settle(direction, position["entry"], raw_exit, position["lots"], stop_pips, costs)
            pnl = settled["pnl"]
            self.balance += pnl
            self.equity = self.balance
            self.high_watermark = max(self.high_watermark, self.equity)
            self.daily_realized_pnl += pnl
            drawdown = (self.equity - self.high_watermark) / self.high_watermark
            closed.append(
                {
                    **position,
                    "status": "CLOSED",
                    "exit_time": timestamp,
                    "exit": settled["exit"],
                    "exit_raw": raw_exit,
                    "result": result,
                    "pnl": pnl,
                    "net_pips": settled["net_pips"],
                    "r_multiple": settled["r_multiple"],
                    "cost_pips": settled["cost_pips"],
                    "cost_cash": settled["cost_cash"],
                    "balance": self.balance,
                    "equity": self.equity,
                    "drawdown": drawdown,
                }
            )
        self.open_positions = remaining
        return closed

    def snapshot(self, last_processed_candle: pd.Timestamp | None) -> dict[str, Any]:
        return {
            "balance": self.balance,
            "equity": self.equity,
            "high_watermark": self.high_watermark,
            "daily_date": self.daily_date,
            "daily_realized_pnl": self.daily_realized_pnl,
            "last_processed_candle": last_processed_candle.isoformat() if last_processed_candle is not None else None,
            "open_positions": self.open_positions,
        }
