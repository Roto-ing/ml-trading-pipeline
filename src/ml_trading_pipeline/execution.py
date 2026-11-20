"""Contrato único de ejecución: labels, backtest y paper/live comparten estas funciones.

Convención (idéntica en los tres consumidores):

* **Señal** al cierre de la vela ``t``; la **entrada** ocurre en el ``Open`` de
  ``t+1`` (``next_open``) o en una cotización ejecutable equivalente (mid de la
  cotización tras el cierre). El precio de referencia ``raw_entry`` es siempre un
  precio *mid*.
* **Relleno de entrada**: ``raw + d·(spread/2 + slippage)``; **de salida**:
  ``raw − d·(spread/2 + slippage)`` (``d`` = +1 LONG, −1 SHORT).
* **Barreras** SL/TP: ``fill ∓ d·ATR·mult`` calculadas desde el precio *rellenado*
  con el ATR de la vela de señal.
* **Evaluación barra a barra** empezando en la vela de entrada: si SL y TP se tocan
  en la misma barra se asume **SL** (conservador). Si tras ``max_holding_bars``
  barras no hay toque, salida **TIME** al ``Close`` de la última barra.
* **PnL neto** = pips·valor_pip·lotes − comisión_round_trip·lotes. Como el tamaño
  de posición es proporcional a ``1/stop``, el *signo* del PnL no depende de los
  lotes: ``net_pips = pips − comisión/valor_pip``. Una etiqueta positiva significa
  exactamente ``net_pips > 0`` con las mismas reglas de coste y salida.

Las funciones son puras (solo floats), de modo que el kernel NumPy de etiquetado,
el backtester y el motor paper producen resultados idénticos bit a bit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .config import RiskConfig, TradeSpecification

EXIT_SL = "SL"
EXIT_TP = "TP"
EXIT_TIME = "TIME"


@dataclass(frozen=True)
class ExecutionCosts:
    """Costes por operación en pips/USD, parametrizables y escalables."""

    spread_pips: float = 0.8
    slippage_pips: float = 0.0
    round_trip_commission_per_lot: float = 7.0
    pip_size: float = 0.0001
    pip_value_per_lot: float = 10.0

    @classmethod
    def from_config(
        cls,
        trade: TradeSpecification,
        risk: RiskConfig,
        cost_multiplier: float = 1.0,
        spread_pips: float | None = None,
    ) -> "ExecutionCosts":
        """``cost_multiplier`` escala spread, slippage y comisión (sensibilidad 1x/1.5x/2x)."""
        base_spread = trade.spread_pips if spread_pips is None else spread_pips
        return cls(
            spread_pips=base_spread * cost_multiplier,
            slippage_pips=risk.slippage_pips * cost_multiplier,
            round_trip_commission_per_lot=trade.round_trip_commission_per_lot * cost_multiplier,
            pip_size=risk.pip_size,
            pip_value_per_lot=risk.pip_value_per_standard_lot,
        )

    def scaled(self, factor: float) -> "ExecutionCosts":
        return replace(
            self,
            spread_pips=self.spread_pips * factor,
            slippage_pips=self.slippage_pips * factor,
            round_trip_commission_per_lot=self.round_trip_commission_per_lot * factor,
        )

    @property
    def half_cost_price(self) -> float:
        """Coste adverso por lado en unidades de precio (spread/2 + slippage)."""
        return (self.spread_pips / 2.0 + self.slippage_pips) * self.pip_size

    @property
    def commission_pips(self) -> float:
        return self.round_trip_commission_per_lot / self.pip_value_per_lot

    @property
    def round_trip_cost_pips(self) -> float:
        """Spread + 2·slippage + comisión: coste total teórico de una operación."""
        return self.spread_pips + 2.0 * self.slippage_pips + self.commission_pips


def entry_fill(direction: int, raw_entry: float, costs: ExecutionCosts) -> float:
    """Precio de entrada rellenado (ask para LONG, bid para SHORT, más slippage)."""
    return raw_entry + direction * costs.half_cost_price


def exit_fill(direction: int, raw_exit: float, costs: ExecutionCosts) -> float:
    return raw_exit - direction * costs.half_cost_price


def barriers(direction: int, filled_entry: float, atr: float, trade: TradeSpecification) -> tuple[float, float]:
    """``(stop, take_profit)`` desde el precio rellenado y el ATR de la vela de señal."""
    stop = filled_entry - direction * atr * trade.sl_atr_mult
    take_profit = filled_entry + direction * atr * trade.tp_atr_mult
    return stop, take_profit


def check_exit(
    direction: int,
    stop: float,
    take_profit: float,
    high: float,
    low: float,
    close: float,
    bars_held: int,
    max_holding_bars: int,
) -> tuple[str, float] | None:
    """Evalúa una barra. ``bars_held`` incluye la barra actual (1 en la barra de entrada).

    Devuelve ``(motivo, precio_bruto_de_salida)`` o ``None`` si la posición sigue viva.
    """
    if direction == 1:
        hit_stop, hit_tp = low <= stop, high >= take_profit
    else:
        hit_stop, hit_tp = high >= stop, low <= take_profit
    if hit_stop:  # SL antes que TP si ambos tocan en la misma barra
        return EXIT_SL, stop
    if hit_tp:
        return EXIT_TP, take_profit
    if bars_held >= max_holding_bars:
        return EXIT_TIME, close
    return None


def gross_pips(direction: int, filled_entry: float, filled_exit: float, pip_size: float) -> float:
    return direction * (filled_exit - filled_entry) / pip_size


def net_pips(direction: int, filled_entry: float, filled_exit: float, costs: ExecutionCosts) -> float:
    return gross_pips(direction, filled_entry, filled_exit, costs.pip_size) - costs.commission_pips


def pnl_cash(direction: int, filled_entry: float, filled_exit: float, lots: float, costs: ExecutionCosts) -> float:
    """PnL neto en USD: bruto − comisión round-trip (el spread ya está en los rellenos)."""
    gross = gross_pips(direction, filled_entry, filled_exit, costs.pip_size) * costs.pip_value_per_lot * lots
    return gross - costs.round_trip_commission_per_lot * lots


def settle(
    direction: int,
    filled_entry: float,
    raw_exit: float,
    lots: float,
    stop_pips: float,
    costs: ExecutionCosts,
) -> dict[str, float]:
    """Liquidación completa de una salida: precio ejecutado, PnL, R-múltiplo y costes."""
    filled_exit = exit_fill(direction, raw_exit, costs)
    pnl = pnl_cash(direction, filled_entry, filled_exit, lots, costs)
    npips = net_pips(direction, filled_entry, filled_exit, costs)
    return {
        "exit": filled_exit,
        "pnl": pnl,
        "net_pips": npips,
        "r_multiple": npips / stop_pips if stop_pips > 0 else 0.0,
        "cost_pips": costs.round_trip_cost_pips,
        "cost_cash": costs.round_trip_cost_pips * costs.pip_value_per_lot * lots,
        "commission": costs.round_trip_commission_per_lot * lots,
    }


def simulate_trade(
    direction: int,
    raw_entry: float,
    atr: float,
    highs: Any,
    lows: Any,
    closes: Any,
    trade: TradeSpecification,
    costs: ExecutionCosts,
) -> dict[str, Any]:
    """Recorre las barras desde la barra de entrada y devuelve el desenlace neto.

    ``highs/lows/closes`` empiezan en la **barra de entrada** y deben contener al
    menos ``max_holding_bars`` elementos. Es la función que define la etiqueta.
    """
    filled = entry_fill(direction, raw_entry, costs)
    stop, take_profit = barriers(direction, filled, atr, trade)
    stop_pips = abs(filled - stop) / costs.pip_size
    horizon = trade.max_holding_bars
    for k in range(horizon):
        outcome = check_exit(direction, stop, take_profit, float(highs[k]), float(lows[k]), float(closes[k]), k + 1, horizon)
        if outcome is not None:
            reason, raw_exit = outcome
            return {"reason": reason, "bars_held": k + 1, "exit_offset": k, "entry": filled, "stop": stop,
                    "take_profit": take_profit, **settle(direction, filled, raw_exit, 1.0, stop_pips, costs)}
    raise ValueError("simulate_trade requiere al menos max_holding_bars barras")
