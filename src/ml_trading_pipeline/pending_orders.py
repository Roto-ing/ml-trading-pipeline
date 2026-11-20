"""Capa de ejecución pendiente para PAPER: la señal nace al cierre de ``t`` y se ejecuta con el primer quote de ``t+1``.

Contrato (el histórico entra en ``Open[t+1]``; live no puede conocer ese open hasta que ``t+1`` cierre):

1. Al cierre de ``t`` se guarda una :class:`PendingOrder` con la hora exacta esperada de entrada (apertura de ``t+1``).
2. :func:`evaluate_quote` la ejecuta con el **primer quote válido** de la nueva vela, siempre dentro de una ventana
   (``max_delay_seconds``) y de unas tolerancias de spread y de desviación respecto al cierre de ``t`` (proxy del open).
3. Si no hay quote válido a tiempo, la orden se **cancela** (``NOT_EXECUTABLE``): no se inventa ningún fill.
4. Cuando la vela ``t+1`` ya está cerrada se **reconcilia** con ``Open[t+1]`` histórico (:func:`reconcile_execution`): diferencia
   entre open histórico, primer mid live, bid/ask y fill final, y su coste respecto al contrato de backtest.

Este módulo no abre posiciones ni llama a ningún broker; es lógica pura y determinista (testeable con un feed simulado).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from .execution import ExecutionCosts, entry_fill

FILLED, WAIT, CANCELLED = "FILLED", "WAIT", "NOT_EXECUTABLE"

TIMEFRAME_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}


def bar_seconds(timeframe: str | None) -> int | None:
    """Duración de la vela en segundos; ``None`` si el marco temporal no se conoce (entonces no se puede verificar la vela efectiva)."""
    return TIMEFRAME_SECONDS.get(str(timeframe or "").upper())


def candle_open(ts: Any, seconds: int) -> pd.Timestamp:
    """Apertura (UTC) de la vela que contiene ``ts``."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.floor(f"{int(seconds)}s")


@dataclass(frozen=True)
class ExecutionTolerance:
    """Tolerancias máximas de desviación entre el contrato histórico y el quote live."""

    max_delay_seconds: float = 30.0          # el primer quote válido de t+1 debe llegar dentro de esta ventana
    max_mid_deviation_pips: float = 1.5      # |mid − Close[t]|; el open real puede diferir del cierre por huecos/noticias
    max_spread_pips: float = 3.0             # spread observado máximo aceptable para ejecutar (el contrato asume 0.8)

    def deadline(self, expected_entry: pd.Timestamp) -> pd.Timestamp:
        return expected_entry + pd.Timedelta(seconds=self.max_delay_seconds)


@dataclass
class PendingOrder:
    order_id: str
    symbol: str
    timeframe: str
    signal_time: str                 # apertura de la vela de señal t (igual que backtest/ledger)
    expected_entry_time: str         # apertura de t+1
    direction: int                   # +1 LONG / -1 SHORT
    signal_close: float              # Close[t]: referencia previa al fill
    atr: float
    probability: float
    model_version: str = ""
    created_utc: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingOrder":
        return cls(**data)

    @property
    def expected(self) -> pd.Timestamp:
        return pd.Timestamp(self.expected_entry_time)


@dataclass(frozen=True)
class FillDecision:
    status: str                      # FILLED | WAIT | NOT_EXECUTABLE
    reason: str
    raw_entry: float | None = None   # mid del primer quote válido
    bid: float | None = None
    ask: float | None = None
    spread_pips: float | None = None
    quote_time: str | None = None
    delay_seconds: float | None = None
    deviation_vs_close_pips: float | None = None
    executed_candle: str | None = None   # apertura de la vela en la que cae el quote usado: de ella parte la entrada y la expiración TIME


def _valid(quote: Any) -> bool:
    try:
        return quote is not None and quote.bid > 0 and quote.ask > 0 and quote.ask >= quote.bid and math.isfinite(quote.bid + quote.ask)
    except (TypeError, AttributeError):
        return False


def evaluate_quote(order: PendingOrder, quote: Any, tol: ExecutionTolerance, now: pd.Timestamp, pip_size: float = 0.0001) -> FillDecision:
    """Decide si ``quote`` ejecuta la orden pendiente. ``now`` = reloj UTC del sistema (real o simulado)."""
    expected, deadline = order.expected, tol.deadline(order.expected)
    expired = now > deadline
    if not _valid(quote):
        return FillDecision(CANCELLED, "no_valid_quote_in_window") if expired else FillDecision(WAIT, "no_valid_quote_yet")
    qt = pd.Timestamp(quote.timestamp)
    qt = qt.tz_localize("UTC") if qt.tzinfo is None else qt.tz_convert("UTC")
    spread = float(quote.ask - quote.bid) / pip_size
    mid = (float(quote.bid) + float(quote.ask)) / 2.0
    delay = (qt - expected).total_seconds()
    secs = bar_seconds(order.timeframe)
    executed = candle_open(qt, secs) if secs else None          # vela EFECTIVAMENTE ejecutada (no la prevista)
    base = dict(raw_entry=mid, bid=float(quote.bid), ask=float(quote.ask), spread_pips=spread, quote_time=qt.isoformat(), delay_seconds=delay,
                deviation_vs_close_pips=(mid - order.signal_close) / pip_size, executed_candle=executed.isoformat() if executed is not None else None)
    if qt < expected:  # el quote todavía pertenece a la vela anterior: no es ejecutable como entrada de t+1
        return FillDecision(CANCELLED, "stale_quote_no_new_bar_quote", **base) if expired else FillDecision(WAIT, "quote_before_new_bar", **base)
    if executed is not None and executed != expected:
        # Un fill en una vela posterior a t+1 jamás se registra como entrada de t+1: la señal ya no corresponde a ese contrato.
        return FillDecision(CANCELLED, "quote_in_later_candle", **base)
    if delay > tol.max_delay_seconds:
        return FillDecision(CANCELLED, "late_quote", **base)
    if spread > tol.max_spread_pips:
        return FillDecision(CANCELLED, "spread_exceeds_tolerance", **base)
    if abs(mid - order.signal_close) / pip_size > tol.max_mid_deviation_pips:
        return FillDecision(CANCELLED, "mid_deviation_exceeds_tolerance", **base)
    return FillDecision(FILLED, "first_valid_quote_of_new_bar", **base)


def fill_price(order: PendingOrder, decision: FillDecision, costs: ExecutionCosts) -> float:
    """Precio rellenado con el contrato: mid ± (spread observado/2 + slippage). LONG = ask, SHORT = bid cuando slippage = 0."""
    if decision.raw_entry is None:
        raise ValueError("fill_price requiere una decisión con quote")
    return entry_fill(order.direction, decision.raw_entry, costs)


def execution_record(order: PendingOrder, decision: FillDecision, stage: str, fill: float | None = None, assumed_spread_pips: float = 0.8) -> dict[str, Any]:
    """Fila de ``execution_audit.csv`` (una por etapa: ``EXECUTION`` y luego ``RECONCILED``)."""
    return {
        "order_id": order.order_id, "stage": stage, "signal_time": order.signal_time, "expected_entry_time": order.expected_entry_time,
        "direction": "LONG" if order.direction == 1 else "SHORT", "status": decision.status, "reason": decision.reason,
        "quote_time": decision.quote_time, "delay_seconds": decision.delay_seconds, "bid": decision.bid, "ask": decision.ask,
        "spread_observed_pips": decision.spread_pips, "spread_assumed_pips": assumed_spread_pips, "signal_close": order.signal_close,
        "first_mid": decision.raw_entry, "entry_fill": fill, "dev_mid_vs_close_pips": decision.deviation_vs_close_pips,
        "executed_candle": decision.executed_candle,
        "candle_matches_plan": (decision.executed_candle == pd.Timestamp(order.expected_entry_time).isoformat()) if decision.executed_candle else None,
        "open_hist": None, "adverse_mid_vs_open_pips": None, "entry_slippage_vs_contract_pips": None,
    }


def reconcile_execution(record: dict[str, Any], open_hist: float, direction: int, assumed_spread_pips: float, pip_size: float = 0.0001) -> dict[str, Any]:
    """Compara el fill live con el contrato de backtest una vez conocido ``Open[t+1]`` histórico.

    * ``adverse_mid_vs_open_pips``: ``d·(first_mid − Open[t+1])/pip`` (> 0 = peor que el histórico).
    * ``entry_slippage_vs_contract_pips``: ``d·(fill_live − fill_contract)/pip`` donde ``fill_contract = Open[t+1] + d·spread_asumido/2``;
      incluye la deriva del precio **y** la diferencia de spread observado frente al asumido.
    """
    out = dict(record)
    out["stage"] = "RECONCILED"
    out["open_hist"] = float(open_hist)
    if record.get("first_mid") is not None and record.get("entry_fill") is not None:
        out["adverse_mid_vs_open_pips"] = direction * (float(record["first_mid"]) - open_hist) / pip_size
        contract_fill = open_hist + direction * (assumed_spread_pips / 2.0) * pip_size
        out["entry_slippage_vs_contract_pips"] = direction * (float(record["entry_fill"]) - contract_fill) / pip_size
    return out
