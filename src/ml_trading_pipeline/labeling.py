"""Kernel de etiquetado neto de costes y su versión paralela por descomposición de dominio.

``triple_barrier_kernel`` implementa el contrato de :mod:`execution` (entrada en el
Open siguiente con spread/slippage, empate intrabar resuelto a favor del SL,
salida TIME al cierre de la última barra, comisión round-trip). **La etiqueta es 1
si y solo si la operación habría tenido PnL neto positivo** bajo el mismo motor
de ejecución que usan el backtest y el paper trading.

``label_events_parallel`` divide el eje temporal en bloques ``[start, stop)``.
Cada bloque lee ``horizon + 1`` barras posteriores (*halo*): la etiqueta del evento
``i`` solo depende de ``[i, i + horizon + 1]``. Con ese halo el resultado es
**bit a bit idéntico** al serial (ver ``tests/test_parallel_equivalence.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RiskConfig, TradeSpecification
from .execution import ExecutionCosts, barriers, check_exit, entry_fill, settle


@dataclass(frozen=True)
class LabelArrays:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vol: np.ndarray
    side: np.ndarray

    @classmethod
    def from_frame(cls, data: pd.DataFrame, sides: pd.Series, vol_column: str = "atr") -> "LabelArrays":
        return cls(
            data["Open"].to_numpy(float), data["High"].to_numpy(float),
            data["Low"].to_numpy(float), data["Close"].to_numpy(float),
            data[vol_column].to_numpy(float), sides.reindex(data.index).fillna(0).to_numpy(np.int8),
        )

    def slice(self, start: int, stop: int) -> "LabelArrays":
        return LabelArrays(*(a[start:stop] for a in (self.open, self.high, self.low, self.close, self.vol, self.side)))


def default_costs(trade: TradeSpecification, risk: RiskConfig | None = None) -> ExecutionCosts:
    return ExecutionCosts.from_config(trade, risk or RiskConfig())


def triple_barrier_kernel(
    arr: LabelArrays,
    trade: TradeSpecification,
    costs: ExecutionCosts,
    start: int = 0,
    stop: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Etiqueta eventos en ``[start, stop)``.

    Returns:
        ``(label, ret, exit_idx, net_pips, r_multiple)`` de longitud ``stop - start``;
        NaN/-1 donde no hay evento etiquetable. ``ret`` es el retorno neto sobre el
        precio de entrada de referencia.
    """
    n = arr.close.shape[0]
    stop = n if stop is None else stop
    m = stop - start
    label = np.full(m, np.nan)
    ret = np.full(m, np.nan)
    exit_idx = np.full(m, -1, dtype=np.int64)
    net = np.full(m, np.nan)
    r_mult = np.full(m, np.nan)
    o, h, lo, c, v, s = arr.open, arr.high, arr.low, arr.close, arr.vol, arr.side
    horizon = trade.max_holding_bars
    next_open = trade.entry_price == "next_open"
    for i in range(start, stop):
        side = int(s[i])
        if side == 0:
            continue
        first_bar = i + 1  # next_open: barra de entrada; current_close: primera barra posterior
        if first_bar >= n:
            continue
        raw_entry = o[first_bar] if next_open else c[i]
        vol = v[i]
        if not np.isfinite(vol) or vol <= 0:
            continue
        final_idx = first_bar + horizon - 1
        if final_idx > n - 1:
            continue
        filled = entry_fill(side, raw_entry, costs)
        stop_px, tp_px = barriers(side, filled, vol, trade)
        stop_pips = abs(filled - stop_px) / costs.pip_size
        for j in range(first_bar, final_idx + 1):
            outcome = check_exit(side, stop_px, tp_px, h[j], lo[j], c[j], j - first_bar + 1, horizon)
            if outcome is not None:
                reason, raw_exit = outcome
                settled = settle(side, filled, raw_exit, 1.0, stop_pips, costs)
                break
        k = i - start
        label[k] = 1.0 if settled["net_pips"] > 0 else 0.0
        net[k] = settled["net_pips"]
        r_mult[k] = settled["r_multiple"]
        ret[k] = settled["net_pips"] * costs.pip_size / raw_entry
        exit_idx[k] = j
    return label, ret, exit_idx, net, r_mult


def label_events_serial(
    data: pd.DataFrame, sides: pd.Series, trade: TradeSpecification, costs: ExecutionCosts | None = None
) -> pd.DataFrame:
    arr = LabelArrays.from_frame(data, sides)
    out = triple_barrier_kernel(arr, trade, costs or default_costs(trade))
    return _to_frame(data.index, *out, sides)


def _chunk_task(payload: tuple) -> tuple:
    arr, start, stop, offset, trade, costs = payload
    label, ret, exit_idx, net, r_mult = triple_barrier_kernel(arr, trade, costs, start - offset, stop - offset)
    exit_idx = np.where(exit_idx >= 0, exit_idx + offset, -1)
    return start, label, ret, exit_idx, net, r_mult


def chunk_bounds(n: int, n_chunks: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n, max(1, n_chunks) + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def label_events_parallel(
    data: pd.DataFrame,
    sides: pd.Series,
    trade: TradeSpecification,
    n_workers: int,
    n_chunks: int | None = None,
    costs: ExecutionCosts | None = None,
) -> pd.DataFrame:
    """Domain decomposition con halo de ``horizon + 1`` barras por bloque."""
    from .parallel.executor import parallel_map

    costs = costs or default_costs(trade)
    arr = LabelArrays.from_frame(data, sides)
    n = arr.close.shape[0]
    halo = trade.max_holding_bars + 1
    tasks = []
    for start, stop in chunk_bounds(n, n_chunks or n_workers * 4):
        hi = min(n, stop + halo)
        tasks.append((arr.slice(start, hi), start, stop, start, trade, costs))
    results = parallel_map(_chunk_task, tasks, n_workers=n_workers)
    label = np.full(n, np.nan)
    ret = np.full(n, np.nan)
    exit_idx = np.full(n, -1, dtype=np.int64)
    net = np.full(n, np.nan)
    r_mult = np.full(n, np.nan)
    for res in results:
        start, lab, r, xi, npips, rm = res.value
        label[start:start + lab.size] = lab
        ret[start:start + r.size] = r
        exit_idx[start:start + xi.size] = xi
        net[start:start + npips.size] = npips
        r_mult[start:start + rm.size] = rm
    return _to_frame(data.index, label, ret, exit_idx, net, r_mult, sides)


def _to_frame(index: pd.Index, label, ret, exit_idx, net, r_mult, sides: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"target": label, "ret": ret, "exit_idx": exit_idx, "net_pips": net, "r_multiple": r_mult}, index=index
    )
    frame["side"] = sides.reindex(index).fillna(0).astype(int)
    t1 = pd.Series(pd.NaT, index=index, dtype=index.dtype)
    valid = (frame["exit_idx"] >= 0).to_numpy()
    t1.iloc[np.flatnonzero(valid)] = index[frame["exit_idx"].to_numpy()[valid]]
    frame["t1"] = t1
    return frame
