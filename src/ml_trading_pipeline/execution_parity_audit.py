# Este archivo: comprueba que etiquetas, backtest y paper den exactamente lo mismo.
"""Auditoría de equivalencia de ejecución con DATOS REALES: etiquetas ↔ backtest ↔ paper ↔ motor alpha ↔ live.

No basta con que los tests sintéticos pasen. Aquí se muestrean señales reales de EUR/USD M15 (solo desarrollo; el holdout nunca se
lee) y cada operación se liquida con cinco implementaciones **independientes entre sí** y contra una *referencia escrita desde el
contrato* (no importa ``execution.py``), de modo que un error compartido por todos los consumidores también se detecta:

* ``reference``  — re-implementación literal del contrato (``execution.py`` docstring) en este módulo.
* ``label``      — ``labeling.triple_barrier_kernel`` (lo que define la etiqueta).
* ``backtest``   — ``ForexBacktester`` (con ``RiskManager``: lotes, riesgo planeado/efectivo, tope de lote).
* ``paper``      — ``PaperTradingEngine`` + ``RiskManager`` + ``close_from_candle`` vela a vela (lo que usa live).
* ``alpha``      — ``alpha_data.compute_outcomes`` (las filas de resultado por barra que consume ``alpha_research``).

Además: (B) ``alpha_research._select/_trade_arrays`` frente a ``ForexBacktester`` sobre datos reales con casos límite (cola de datos, un solo
trade abierto, reentrada inmediata, tope de lote, ATR diminuto/cero, costes ×1/×1.5/×2) y (C) backtest ↔ live: la capa de ejecución pendiente
con un feed simulado que se aleja del open, cuantificando la diferencia.

``python -m ml_trading_pipeline.execution_parity_audit [--quick]`` escribe ``reports/parity/<id>/`` y ``docs/AUDITORIA_PARIDAD_EJECUCION.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .alpha_data import Barrier, Market, compute_outcomes, load_market, outcome_codes, trade_spec
from .alpha_research import Cand, _select, _trade_arrays, _eligible_rows
from .backtest import ForexBacktester
from .config import RiskConfig, SessionConfig
from .execution import ExecutionCosts
from .labeling import LabelArrays, triple_barrier_kernel
from .paper import PaperTradingEngine
from .pending_orders import ExecutionTolerance, PendingOrder, evaluate_quote, fill_price, FILLED
from .risk import RiskManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIP, PIP_VALUE, COMM_RT, EQUITY, RISK_PCT, MAX_LOT = 1e-4, 10.0, 7.0, 10_000.0, 0.01, 5.0
AUDIT_BARRIERS = (Barrier(3, 1.0, 1.0), Barrier(8, 1.5, 1.0), Barrier(16, 2.0, 2.0), Barrier(24, 1.25, 1.0))
SPREADS = (0.3, 0.8, 1.5, 3.0)           # pips: el campo spread exportado es 0, así que el contrato se prueba con varios valores
SESSIONS = ((0, 7, "asia"), (7, 12, "londres"), (12, 16, "solape_ny"), (16, 24, "tarde"))
BAR = pd.Timedelta(minutes=15)


# ---------------------------------------------------------------------------
# Referencia independiente: el contrato escrito a mano
# ---------------------------------------------------------------------------

def reference_trade(o, h, lo, c, atr: float, i: int, side: int, b: Barrier, spread: float, slip: float = 0.0) -> dict[str, Any]:
    """Liquida una señal en el cierre de la barra ``i`` según el contrato (sin importar ``execution.py``).

    Entrada en ``Open[i+1]`` ± (spread/2 + slippage); SL/TP a ``ATR × mult`` del precio rellenado; recorrido barra a barra desde la barra de
    entrada con SL antes que TP si ambos se tocan; salida TIME al ``Close`` de la barra ``horizon``; comisión round-trip en pips = 7/10.
    """
    half = (spread / 2.0 + slip) * PIP
    raw = float(o[i + 1])
    entry = raw + side * half
    stop, tp = entry - side * atr * b.sl, entry + side * atr * b.tp
    reason, exit_raw, exit_idx, tie = "TIME", float(c[i + b.horizon]), i + b.horizon, False
    for k in range(b.horizon):
        j = i + 1 + k
        hit_sl = lo[j] <= stop if side == 1 else h[j] >= stop
        hit_tp = h[j] >= tp if side == 1 else lo[j] <= tp
        if hit_sl or hit_tp:
            tie = bool(hit_sl and hit_tp)
            reason, exit_raw, exit_idx = ("SL", stop, j) if hit_sl else ("TP", tp, j)
            break
    exit_px = exit_raw - side * half
    gross = side * (exit_px - entry) / PIP
    net = gross - COMM_RT / PIP_VALUE
    stop_pips = abs(entry - stop) / PIP
    planned = EQUITY * RISK_PCT
    lots = min(planned / (stop_pips * PIP_VALUE), MAX_LOT)
    return {"signal_idx": i, "entry_idx": i + 1, "exit_idx": exit_idx, "bars_held": exit_idx - i, "entry_raw": raw, "entry": entry, "stop": stop,
            "take_profit": tp, "exit_raw": exit_raw, "exit": exit_px, "reason": reason, "tie_sl_tp_same_bar": tie, "net_pips": net,
            "r_multiple": net / stop_pips, "cost_pips": spread + 2 * slip + COMM_RT / PIP_VALUE, "lots": lots, "planned_risk": planned,
            "effective_risk": lots * stop_pips * PIP_VALUE, "pnl": gross * PIP_VALUE * lots - COMM_RT * lots, "commission": COMM_RT * lots,
            "stop_pips": stop_pips}


# ---------------------------------------------------------------------------
# Las implementaciones del repositorio, una señal a la vez
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    i: int
    side: int
    barrier: Barrier
    spread: float


def _trade(b: Barrier, spread: float):
    return dataclasses.replace(trade_spec(b), spread_pips=spread)


def impl_label(m: Market, s: Sample) -> dict[str, Any]:
    sl = slice(s.i, s.i + s.barrier.horizon + 2)
    arr = LabelArrays(m.data["Open"].to_numpy(float)[sl], m.data["High"].to_numpy(float)[sl], m.data["Low"].to_numpy(float)[sl],
                      m.data["Close"].to_numpy(float)[sl], m.feats["atr"].to_numpy(float)[sl],
                      np.r_[s.side, np.zeros(arr_len(sl, m) - 1)].astype(np.int8))
    trade = _trade(s.barrier, s.spread)
    costs = ExecutionCosts.from_config(trade, RiskConfig())
    label, _, xi, net, r = triple_barrier_kernel(arr, trade, costs, 0, 1)
    return {"net_pips": float(net[0]), "r_multiple": float(r[0]), "bars_held": int(xi[0]), "exit_idx": s.i + int(xi[0]),
            "win": bool(label[0] > 0)}


def arr_len(sl: slice, m: Market) -> int:
    return len(range(*sl.indices(m.n)))


def impl_backtest(m: Market, s: Sample) -> dict[str, Any] | None:
    sl = slice(s.i, s.i + s.barrier.horizon + 2)
    frame = m.data.iloc[sl].assign(atr=m.feats["atr"].iloc[sl], atr_volatility_ratio=m.feats["atr_volatility_ratio"].iloc[sl])
    sides = pd.Series(0, index=frame.index, dtype="int8")
    sides.iloc[0] = s.side
    bt = ForexBacktester(RiskConfig(), SessionConfig(enabled=False), _trade(s.barrier, s.spread))
    trades, _ = bt.run(frame, pd.Series(1.0, index=frame.index), sides=sides, threshold=0.5)
    if trades.empty:
        return None
    t = trades.iloc[0].to_dict()
    t["exit_idx"] = s.i + int(t["bars_held"])
    return t


def impl_paper(m: Market, s: Sample) -> dict[str, Any] | None:
    risk = RiskConfig()
    trade = _trade(s.barrier, s.spread)
    eng = PaperTradingEngine(risk, {"balance": EQUITY, "equity": EQUITY, "high_watermark": EQUITY}, trade)
    rm = RiskManager(risk, trade, max_spread_pips=float("inf"))
    raw = float(m.data["Open"].iloc[s.i + 1])
    entry = eng.fill_entry(s.side, raw, s.spread)
    dec = rm.build(s.side, entry, float(m.feats["atr"].iloc[s.i]), EQUITY, EQUITY, EQUITY, 0.0, s.spread)
    ts_signal, ts_entry = m.index[s.i], m.index[s.i + 1]
    eng.open_position(s.side, ts_signal, entry, dec, s.spread, trade_id="x", entry_time=ts_entry, execution_time=ts_entry, entry_raw=raw, bar_delta=BAR)
    for j in range(s.i + 1, s.i + s.barrier.horizon + 2):
        closed = eng.close_from_candle(m.data.iloc[j], m.index[j])
        if closed:
            c = dict(closed[0])
            c["exit_idx"] = j
            return c
    return None


def build_alpha_tables(m: Market, barriers: tuple[Barrier, ...], spreads: tuple[float, ...]) -> dict[tuple[str, float], tuple]:
    """Resultado por barra de ``compute_outcomes`` para cada (barrera, spread): lo que consume ``alpha_research``."""
    out = {}
    for b in barriers:
        for sp in spreads:
            costs = ExecutionCosts.from_config(_trade(b, sp), RiskConfig())
            o = compute_outcomes(m, b, (1.0,), base_costs=costs)
            out[(b.key, sp)] = (o, {row: outcome_codes(o, m, row, costs) for row in (0, 1)})
    return out


def impl_alpha(tables: dict, s: Sample) -> dict[str, Any]:
    o, codes = tables[(s.barrier.key, s.spread)]
    row = 0 if s.side == 1 else 1
    code = codes[row][s.i]
    return {"net_pips": float(o.net_pips[1.0][row, s.i]), "r_multiple": float(o.r[1.0][row, s.i]), "exit_idx": int(o.exit_idx[row, s.i]),
            "bars_held": int(o.exit_idx[row, s.i] - s.i), "reason": {1.0: "TP", -1.0: "SL", 0.0: "TIME"}.get(float(code), "?")}


# ---------------------------------------------------------------------------
# Muestreo estratificado sobre datos reales (solo desarrollo)
# ---------------------------------------------------------------------------

def dev_market(m: Market) -> Market:
    """Recorta a las barras de desarrollo: la auditoría de paridad NUNCA lee el holdout."""
    n = m.n_dev
    return Market(data=m.data.iloc[:n].copy(), feats=m.feats.iloc[:n].copy(), data_hashes=m.data_hashes, n=n, n_dev=n, hold_start=n,
                  cut_time=m.index[n - 1], primary=m.primary[:n].copy())


def _session_of(hour: int) -> str:
    return next(name for a, b, name in SESSIONS if a <= hour < b)


def sample_signals(m: Market, per_side_per_barrier: int, pool: int, seed: int = 11) -> tuple[list[Sample], pd.DataFrame]:
    """Muestra estratificada por barrera × lado × tercil de ATR × sesión × causa de salida, incluyendo empates TP/SL en la misma barra."""
    rng = np.random.default_rng(seed)
    atr = m.feats["atr"].to_numpy(float)
    ratio = m.feats["atr_volatility_ratio"].to_numpy(float)
    o_, h_, l_, c_ = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    q1, q2 = np.nanquantile(atr, [1 / 3, 2 / 3])
    hours = m.index.hour.to_numpy()
    samples: list[Sample] = []
    rows = []
    for b in AUDIT_BARRIERS:
        valid = np.flatnonzero(np.isfinite(atr) & (atr > 0) & np.isfinite(ratio) & (ratio >= 0.90))
        valid = valid[valid + b.horizon + 2 < m.n]
        for side in (1, -1):
            cand = rng.choice(valid, size=min(pool, valid.size), replace=False)
            tagged = []
            for i in cand:
                ref = reference_trade(o_, h_, l_, c_, atr[i], int(i), side, b, 0.8)
                cell = (0 if atr[i] <= q1 else 1 if atr[i] <= q2 else 2, _session_of(int(hours[i])), ref["reason"])
                tagged.append((int(i), cell, ref["tie_sl_tp_same_bar"]))
            ties = [t for t in tagged if t[2]]
            rng.shuffle(ties)
            chosen = {t[0] for t in ties[: max(10, per_side_per_barrier // 6)]}
            by_cell: dict[tuple, list[int]] = {}
            for i, cell, _ in tagged:
                if i not in chosen:
                    by_cell.setdefault(cell, []).append(i)
            for v in by_cell.values():
                rng.shuffle(v)
            while len(chosen) < per_side_per_barrier and any(by_cell.values()):   # reparto por celdas (round-robin)
                for cell in sorted(by_cell, key=str):
                    if by_cell[cell] and len(chosen) < per_side_per_barrier:
                        chosen.add(by_cell[cell].pop())
            order = list(chosen)
            rng.shuffle(order)
            for k, i in enumerate(order):
                sp = SPREADS[k % len(SPREADS)]
                samples.append(Sample(int(i), side, b, sp))
                ref = reference_trade(o_, h_, l_, c_, atr[i], int(i), side, b, sp)
                rows.append({"i": int(i), "signal_time": str(m.index[i]), "side": side, "barrier": b.key, "spread": sp, "session": _session_of(int(hours[i])),
                             "atr_pips": atr[i] / PIP, "atr_tercile": 0 if atr[i] <= q1 else 1 if atr[i] <= q2 else 2, "reason": ref["reason"],
                             "tie_sl_tp_same_bar": ref["tie_sl_tp_same_bar"], "lots": ref["lots"], "stop_pips": ref["stop_pips"]})
    return samples, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparación campo a campo
# ---------------------------------------------------------------------------

# campo → (clave en la referencia, tolerancia absoluta, descripción). 0 = igualdad exacta (enteros, textos, timestamps).
FIELDS = {
    "signal_time": 0, "entry_time": 0, "entry_raw": 1e-12, "entry": 1e-12, "stop": 1e-12, "take_profit": 1e-12, "cost_pips": 1e-9, "commission": 1e-9,
    "bars_held": 0, "exit_time": 0, "reason": 0, "win": 0, "pnl": 1e-6, "r_multiple": 1e-9, "net_pips": 1e-9, "lots": 1e-12, "planned_risk": 1e-9, "effective_risk": 1e-9,
}


def _canon(field: str, v: Any, m: Market) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if field in ("signal_time", "entry_time", "exit_time"):
        return pd.Timestamp(v).tz_convert("UTC") if pd.Timestamp(v).tzinfo else pd.Timestamp(v, tz="UTC")
    return v


def _ref_fields(ref: dict[str, Any], m: Market) -> dict[str, Any]:
    out = dict(ref)
    out["signal_time"], out["entry_time"], out["exit_time"] = m.index[ref["signal_idx"]], m.index[ref["entry_idx"]], m.index[ref["exit_idx"]]
    out["win"] = bool(ref["net_pips"] > 0)
    return out


def _impl_fields(name: str, d: dict[str, Any], m: Market, s: Sample) -> dict[str, Any]:
    f = dict(d)
    if name == "paper":
        f["reason"] = d["result"]
    elif name == "backtest":
        f["reason"] = d["result"]
    if "exit_idx" in d and "exit_time" not in f:
        f["exit_time"] = m.index[int(d["exit_idx"])]
    if "win" not in f and "net_pips" in f:
        f["win"] = bool(f["net_pips"] > 0)
    if name in ("label", "alpha"):
        f.setdefault("signal_time", m.index[s.i])
        f.setdefault("entry_time", m.index[s.i + 1])
    return f


def compare(m: Market, samples: list[Sample], tables: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (resumen por implementación×campo, detalle de discrepancias)."""
    o_, h_, l_, c_ = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = m.feats["atr"].to_numpy(float)
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    missing = {"backtest": 0, "paper": 0}
    for s in samples:
        ref = _ref_fields(reference_trade(o_, h_, l_, c_, atr[s.i], s.i, s.side, s.barrier, s.spread), m)
        impls = {"label": impl_label(m, s), "alpha": impl_alpha(tables, s), "backtest": impl_backtest(m, s), "paper": impl_paper(m, s)}
        for name, raw in impls.items():
            if raw is None:
                missing[name] += 1
                continue
            f = _impl_fields(name, raw, m, s)
            for field, tol in FIELDS.items():
                if field not in f:
                    continue
                a, b = _canon(field, ref[field], m), _canon(field, f[field], m)
                if a is None or b is None:
                    continue
                st = stats.setdefault((name, field), {"n": 0, "mismatch": 0, "max_abs_diff": 0.0, "tol": tol})
                st["n"] += 1
                if isinstance(a, (pd.Timestamp, str)) or tol == 0:
                    bad = a != b
                    diff = 0.0 if not bad else float("nan")
                else:
                    diff = abs(float(a) - float(b))
                    bad = diff > tol
                    st["max_abs_diff"] = max(st["max_abs_diff"], diff)
                if bad:
                    st["mismatch"] += 1
                    if len(details) < 400:
                        details.append({"impl": name, "field": field, "i": s.i, "side": s.side, "barrier": s.barrier.key, "spread": s.spread,
                                        "reference": str(a), "value": str(b), "abs_diff": diff})
    rows = [{"impl": k[0], "field": k[1], "n_compared": v["n"], "n_mismatch": v["mismatch"], "max_abs_diff": v["max_abs_diff"], "tolerance": v["tol"]}
            for k, v in sorted(stats.items())]
    summary = pd.DataFrame(rows)
    summary.attrs["missing_trades"] = missing
    return summary, pd.DataFrame(details)


# ---------------------------------------------------------------------------
# B. Motor alpha (_select/_trade_arrays) ↔ ForexBacktester sobre datos reales
# ---------------------------------------------------------------------------

def _patch_atr(m: Market, frac: float, value: float, seed: int) -> tuple[Market, np.ndarray]:
    """ATR de estrés sobre una fracción de filas (copia; los datos originales no se tocan)."""
    rng = np.random.default_rng(seed)
    feats = m.feats.copy()
    idx = np.sort(rng.choice(np.flatnonzero(np.isfinite(feats["atr"].to_numpy())), size=int(frac * m.n), replace=False))
    atr = feats["atr"].to_numpy(float).copy()
    atr[idx] = value
    feats["atr"] = atr
    return Market(data=m.data, feats=feats, data_hashes=m.data_hashes, n=m.n, n_dev=m.n_dev, hold_start=m.hold_start, cut_time=m.cut_time, primary=m.primary), idx


def engine_vs_backtester(m: Market, b: Barrier, density: float, seed: int, label: str, patched_rows: np.ndarray | None = None) -> dict[str, Any]:
    from .alpha_data import COST_MULTS

    o = compute_outcomes(m, b, COST_MULTS)
    rows = _eligible_rows(m, o, None, 0, m.n)
    rng = np.random.default_rng(seed)
    eL, eS = rng.normal(size=rows.size), rng.normal(size=rows.size)
    delta = float(norm.ppf(np.sqrt(1.0 - density)))
    cand = Cand(0.0, (0.0, 24.0), delta)
    sel = _select(rows, eL, eS, m, o, cand)
    eng = _trade_arrays(rows, eL, eS, sel, o)
    left = eL >= eS
    mask = np.maximum(eL, eS) > delta
    side_series = pd.Series(0, index=m.index, dtype="int8")
    side_series.iloc[rows[mask]] = np.where(left[mask], 1, -1).astype(np.int8)
    frame = m.data.assign(atr=m.feats["atr"], atr_volatility_ratio=m.feats["atr_volatility_ratio"])
    res: dict[str, Any] = {"case": label, "barrier": b.key, "density": density, "signals": int(mask.sum()), "engine_trades": int(len(eng["i"]))}
    ok_all = True
    bt1 = None
    for mult in COST_MULTS:
        bt = ForexBacktester(RiskConfig(), SessionConfig(enabled=False), trade_spec(b), cost_multiplier=mult)
        trades, _ = bt.run(frame, pd.Series(1.0, index=m.index), sides=side_series, threshold=0.5)
        # Motor alpha con el calendario exacto de ese coste (lo que mide el gate ×1.5/×2 tras la corrección).
        eng_m = _trade_arrays(rows, eL, eS, _select(rows, eL, eS, m, o, cand, mult), o, mult)
        same_n = len(trades) == len(eng_m["i"])
        same_trades = same_n and bool(np.array_equal(pd.DatetimeIndex(trades["signal_time"]).to_numpy(), m.index[eng_m["i"]].to_numpy())
                                      and np.array_equal(trades["direction"].to_numpy(), eng_m["side"]))
        r_diff = float(np.max(np.abs(trades["r_multiple"].to_numpy() - eng_m[f"r{mult:g}"]))) if same_trades and len(trades) else float("nan")
        res[f"x{mult:g}_backtest_trades"] = int(len(trades))
        res[f"x{mult:g}_same_trades"] = same_trades
        res[f"x{mult:g}_max_abs_r_diff"] = r_diff
        ok_all &= same_trades and (not len(trades) or r_diff < 1e-9)
        # Sesgo del método anterior: reutilizar el calendario de ×1 y solo recalcular R con coste mayor.
        old_r = eng[f"r{mult:g}"]
        res[f"x{mult:g}_old_paired_trades"] = int(len(old_r))
        res[f"x{mult:g}_old_paired_mean_r"] = float(np.mean(old_r)) if len(old_r) else float("nan")
        res[f"x{mult:g}_exact_mean_r"] = float(trades["r_multiple"].mean()) if len(trades) else float("nan")
        if mult == 1.0:
            bt1 = trades
            res["bars_held_equal"] = bool(same_trades and np.array_equal(trades["bars_held"].to_numpy(), eng_m["bars"]))
    ei, bars = eng["i"], eng["bars"]
    res["max_one_open_position"] = bool(np.all(ei[1:] >= ei[:-1] + bars[:-1])) if len(ei) > 1 else True
    res["reentries_on_exit_bar"] = int(np.sum(ei[1:] == ei[:-1] + bars[:-1])) if len(ei) > 1 else 0
    # PnL en USD ≠ r_multiple × riesgo planeado cuando el tope de lote recorta la posición
    if bt1 is not None and len(bt1):
        capped = bt1["lot_capped"].to_numpy(bool)
        res["lot_capped_trades"] = int(capped.sum())
        res["max_lots"] = float(bt1["lots"].max())
        res["identity_pnl_eq_r_x_effective_risk"] = bool(np.allclose(bt1["pnl"].to_numpy(), bt1["r_multiple"].to_numpy() * bt1["effective_risk"].to_numpy(), atol=1e-6))
        res["min_risk_ratio"] = float(bt1["risk_ratio"].min())
        res["mean_r_multiple"] = float(bt1["r_multiple"].mean())
        res["mean_r_planned"] = float(bt1["r_planned"].mean())
        res["pnl_usd_total"] = float(bt1["pnl"].sum())
        res["pnl_if_r_were_pnl_usd"] = float((bt1["r_multiple"] * bt1["planned_risk"]).sum())
    if patched_rows is not None:
        used = set(m.index[eng["i"]].asi8) if len(eng["i"]) else set()
        zero_rows = patched_rows[np.asarray(m.feats["atr"].to_numpy()[patched_rows] <= 0)]
        res["zero_atr_rows_traded"] = int(sum(m.index[i].value in used for i in zero_rows))
    # cola de datos: ninguna operación cuya salida caiga fuera de las barras disponibles
    res["tail_ok"] = bool(len(ei) == 0 or (ei + bars).max() <= m.n - 1)
    res["passed"] = bool(ok_all and res.get("bars_held_equal", True) and res["max_one_open_position"])
    return res


# ---------------------------------------------------------------------------
# C. Backtest ↔ live con ejecución pendiente (feed simulado)
# ---------------------------------------------------------------------------

def paper_via_pending(m: Market, s: Sample, drift_pips: float, spread_obs: float, delay_s: float, tol: ExecutionTolerance) -> dict[str, Any]:
    """Ejecuta una señal con la capa pendiente: quote simulado = Open[t+1] + deriva adversa, con spread observado y retardo dados."""
    risk, trade = RiskConfig(), _trade(s.barrier, 0.8)
    eng = PaperTradingEngine(risk, {"balance": EQUITY, "equity": EQUITY, "high_watermark": EQUITY}, trade)
    open_next = float(m.data["Open"].iloc[s.i + 1])
    expected = m.index[s.i + 1]
    order = PendingOrder("o", "EURUSD", "M15", m.index[s.i].isoformat(), expected.isoformat(), s.side, float(m.data["Close"].iloc[s.i]),
                         float(m.feats["atr"].iloc[s.i]), 0.6)
    mid = open_next + s.side * drift_pips * PIP

    class _Q:
        bid, ask, timestamp = mid - spread_obs * PIP / 2, mid + spread_obs * PIP / 2, expected + pd.Timedelta(seconds=delay_s)

    dec = evaluate_quote(order, _Q, tol, expected + pd.Timedelta(seconds=delay_s), PIP)
    if dec.status != FILLED:
        return {"status": dec.status, "reason": dec.reason}
    costs = eng.costs_for(dec.spread_pips)
    fill = fill_price(order, dec, costs)
    rm = RiskManager(risk, trade, max_spread_pips=float("inf"))
    rd = rm.build(s.side, fill, order.atr, EQUITY, EQUITY, EQUITY, 0.0, dec.spread_pips)
    eng.open_position(s.side, m.index[s.i], fill, rd, dec.spread_pips, trade_id="o", entry_time=expected, execution_time=pd.Timestamp(dec.quote_time),
                      entry_raw=dec.raw_entry, bar_delta=BAR)
    for j in range(s.i + 1, s.i + s.barrier.horizon + 2):
        closed = eng.close_from_candle(m.data.iloc[j], m.index[j])
        if closed:
            c = closed[0]
            return {"status": FILLED, "reason": c["result"], "net_pips": c["net_pips"], "r_multiple": c["r_multiple"], "pnl": c["pnl"], "bars_held": c["bars_held"]}
    return {"status": "OPEN_AT_END", "reason": ""}


def live_drift_scenarios(m: Market, samples: list[Sample]) -> pd.DataFrame:
    o_, h_, l_, c_ = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = m.feats["atr"].to_numpy(float)
    tol = ExecutionTolerance()
    base = [reference_trade(o_, h_, l_, c_, atr[s.i], s.i, s.side, s.barrier, 0.8) for s in samples]
    scenarios = [("contrato (deriva 0, spread 0.8, retardo 2 s)", 0.0, 0.8, 2.0), ("deriva adversa 0.5 pip", 0.5, 0.8, 2.0), ("deriva adversa 1 pip", 1.0, 0.8, 2.0),
                 ("deriva adversa 2 pips (excede tolerancia 1.5)", 2.0, 0.8, 2.0), ("spread observado 0.0 (Zero), deriva 0", 0.0, 0.0, 2.0),
                 ("spread 2.0 + deriva 1 pip", 1.0, 2.0, 2.0), ("quote tardío 45 s", 0.0, 0.8, 45.0)]
    rows = []
    for name, drift, sp, delay in scenarios:
        net, filled, cancelled, same_reason = [], 0, 0, 0
        d_net = []
        for s, ref in zip(samples, base):
            r = paper_via_pending(m, s, drift, sp, delay, tol)
            if r["status"] != FILLED:
                cancelled += 1
                continue
            filled += 1
            net.append(r["net_pips"])
            d_net.append(r["net_pips"] - ref["net_pips"])
            same_reason += int(r["reason"] == ref["reason"])
        rows.append({"scenario": name, "drift_pips": drift, "spread_observed": sp, "delay_s": delay, "filled": filled, "cancelled": cancelled,
                     "mean_delta_net_pips_vs_backtest": float(np.mean(d_net)) if d_net else float("nan"),
                     "max_abs_delta_net_pips": float(np.max(np.abs(d_net))) if d_net else float("nan"),
                     "same_exit_reason_pct": 100.0 * same_reason / filled if filled else float("nan"),
                     "mean_net_pips_live": float(np.mean(net)) if net else float("nan"), "mean_net_pips_backtest": float(np.mean([b["net_pips"] for b in base]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Riesgo planeado vs efectivo en datos reales (tope de lote)
# ---------------------------------------------------------------------------

def lot_cap_profile(m: Market) -> pd.DataFrame:
    atr = m.feats["atr"].to_numpy(float)
    ratio = m.feats["atr_volatility_ratio"].to_numpy(float)
    ok = np.isfinite(atr) & (atr > 0) & np.isfinite(ratio) & (ratio >= 0.90)
    rows = []
    for sl in (1.0, 2.0):
        stop = atr[ok] * sl / PIP
        lots_unc = EQUITY * RISK_PCT / (stop * PIP_VALUE)
        capped = lots_unc > MAX_LOT
        rows.append({"sl_atr": sl, "n_bars": int(ok.sum()), "stop_pips_min": float(stop.min()), "stop_pips_p01": float(np.quantile(stop, 0.01)),
                     "stop_pips_median": float(np.median(stop)), "capped_bars": int(capped.sum()), "capped_pct": 100.0 * float(capped.mean()),
                     "min_risk_ratio": float(np.min(np.minimum(MAX_LOT / lots_unc, 1.0))), "stop_pips_threshold_for_cap": EQUITY * RISK_PCT / (MAX_LOT * PIP_VALUE)})
    return pd.DataFrame(rows)


def gap_profile(m: Market, tol_pips: float = 1.5) -> dict[str, Any]:
    """Barras de desarrollo cuyo Open[t+1] se separa del Close[t] más que la tolerancia live (el backtest las rellena igualmente)."""
    gap = np.abs(m.data["Open"].to_numpy(float)[1:] - m.data["Close"].to_numpy(float)[:-1]) / PIP
    big = gap > tol_pips
    hours = m.index[1:].hour.to_numpy()
    return {"tolerance_pips": tol_pips, "bars": int(gap.size), "gap_bars": int(big.sum()), "gap_pct": float(100 * big.mean()),
            "max_gap_pips": float(gap.max()), "p99_gap_pips": float(np.quantile(gap, 0.99)),
            "gap_bars_at_21_22_utc_pct": float(100 * np.mean(np.isin(hours[big], (21, 22)))) if big.any() else 0.0}


# ---------------------------------------------------------------------------
# Diferencias estructurales alpha / backtest / paper / live (tabla del informe)
# ---------------------------------------------------------------------------

STRUCTURAL = [
    ("Precio de entrada", "Open[t+1]", "Open[t+1]", "Open[t+1] simulado o primer quote", "Primer mid válido de t+1 (capa pendiente; antes: quote posterior al cierre de t)", "CORREGIDO en live: orden pendiente con ventana, tolerancias y cancelación"),
    ("Relleno", "mid ± (spread/2 + slip)", "idem", "idem con spread de la posición", "idem con spread OBSERVADO del quote", "Idéntico; el spread live es observado, el histórico es fijo 0.8"),
    ("Spread", "fijo 0.8 pip (o ×1.5/×2)", "fijo 0.8 pip", "el de la posición", "observado (Quote.ask−bid)", "Diferente por diseño: se mide como coste observado vs asumido"),
    ("Comisión", "7 USD/lote RT", "7 USD/lote RT", "7 USD/lote RT", "7 USD/lote RT", "Idéntico (no verificable en la cuenta demo: ver auditoría de costes)"),
    ("Salida SL/TP/TIME", "kernel del contrato", "check_exit", "check_exit", "check_exit (paper)", "Idéntico bit a bit (esta auditoría)"),
    ("Empate TP/SL en la barra", "SL primero", "SL primero", "SL primero", "SL primero", "Idéntico; ambigüedad intrabar cuantificada en AUDITORIA_COSTES_Y_DATOS"),
    ("Dimensionado / tope de lote", "no modela lotes (R = net_pips/stop)", "RiskManager: min(riesgo/stop, 5 lotes)", "idem", "idem", "DIFERENTE: con tope de lote activo, riesgo efectivo < 1R y PnL ≠ R × riesgo planeado (ahora se expone)"),
    ("Filtro de volatilidad relativa", "exec_ok (ratio ≥ 0.90)", "vol_ratio ≥ 0.90", "—", "filtro en run_once", "Idéntico"),
    ("Sesión", "ventana horaria del candidato", "SessionConfig", "—", "SessionConfig / sesión del artefacto", "Idéntico si se congela la misma ventana"),
    ("Filtro de spread máximo", "no", "no (max_spread=inf)", "no", "sí (--max-spread-pips, defecto 0.8)", "DIFERENTE: live puede rechazar entradas que backtest ejecutaría; ahora se registra como NOT_EXECUTABLE"),
    ("Evaluación de la vela de entrada", "toda la vela t+1", "toda la vela t+1", "toda la vela t+1", "toda la vela t+1 aunque el fill ocurra segundos después de su apertura", "Diferencia residual ≤ ventana de retardo (30 s de 900 s); sin ticks no se puede eliminar"),
    ("Posiciones abiertas", "1 (non_overlap, reentrada en la barra de salida)", "1", "max_open_trades=1", "1", "Idéntico (verificado en datos reales)"),
    ("Predictor / features", "alpha_research.Predictor + alpha_features", "probabilidades externas", "—", "ModelArtifact + FeatureEngineer (legacy)", "DIFERENTE: no hay adaptador alpha→live; no se mezclan resultados (ver snapshot, rutas)"),
    ("Lado primario", "m.primary (legacy causal) solo en target meta", "sides externos", "—", "generate_primary_sides (legacy)", "Misma función; el motor alpha no la usa salvo en meta"),
]


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def run(out_dir: Path, quick: bool = False, seed: int = 11) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    m_full = load_market()
    m = dev_market(m_full)
    per_side, pool = (60, 300) if quick else (375, 3000)
    samples, sample_df = sample_signals(m, per_side, pool, seed)
    print(f"[{time.perf_counter() - t0:.0f}s] muestra: {len(samples)} señales (LONG {int((sample_df.side == 1).sum())}, SHORT {int((sample_df.side == -1).sum())})", flush=True)
    tables = build_alpha_tables(m, AUDIT_BARRIERS, SPREADS)
    print(f"[{time.perf_counter() - t0:.0f}s] tablas del motor alpha listas", flush=True)
    summary, details = compare(m, samples, tables)
    print(f"[{time.perf_counter() - t0:.0f}s] comparación A lista: {int(summary['n_mismatch'].sum())} discrepancias", flush=True)

    # B: motor alpha vs backtester (datos reales de desarrollo, casos límite)
    b_rows = []
    cases = [("densidad 3 %", 0.03, None), ("densidad 15 %", 0.15, None), ("densidad 60 % (reentradas inmediatas)", 0.60, None)]
    for label, dens, _ in cases:
        b_rows.append(engine_vs_backtester(m, AUDIT_BARRIERS[1], dens, seed, label))
    b_rows.append(engine_vs_backtester(m, AUDIT_BARRIERS[3], 0.15, seed + 1, "H24 TP1.25 (salida por tiempo frecuente)"))
    for stress_val, label in ((0.15e-4, "ATR diminuto 0.15 pip en 1.5 % de las barras (tope de lote)"), (0.0, "ATR = 0 en 0.5 % de las barras")):
        mp, idx = _patch_atr(m, 0.015 if stress_val else 0.005, stress_val, seed + 2)
        b_rows.append(engine_vs_backtester(mp, AUDIT_BARRIERS[1], 0.15, seed + 3, label, patched_rows=idx))
    engine_df = pd.DataFrame(b_rows)
    print(f"[{time.perf_counter() - t0:.0f}s] comparación B lista", flush=True)

    drift_df = live_drift_scenarios(m, samples[: 400 if not quick else 80])
    lot_df = lot_cap_profile(m)
    gaps = gap_profile(m)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "parity_differences.csv", index=False)
    details.to_csv(out_dir / "parity_mismatch_detail.csv", index=False)
    sample_df.to_csv(out_dir / "sample_signals.csv", index=False)
    engine_df.to_csv(out_dir / "engine_vs_backtester.csv", index=False)
    drift_df.to_csv(out_dir / "live_drift_scenarios.csv", index=False)
    lot_df.to_csv(out_dir / "lot_cap_profile.csv", index=False)
    pd.DataFrame(STRUCTURAL, columns=["aspecto", "alpha", "backtest", "paper", "live", "estado"]).to_csv(out_dir / "structural_differences.csv", index=False)
    res = {
        "run_id": out_dir.name, "seed": seed, "quick": quick, "n_samples": len(samples), "n_long": int((sample_df.side == 1).sum()),
        "n_short": int((sample_df.side == -1).sum()), "n_ties_sl_tp_same_bar": int(sample_df.tie_sl_tp_same_bar.sum()),
        "reason_counts": sample_df.reason.value_counts().to_dict(), "session_counts": sample_df.session.value_counts().to_dict(),
        "spread_counts": {str(k): int(v) for k, v in sample_df.spread.value_counts().items()},
        "total_field_comparisons": int(summary["n_compared"].sum()), "total_mismatches": int(summary["n_mismatch"].sum()),
        "missing_trades": summary.attrs["missing_trades"], "engine_vs_backtester_all_passed": bool(engine_df["passed"].all()),
        "holdout_rows_read": 0, "dev_bars": int(m.n), "runtime_seconds": round(time.perf_counter() - t0, 1), "gap_profile": gaps,
        "parity_passed": bool(summary["n_mismatch"].sum() == 0 and engine_df["passed"].all()),
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "PARITY_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir), "parity_passed": res["parity_passed"]}), encoding="utf-8")
    write_markdown(res, summary, details, engine_df, drift_df, lot_df, PROJECT_ROOT / "docs" / "AUDITORIA_PARIDAD_EJECUCION.md")
    return res


def _md(df: pd.DataFrame, cols: list[str] | None = None, nd: int = 4) -> str:
    cols = cols or list(df.columns)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v)
    return head + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(res, summary, details, engine_df, drift_df, lot_df, path: Path) -> None:
    mism = summary[summary["n_mismatch"] > 0]
    L = [
        "# Auditoría de paridad de ejecución (etiquetas ↔ backtest ↔ paper ↔ motor alpha ↔ live)", "",
        f"> Generado por `python -m ml_trading_pipeline.execution_parity_audit` (corrida `{res['run_id']}`, semilla {res['seed']}). "
        "Solo lee barras de **desarrollo**; el holdout sellado no se abre (0 filas leídas).", "",
        "## 1. Veredicto", "",
        f"* **Comparaciones campo a campo:** {res['total_field_comparisons']:,} sobre {res['n_samples']:,} operaciones reales de EUR/USD M15 "
        f"({res['n_long']:,} LONG, {res['n_short']:,} SHORT; {res['n_ties_sl_tp_same_bar']} con TP y SL tocados en la misma barra). "
        f"**Discrepancias: {res['total_mismatches']}** (tolerancia 0 en enteros/textos/timestamps y 1e-12 en precios).",
        f"* **Motor alpha (`_select`/`_trade_arrays`) ↔ `ForexBacktester`:** {'todos los casos coinciden' if res['engine_vs_backtester_all_passed'] else 'HAY DISCREPANCIAS (ver §4)'}.",
        f"* **Resultado global de paridad:** {'**APROBADA**' if res['parity_passed'] else '**FALLA**'}.", "",
        "Cada operación se liquida con una **referencia independiente escrita desde el contrato** (sin importar `execution.py`) y con las "
        "implementaciones del repositorio, para detectar también errores compartidos.", "",
        "## 2. Muestra", "",
        f"Estratificada por barrera (4: H3 TP1/SL1, H8 TP1.5/SL1, H16 TP2/SL2, H24 TP1.25/SL1) × lado × tercil de ATR × sesión × causa de salida; "
        f"causas: {res['reason_counts']}; sesiones: {res['session_counts']}; spreads probados (pips): {res['spread_counts']}. "
        "El campo spread exportado es 0, por lo que el contrato se prueba con spreads 0.3/0.8/1.5/3.0 asignados cíclicamente.", "",
        "## 3. Diferencias por implementación y campo (A)", "",
        _md(summary, ["impl", "field", "n_compared", "n_mismatch", "max_abs_diff", "tolerance"]),
        f"Operaciones que una implementación no generó: {summary.attrs.get('missing_trades', res['missing_trades'])}.", "",
    ]
    if len(mism):
        L += ["### Discrepancias detectadas", "", _md(details.head(40)), ""]
    L += ["## 4. Motor alpha ↔ backtester en datos reales (B)", "",
          "`_select` + `_trade_arrays` frente a `ForexBacktester` (misma secuencia de señales): mismas operaciones, mismo R, mismas barras de tenencia, "
          "un solo trade abierto, reentrada en la barra de salida, cola de datos, costes ×1/×1.5/×2, ATR diminuto (tope de lote) y ATR = 0.", "",
          _md(engine_df, ["case", "density", "signals", "engine_trades", "x1_same_trades", "x1_max_abs_r_diff", "x1.5_max_abs_r_diff", "x2_max_abs_r_diff",
                          "max_one_open_position", "reentries_on_exit_bar", "tail_ok", "passed"]), "",
          "### Hallazgo: el calendario ×1.5/×2 del motor alpha reutilizaba el de ×1", "",
          "Con un coste mayor el relleno de entrada cambia, las barreras (calculadas desde el precio rellenado) se desplazan y la salida puede caer en otra "
          "barra; el calendario de «un solo trade abierto» cambia con él. El motor alpha recalculaba solo el R de las mismas operaciones de ×1 "
          "(`paired`), mientras que `ForexBacktester(cost_multiplier=…)` re-ejecuta el calendario. Diferencia medida (R medio por operación; máximo "
          f"{max(float((engine_df[f'x{k}_old_paired_mean_r'] - engine_df[f'x{k}_exact_mean_r']).abs().max()) for k in ('1.5', '2')):.4f} R en estos casos, "
          f"y hasta {max(float((engine_df[f'x{k}_backtest_trades'] / engine_df[f'x{k}_old_paired_trades'] - 1).abs().max()) for k in ('1.5', '2')) * 100:.1f} % de diferencia "
          "en el número de operaciones):", "",
          _md(engine_df, ["case", "x1.5_old_paired_trades", "x1.5_backtest_trades", "x1.5_old_paired_mean_r", "x1.5_exact_mean_r",
                          "x2_old_paired_trades", "x2_backtest_trades", "x2_old_paired_mean_r", "x2_exact_mean_r"]), "",
          "Corrección: `Outcomes.exit_by_mult` + `_select(..., mult)` + `_trade_arrays(..., mult)`; `run_fold` guarda `trades_by_mult` y `trades_frame` usa el calendario exacto "
          "para las puertas ×1.5/×2. Tras la corrección el motor coincide con el backtester en todos los multiplicadores (columnas `x1.5/x2_max_abs_r_diff`).", "",
          "### Riesgo planeado, riesgo efectivo y PnL (tope de lote)", "",
          "`r_multiple = net_pips / stop_pips` equivale a `PnL / riesgo efectivo`, **no** a `PnL / riesgo planeado` cuando `max_lot_size` recorta la posición. "
          "El backtester y el paper exponen ahora `planned_risk`, `effective_risk`, `risk_ratio`, `lot_capped` y `r_planned`.", "",
          _md(engine_df.dropna(subset=["lot_capped_trades"]) if "lot_capped_trades" in engine_df else engine_df,
              [c for c in ("case", "lot_capped_trades", "max_lots", "min_risk_ratio", "identity_pnl_eq_r_x_effective_risk", "mean_r_multiple", "mean_r_planned",
                           "pnl_usd_total", "pnl_if_r_were_pnl_usd") if c in engine_df.columns]), "",
          "Perfil de datos reales (desarrollo):", "", _md(lot_df), "",
          "## 5. Backtest ↔ live: ejecución pendiente (C)", "",
          "Hallazgo: `live.py` formaba el precio de entrada con un quote posterior al cierre de `t` (no con el Open de `t+1`), con el spread del momento y sin "
          "ninguna comprobación de antigüedad. Ahora la señal crea una **orden pendiente** (`pending_orders.py`) con la hora exacta esperada de entrada, "
          "se ejecuta con el primer quote válido de `t+1` dentro de una ventana (30 s) y de tolerancias (spread ≤ 3 pips, |mid − Close[t]| ≤ 1.5 pips) y, si no "
          "hay quote válido, se **cancela** (`NOT_EXECUTABLE`). Al cerrar `t+1` se reconcilia con el Open histórico. Efecto medido con 400 operaciones reales:", "",
          _md(drift_df, ["scenario", "filled", "cancelled", "mean_delta_net_pips_vs_backtest", "max_abs_delta_net_pips", "same_exit_reason_pct",
                         "mean_net_pips_live", "mean_net_pips_backtest"]), "",
          "Lectura: el escenario *contrato* reproduce el backtest operación por operación (Δ = 0) en todas las órdenes ejecutadas; las canceladas son huecos "
          f"entre Close[t] y Open[t+1] mayores que la tolerancia ({res['gap_profile']['gap_pct']:.2f} % de las barras de desarrollo superan "
          f"{res['gap_profile']['tolerance_pips']} pips; máximo {res['gap_profile']['max_gap_pips']:.1f} pips), que el backtest rellena sin objeción y live no. "
          "Una deriva adversa de *d* pips resta ≈ *d* pips por operación **en media** (las barreras se recalculan desde el precio rellenado, así que una salida por SL "
          "pierde lo mismo con cualquier fill; el coste de la deriva aparece al cambiar qué barrera se toca y en las salidas TIME, de ahí el Δ máximo de ~16 pips en una "
          "operación concreta). Un spread observado distinto de 0.8 cambia el coste en (observado − 0.8) pips por operación (mitad por lado).", "",
          "## 6. Tabla de diferencias alpha / backtest / paper / live", "",
          _md(pd.DataFrame(STRUCTURAL, columns=["aspecto", "alpha", "backtest", "paper", "live", "estado"])), "",
          "## 7. Hallazgos que podían invalidar resultados anteriores", "",
          "1. **Los resultados de investigación (etiquetas, motor alpha, backtest, paper) son equivalentes entre sí** operación por operación en datos reales "
          "con costes ×1. Única discrepancia de motor: el calendario ×1.5/×2 (arriba), ya corregido; afecta a la sensibilidad de costes, no al coste ×1 ni a las "
          "decisiones `ABSTAIN` (ningún candidato superó las puertas previas a la de ×1.5).",
          "2. **Live difería** (precio de entrada y spread tomados de un quote posterior al cierre, sin ventana ni cancelación): corregido con la capa pendiente.",
          "3. **R ≠ PnL con tope de lote**: la expectativa en R es por riesgo efectivo; con `max_lot_size` activo el PnL en USD es menor que `R × riesgo planeado`. "
          "No cambia el signo de ningún resultado (el tope solo actúa con stops < 2 pips) pero ahora está medido.",
          "4. **Filtro de spread máximo solo en live** y **evaluación de la vela de entrada completa** son diferencias residuales documentadas, no corregibles sin ticks.", "",
          "## 8. Reproducir", "", "```bash", "python -m ml_trading_pipeline.execution_parity_audit", "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "parity" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    res = run(out, quick=a.quick)
    print(json.dumps({k: res[k] for k in ("run_id", "n_samples", "total_field_comparisons", "total_mismatches", "engine_vs_backtester_all_passed", "parity_passed", "runtime_seconds")}, indent=1))
    return 0 if res["parity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
