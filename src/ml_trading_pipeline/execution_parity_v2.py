# Este archivo: segunda version de la auditoria de paridad, con mas casos.
"""Auditoría de paridad V2: secuencias reales, costes ×1/×1.5/×2, tamaño real de posición, órdenes pendientes y selección anidada.

La V1 (``execution_parity_audit``) verificó operación por operación a coste ×1. Esta segunda auditoría añade lo que faltaba:

* **A. Por operación a ×1, ×1.5 y ×2** contra una referencia independiente (``Contract``/``ref_trade``, escrita desde el contrato sin importar
  ``execution.py``), incluyendo dirección, precios de entrada/salida, coste en pips y en USD, comisión, R, PnL y lotes.
* **B. Por secuencia** (miles de señales reales con un solo trade abierto, reentradas, sesiones, puertas de stop, ATR bajo/medio/alto, LONG/SHORT):
  el motor alpha (``_select``/``_trade_arrays``) y ``ForexBacktester`` frente a una referencia **secuencial** independiente que además lleva la
  curva de equity y el drawdown.
* **C. Riesgo teórico vs efectivo**: cuándo el tope ``max_lot_size`` recorta la posición y cuánto (% de diferencia), y por qué R ≠ PnL/riesgo planeado.
* **D. Órdenes pendientes**: la entrada y la expiración parten de la vela EFECTIVAMENTE ejecutada y un fill fuera de ``t+1`` nunca se registra como ``t+1``;
  comparación diaria Open[t+1] vs fill (herramienta ``execution_monitor``; sin datos observados todavía).
* **E. Selección anidada**: el train de cada fold decide familias, normalización y escala; validación elige; test se mide una vez. Prueba empírica
  de ausencia de fuga (perturbar el futuro no cambia el pasado) y estabilidad de la selección por fold.

Solo lee barras de **desarrollo**; el holdout sellado no se abre. ``python -m ml_trading_pipeline.execution_parity_v2 [--quick] [--skip-nested]``
escribe ``reports/parity_v2/<id>/`` y ``docs/AUDITORIA_PARIDAD_V2.md``.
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

from .alpha_data import COST_MULTS, Barrier, Market, compute_outcomes, load_market, make_bar_folds, trade_spec
from .alpha_research import Cand, _eligible_rows, _select, _trade_arrays
from .backtest import ForexBacktester
from .config import RiskConfig, SessionConfig
from .execution import ExecutionCosts
from .execution_monitor import daily_open_vs_fill, spread_by_hour
from .execution_parity_audit import AUDIT_BARRIERS, SPREADS, Sample, dev_market, sample_signals
from .labeling import LabelArrays, triple_barrier_kernel
from .market import Quote
from .paper import PaperTradingEngine
from .pending_orders import FILLED, ExecutionTolerance, PendingOrder, evaluate_quote, execution_record, fill_price, reconcile_execution
from .risk import RiskManager
from .strategy_validation import max_drawdown_from_pnl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIP, PIP_VALUE = 1e-4, 10.0
MIN_VOL_RATIO = 0.90          # contrato: ratio de volatilidad relativa mínimo para operar (ver AUDITORIA_PARIDAD_EJECUCION.md §6)
BAR = pd.Timedelta(minutes=15)
B8 = AUDIT_BARRIERS[1]        # h8 TP1.5/SL1: barrera de referencia para estratos
CAPITAL = 10_000.0


# ---------------------------------------------------------------------------
# Referencia independiente (contrato escrito a mano, parametrizada por multiplicador y capital)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Contract:
    spread: float = 0.8            # pips (×mult)
    slippage: float = 0.0          # pips (×mult)
    commission_rt: float = 7.0     # USD por lote round-trip (×mult)
    risk_pct: float = 0.01
    max_lot: float = 5.0
    capital: float = CAPITAL
    mult: float = 1.0

    @property
    def half(self) -> float:
        return (self.spread / 2.0 + self.slippage) * self.mult * PIP

    @property
    def commission_pips(self) -> float:
        return self.commission_rt * self.mult / PIP_VALUE

    @property
    def cost_pips(self) -> float:
        return (self.spread + 2.0 * self.slippage) * self.mult + self.commission_pips


def ref_trade(arr: tuple, i: int, side: int, b: Barrier, K: Contract, equity: float) -> dict[str, Any] | None:
    """Liquida la señal del cierre de la barra ``i`` (entrada Open[i+1]); ``None`` si la posición no llega a cerrarse dentro de los datos."""
    o, h, lo, c, atr = arr[:5]
    n = len(o)
    if i + 1 >= n:
        return None
    raw = float(o[i + 1])
    entry = raw + side * K.half
    stop, tp = entry - side * float(atr[i]) * b.sl, entry + side * float(atr[i]) * b.tp
    reason = exit_raw = exit_idx = None
    tie = False
    for k in range(b.horizon):
        j = i + 1 + k
        if j >= n:
            return None
        hit_sl = lo[j] <= stop if side == 1 else h[j] >= stop
        hit_tp = h[j] >= tp if side == 1 else lo[j] <= tp
        if hit_sl or hit_tp:
            tie = bool(hit_sl and hit_tp)
            reason, exit_raw, exit_idx = ("SL", stop, j) if hit_sl else ("TP", tp, j)
            break
        if k == b.horizon - 1:
            reason, exit_raw, exit_idx = "TIME", float(c[j]), j
    exit_px = exit_raw - side * K.half
    gross = side * (exit_px - entry) / PIP
    net = gross - K.commission_pips
    stop_pips = abs(entry - stop) / PIP
    planned = equity * K.risk_pct
    uncapped = planned / (stop_pips * PIP_VALUE)
    lots = min(uncapped, K.max_lot)
    return {"signal_idx": i, "entry_idx": i + 1, "exit_idx": exit_idx, "direction": side, "entry_raw": raw, "entry": entry, "exit_raw": float(exit_raw), "exit": exit_px,
            "stop": stop, "take_profit": tp, "reason": reason, "tie_sl_tp_same_bar": tie, "bars_held": exit_idx - i, "cost_pips": K.cost_pips,
            "cost_cash": K.cost_pips * PIP_VALUE * lots, "commission": K.commission_rt * K.mult * lots, "net_pips": net, "r_multiple": net / stop_pips,
            "pnl": gross * PIP_VALUE * lots - K.commission_rt * K.mult * lots, "lots": lots, "planned_risk": planned, "effective_risk": lots * stop_pips * PIP_VALUE,
            "lot_capped": bool(uncapped > K.max_lot + 1e-12), "stop_pips": stop_pips, "equity_before": equity}


def ref_sequence(arr: tuple, side_arr: np.ndarray, b: Barrier, K: Contract, session: tuple[int, int] | None = None) -> pd.DataFrame:
    """Secuencia de operaciones por señal (un solo trade abierto; la salida de una barra se procesa antes que la señal de esa misma barra)."""
    atr, ratio, hours = arr[4], arr[5], arr[6]
    n = len(arr[0])
    equity, busy, rows = K.capital, -1, []
    for i in np.flatnonzero(side_arr != 0):
        i = int(i)
        if i < busy:
            continue
        if session is not None and not (session[0] <= hours[i] < session[1]):
            continue
        if not (np.isfinite(ratio[i]) and ratio[i] >= MIN_VOL_RATIO) or not (np.isfinite(atr[i]) and atr[i] > 0) or equity <= 0:
            continue
        t = ref_trade(arr, i, int(side_arr[i]), b, K, equity)
        if t is None:
            busy = n                      # la posición queda abierta al final de los datos: bloquea el resto (como el backtester)
            continue
        rows.append(t)
        equity += t["pnl"]
        busy = t["exit_idx"]
    return pd.DataFrame(rows)


def equity_curve(trades: pd.DataFrame, n: int, capital: float) -> np.ndarray:
    eq = np.full(n, capital, dtype=float)
    for ex, pnl in zip(trades["exit_idx"].to_numpy(int), trades["pnl"].to_numpy(float)) if len(trades) else []:
        eq[ex:] += pnl
    return eq


def max_dd(eq: np.ndarray) -> tuple[float, float]:
    """(drawdown máximo en USD, drawdown máximo en fracción) de una curva de equity."""
    peak = np.maximum.accumulate(eq)
    return float((eq - peak).min()), float((eq / peak - 1.0).min())


def cum_r_dd(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    c = np.cumsum(r)
    return float((c - np.maximum.accumulate(np.r_[0.0, c])[1:]).min())


def _arrays(m: Market) -> tuple:
    return (m.data["Open"].to_numpy(float), m.data["High"].to_numpy(float), m.data["Low"].to_numpy(float), m.data["Close"].to_numpy(float),
            m.feats["atr"].to_numpy(float), m.feats["atr_volatility_ratio"].to_numpy(float), m.index.hour.to_numpy())


# ---------------------------------------------------------------------------
# Comparación campo a campo
# ---------------------------------------------------------------------------

def _ts_arr(x: Any) -> np.ndarray:
    idx = pd.DatetimeIndex(x)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.tz_localize(None).to_numpy("datetime64[ns]")


def _cmp(stats: dict, impl: str, field: str, a: Any, b: Any, tol: float, timestamps: bool = False) -> int:
    st = stats.setdefault((impl, field), {"n": 0, "mismatch": 0, "max_abs_diff": 0.0, "tol": tol})
    if timestamps:
        a, b = _ts_arr(a), _ts_arr(b)
    else:
        a, b = np.asarray(a), np.asarray(b)
    st["n"] += int(len(a))
    if len(a) == 0:
        return 0
    if tol == 0:
        bad = int(np.sum(a != b))
    else:
        d = np.abs(a.astype(float) - b.astype(float))
        bad = int(np.sum(d > tol))
        st["max_abs_diff"] = max(st["max_abs_diff"], float(np.nanmax(d)))
    st["mismatch"] += bad
    return bad


def _stats_df(stats: dict) -> pd.DataFrame:
    return pd.DataFrame([{"impl": k[0], "field": k[1], "n_compared": v["n"], "n_mismatch": v["mismatch"], "max_abs_diff": v["max_abs_diff"], "tolerance": v["tol"]}
                         for k, v in sorted(stats.items())])


# campo → tolerancia (0 = igualdad exacta). Columnas del backtester; ``reason`` ↔ ``result``.
SEQ_FIELDS = {"signal_time": 0, "entry_time": 0, "exit_time": 0, "direction": 0, "reason": 0, "bars_held": 0, "entry_raw": 1e-12, "entry": 1e-12, "exit_raw": 1e-12,
              "exit": 1e-12, "stop": 1e-12, "take_profit": 1e-12, "cost_pips": 1e-9, "cost_cash": 1e-6, "commission": 1e-6, "net_pips": 1e-9,
              "r_multiple": 1e-9, "pnl": 1e-6, "lots": 1e-9, "planned_risk": 1e-6, "effective_risk": 1e-6}
# Tolerancia de lotes 1e-9 (V1: 1e-12): ``entry − stop`` resta dos precios ≈ 1.1 para obtener ≈ 0.0006, así que el stop en pips de la referencia difiere del del
# RiskManager (``ATR·mult/pip``) en ≈ 4e-13 relativos; con equity alta los lotes llegan a 5 y la diferencia absoluta alcanza 1.2e-12. Es cancelación numérica,
# no lógica: cualquier diferencia de lógica (tope, riesgo, stop) movería los lotes ≥ 1e-6.
TS_FIELDS = {"signal_time", "entry_time", "exit_time"}


# ---------------------------------------------------------------------------
# A. Por operación a ×1 / ×1.5 / ×2
# ---------------------------------------------------------------------------

def _trade_s(b: Barrier, spread: float):
    return dataclasses.replace(trade_spec(b), spread_pips=spread)


def _scaled_spec(b: Barrier, spread: float, mult: float):
    t = trade_spec(b)
    return dataclasses.replace(t, spread_pips=spread * mult, one_way_commission_per_lot=t.one_way_commission_per_lot * mult)


def impl_label_m(m: Market, s: Sample, mult: float) -> dict[str, Any]:
    sl = slice(s.i, s.i + s.barrier.horizon + 2)
    arr = LabelArrays(m.data["Open"].to_numpy(float)[sl], m.data["High"].to_numpy(float)[sl], m.data["Low"].to_numpy(float)[sl], m.data["Close"].to_numpy(float)[sl],
                      m.feats["atr"].to_numpy(float)[sl], np.r_[s.side, np.zeros(len(range(*sl.indices(m.n))) - 1)].astype(np.int8))
    trade = _trade_s(s.barrier, s.spread)
    costs = ExecutionCosts.from_config(trade, RiskConfig(), cost_multiplier=mult)
    label, _, xi, net, r = triple_barrier_kernel(arr, trade, costs, 0, 1)
    return {"net_pips": float(net[0]), "r_multiple": float(r[0]), "bars_held": int(xi[0]), "exit_idx": s.i + int(xi[0]), "cost_pips": costs.round_trip_cost_pips}


def impl_backtest_m(m: Market, s: Sample, mult: float) -> dict[str, Any] | None:
    sl = slice(s.i, s.i + s.barrier.horizon + 2)
    frame = m.data.iloc[sl].assign(atr=m.feats["atr"].iloc[sl], atr_volatility_ratio=m.feats["atr_volatility_ratio"].iloc[sl])
    sides = pd.Series(0, index=frame.index, dtype="int8")
    sides.iloc[0] = s.side
    bt = ForexBacktester(RiskConfig(), SessionConfig(enabled=False), _trade_s(s.barrier, s.spread), cost_multiplier=mult)
    trades, _ = bt.run(frame, pd.Series(1.0, index=frame.index), sides=sides, threshold=0.5)
    if trades.empty:
        return None
    t = trades.iloc[0].to_dict()
    t["exit_idx"] = s.i + int(t["bars_held"])
    return t


def impl_paper_m(m: Market, s: Sample, mult: float) -> dict[str, Any] | None:
    risk, trade = RiskConfig(), _scaled_spec(s.barrier, s.spread, mult)
    eng = PaperTradingEngine(risk, {"balance": CAPITAL, "equity": CAPITAL, "high_watermark": CAPITAL}, trade)
    rm = RiskManager(risk, trade, max_spread_pips=float("inf"))
    sp, raw = s.spread * mult, float(m.data["Open"].iloc[s.i + 1])
    entry = eng.fill_entry(s.side, raw, sp)
    dec = rm.build(s.side, entry, float(m.feats["atr"].iloc[s.i]), CAPITAL, CAPITAL, CAPITAL, 0.0, sp)
    ts_signal, ts_entry = m.index[s.i], m.index[s.i + 1]
    eng.open_position(s.side, ts_signal, entry, dec, sp, trade_id="x", entry_time=ts_entry, execution_time=ts_entry, entry_raw=raw, bar_delta=BAR)
    for j in range(s.i + 1, s.i + s.barrier.horizon + 2):
        closed = eng.close_from_candle(m.data.iloc[j], m.index[j])
        if closed:
            c = dict(closed[0])
            c["exit_idx"] = j
            c["direction"] = s.side
            return c
    return None


def alpha_tables(m: Market, barriers: tuple[Barrier, ...], spreads: tuple[float, ...]) -> dict[tuple[str, float], Any]:
    return {(b.key, sp): compute_outcomes(m, b, COST_MULTS, base_costs=ExecutionCosts.from_config(_trade_s(b, sp), RiskConfig())) for b in barriers for sp in spreads}


def trade_level(m: Market, samples: list[Sample]) -> tuple[pd.DataFrame, dict[str, int]]:
    arr = _arrays(m)
    tables = alpha_tables(m, AUDIT_BARRIERS, SPREADS)
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    per_mult: dict[str, int] = {}
    n_trades = 0
    missing = {"backtest": 0, "paper": 0}
    for mult in COST_MULTS:
        bad_mult = 0
        for s in samples:
            K = Contract(spread=s.spread, mult=mult)
            ref = ref_trade(arr, s.i, s.side, s.barrier, K, CAPITAL)
            ref["signal_time"], ref["entry_time"], ref["exit_time"] = m.index[s.i], m.index[s.i + 1], m.index[ref["exit_idx"]]
            ref["win"] = bool(ref["net_pips"] > 0)
            n_trades += 1
            o = tables[(s.barrier.key, s.spread)]
            row = 0 if s.side == 1 else 1
            impls: dict[str, dict[str, Any] | None] = {
                "label": impl_label_m(m, s, mult),
                "alpha": {"net_pips": float(o.net_pips[mult][row, s.i]), "r_multiple": float(o.r[mult][row, s.i]), "exit_idx": int(o.exit_by_mult[mult][row, s.i]),
                          "bars_held": int(o.exit_by_mult[mult][row, s.i] - s.i), "cost_pips": float(o.cost_r[s.i] * o.stop_pips[s.i] * mult)},
                "backtest": impl_backtest_m(m, s, mult),
                "paper": impl_paper_m(m, s, mult),
            }
            for name, d in impls.items():
                if d is None:
                    missing[name] += 1
                    continue
                f = dict(d)
                if name in ("backtest", "paper"):
                    f["reason"] = d["result"]                                       # backtest y paper traen sus propias marcas de tiempo: se comparan tal cual
                else:
                    f["exit_time"] = m.index[int(f["exit_idx"])]                    # etiqueta y alpha solo conocen el índice de salida
                    f["signal_time"], f["entry_time"] = m.index[s.i], m.index[s.i + 1]
                f["win"] = bool(f["net_pips"] > 0)
                if name == "backtest":
                    f["direction"] = int(f["direction"])
                for field, tol in {**SEQ_FIELDS, "win": 0}.items():
                    if field not in f or f[field] is None or (isinstance(f[field], float) and np.isnan(f[field])):
                        continue
                    if field == "reason" and name == "alpha":
                        continue
                    bad = _cmp(stats, name, field, [ref[field]], [f[field]], tol, timestamps=field in TS_FIELDS)
                    bad_mult += bad
        per_mult[f"x{mult:g}"] = bad_mult
    return _stats_df(stats), {**per_mult, "trades": n_trades, **{f"missing_{k}": v for k, v in missing.items()}}


# ---------------------------------------------------------------------------
# B. Secuencias reales: motor alpha ↔ ForexBacktester ↔ referencia secuencial
# ---------------------------------------------------------------------------

def signal_stream(m: Market, o: Any, density: float, seed: int, rows_mask: np.ndarray | None = None, side_mode: str = "both") -> tuple:
    rows = _eligible_rows(m, o, None, 0, m.n)
    if rows_mask is not None:
        rows = rows[rows_mask[rows]]
    rng = np.random.default_rng(seed)
    eL, eS = rng.normal(size=rows.size), rng.normal(size=rows.size)
    if side_mode == "long":
        eS = np.full(rows.size, -np.inf)
        delta = float(norm.ppf(1.0 - density))
    elif side_mode == "short":
        eL = np.full(rows.size, -np.inf)
        delta = float(norm.ppf(1.0 - density))
    else:
        delta = float(norm.ppf(np.sqrt(1.0 - density)))      # P(max(eL, eS) > delta) = densidad
    return rows, eL, eS, delta


def run_sequence_case(m: Market, o: Any, b: Barrier, stats: dict, label: str, group: str, mult: float = 1.0, density: float = 0.15, seed: int = 11,
                      session: tuple[int, int] | None = None, gate: float = 0.0, side_mode: str = "both", rows_mask: np.ndarray | None = None,
                      capital: float = CAPITAL, keep_trades: bool = False, ratio_patch: tuple[float, float] | None = None) -> dict[str, Any]:
    rows, eL, eS, delta = signal_stream(m, o, density, seed, rows_mask, side_mode)
    compare_alpha = ratio_patch is None
    if ratio_patch is not None:
        # El ratio de volatilidad pasa a ``value`` (NaN = desconocido; 0.5 = régimen de baja volatilidad) en una fracción de barras DESPUÉS de generar las señales:
        # ni el backtester ni la referencia deben operar esas barras. El motor alpha no se compara aquí (``exec_ok`` ya se calculó con el ratio original).
        frac, value = ratio_patch
        feats = m.feats.copy()
        ratio = feats["atr_volatility_ratio"].to_numpy(float).copy()
        ratio[np.random.default_rng(seed + 99).random(m.n) < frac] = value
        feats["atr_volatility_ratio"] = ratio
        m = Market(data=m.data, feats=feats, data_hashes=m.data_hashes, n=m.n, n_dev=m.n_dev, hold_start=m.hold_start, cut_time=m.cut_time, primary=m.primary)
    arr = _arrays(m)
    left = eL >= eS
    e = np.where(left, eL, eS)
    mask = (e > delta) & np.isfinite(e) & (o.stop_pips[rows] >= gate)         # la puerta de stop es un filtro de señal (solo alpha); no tiene equivalente en el backtester
    side_arr = np.zeros(m.n, dtype=np.int8)
    side_arr[rows[mask]] = np.where(left[mask], 1, -1).astype(np.int8)
    # motor alpha: sesión y puerta como en una candidata; el backtester recibe TODAS las señales y aplica su propia SessionConfig
    cand = Cand(gate, (float(session[0]), float(session[1])) if session else (0.0, 24.0), delta)
    sel = _select(rows, eL, eS, m, o, cand, mult)
    eng = _trade_arrays(rows, eL, eS, sel, o, mult)
    K = Contract(mult=mult, capital=capital)
    ref = ref_sequence(arr, side_arr, b, K, session)
    frame = m.data.assign(atr=m.feats["atr"], atr_volatility_ratio=m.feats["atr_volatility_ratio"])
    sess_cfg = SessionConfig(enabled=session is not None, start_hour_utc=session[0] if session else 0, end_hour_utc=session[1] if session else 24)
    bt = ForexBacktester(dataclasses.replace(RiskConfig(), initial_capital=capital), sess_cfg, trade_spec(b), cost_multiplier=mult)
    trades, eq_df = bt.run(frame, pd.Series(1.0, index=m.index), sides=pd.Series(side_arr, index=m.index), threshold=0.5)

    res: dict[str, Any] = {"group": group, "case": label, "barrier": b.key, "cost_mult": mult, "density": density, "session": f"{session[0]}-{session[1]}" if session else "24h",
                           "gate_pips": gate, "sides": side_mode, "capital": capital, "signals": int(mask.sum()), "trades_ref": len(ref), "trades_bt": len(trades),
                           "trades_alpha": int(len(eng["i"]))}
    # --- backtester ↔ referencia
    same_bt = len(ref) == len(trades) and (len(ref) == 0 or (np.array_equal(_ts_arr(m.index[ref["signal_idx"].to_numpy(int)]), _ts_arr(trades["signal_time"]))
                                                               and np.array_equal(ref["direction"].to_numpy(int), trades["direction"].to_numpy(int))))
    res["same_trades_bt"] = bool(same_bt)
    bad = 0
    if same_bt and len(ref):
        ref = ref.assign(signal_time=m.index[ref["signal_idx"].to_numpy(int)], entry_time=m.index[ref["entry_idx"].to_numpy(int)], exit_time=m.index[ref["exit_idx"].to_numpy(int)])
        bt_t = trades.rename(columns={"result": "reason"})
        for field, tol in SEQ_FIELDS.items():
            bad += _cmp(stats, "backtest", field, ref[field].to_numpy(), bt_t[field].to_numpy(), tol, timestamps=field in TS_FIELDS)
        bad += _cmp(stats, "backtest", "lot_capped", ref["lot_capped"].to_numpy(bool).astype(int), trades["lot_capped"].to_numpy(bool).astype(int), 0)
    res["field_mismatches_bt"] = bad if same_bt else -1
    eq_ref = equity_curve(ref, m.n, capital) if len(ref) else np.full(m.n, capital)
    eq_bt = eq_df["equity"].to_numpy(float)
    res["equity_max_abs_diff"] = float(np.max(np.abs(eq_ref - eq_bt)))
    res["final_equity_ref"], res["final_equity_bt"] = float(eq_ref[-1]), float(eq_bt[-1])
    (res["maxdd_usd_ref"], res["maxdd_pct_ref"]), (res["maxdd_usd_bt"], res["maxdd_pct_bt"]) = max_dd(eq_ref), max_dd(eq_bt)
    # --- motor alpha ↔ referencia (solo R: el motor no dimensiona lotes)
    same_alpha = len(eng["i"]) == len(ref) and (len(ref) == 0 or (np.array_equal(eng["i"], ref["signal_idx"].to_numpy(int)) and np.array_equal(eng["side"], ref["direction"].to_numpy(int))))
    res["same_trades_alpha"] = bool(same_alpha)
    rdiff = float("nan")
    if same_alpha and len(ref):
        r_alpha = eng[f"r{mult:g}"]
        bad_a = _cmp(stats, "alpha", "bars_held", ref["bars_held"].to_numpy(), eng["bars"], 0)
        bad_a += _cmp(stats, "alpha", "r_multiple", ref["r_multiple"].to_numpy(), r_alpha, 1e-9)
        bad_a += _cmp(stats, "alpha", "cost_pips", ref["cost_pips"].to_numpy(), eng["cost_r"] * ref["stop_pips"].to_numpy() * mult, 1e-9)
        rdiff = float(np.max(np.abs(r_alpha - ref["r_multiple"].to_numpy())))
        res["field_mismatches_alpha"] = bad_a
        res["cum_r_dd_alpha"], res["cum_r_dd_ref"] = cum_r_dd(r_alpha), cum_r_dd(ref["r_multiple"].to_numpy())
        res["dd_fixed_risk_pct_alpha_gate"] = 100.0 * max_drawdown_from_pnl(r_alpha * 100.0, CAPITAL)       # lo que miden las puertas del motor alpha (100 USD por R, sin interés compuesto)
    else:
        res["field_mismatches_alpha"] = -1
    res["alpha_r_max_abs_diff"] = rdiff
    res["dd_compounded_pct_bt"] = 100.0 * res["maxdd_pct_bt"]
    if len(trades):
        res["lot_capped_trades_bt"] = int(trades["lot_capped"].sum())
        res["mean_risk_ratio_bt"] = float(trades["risk_ratio"].mean())
        res["max_lots_bt"] = float(trades["lots"].max())
        res["bt_outside_session_blocked"] = int(bt.diagnostics["outside_session"])
    res["one_open_at_a_time"] = bool(len(ref) < 2 or np.all(ref["entry_idx"].to_numpy()[1:] > ref["exit_idx"].to_numpy()[:-1]))
    res["reentries_on_exit_bar"] = int(np.sum(ref["signal_idx"].to_numpy()[1:] == ref["exit_idx"].to_numpy()[:-1])) if len(ref) > 1 else 0
    alpha_ok = (not compare_alpha) or (same_alpha and (len(ref) == 0 or (rdiff < 1e-9 and res["field_mismatches_alpha"] == 0
                                                                           and abs(res["cum_r_dd_alpha"] - res["cum_r_dd_ref"]) < 1e-9)))
    res["alpha_compared"] = bool(compare_alpha)
    res["passed"] = bool(same_bt and bad == 0 and res["equity_max_abs_diff"] < 1e-6 and abs(res["maxdd_usd_ref"] - res["maxdd_usd_bt"]) < 1e-6 and alpha_ok)
    if keep_trades:
        res["_trades"] = trades
    return res


def sequence_catalogue(m: Market, quick: bool) -> list[dict[str, Any]]:
    atr = m.feats["atr"].to_numpy(float)
    q1, q2 = np.nanquantile(atr[np.isfinite(atr) & (atr > 0)], [1 / 3, 2 / 3])
    strata = {"ATR bajo": np.isfinite(atr) & (atr <= q1), "ATR medio": np.isfinite(atr) & (atr > q1) & (atr <= q2), "ATR alto": np.isfinite(atr) & (atr > q2)}
    cases: list[dict[str, Any]] = []
    barrs = (B8,) if quick else AUDIT_BARRIERS
    dens = (0.15,) if quick else (0.03, 0.15, 0.60)
    for b in barrs:
        for mult in COST_MULTS:
            for d in dens:
                cases.append(dict(b=b, label=f"{b.key} ×{mult:g} dens {d:.0%}", group="núcleo", mult=mult, density=d))
    for b in barrs:
        cases.append(dict(b=b, label=f"{b.key} reentradas inmediatas (99 % de barras)", group="consecutivas", mult=1.0, density=0.99))
    for name, mk in strata.items():
        for mult in COST_MULTS:
            cases.append(dict(b=B8, label=f"{name} ×{mult:g}", group="estrato ATR", mult=mult, density=0.15, rows_mask=mk))
    for sess in ((0, 7), (7, 12), (12, 16), (16, 24), (7, 16), (12, 13), (23, 24)):
        cases.append(dict(b=B8, label=f"sesión {sess[0]}–{sess[1]} h", group="sesión", mult=1.0, density=0.40, session=sess))
    cases.append(dict(b=B8, label="ratio de volatilidad NaN en el 5 % de las barras", group="filtro de volatilidad", mult=1.0, density=0.30, ratio_patch=(0.05, float("nan"))))
    cases.append(dict(b=B8, label="ratio de volatilidad 0.5 (< 0.90) en el 10 % de las barras", group="filtro de volatilidad", mult=1.0, density=0.30, ratio_patch=(0.10, 0.5)))
    for gate in (8.0, 12.0):
        for mult in COST_MULTS:
            cases.append(dict(b=B8, label=f"puerta stop ≥ {gate:g} pips ×{mult:g}", group="puerta de stop", mult=mult, density=0.30, gate=gate))
    for sm in ("long", "short"):
        for mult in (1.0, 1.5):
            cases.append(dict(b=B8, label=f"solo {sm.upper()} ×{mult:g}", group="lado", mult=mult, density=0.20, side_mode=sm))
    for cap in (10_000.0, 25_000.0, 50_000.0, 100_000.0, 250_000.0, 1_000_000.0):
        cases.append(dict(b=B8, label=f"capital {cap:,.0f} USD", group="tamaño", mult=1.0, density=0.15, capital=cap, keep_trades=True))
    return cases


# ---------------------------------------------------------------------------
# C. Riesgo teórico vs efectivo
# ---------------------------------------------------------------------------

STOP_BUCKETS = (0.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, np.inf)


def sizing_tables(results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, buckets = [], []
    for r in results:
        t = r.get("_trades")
        if r["group"] != "tamaño" or t is None or t.empty:
            continue
        diff = (t["effective_risk"] - t["planned_risk"]) / t["planned_risk"] * 100.0
        pnl_r = float((t["r_multiple"] * t["planned_risk"]).sum())
        rows.append({"capital_usd": r["capital"], "trades": len(t), "lot_capped_trades": int(t["lot_capped"].sum()), "capped_pct": 100.0 * float(t["lot_capped"].mean()),
                     "mean_diff_effective_vs_planned_pct": float(diff.mean()), "worst_diff_pct": float(diff.min()), "mean_r_multiple": float(t["r_multiple"].mean()),
                     "mean_r_planned": float(t["r_planned"].mean()), "pnl_usd": float(t["pnl"].sum()), "pnl_if_R_equalled_planned_risk": pnl_r,
                     "pnl_gap_pct": float(100.0 * (t["pnl"].sum() - pnl_r) / abs(pnl_r)) if pnl_r else float("nan"), "max_lots": float(t["lots"].max())})
        stop_pips = (t["entry"] - t["stop"]).abs() / PIP
        cut = pd.cut(stop_pips, list(STOP_BUCKETS), right=False)
        for iv, g in t.groupby(cut, observed=True):
            buckets.append({"capital_usd": r["capital"], "stop_pips": f"[{iv.left:g}, {iv.right:g})", "trades": len(g), "capped_pct": 100.0 * float(g["lot_capped"].mean()),
                            "mean_risk_ratio": float(g["risk_ratio"].mean()), "mean_diff_effective_vs_planned_pct": float(((g["effective_risk"] - g["planned_risk"]) / g["planned_risk"] * 100.0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(buckets)


# ---------------------------------------------------------------------------
# D. Órdenes pendientes
# ---------------------------------------------------------------------------

def pending_simulation(m: Market, samples: list[Sample], seed: int = 17) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Feed SIMULADO sobre señales reales (Open[t+1] histórico + deriva y retardo aleatorios): comprueba las reglas, no mide mercado.

    Devuelve (decisiones, invariantes, filas tipo ``execution_audit`` de la tolerancia de producción: ``EXECUTION`` de todas las órdenes y ``RECONCILED`` de las ejecutadas).
    """
    rng = np.random.default_rng(seed)
    risk = RiskConfig()
    rows, audit = [], []
    viol = {"filled_in_other_candle": 0, "filled_but_not_executed_candle": 0, "expiry_mismatch_vs_backtest_time_exit": 0, "filled_after_900s": 0, "filled_with_wrong_expiry_anchor": 0}
    info = {"nominal_expiry_earlier_than_bar_count_expiry_across_market_closure": 0}
    tolerances = (("ventana 30 s (producción)", ExecutionTolerance()), ("ventana 5000 s (aísla la regla de la vela)", ExecutionTolerance(5000.0, 50.0, 50.0)))
    for k, s in enumerate(samples):
        expected = m.index[s.i + 1]
        u = rng.random()
        delay = float(rng.uniform(0.2, 20) if u < 0.70 else rng.uniform(20, 120) if u < 0.85 else rng.uniform(120, 899) if u < 0.95 else rng.uniform(900, 1500))
        spread = float(rng.choice([0.4, 0.8, 1.2, 2.0, 3.5]))
        drift = float(rng.normal(0.0, 0.4))
        open_hist = float(m.data["Open"].iloc[s.i + 1])
        mid = open_hist + s.side * drift * PIP
        qt = expected + pd.Timedelta(seconds=delay)
        quote = Quote(mid - spread * PIP / 2, mid + spread * PIP / 2, qt)
        order = PendingOrder(f"o{k}", "EURUSD", "M15", m.index[s.i].isoformat(), expected.isoformat(), s.side, float(m.data["Close"].iloc[s.i]), float(m.feats["atr"].iloc[s.i]), 0.6)
        for ti, (tol_name, tol) in enumerate(tolerances):
            d = evaluate_quote(order, quote, tol, qt, PIP)
            rows.append({"tolerance": tol_name, "status": d.status, "reason": d.reason, "delay_s": delay, "executed_candle": d.executed_candle, "planned_candle": expected.isoformat()})
            fill = None
            if d.status == FILLED:
                eng = PaperTradingEngine(risk, {"balance": CAPITAL, "equity": CAPITAL, "high_watermark": CAPITAL}, trade_spec(s.barrier))
                fill = fill_price(order, d, eng.costs_for(d.spread_pips))
                dec = RiskManager(risk, trade_spec(s.barrier), max_spread_pips=float("inf")).build(s.side, fill, order.atr, CAPITAL, CAPITAL, CAPITAL, 0.0, d.spread_pips)
                pos = eng.open_position(s.side, m.index[s.i], fill, dec, d.spread_pips, trade_id=order.order_id, entry_time=pd.Timestamp(d.executed_candle),
                                        execution_time=pd.Timestamp(d.quote_time), entry_raw=d.raw_entry, bar_delta=BAR)
                if d.executed_candle != expected.isoformat():
                    viol["filled_in_other_candle"] += 1
                if pos["entry_time"] != pd.Timestamp(d.executed_candle).isoformat():
                    viol["filled_but_not_executed_candle"] += 1
                if delay >= 900:
                    viol["filled_after_900s"] += 1
                horizon = s.barrier.horizon
                nominal = pd.Timestamp(pos["expiry_time"])
                if s.i + horizon < m.n and nominal != m.index[s.i + horizon]:
                    # La salida TIME se decide CONTANDO velas cerradas (backtest y motor paper); ``expiry_time`` es la hora nominal de calendario. Solo pueden
                    # diferir si el horizonte atraviesa un cierre de mercado (fin de semana/festivo): eso es informativo; cualquier otra diferencia es una violación.
                    if m.index[s.i + horizon] - m.index[s.i + 1] != (horizon - 1) * BAR:
                        info["nominal_expiry_earlier_than_bar_count_expiry_across_market_closure"] += 1
                    else:
                        viol["expiry_mismatch_vs_backtest_time_exit"] += 1
                if nominal != pd.Timestamp(d.executed_candle) + (horizon - 1) * BAR:
                    viol["filled_with_wrong_expiry_anchor"] += 1
            if ti == 0:                                                         # tolerancia de producción → tabla tipo execution_audit.csv
                rec = execution_record(order, d, "EXECUTION", fill, 0.8)
                audit.append(rec)
                if d.status == FILLED:
                    audit.append(reconcile_execution(rec, open_hist, s.side, 0.8, PIP))
    sim = pd.DataFrame(rows)
    audit_df = pd.DataFrame(audit)
    summary = {"orders": len(samples), "violations": viol, "informational": info, "all_invariants_hold": all(v == 0 for v in viol.values()),
               "filled_production": int(((sim["tolerance"] == tolerances[0][0]) & (sim["status"] == FILLED)).sum()),
               "filled_wide_window": int(((sim["tolerance"] == tolerances[1][0]) & (sim["status"] == FILLED)).sum()),
               "cancelled_later_candle_wide_window": int(((sim["tolerance"] == tolerances[1][0]) & (sim["reason"] == "quote_in_later_candle")).sum())}
    return sim, summary, audit_df


# ---------------------------------------------------------------------------
# E. Selección anidada
# ---------------------------------------------------------------------------

def _truncate(m: Market, n: int) -> Market:
    return Market(data=m.data.iloc[:n].copy(), feats=m.feats.iloc[:n].copy(), data_hashes=m.data_hashes, n=n, n_dev=n, hold_start=n, cut_time=m.index[n - 1], primary=m.primary[:n].copy())


def _perturb_from(m: Market, start: int, seed: int) -> Market:
    """Copia del mercado con TODO lo posterior a ``start`` (precios y variables) sustituido por ruido: lo que el pasado no debería ver."""
    rng = np.random.default_rng(seed)
    data, feats = m.data.copy(), m.feats.copy()
    for col in ("Open", "High", "Low", "Close"):
        data.iloc[start:, data.columns.get_loc(col)] = data[col].to_numpy(float)[start:] * (1.0 + 0.01 * rng.normal(size=m.n - start))
    num = feats.select_dtypes("number").columns
    block = feats[num].astype(float)                       # float explícito: sin conversiones silenciosas de enteros
    block.iloc[start:, :] = rng.normal(size=(m.n - start, len(num)))
    feats[num] = block
    primary = m.primary.copy()
    primary[start:] = rng.integers(-1, 2, size=m.n - start)
    return Market(data=data, feats=feats, data_hashes=m.data_hashes, n=m.n, n_dev=m.n_dev, hold_start=m.hold_start, cut_time=m.cut_time, primary=primary)


def _num(x: Any) -> float | None:
    return round(float(x), 12) if x is not None and np.isfinite(float(x)) else None          # NaN ≠ NaN: se normaliza para poder comparar corridas idénticas


def _verdict_key(v: dict[str, Any]) -> tuple:
    return tuple((r["family"], bool(r["keep"]), _num(r["auc_all"]), _num(r["auc_minus"]), _num(r.get("dir_auc_all")), _num(r.get("best_only_auc"))) for r in v["verdicts"])


def _same(a: Any, b: Any) -> bool:
    """Igualdad exacta de estructuras de números/diccionarios tratando NaN == NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return a == b


MIN_NESTED_ROWS = 30_000     # ``leg_d1_sma_50`` necesita 4 105 barras de calentamiento: con menos, el train interno de la ablación queda sin filas finitas


def nested_no_leakage_check(m: Market, n_rows: int = MIN_NESTED_ROWS, n_folds: int = 2, seed: int = 5) -> dict[str, Any]:
    """Prueba empírica: cambiar los datos posteriores al train de un fold NO altera lo que ese fold decide con su train (y sí altera lo posterior)."""
    from .alpha_features import family_columns
    from .alpha_research import Spec, _activation_cfg, fset_families, nested_family_selection, run_fold

    n_rows = min(n_rows, m.n_dev)
    mt = _truncate(m, n_rows)
    out: dict[str, Any] = {"n_rows": n_rows, "n_folds": n_folds}
    t0 = time.perf_counter()
    base = nested_family_selection(mt, n_folds)
    first = min(base)
    cut = base[first]["train_end"]
    pert = nested_family_selection(_perturb_from(mt, cut, seed), n_folds)
    out["family_selection_fold1_identical"] = bool(base[first]["kept"] == pert[first]["kept"] and base[first]["dropped"] == pert[first]["dropped"]
                                                    and _verdict_key(base[first]) == _verdict_key(pert[first]) and base[first]["inner"] == pert[first]["inner"])
    later = [k for k in base if k != first]
    out["family_selection_later_fold_changes_when_future_perturbed"] = bool(any(_verdict_key(base[k]) != _verdict_key(pert[k]) for k in later)) if later else None
    out["fold1_train_end"], out["kept_fold1"] = int(cut), base[first]["kept"]
    out["seconds_family_selection"] = round(time.perf_counter() - t0, 1)
    # predictor: normalización y escala solo con train; elección de candidata solo con validation
    b = Barrier(8, 1.5, 1.0)
    folds = make_bar_folds(mt.n_dev, b.horizon, n_folds)
    f = folds[0]
    cols = family_columns(mt.feats.columns, fset_families("core", []))
    act = _activation_cfg()
    specs = (Spec(b, "clf", "logreg", "core"), Spec(b, "rule", "mom16", "none"))

    def fit(mk: Market, spec: Spec) -> dict[str, Any]:
        o = compute_outcomes(mk, b)
        X = mk.feats[cols].to_numpy(np.float64) if spec.fset != "none" else None
        return run_fold(spec, mk, o, X, cols if X is not None else [], f, act, keep_predictor=True)

    checks: dict[str, bool] = {}
    for spec in specs:
        r0 = fit(mt, spec)
        p0 = r0["predictor"]
        # (1) perturbar validación+test: lo ajustado SOLO con train (escala, normalización, coeficientes) no puede cambiar
        r1 = fit(_perturb_from(mt, f.val[0], seed + 1), spec)
        p1 = r1["predictor"]
        if spec.family == "rule":
            checks[f"{spec.model}: escala (desviación típica de train) idéntica al perturbar validación+test"] = bool(p0.scale == p1.scale)
        else:
            s0, s1 = p0.fitted["logreg:L"][0].named_steps["standardscaler"], p1.fitted["logreg:L"][0].named_steps["standardscaler"]
            m0, m1 = p0.fitted["logreg:L"][0].named_steps["logisticregression"], p1.fitted["logreg:L"][0].named_steps["logisticregression"]
            checks["logreg: media y escala del StandardScaler idénticas al perturbar validación+test"] = bool(np.array_equal(s0.mean_, s1.mean_) and np.array_equal(s0.scale_, s1.scale_))
            checks["logreg: coeficientes entrenados idénticos al perturbar validación+test"] = bool(np.array_equal(m0.coef_, m1.coef_))
        # (2) perturbar solo test: lo que se elige con validation (candidata y sus estadísticos) no puede cambiar
        r2 = fit(_perturb_from(mt, f.test[0], seed + 2), spec)
        checks[f"{spec.model}: candidata y estadísticos de validación idénticos al perturbar solo test"] = bool(
            r0["accepted"] == r2["accepted"] and _same(r0["candidate"], r2["candidate"]) and _same(r0["val"], r2["val"]) and _same(r0["closest_lcb"], r2["closest_lcb"]))
    out["checks"] = checks
    out["predictor_and_selection_checks_all_pass"] = bool(all(checks.values()))
    out["passed"] = bool(out["family_selection_fold1_identical"] and out["predictor_and_selection_checks_all_pass"]
                         and (out["family_selection_later_fold_changes_when_future_perturbed"] in (True, None)))
    return out


def nested_stability(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Estabilidad de la selección por fold a partir de ``nested_selection.json`` (familias elegidas con el train de cada fold)."""
    sel = json.loads(path.read_text(encoding="utf-8-sig"))
    folds = sorted(sel, key=int)
    fams = sorted({v["family"] for k in folds for v in sel[k]["verdicts"]})
    rows = []
    for fam in fams:
        kept = [fam in sel[k]["kept"] for k in folds]
        timing = [next(v for v in sel[k]["verdicts"] if v["family"] == fam)["timing_keep"] for k in folds]
        direction = [next(v for v in sel[k]["verdicts"] if v["family"] == fam)["direction_keep"] for k in folds]
        delta = [float(next(v for v in sel[k]["verdicts"] if v["family"] == fam)["delta_auc_if_removed"]) for k in folds]
        rows.append({"family": fam, **{f"kept_fold{k}": kp for k, kp in zip(folds, kept)}, "kept_in_folds": int(sum(kept)), "of_folds": len(folds),
                     "timing_keep_folds": int(sum(timing)), "direction_keep_folds": int(sum(direction)), "mean_delta_auc_if_removed": float(np.mean(delta)),
                     "sd_delta_auc_if_removed": float(np.std(delta, ddof=1)) if len(delta) > 1 else float("nan")})
    by_family = pd.DataFrame(rows)
    pair = []
    for a, b in zip(folds[:-1], folds[1:]):
        A, B = set(sel[a]["kept"]), set(sel[b]["kept"])
        pair.append({"fold_a": a, "fold_b": b, "kept_a": ",".join(sorted(A)) or "—", "kept_b": ",".join(sorted(B)) or "—",
                     "jaccard": float(len(A & B) / len(A | B)) if (A | B) else float("nan")})
    by_fold = pd.DataFrame(pair)
    summary = {"folds": len(folds), "never_kept": by_family.loc[by_family["kept_in_folds"] == 0, "family"].tolist(),
               "always_kept": by_family.loc[by_family["kept_in_folds"] == len(folds), "family"].tolist(),
               "mean_consecutive_jaccard": float(by_fold["jaccard"].mean()) if len(by_fold) else float("nan"),
               "direction_keep_any": bool(by_family["direction_keep_folds"].sum() > 0)}
    return by_family, by_fold, summary


def nested_code_contract() -> pd.DataFrame:
    """Qué se ajusta con qué datos (verificado en el código y por las pruebas empíricas de arriba)."""
    rows = [
        ("Familias de variables (selección)", "ablación en [0, 70 % del train) → [70 % + purga, fin del train − embargo)", "solo train del fold", "nested_family_selection", "perturbación posterior al train: idéntica"),
        ("Universo y exclusión de niveles de precio", "build_universe(m, slice(0, train_end − embargo))", "solo train del fold", "nested_family_selection", "idem"),
        ("Normalización (StandardScaler)", "make_pipeline(StandardScaler(), …).fit(Xtr)", "solo train", "fit_predictor", "media/escala idénticas al perturbar val+test"),
        ("Escala de las reglas / tabla horaria", "np.nanstd(señal en train) · t-stat por hora con train", "solo train", "fit_predictor", "escala idéntica al perturbar val+test"),
        ("Imputación", "no hay: ``_eligible_rows`` descarta filas con cualquier valor no finito (sin estadísticos entre filas)", "no aplica (cero fuga por construcción)", "_eligible_rows", "—"),
        ("Filtro de deriva (PSI)", "no se usa para elegir: ``signal_audit.drift_table`` es un diagnóstico de variables SIN etiquetas", "no interviene en la selección", "signal_audit", "ver test de contrato de código"),
        ("Calibración (Platt) y tasa base", "Platt(p_val, y_val)", "solo validation", "fit_predictor", "—"),
        ("Elección de umbral/sesión/puerta", "choose_candidate sobre validation", "solo validation", "choose_candidate", "candidata idéntica al perturbar solo test"),
        ("Medición en test", "rows_te solo si hay candidata; una vez por (experimento, fold)", "test, una vez", "run_fold", "×1.5/×2 re-ejecutan el calendario de la MISMA candidata, sin reelegir"),
        ("Holdout", "no se lee: ``--keep-sealed``", "nunca", "alpha_research.run", "0 filas leídas"),
    ]
    return pd.DataFrame(rows, columns=["componente", "cómo", "datos que usa", "dónde", "evidencia"])


# ---------------------------------------------------------------------------
# Ejecución y documento
# ---------------------------------------------------------------------------

def _md(df: pd.DataFrame, cols: list[str] | None = None, nd: int = 4) -> str:
    cols = cols or list(df.columns)
    if df.empty:
        return "_(sin filas)_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"

    def f(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v)
    return head + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def run(out_dir: Path, quick: bool = False, skip_nested: bool = False, seed: int = 11) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    m = dev_market(load_market())
    print(f"[{time.perf_counter() - t0:.0f}s] mercado de desarrollo: {m.n} barras", flush=True)
    assert abs(trade_spec(B8).min_volatility_ratio - MIN_VOL_RATIO) < 1e-12, "el contrato de volatilidad mínima cambió: actualizar MIN_VOL_RATIO"

    per_side, pool = (30, 300) if quick else (300, 4000)
    samples, sample_df = sample_signals(m, per_side, pool, seed)
    tl_df, tl_sum = trade_level(m, samples)
    print(f"[{time.perf_counter() - t0:.0f}s] A por operación: {tl_sum['trades']} liquidaciones, discrepancias {int(tl_df['n_mismatch'].sum())}", flush=True)

    stats: dict[tuple[str, str], dict[str, Any]] = {}
    outcomes: dict[str, Any] = {}
    results = []
    for k, c in enumerate(sequence_catalogue(m, quick)):
        b = c.pop("b")
        if b.key not in outcomes:
            outcomes[b.key] = compute_outcomes(m, b)
        results.append(run_sequence_case(m, outcomes[b.key], b, stats, seed=seed + k, **c))
        if k % 10 == 0:
            print(f"[{time.perf_counter() - t0:.0f}s] B secuencias: caso {k + 1}", flush=True)
    cases_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    seq_df = _stats_df(stats)
    size_df, bucket_df = sizing_tables(results)
    print(f"[{time.perf_counter() - t0:.0f}s] B secuencias: {len(cases_df)} casos, {int(cases_df['passed'].sum())} aprobados", flush=True)

    sim_df, sim_sum, audit_df = pending_simulation(m, samples[: 400 if quick else 2000])
    daily_df, hour_df = daily_open_vs_fill(audit_df), spread_by_hour(audit_df)
    print(f"[{time.perf_counter() - t0:.0f}s] D órdenes pendientes: {sim_sum}", flush=True)

    nested: dict[str, Any] = {"skipped": True}
    stab_f, stab_p, stab_s = pd.DataFrame(), pd.DataFrame(), {}
    latest =json.loads((PROJECT_ROOT / "reports" / "ALPHA_NESTED_LATEST.json").read_text(encoding="utf-8-sig")) if (PROJECT_ROOT / "reports" / "ALPHA_NESTED_LATEST.json").exists() else None
    if latest and (PROJECT_ROOT / latest["path"] / "nested_selection.json").exists():
        stab_f, stab_p, stab_s = nested_stability(PROJECT_ROOT / latest["path"] / "nested_selection.json")
        stab_s["source_run"] = latest["run_id"]
    if not skip_nested:
        try:
            nested = nested_no_leakage_check(m, n_rows=MIN_NESTED_ROWS)
        except Exception as exc:                                       # un fallo de la prueba no debe perder el resto de la auditoría: queda registrado como NO aprobada
            nested = {"skipped": False, "passed": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "n_rows": MIN_NESTED_ROWS, "n_folds": 2, "checks": {},
                      "fold1_train_end": 0, "kept_fold1": [], "seconds_family_selection": 0.0, "family_selection_fold1_identical": False,
                      "family_selection_later_fold_changes_when_future_perturbed": None}
        print(f"[{time.perf_counter() - t0:.0f}s] E selección anidada: {nested}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tl_df.to_csv(out_dir / "trade_level_differences.csv", index=False)
    seq_df.to_csv(out_dir / "sequence_differences.csv", index=False)
    cases_df.to_csv(out_dir / "sequence_cases.csv", index=False)
    size_df.to_csv(out_dir / "sizing_by_capital.csv", index=False)
    bucket_df.to_csv(out_dir / "sizing_by_stop_bucket.csv", index=False)
    sim_df.to_csv(out_dir / "pending_simulation.csv", index=False)
    daily_df.to_csv(out_dir / "pending_daily_open_vs_fill_SIMULATED.csv", index=False)
    hour_df.to_csv(out_dir / "pending_spread_by_hour_SIMULATED.csv", index=False)
    if len(stab_f):
        stab_f.to_csv(out_dir / "nested_stability_by_family.csv", index=False)
        stab_p.to_csv(out_dir / "nested_stability_by_fold.csv", index=False)
    sample_df.to_csv(out_dir / "sample_signals.csv", index=False)
    n_cmp = int(tl_df["n_compared"].sum() + seq_df["n_compared"].sum())
    n_bad = int(tl_df["n_mismatch"].sum() + seq_df["n_mismatch"].sum())
    res = {"run_id": out_dir.name, "quick": quick, "seed": seed, "dev_bars": int(m.n), "holdout_rows_read": 0,
           "trade_level": {**tl_sum, "field_comparisons": int(tl_df["n_compared"].sum()), "mismatches": int(tl_df["n_mismatch"].sum())},
           "sequence": {"cases": int(len(cases_df)), "passed": int(cases_df["passed"].sum()), "trades_bt": int(cases_df["trades_bt"].sum()),
                        "signals": int(cases_df["signals"].sum()), "field_comparisons": int(seq_df["n_compared"].sum()), "mismatches": int(seq_df["n_mismatch"].sum()),
                        "max_equity_abs_diff_usd": float(cases_df["equity_max_abs_diff"].max())},
           "pending": sim_sum, "nested": nested, "nested_stability": stab_s, "total_field_comparisons": n_cmp, "total_mismatches": n_bad,
           "sizing": size_df.to_dict("records"), "runtime_seconds": round(time.perf_counter() - t0, 1)}
    res["parity_v2_passed"] = bool(n_bad == 0 and cases_df["passed"].all() and sim_sum["all_invariants_hold"] and (nested.get("skipped") or nested.get("passed")))
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "PARITY_V2_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": f"reports/parity_v2/{out_dir.name}", "parity_v2_passed": res["parity_v2_passed"]}), encoding="utf-8")
    write_markdown(res, tl_df, seq_df, cases_df, size_df, bucket_df, sim_df, daily_df, hour_df, stab_f, stab_p, PROJECT_ROOT / "docs" / "AUDITORIA_PARIDAD_V2.md")
    return res


def write_markdown(res: dict[str, Any], tl_df: pd.DataFrame, seq_df: pd.DataFrame, cases_df: pd.DataFrame, size_df: pd.DataFrame, bucket_df: pd.DataFrame,
                   sim_df: pd.DataFrame, daily_df: pd.DataFrame, hour_df: pd.DataFrame, stab_f: pd.DataFrame, stab_p: pd.DataFrame, path: Path) -> None:
    tl, sq, pend, nest = res["trade_level"], res["sequence"], res["pending"], res["nested"]
    sim_summary = (sim_df.groupby(["tolerance", "status", "reason"]).size().rename("n").reset_index() if len(sim_df) else pd.DataFrame())
    by_group = cases_df.groupby("group").agg(casos=("case", "count"), señales=("signals", "sum"), operaciones_bt=("trades_bt", "sum"), aprobados=("passed", "sum"),
                                              max_dif_equity_usd=("equity_max_abs_diff", "max"), max_dif_r_alpha=("alpha_r_max_abs_diff", "max")).reset_index()
    seq_by_impl = seq_df.groupby(["impl", "field"], as_index=False).agg(n_compared=("n_compared", "sum"), n_mismatch=("n_mismatch", "sum"), max_abs_diff=("max_abs_diff", "max"), tolerance=("tolerance", "max"))
    dd = cases_df[cases_df["dd_fixed_risk_pct_alpha_gate"].notna()][["case", "cost_mult", "maxdd_usd_ref", "maxdd_usd_bt", "maxdd_pct_ref", "maxdd_pct_bt", "cum_r_dd_alpha", "cum_r_dd_ref",
                                                                      "dd_fixed_risk_pct_alpha_gate", "dd_compounded_pct_bt"]].head(14)
    L = [
        "# Auditoría de paridad V2 (secuencias, costes ×1/×1.5/×2, tamaño real de posición, órdenes pendientes, selección anidada)", "",
        f"> Generado por `python -m ml_trading_pipeline.execution_parity_v2` (corrida `{res['run_id']}`, semilla {res['seed']}{', modo rápido' if res['quick'] else ''}). "
        "Solo lee barras de **desarrollo**; el holdout sellado no se abre (0 filas leídas). Complementa `docs/AUDITORIA_PARIDAD_EJECUCION.md` (V1).", "",
        "## 1. Veredicto", "",
        f"* **Por operación (×1, ×1.5, ×2):** {tl['trades']:,} liquidaciones reales × 4 implementaciones (etiqueta, motor alpha, backtester, paper) contra la referencia independiente: "
        f"{tl['field_comparisons']:,} comparaciones de campo, **{tl['mismatches']} discrepancias** (por multiplicador: ×1 {tl['x1']}, ×1.5 {tl['x1.5']}, ×2 {tl['x2']}).",
        f"* **Por secuencia:** {sq['cases']} casos ({sq['signals']:,} señales, {sq['trades_bt']:,} operaciones) — **{sq['passed']}/{sq['cases']} aprobados**; {sq['field_comparisons']:,} comparaciones "
        f"de campo y {sq['mismatches']} discrepancias; diferencia máxima de la curva de equity {sq['max_equity_abs_diff_usd']:.2e} USD.",
        f"* **Órdenes pendientes:** invariantes de la vela efectiva {'**se cumplen**' if pend['all_invariants_hold'] else '**FALLAN**'} en {pend['orders']:,} órdenes simuladas sobre señales reales "
        f"(violaciones: {pend['violations']}).",
        f"* **Selección anidada:** {'prueba empírica de ausencia de fuga **superada**' if nest.get('passed') else ('no ejecutada en esta corrida' if nest.get('skipped') else '**FALLÓ**')}.",
        f"* **Resultado global:** **{'APROBADA' if res['parity_v2_passed'] else 'NO APROBADA'}**.", "",
        "### Qué cambió en el código por esta auditoría", "",
        "1. `pending_orders.evaluate_quote` calcula la vela **efectivamente ejecutada** (`executed_candle`) y cancela (`quote_in_later_candle`) cualquier fill que no caiga en `t+1`, "
        "aunque la ventana de tolerancia fuera mayor que una vela. `live._process_pending` fija `entry_time` y, con él, `expiry_time` desde esa vela, no desde la prevista. "
        "Antes, con una ventana ≥ 900 s, un fill de la vela `t+2` se habría registrado como entrada de `t+1` y la expiración TIME habría salido una vela antes de lo debido.",
        "2. `execution_audit.csv` guarda `executed_candle` y `candle_matches_plan`; `execution_monitor` agrega la comparación diaria Open[t+1] histórico vs fill observado, el spread por hora y el coste observado vs asumido.",
        "3. `ForexBacktester` dejaba operar barras con ratio de volatilidad **NaN** (`NaN < 0.90` es falso) mientras que el motor alpha (`exec_ok`) y la referencia las excluyen; "
        "ahora un ratio desconocido bloquea la entrada (`not ratio >= mínimo`). Solo afecta a las 154 primeras barras (calentamiento: 99 con ATR válido) y no cambia ningún resultado anterior, "
        "pero era una inconsistencia real entre motores; el caso «datos faltantes» lo verifica.",
        "4. Se añaden las pruebas `tests/test_pending_effective_candle.py` y `tests/test_parity_v2.py`.", "",
        "## 2. Qué añade V2 respecto a V1", "",
        "| aspecto | V1 | V2 |", "|---|---|---|",
        "| costes | ×1 contra la referencia; ×1.5/×2 solo motor ↔ backtester en R | ×1/×1.5/×2 contra la referencia independiente, en R, pips y USD |",
        "| unidad | operación aislada y secuencias en R | además lotes, USD, comisión, riesgo planeado/efectivo, curva de equity y drawdown |",
        "| secuencias | motor ↔ backtester (mismas operaciones y R) | referencia secuencial independiente que decide también la posición única y reentradas; sesión, puerta de stop, estratos de ATR, LONG/SHORT |",
        "| ejecución live | capa pendiente con tolerancias | vela efectivamente ejecutada, expiración desde ella y comparación diaria |",
        "| selección anidada | solo documentada | prueba de perturbación del futuro + estabilidad por fold |", "",
        "## 3. Paridad por operación a ×1, ×1.5 y ×2", "",
        "Muestra estratificada (barrera × lado × tercil de ATR × sesión × causa de salida, con empates TP/SL en la misma barra) y spreads 0.3/0.8/1.5/3.0 pips asignados cíclicamente; "
        "cada operación se liquida a los tres multiplicadores (que escalan spread, slippage y comisión).", "",
        _md(tl_df), "",
        "## 4. Paridad por secuencia (un solo trade abierto)", "",
        "Cada caso genera una secuencia de señales sobre barras reales de desarrollo; se compara el motor alpha (`_select` + `_trade_arrays`, solo R) y `ForexBacktester` con una referencia "
        "**secuencial** escrita aparte (decide la posición única y la reentrada en la barra de salida, dimensiona lotes con la equity del momento y lleva la curva de equity).", "",
        _md(by_group), "",
        "Campos comparados (agregados sobre todos los casos):", "", _md(seq_by_impl), "",
        "Sin discrepancias en: marcas de tiempo de señal/entrada/salida, dirección, entrada y salida (cruda y rellenada), SL/TP, motivo de salida, barras sostenidas, coste en pips y en USD, "
        "comisión, R, PnL, lotes, riesgo planeado y efectivo; la curva de equity y el drawdown máximo del backtester coinciden con la referencia."
        if sq["mismatches"] == 0 else "**Hay discrepancias**: ver `sequence_cases.csv` y `sequence_differences.csv`.", "",
        "### Casos", "", _md(cases_df[["group", "case", "cost_mult", "session", "signals", "trades_ref", "trades_bt", "trades_alpha", "reentries_on_exit_bar", "equity_max_abs_diff", "alpha_r_max_abs_diff", "passed"]]), "",
        "## 5. Drawdown: puerta del motor alpha vs curva compuesta del backtester", "",
        "El motor alpha mide el drawdown con `max_drawdown_from_pnl(R × 100 USD, 10 000)` (riesgo fijo por operación, sin interés compuesto); el backtester dimensiona con la equity del momento. "
        "Ambos coinciden en el drawdown **en R acumulado** (`cum_r_dd_*`); en % de equity son medidas distintas y se reportan las dos. Una estrategia con expectativa negativa "
        "reduce el riesgo en USD al perder, así que el drawdown compuesto es menor que el de riesgo fijo; con expectativa positiva ocurre lo contrario.", "",
        _md(dd), "",
        "## 6. Riesgo teórico vs efectivo (`max_lot_size`)", "",
        "`lots = min(equity · 1 % / (stop_pips · 10), 5)`. Cuando el tope actúa, el riesgo **efectivo** es menor que el **planeado** y `r_multiple = net_pips / stop_pips` ya no equivale a "
        "`PnL / riesgo planeado` (sí a `PnL / riesgo efectivo`). Misma secuencia de señales (barrera h8 TP1.5/SL1, densidad 15 %, ×1) con distinto capital:", "",
        _md(size_df), "",
        "Por tamaño del stop (qué operaciones recorta el tope):", "", _md(bucket_df), "",
        "Lectura: con 10 000 USD el tope no actúa (el stop mínimo observado es ≈ 3 pips y el tope exige stops < 2 pips); a medida que crece la equity el tope recorta primero los stops "
        "cortos y el riesgo efectivo medio queda por debajo del 1 %. **Una expectativa en R no es una expectativa en USD con equity alta**: el PnL real queda por debajo de `R × riesgo planeado` en la "
        "columna `pnl_gap_pct` (con expectativa negativa, el tope reduce la pérdida; con positiva, reduciría la ganancia). Las puertas del motor alpha miden R y drawdown con riesgo fijo; "
        "cualquier cifra en USD de una estrategia candidata debe calcularse con `ForexBacktester` y la equity real de la cuenta.", "",
        "## 7. Órdenes pendientes (backtest ↔ live)", "",
        "| requisito | evidencia | estado |", "|---|---|---|",
        "| La señal nace al cierre de `t`; la referencia es el primer quote válido de `t+1` con bid/ask/mid/spread | `PendingOrder` + `evaluate_quote` → `FillDecision(raw_entry=mid, bid, ask, spread_pips, quote_time, delay)` | ✅ |",
        "| La expiración se calcula desde la vela efectivamente ejecutada | `executed_candle` → `entry_time` → `expiry_time = entry + (horizonte − 1) · vela`; coincide con la barra de salida TIME del backtest en todas las órdenes simuladas | ✅ (nuevo) |",
        "| Nunca registrar como `t+1` una entrada ejecutada antes o después | quote anterior a `t+1` → WAIT/`stale_quote_no_new_bar_quote`; quote de una vela posterior → `quote_in_later_candle` | ✅ (nuevo) |",
        "| Cancelar si no hay quote válido | `no_valid_quote_in_window` | ✅ (V1) |",
        "| Comparación diaria Open[t+1] histórico vs fill observado, en pips | `reconcile_execution` por orden + `execution_monitor.daily_open_vs_fill` | ✅ herramienta; **0 fills observados** |",
        "| Spread observado por hora y coste observado vs asumido | `execution_monitor.spread_by_hour` / `observed_vs_assumed` | ✅ herramienta; sin datos |", "",
        "Simulación sobre señales reales (feed **simulado**: Open[t+1] histórico + deriva N(0, 0.4 pip), spread ∈ {0.4, 0.8, 1.2, 2.0, 3.5} y retardo del primer quote entre 0.2 y 1 500 s):", "",
        _md(sim_summary), "",
        f"Invariantes: {pend['violations']} (todas deben ser 0). Órdenes ejecutadas con la ventana de producción (30 s): {pend['filled_production']:,}; con la ventana de 5 000 s: "
        f"{pend['filled_wide_window']:,}, y {pend['cancelled_later_candle_wide_window']:,} canceladas por `quote_in_later_candle` (con la regla antigua se habrían registrado como `t+1`).", "",
        f"Informativo: {pend['informational']}. La salida TIME se decide **contando velas cerradas** (backtest y motor paper idénticos); `expiry_time` es la hora **nominal** de calendario "
        "(`vela de entrada + (horizonte − 1) · vela`). Solo difieren cuando el horizonte atraviesa un cierre de mercado (fin de semana): la hora nominal cae antes que la vela real de salida. "
        "No altera ningún resultado, pero `expiry_time` no debe leerse como hora de cierre garantizada.", "",
        "**Datos observados:** no existe ningún `execution_audit.csv` (el sistema live no ha ejecutado órdenes pendientes en una cuenta demo). Las tablas diarias y por hora siguen vacías hasta que haya "
        "fills reales; los valores de abajo proceden del feed simulado y **solo demuestran la herramienta**, no el mercado.", "",
        "Comparación diaria Open[t+1] histórico vs fill (feed simulado; 10 primeros días):", "", _md(daily_df.head(10)), "",
        "Spread por hora UTC de la vela de entrada (feed simulado):", "", _md(hour_df), "",
        "## 8. Selección anidada", "",
        _md(nested_code_contract()), "",
    ]
    if nest.get("skipped"):
        L += ["_La prueba de perturbación no se ejecutó en esta corrida (`--skip-nested`)._", ""]
    else:
        L += [f"**Prueba de perturbación** ({nest['n_rows']:,} barras, {nest['n_folds']} folds, {nest['seconds_family_selection']} s): se sustituyen por ruido todos los precios y variables "
              f"posteriores al train del fold 1 (barra {nest['fold1_train_end']:,}). Familias elegidas en el fold 1: {nest['kept_fold1'] or 'ninguna'}.", "",
              f"* Selección de familias del fold 1 idéntica: **{nest['family_selection_fold1_identical']}** (control positivo: la de los folds posteriores cambia → "
              f"{nest['family_selection_later_fold_changes_when_future_perturbed']}).", ""]
        L += [f"* {k}: **{v}**" for k, v in nest["checks"].items()]
        L += [""]
    if len(stab_f):
        stab_s = res["nested_stability"]
        L += [f"**Estabilidad por fold** (selección de la corrida `{stab_s.get('source_run', '—')}`, familias elegidas solo con el train de cada fold):", "", _md(stab_f), "", _md(stab_p), "",
              f"Nunca elegidas: {stab_s['never_kept'] or '—'}; siempre elegidas: {stab_s['always_kept'] or '—'}; Jaccard medio entre folds consecutivos: {stab_s['mean_consecutive_jaccard']:.2f}; "
              f"alguna familia con ganancia direccional (`direction_keep`): {stab_s['direction_keep_any']}. Una selección que cambia casi por completo de un fold a otro indica que "
              "las familias no tienen un efecto estable: es coherente con el resultado ABSTAIN de la etapa 3 y avisa de que elegir variables con todo el desarrollo habría sobreajustado.", ""]
    L += ["## 9. Limitaciones", "",
          "* Sin ticks no se puede comprobar la evaluación intrabarra de la vela de entrada (el fill ocurre segundos después de su apertura y la vela se evalúa entera).",
          "* La puerta de stop mínimo (`Cand.gate`) solo existe en el motor alpha; si alguna candidata la usara habría que añadirla al `RiskManager` antes de operar en paper.",
          "* `ForexBacktester(enforce_risk_limits=False)` por defecto: las pérdidas diarias/drawdown máximo de `RiskManager` solo actúan en live; esta auditoría las deja fuera a propósito.",
          "* El alpha admite sesiones con horas fraccionarias; el backtester solo horas enteras (todas las sesiones pre-registradas son enteras).",
          "* Los multiplicadores de coste escalan spread, slippage y comisión por igual; no modelan un spread que cambie con la hora (eso lo mide `execution_monitor` cuando haya fills).", "",
          "## 10. Reproducir", "", "```bash", "python -m ml_trading_pipeline.execution_parity_v2", "python -m pytest tests/test_parity_v2.py tests/test_pending_effective_candle.py -q", "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-nested", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "parity_v2" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    res = run(out, quick=a.quick, skip_nested=a.skip_nested)
    print(json.dumps({k: res[k] for k in ("run_id", "total_field_comparisons", "total_mismatches", "parity_v2_passed", "runtime_seconds")}, indent=1))
    return 0 if res["parity_v2_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
