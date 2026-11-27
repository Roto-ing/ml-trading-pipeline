# Este archivo: revisa cuanto cuestan las operaciones (spread, comision) segun hora y volatilidad.
"""Auditoría de costes y datos de EUR/USD M15 (Fase 2).

Qué se puede y qué NO se puede medir con las fuentes disponibles (todo queda registrado, nada se inventa):

* **Medible exactamente:** el coste del contrato en unidades de riesgo (R) por hora/día/sesión/volatilidad (``round_trip_cost_pips / stop_pips``);
  la sensibilidad a modelos de coste (``fixed``, ``empirical_by_session``, ``empirical_by_volatility``, ``worst_case``); el efecto de resolver el
  empate TP/SL de una vela M15 con barras M5; y la diferencia entre el contrato (disparo con mid, relleno con ±spread/2) y un disparo con bid/ask.
* **Medible solo si la cuenta lo expone:** spread real por tick (MT5 ``copy_ticks_range``), comisión, swap, deslizamiento. En la cuenta demo *Zero* el
  histórico de ticks es corto y con bid == ask (spread ≈ 0) y el campo ``spread`` de las velas exportadas es 0: **no hay evidencia empírica utilizable**
  de spread/slippage de un entorno real. El contrato fijo de 0.8 pip + 7 USD/lote se mantiene como primario y los modelos empíricos se marcan como
  ``evidence = none`` cuando no tienen muestra suficiente.

``python -m ml_trading_pipeline.cost_audit [--no-mt5]`` escribe ``reports/costs/<id>/`` y ``docs/AUDITORIA_COSTES_Y_DATOS.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alpha_data import MANIFEST_PATH, RAW_DIR, Barrier, Market, Outcomes, compute_outcomes, load_market, trade_spec
from .alpha_research import non_overlap
from .config import RiskConfig
from .data_sources import load_utc
from .execution import ExecutionCosts
from .execution_parity_audit import PIP, COMM_RT, PIP_VALUE, SESSIONS, dev_market, _session_of
from .multiple_testing import block_bootstrap_ci

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMISSION_PIPS = COMM_RT / PIP_VALUE
CONTRACT_SPREAD = 0.8
BARRIERS = (Barrier(8, 1.5, 1.0), Barrier(16, 2.0, 2.0), Barrier(3, 1.0, 1.0))
ROLLOVER_HOURS = (21, 22)       # liquidez mínima / spread máximo habitual: solo se usa en el estrés ``worst_case`` (supuesto, no medición)
MIN_TICKS_FOR_EVIDENCE = 2_000      # por celda (sesión o tercil de volatilidad); por debajo el modelo empírico degrada al contrato


# ---------------------------------------------------------------------------
# Modelos de coste
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """Spread (pips) por barra según la sesión y/o el tercil de volatilidad. La comisión es siempre la del contrato (7 USD/lote RT)."""

    name: str
    by_session: dict[str, float] = field(default_factory=dict)
    by_vol_tercile: tuple[float, float, float] | None = None
    rollover_spread: float | None = None
    evidence: str = "contract"     # contract | measured | none | assumption
    note: str = ""

    def spread_vector(self, m: Market) -> np.ndarray:
        n = m.n
        hours = m.index.hour.to_numpy()
        if self.by_vol_tercile is not None:
            atr = m.feats["atr"].to_numpy(float)
            q1, q2 = np.nanquantile(atr[: m.n_dev], [1 / 3, 2 / 3])
            sp = np.where(atr <= q1, self.by_vol_tercile[0], np.where(atr <= q2, self.by_vol_tercile[1], self.by_vol_tercile[2])).astype(float)
        elif self.by_session:
            sp = np.array([self.by_session[_session_of(int(h))] for h in range(24)])[hours]
        else:
            sp = np.full(n, CONTRACT_SPREAD)
        if self.rollover_spread is not None:
            sp = np.where(np.isin(hours, ROLLOVER_HOURS), np.maximum(sp, self.rollover_spread), sp)
        return sp

    def levels(self, m: Market) -> np.ndarray:
        return np.unique(np.round(self.spread_vector(m), 6))


def build_cost_models(tick_summary: dict[str, Any] | None) -> list[CostModel]:
    """Los cuatro modelos pedidos. Los empíricos usan SOLO medición MT5; sin muestra suficiente degradan al contrato y lo declaran."""
    sess = [name for _, _, name in SESSIONS]
    models = [CostModel("fixed", {s: CONTRACT_SPREAD for s in sess}, evidence="contract", note="0.8 pip fijo (contrato primario)")]
    measured = (tick_summary or {}).get("by_session", {})
    by_hour = {r["hour"]: r for r in (tick_summary or {}).get("by_hour", [])}
    roll = [by_hour[h] for h in ROLLOVER_HOURS if h in by_hour]
    roll_ticks = sum(r["n_ticks"] for r in roll)
    roll_mean = float(sum(r["mean"] * r["n_ticks"] for r in roll) / roll_ticks) if roll_ticks else None
    ok = {s: measured.get(s, {}) for s in sess if measured.get(s, {}).get("n_ticks", 0) >= MIN_TICKS_FOR_EVIDENCE}
    if len(ok) == len(sess) and roll_ticks >= 500:
        # El coste esperado por operación es la MEDIA del spread (la mediana es 0 casi todo el día y esconde el rollover).
        models.append(CostModel("empirical_by_session", {s: float(ok[s]["mean"]) for s in sess}, rollover_spread=roll_mean, evidence="measured",
                                note="media de spread por tick MT5 (demo Zero) por sesión + media medida en 21–22 UTC; es una SENSIBILIDAD, no sustituye al contrato"))
    else:
        models.append(CostModel("empirical_by_session", {s: CONTRACT_SPREAD for s in sess}, evidence="none",
                                note="sin ticks suficientes por sesión en la cuenta demo: degrada al contrato (0.8 pip)"))
    vol = (tick_summary or {}).get("by_vol_tercile")
    if vol and all(v.get("n_ticks", 0) >= MIN_TICKS_FOR_EVIDENCE for v in vol):
        models.append(CostModel("empirical_by_volatility", by_vol_tercile=tuple(float(v["mean"]) for v in vol), evidence="measured",
                                note="media de spread por tercil de ATR (ticks MT5, ATR de la última vela cerrada)"))
    else:
        models.append(CostModel("empirical_by_volatility", by_vol_tercile=(CONTRACT_SPREAD,) * 3, evidence="none",
                                note="sin ticks suficientes por tercil de volatilidad: degrada al contrato (0.8 pip)"))
    p99_s = {s: float(measured.get(s, {}).get("p99", 0.0)) for s in sess}
    p99_roll = max([float(by_hour[h]["p99"]) for h in ROLLOVER_HOURS if h in by_hour] or [0.0])
    models.append(CostModel("worst_case", {s: max(2 * CONTRACT_SPREAD, p99_s[s]) for s in sess}, rollover_spread=max(4 * CONTRACT_SPREAD, p99_roll),
                            evidence="assumption", note="estrés SUPUESTO: max(2×0.8, p99 medido) por sesión y max(4×0.8, p99 medido) en 21–22 UTC; no es una medición del coste esperado"))
    return models


def compose_outcomes(tables: dict[float, Outcomes], spread_per_bar: np.ndarray, key_round: int = 6) -> Outcomes:
    """Une resultados por barra de varios niveles de spread: cada barra toma el nivel de su modelo (el kernel usa un spread por operación)."""
    keys = sorted(tables)
    lvl = np.round(spread_per_bar, key_round)
    base = tables[keys[0]]
    mults = list(base.r)
    out_r = {mm: np.full_like(base.r[mm], np.nan) for mm in mults}
    out_n = {mm: np.full_like(base.net_pips[mm], np.nan) for mm in mults}
    out_x = {mm: np.full_like(base.exit_by_mult[mm], -1) for mm in mults}
    cost_r = np.full_like(base.cost_r, np.nan)
    for k in keys:
        sel = lvl == round(k, key_round)
        if not sel.any():
            continue
        t = tables[k]
        for mm in mults:
            out_r[mm][:, sel], out_n[mm][:, sel], out_x[mm][:, sel] = t.r[mm][:, sel], t.net_pips[mm][:, sel], t.exit_by_mult[mm][:, sel]
        cost_r[sel] = t.cost_r[sel]
    return Outcomes(base.barrier, out_r, out_n, out_x[1.0], cost_r, base.stop_pips, base.exec_ok, out_x)


def outcomes_for_model(m: Market, b: Barrier, model: CostModel, mults: tuple[float, ...] = (1.0, 1.5)) -> Outcomes:
    sp = model.spread_vector(m)
    tables = {}
    for lv in model.levels(m):
        costs = ExecutionCosts.from_config(dataclasses.replace(trade_spec(b), spread_pips=float(lv)), RiskConfig())
        tables[float(lv)] = compute_outcomes(m, b, mults, base_costs=costs)
    return compose_outcomes(tables, sp)


# ---------------------------------------------------------------------------
# Baselines bajo cada modelo
# ---------------------------------------------------------------------------

def baseline_signals(m: Market, seed: int = 5) -> dict[str, np.ndarray]:
    close = m.data["Close"].to_numpy(float)
    mom = np.zeros(m.n)
    mom[16:] = np.sign(close[16:] - close[:-16])
    rng = np.random.default_rng(seed)
    return {"siempre_LONG": np.ones(m.n, np.int8), "siempre_SHORT": -np.ones(m.n, np.int8),
            "aleatorio_50_50": rng.choice(np.array([-1, 1], np.int8), size=m.n), "primaria_actual": m.primary.astype(np.int8),
            "momentum_16": mom.astype(np.int8)}


def run_baseline(o: Outcomes, signal: np.ndarray, mult: float = 1.0) -> dict[str, float]:
    rows = np.flatnonzero((signal != 0) & o.exec_ok & np.isfinite(o.r[mult][0]) & np.isfinite(o.r[mult][1]))
    if rows.size == 0:
        return {"n": 0, "mean_r": float("nan")}
    side = np.where(signal[rows] > 0, 0, 1)
    ex = (o.exit_by_mult[mult] if mult in (o.exit_by_mult or {}) else o.exit_idx)
    keep = non_overlap(rows, ex[side, rows])
    r = o.r[mult][side[keep], rows[keep]]
    return {"n": int(r.size), "mean_r": float(r.mean()), "pct_positive": float((r > 0).mean())}


def baselines_under_models(m: Market, models: list[CostModel], barriers: tuple[Barrier, ...] = BARRIERS) -> pd.DataFrame:
    sigs = baseline_signals(m)
    rows = []
    for b in barriers:
        for model in models:
            o = outcomes_for_model(m, b, model)
            for name, s in sigs.items():
                for mult in (1.0, 1.5):
                    res = run_baseline(o, s, mult)
                    rows.append({"barrier": b.key, "model": model.name, "evidence": model.evidence, "baseline": name, "cost_mult": mult, **res,
                                 "mean_cost_r": float(np.nanmean(o.cost_r[o.exec_ok]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Coste del contrato en R por hora / día / sesión / volatilidad
# ---------------------------------------------------------------------------

def cost_in_r_profile(m: Market, b: Barrier = BARRIERS[0], spread: float = CONTRACT_SPREAD) -> dict[str, pd.DataFrame]:
    atr = m.feats["atr"].to_numpy(float)
    ok = np.isfinite(atr) & (atr > 0) & (m.feats["atr_volatility_ratio"].to_numpy(float) >= 0.90)
    stop = atr * b.sl / PIP
    cost_pips = spread + COMMISSION_PIPS
    df = pd.DataFrame({"hour": m.index.hour, "weekday": m.index.dayofweek, "stop_pips": stop, "cost_r": cost_pips / np.where(stop > 0, stop, np.nan),
                       "atr_tercile": pd.qcut(pd.Series(atr)[ok], 3, labels=["baja", "media", "alta"]).reindex(range(m.n)).to_numpy()})
    df["session"] = [_session_of(h) for h in df["hour"]]
    df = df[ok]
    def agg(g):
        return g.agg(n=("cost_r", "size"), stop_pips_median=("stop_pips", "median"), cost_r_mean=("cost_r", "mean"), cost_r_p90=("cost_r", lambda x: x.quantile(.9)),
                     break_even_win_rate_1to1=("cost_r", lambda x: 0.5 * (1 + x.mean()))).reset_index()
    return {"hour": agg(df.groupby("hour")), "weekday": agg(df.groupby("weekday")), "session": agg(df.groupby("session")), "volatility": agg(df.groupby("atr_tercile", observed=True))}


# ---------------------------------------------------------------------------
# Contrato (disparo con mid) vs disparo con bid/ask
# ---------------------------------------------------------------------------

def vector_net_pips(m: Market, b: Barrier, side: int, spread: float, mode: str, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Resultado neto (pips) de abrir ``side`` en cada barra de ``rows``. mode='contract': disparo contra mid, relleno de salida ±spread/2.
    mode='quote': el SL/TP se dispara contra bid (LONG) / ask (SHORT) y se rellena al precio de la barrera; TIME sale al Close ∓ spread/2.
    Devuelve (net_pips, exit_code) con código 1=TP, −1=SL, 0=TIME."""
    o, h, lo, c = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = m.feats["atr"].to_numpy(float)
    n = m.n
    idx = np.arange(n - b.horizon - 2) if rows is None else rows[rows + b.horizon + 1 < n]
    half = spread / 2.0 * PIP
    entry = o[idx + 1] + side * half
    stop, tp = entry - side * atr[idx] * b.sl, entry + side * atr[idx] * b.tp
    alive = np.ones(idx.size, bool)
    exit_px = np.full(idx.size, np.nan)
    code = np.zeros(idx.size)
    for k in range(b.horizon):
        j = idx + 1 + k
        hl, hh = lo[j], h[j]
        if mode == "contract":
            sl_hit = (hl <= stop) if side == 1 else (hh >= stop)
            tp_hit = (hh >= tp) if side == 1 else (hl <= tp)
            sl_px, tp_px = stop - side * half, tp - side * half
        else:
            sl_hit = (hl - half <= stop) if side == 1 else (hh + half >= stop)
            tp_hit = (hh - half >= tp) if side == 1 else (hl + half <= tp)
            sl_px, tp_px = stop, tp
        hit_sl = alive & sl_hit
        hit_tp = alive & ~sl_hit & tp_hit
        exit_px[hit_sl], code[hit_sl] = sl_px[hit_sl], -1
        exit_px[hit_tp], code[hit_tp] = tp_px[hit_tp], 1
        alive &= ~(hit_sl | hit_tp)
    timed = alive
    exit_px[timed] = c[idx[timed] + b.horizon] - side * half
    net = side * (exit_px - entry) / PIP - COMMISSION_PIPS
    full_net = np.full(n, np.nan)
    full_code = np.full(n, np.nan)
    full_net[idx], full_code[idx] = net, code
    return full_net, full_code


def contract_vs_quote(m: Market, b: Barrier, spreads: tuple[float, ...] = (0.3, 0.8, 1.5)) -> pd.DataFrame:
    atr = m.feats["atr"].to_numpy(float)
    ok = np.isfinite(atr) & (atr > 0) & (m.feats["atr_volatility_ratio"].to_numpy(float) >= 0.90)
    rows = []
    for sp in spreads:
        for side in (1, -1):
            nc, cc = vector_net_pips(m, b, side, sp, "contract")
            nq, cq = vector_net_pips(m, b, side, sp, "quote")
            sel = ok & np.isfinite(nc) & np.isfinite(nq)
            stop = atr[sel] * b.sl / PIP
            rows.append({"barrier": b.key, "spread": sp, "side": side, "n": int(sel.sum()), "mean_net_pips_contract": float(nc[sel].mean()),
                         "mean_net_pips_quote_aware": float(nq[sel].mean()), "delta_pips_quote_minus_contract": float((nq[sel] - nc[sel]).mean()),
                         "delta_R": float(((nq[sel] - nc[sel]) / stop).mean()), "pct_tp_contract": float((cc[sel] == 1).mean() * 100),
                         "pct_tp_quote": float((cq[sel] == 1).mean() * 100), "pct_sl_contract": float((cc[sel] == -1).mean() * 100),
                         "pct_sl_quote": float((cq[sel] == -1).mean() * 100)})
    return pd.DataFrame(rows)


def verify_vector_matches_kernel(m: Market, b: Barrier, spread: float = CONTRACT_SPREAD, n_check: int = 20_000) -> dict[str, float]:
    """El vector 'contract' tiene que reproducir ``compute_outcomes`` (si no, la comparación con 'quote' no vale)."""
    costs = ExecutionCosts.from_config(dataclasses.replace(trade_spec(b), spread_pips=spread), RiskConfig())
    o = compute_outcomes(m, b, (1.0,), base_costs=costs)
    out = {}
    for row, side in enumerate((1, -1)):
        net, _ = vector_net_pips(m, b, side, spread, "contract")
        ref = o.net_pips[1.0][row]
        sel = np.isfinite(net) & np.isfinite(ref)
        out[f"max_abs_diff_side{side}"] = float(np.max(np.abs(net[sel] - ref[sel])))
    return out


# ---------------------------------------------------------------------------
# Ambigüedad intrabar TP/SL (M15) resuelta con M5
# ---------------------------------------------------------------------------

def intrabar_ambiguity(m: Market, b: Barrier, spread: float = CONTRACT_SPREAD) -> dict[str, Any]:
    """Operaciones LONG/SHORT de la ventana con M5 cuyo recorrido M15 tiene TP y SL tocados en la MISMA vela M15 antes de cualquier otra salida."""
    try:
        m5 = load_utc(RAW_DIR / "eurusd_m5_mt5.csv", interval="M5")
    except Exception as exc:       # noqa: BLE001 — la auditoría sigue sin M5 pero lo declara
        return {"available": False, "reason": repr(exc)}
    o, h, lo, c = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = m.feats["atr"].to_numpy(float)
    half = spread / 2.0 * PIP
    m5h, m5l = m5["High"].reindex(m.index.union(m5.index)), m5["Low"].reindex(m.index.union(m5.index))
    t0 = max(m5.index[0], m.index[0])
    window = np.flatnonzero((m.index >= t0) & (np.arange(m.n) + b.horizon + 2 < m.n))
    ok = np.isfinite(atr[window]) & (atr[window] > 0) & (m.feats["atr_volatility_ratio"].to_numpy(float)[window] >= 0.90)
    window = window[ok]
    res: dict[str, Any] = {"available": True, "m5_first": str(m5.index[0]), "window_signals": int(window.size), "per_side": {}}
    m5h_arr, m5l_arr = m5["High"], m5["Low"]
    for side in (1, -1):
        entry = o[window + 1] + side * half
        stop, tp = entry - side * atr[window] * b.sl, entry + side * atr[window] * b.tp
        tie_k = np.full(window.size, -1)
        first_exit_sl_first_pnl = np.full(window.size, np.nan)
        alive = np.ones(window.size, bool)
        for k in range(b.horizon):
            j = window + 1 + k
            sl_hit = (lo[j] <= stop) if side == 1 else (h[j] >= stop)
            tp_hit = (h[j] >= tp) if side == 1 else (lo[j] <= tp)
            tie = alive & sl_hit & tp_hit
            tie_k[tie] = k
            alive &= ~(sl_hit | tp_hit)
        ties = np.flatnonzero(tie_k >= 0)
        stats = {"n_signals": int(window.size), "n_ties": int(ties.size), "pct_ties": float(100 * ties.size / max(window.size, 1))}
        tp_first = sl_first_m5 = unresolved = no_m5 = 0
        d_net = []
        for t in ties:
            j = window[t] + 1 + tie_k[t]
            start = m.index[j]
            subs = [start + pd.Timedelta(minutes=5 * q) for q in range(3)]
            if not all(s in m5.index for s in subs):
                no_m5 += 1
                continue
            verdict = None
            for s in subs:
                sh, sl_ = float(m5h_arr.loc[s]), float(m5l_arr.loc[s])
                hs, ht = ((sl_ <= stop[t]), (sh >= tp[t])) if side == 1 else ((sh >= stop[t]), (sl_ <= tp[t]))
                if hs and ht:
                    verdict = "unresolved"
                    break
                if hs or ht:
                    verdict = "SL" if hs else "TP"
                    break
            if verdict is None or verdict == "unresolved":
                unresolved += 1
            elif verdict == "TP":
                tp_first += 1
                gross_sl = -(abs(entry[t] - stop[t]) / PIP) - spread / 2.0       # contrato: SL-first
                gross_tp = abs(tp[t] - entry[t]) / PIP - spread / 2.0
                d_net.append(gross_tp - gross_sl)
            else:
                sl_first_m5 += 1
        resolved = tp_first + sl_first_m5
        stats.update(resolved_with_m5=int(resolved), m5_says_tp_first=int(tp_first), m5_says_sl_first=int(sl_first_m5), m5_unresolved=int(unresolved), no_m5_bars=int(no_m5),
                     pct_tp_first_of_resolved=float(100 * tp_first / resolved) if resolved else float("nan"),
                     mean_pips_gain_if_tp_first=float(np.mean(d_net)) if d_net else float("nan"),
                     mean_pips_effect_over_all_signals=float(np.sum(d_net) / window.size) if window.size else float("nan"))
        res["per_side"][str(side)] = stats
    return res


# ---------------------------------------------------------------------------
# Sondeo MT5 (opcional): cuenta, símbolo y ticks
# ---------------------------------------------------------------------------

def probe_mt5(symbol: str = "EURUSDz", n_days: int = 40, minutes_per_hour: int = 3, seed: int = 3) -> dict[str, Any]:
    """Spread por tick por hora/día/sesión/volatilidad desde el terminal demo, más metadatos de cuenta/símbolo (sin login ni nombre)."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return {"available": False, "reason": "paquete MetaTrader5 no instalado"}
    if not mt5.initialize():
        return {"available": False, "reason": f"terminal no inicializa: {mt5.last_error()}"}
    try:
        mt5.symbol_select(symbol, True)
        info, acc = mt5.symbol_info(symbol), mt5.account_info()
        meta: dict[str, Any] = {"symbol": symbol}
        if info is not None:
            keys = ("digits", "point", "spread", "spread_float", "trade_contract_size", "swap_long", "swap_short", "swap_mode", "trade_stops_level",
                    "trade_freeze_level", "trade_calc_mode", "trade_exemode", "volume_min", "volume_max", "volume_step", "currency_profit", "path")
            meta["symbol_info"] = {k: getattr(info, k, None) for k in keys}
        if acc is not None:
            meta["account"] = {"trade_mode": acc.trade_mode, "leverage": acc.leverage, "currency": acc.currency, "company": acc.company,
                               "margin_mode": acc.margin_mode, "trade_allowed": acc.trade_allowed, "commission_blocked": getattr(acc, "commission_blocked", None)}
        import datetime as dt
        now = dt.datetime.now(dt.timezone.utc)
        rng = np.random.default_rng(seed)
        days = [(now - dt.timedelta(days=int(d))).replace(hour=0, minute=0, second=0, microsecond=0) for d in rng.choice(np.arange(3, 700), size=n_days * 2, replace=False)]
        days = [d for d in days if d.weekday() < 5][:n_days]
        frames, first_tick = [], None
        for d in sorted(days):
            for hr in range(24):
                a = d.replace(hour=hr, minute=int(rng.integers(0, 60 - minutes_per_hour)))
                tk = mt5.copy_ticks_range(symbol, a, a + dt.timedelta(minutes=minutes_per_hour), mt5.COPY_TICKS_ALL)
                if tk is None or len(tk) == 0:
                    continue
                f = pd.DataFrame(tk)[["time_msc", "bid", "ask"]]
                f = f[(f.bid > 0) & (f.ask > 0)]
                if len(f):
                    first_tick = f.time_msc.min() if first_tick is None else min(first_tick, f.time_msc.min())
                    frames.append(f.assign(spread=(f.ask - f.bid) / PIP, ts=pd.to_datetime(f.time_msc, unit="ms", utc=True))[["ts", "spread"]])
        if not frames:
            return {"available": True, "meta": meta, "n_ticks": 0, "reason": "el terminal no devolvió ticks históricos en ninguna ventana muestreada"}
        t = pd.concat(frames, ignore_index=True)
        t["hour"], t["weekday"] = t.ts.dt.hour, t.ts.dt.dayofweek
        t["session"] = [_session_of(h) for h in t.hour]
        def q(g):
            return g.agg(n_ticks=("spread", "size"), mean=("spread", "mean"), median=("spread", "median"), p90=("spread", lambda x: x.quantile(.9)),
                         p99=("spread", lambda x: x.quantile(.99)), max=("spread", "max"), frac_gt_0=("spread", lambda x: float((x > 0).mean())))
        by_hour, by_day, by_sess = q(t.groupby("hour")).reset_index(), q(t.groupby("weekday")).reset_index(), q(t.groupby("session")).reset_index()
        return {"available": True, "meta": meta, "n_ticks": int(len(t)), "first_tick_in_samples": str(pd.to_datetime(first_tick, unit="ms", utc=True)),
                "days_sampled": len(days), "overall": q(t.assign(g=1).groupby("g")).iloc[0].to_dict(),
                "by_hour": by_hour.to_dict("records"), "by_weekday": by_day.to_dict("records"),
                "by_session": {r["session"]: {k: v for k, v in r.items() if k != "session"} for r in by_sess.to_dict("records")},
                "by_vol_tercile": None, "_ticks": t[["ts", "spread"]],
                "note": "spread por tick (pips) en ventanas aleatorias de 3 min por hora; la cuenta demo no garantiza representatividad de una cuenta real"}
    finally:
        mt5.shutdown()


def spread_by_vol_tercile(m: Market, ticks: pd.DataFrame, n_dev: int | None = None) -> list[dict[str, float]]:
    """Spread por tick según el tercil de ATR de la última vela CERRADA antes del tick (causal; terciles del desarrollo)."""
    atr = m.feats["atr"].reset_index(drop=True)
    q1, q2 = np.nanquantile(atr.iloc[: (n_dev or m.n_dev)], [1 / 3, 2 / 3])
    pos = m.index.searchsorted(ticks["ts"].dt.floor("15min"), side="left") - 1      # barra anterior a la que contiene el tick
    ok = (pos >= 0) & (pos < m.n)
    a = atr.to_numpy(float)[np.clip(pos, 0, m.n - 1)]
    terc = np.where(a <= q1, 0, np.where(a <= q2, 1, 2))
    out = []
    for k in range(3):
        s = ticks["spread"].to_numpy(float)[ok & (terc == k) & np.isfinite(a)]
        out.append({"tercile": k, "n_ticks": int(s.size), "median": float(np.median(s)) if s.size else float("nan"),
                    "p99": float(np.quantile(s, 0.99)) if s.size else float("nan"), "mean": float(s.mean()) if s.size else float("nan")})
    return out


# ---------------------------------------------------------------------------
# Orquestación y documento
# ---------------------------------------------------------------------------

def data_registry() -> pd.DataFrame:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
    return pd.DataFrame([{"file": k, "symbol": v.get("broker_symbol"), "tf": v.get("timeframe"), "rows": v.get("rows"), "first": v.get("first_timestamp"),
                          "last": v.get("last_timestamp"), "sha256": v.get("sha256", "")[:16], "gaps_weekend": v.get("audit", {}).get("weekend_gaps"),
                          "gaps_intraweek": v.get("audit", {}).get("unexpected_intraweek_gaps"), "spread_field_nonzero": v.get("audit", {}).get("spread_field_nonzero", "n/d")}
                         for k, v in man.items()])


def run(out_dir: Path, use_mt5: bool = True, quick: bool = False) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    m_full = load_market()
    m = dev_market(m_full)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_mt5(n_days=8 if quick else 40) if use_mt5 else {"available": False, "reason": "--no-mt5"}
    ticks = probe.pop("_ticks", None)
    if ticks is not None and len(ticks):
        # Los ticks de la cuenta demo caen casi todos DESPUÉS del corte del desarrollo: se usan SOLO para medir coste (spread por tercil de ATR,
        # con los terciles fijados en desarrollo), nunca para evaluar ni seleccionar estrategias.
        probe["by_vol_tercile"] = spread_by_vol_tercile(m_full, ticks, m.n_dev)
    tick_summary = probe if probe.get("n_ticks", 0) else None
    (out_dir / "mt5_probe.json").write_text(json.dumps(probe, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"[{time.perf_counter() - t0:.0f}s] sondeo MT5: {probe.get('n_ticks', 0)} ticks", flush=True)
    models = build_cost_models(tick_summary)
    prof = cost_in_r_profile(m)
    for k, v in prof.items():
        v.to_csv(out_dir / f"cost_in_r_by_{k}.csv", index=False)
    base = baselines_under_models(m, models, BARRIERS[:1] if quick else BARRIERS)
    base.to_csv(out_dir / "baselines_by_cost_model.csv", index=False)
    print(f"[{time.perf_counter() - t0:.0f}s] baselines por modelo listos", flush=True)
    cq = pd.concat([contract_vs_quote(m, b) for b in (BARRIERS[:1] if quick else BARRIERS)], ignore_index=True)
    cq.to_csv(out_dir / "contract_vs_quote_aware.csv", index=False)
    chk = verify_vector_matches_kernel(m, BARRIERS[0])
    intr = {b.key: intrabar_ambiguity(m, b) for b in (BARRIERS[:1] if quick else BARRIERS)}
    (out_dir / "intrabar_ambiguity.json").write_text(json.dumps(intr, indent=1, default=str), encoding="utf-8")
    reg = data_registry()
    reg.to_csv(out_dir / "data_registry.csv", index=False)
    res = {"run_id": out_dir.name, "mt5": {k: probe.get(k) for k in ("available", "n_ticks", "reason", "first_tick_in_samples", "overall", "note")},
           "meta": probe.get("meta"), "models": [dataclasses.asdict(x) for x in models], "vector_vs_kernel": chk, "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "COSTS_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    write_markdown(res, probe, models, prof, base, cq, intr, reg, PROJECT_ROOT / "docs" / "AUDITORIA_COSTES_Y_DATOS.md")
    return res


def _md(df: pd.DataFrame, cols: list[str] | None = None, nd: int = 4) -> str:
    cols = cols or list(df.columns)
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(res, probe, models, prof, base, cq, intr, reg, path: Path) -> None:
    L = ["# Auditoría de costes y datos (EUR/USD M15)", "",
         f"> Generado por `python -m ml_trading_pipeline.cost_audit` (corrida `{res['run_id']}`). Solo barras de desarrollo; holdout sellado.", "",
         "## 1. Qué hay y qué no hay", "",
         "| Dato | Disponible | Evidencia |", "|---|---|---|",
         f"| Spread por vela (`<SPREAD>` del export M15/M5) | sí, pero **todo 0** | inutilizable |",
         f"| Ticks históricos bid/ask (MT5 demo Zero) | {'sí' if probe.get('n_ticks') else 'no'} | {probe.get('n_ticks', 0):,} ticks muestreados; "
         f"primer tick muestreado {probe.get('first_tick_in_samples', 'n/d')} |",
         "| Comisión por lote | declarada (7 USD RT) | no verificable en la cuenta demo (el terminal no la expone) |",
         "| Swap | `swap_long/short` en `symbol_info` | irrelevante: retención ≤ 24 barras (6 h) |",
         "| Deslizamiento observado | ninguno (ledger paper vacío) | no medible |",
         "| Zona horaria / símbolo / tipo de cuenta | UTC; `EURUSDz`; demo *Zero* | ver §2 |", "",
         "### Registro de datos", "", _md(reg), ""]
    meta = res.get("meta") or {}
    if meta:
        L += ["### Metadatos MT5 (sin login ni nombre)", "", "```json", json.dumps(meta, indent=1, default=str, ensure_ascii=False), "```", ""]
    L += ["## 2. Spread observado en ticks (pips)", ""]
    if probe.get("n_ticks"):
        sess = pd.DataFrame([{"session": k, **v} for k, v in probe["by_session"].items()])
        L += [f"Muestra: {probe['n_ticks']:,} ticks en {probe['days_sampled']} días laborables aleatorios (3 min por hora).", "", _md(sess), "",
              "Por hora UTC:", "", _md(pd.DataFrame(probe["by_hour"]), ["hour", "n_ticks", "mean", "median", "p90", "p99", "max", "frac_gt_0"]), "",
              "Por día de la semana (0 = lunes):", "", _md(pd.DataFrame(probe["by_weekday"]), ["weekday", "n_ticks", "mean", "median", "p90", "p99", "max", "frac_gt_0"]), ""]
        med, avg = float(probe["overall"].get("median", np.nan)), float(probe["overall"].get("mean", np.nan))
        hrs = {r["hour"]: r for r in probe["by_hour"]}
        roll = [hrs[h] for h in ROLLOVER_HOURS if h in hrs]
        L += [f"**Lectura:** mediana {med:.2f} pip y media {avg:.3f} pip frente a 0.80 pip del contrato; solo el {100 * float(probe['overall'].get('frac_gt_0', 0)):.2f} % de los ticks "
              f"tiene spread > 0. Todo el spread observado se concentra en el **rollover (21–22 UTC)**: " + "; ".join(f"hora {r['hour']}: media {r['mean']:.2f}, p90 {r['p90']:.2f}, máx {r['max']:.1f} pip" for r in roll)
              + ". " + ("Fuera del rollover el spread medido es **menor** que el contrato (la demo *Zero* es comisión pura): se documenta, pero **no se reduce el coste del contrato** "
                        "(no hay slippage ni rechazos en una demo, el histórico de ticks es corto y empieza en 2026-01, casi todo posterior al corte de desarrollo)." if med < CONTRACT_SPREAD
                        else "Es **mayor o igual** que el contrato: el modelo empírico es el relevante."), ""]
    else:
        L += [f"No se obtuvieron ticks ({probe.get('reason', 'sin motivo')}).", ""]
    L += ["## 3. Modelos de coste", "", _md(pd.DataFrame([{"modelo": x.name, "evidencia": x.evidence, "spread_por_sesión": json.dumps(x.by_session) if x.by_session else "—",
                                                       "por_tercil_vol": x.by_vol_tercile or "—", "rollover": x.rollover_spread or "—", "nota": x.note} for x in models])), "",
          "Los modelos empíricos **degradan al contrato** cuando no hay muestra suficiente (`evidencia = none`): así no aparece ninguna «mejora» por un coste que no se midió. "
          "`worst_case` es un estrés supuesto, no una medición.", "",
          "## 4. Coste del contrato en unidades de riesgo (R)", "",
          "Coste de ida y vuelta = 0.8 pip de spread + 0.7 pip de comisión = 1.5 pip. En R = 1.5 / stop_pips. **Esto es lo que determina dónde puede haber edge**: "
          "con un stop de ~6 pips (mediana) el coste son ≈0.23 R por operación y el win rate de equilibrio 1:1 sube a ≈ 61 %.", ""]
    for k, title in (("session", "Por sesión (0–7 asia, 7–12 londres, 12–16 solape NY, 16–24 tarde)"), ("volatility", "Por tercil de ATR"), ("hour", "Por hora UTC"), ("weekday", "Por día (0 = lunes)")):
        L += [f"**{title}**", "", _md(prof[k]), ""]
    L += ["## 5. Baselines bajo cada modelo de coste (R neto medio por operación, un trade abierto)", "",
          "Solo desarrollo, sin selección ni ajuste: **referencias**, no estrategias. Cualquier modelo candidato debe superarlas **y** ser positivo.", "",
          _md(base[(base.cost_mult == 1.0)].pivot_table(index=["barrier", "baseline"], columns="model", values="mean_r").reset_index()), "",
          "Con costes ×1.5:", "", _md(base[(base.cost_mult == 1.5)].pivot_table(index=["barrier", "baseline"], columns="model", values="mean_r").reset_index()), "",
          "## 6. Contrato (disparo con mid) frente a disparo con bid/ask", "",
          f"El contrato evalúa SL/TP contra el High/Low *mid* y penaliza la salida con spread/2. En un broker real un LONG dispara contra el **bid** (la barrera se toca "
          f"`spread/2` más tarde para el TP y antes para el SL) y se ejecuta a ese precio. Comprobación de que el vector reproduce el kernel (diferencia máxima, pips): {res['vector_vs_kernel']}.", "",
          _md(cq, ["barrier", "spread", "side", "n", "mean_net_pips_contract", "mean_net_pips_quote_aware", "delta_pips_quote_minus_contract", "delta_R", "pct_tp_contract", "pct_tp_quote", "pct_sl_contract", "pct_sl_quote"]), "",
          "## 7. Ambigüedad intrabar TP/SL resuelta con M5", ""]
    for key, v in intr.items():
        if not v.get("available"):
            L += [f"* `{key}`: M5 no disponible ({v.get('reason')})."]
            continue
        for side, s in v["per_side"].items():
            L.append(f"* `{key}` lado {side}: {s['n_ties']} empates TP/SL en la misma vela M15 de {s['n_signals']} señales ({s['pct_ties']:.2f} %); M5 resuelve {s['resolved_with_m5']} "
                     f"→ TP primero {s['pct_tp_first_of_resolved']:.1f} %; sin resolver {s['m5_unresolved']}; efecto medio sobre todas las señales si se usara el orden M5: "
                     f"{s['mean_pips_effect_over_all_signals']:+.4f} pips.")
    L += ["", "El contrato (SL primero) es conservador cuando M5 dice «TP primero» y exacto cuando dice «SL primero». La dependencia del resultado respecto a esta convención es el efecto medio de arriba "
          "(la ventana M5 empieza 2025-07-07: solo ~6.5 meses de desarrollo).", "",
          "## 8. Qué NO se puede concluir", "",
          "* El spread real de una cuenta con dinero real, el deslizamiento y los rechazos no están medidos. Con costes de 0.8 pip + 0.7 pip el coste del contrato es ≈0.23 R (mediana); "
          "si la cuenta real tuviera un spread efectivo cercano a 0.1 pip + 0.7 pip de comisión sería ≈0.13 R: mejor, pero **no se puede apoyar un resultado en esa suposición**.",
          "* Para convertir esta auditoría en evidencia empírica hace falta registrar, durante el paper trading, cada quote y fill (la capa de ejecución pendiente ya lo hace en `execution_audit.csv`).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-mt5", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "costs" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    res = run(out, use_mt5=not a.no_mt5, quick=a.quick)
    print(json.dumps({"run_id": res["run_id"], "mt5": res["mt5"], "runtime_seconds": res["runtime_seconds"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
