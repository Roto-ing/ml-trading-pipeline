# Este archivo: decide el estado de la estrategia segun su resultado neto de costes.
"""Evidencia financiera neta de costes y política de activación (VALIDATED / RESEARCH_ONLY / ABSTAIN).

Separa explícitamente cuatro planos que no deben mezclarse:

1. **Calidad probabilística** (Brier, ECE, PR-AUC, log-loss) – ¿las probabilidades informan?
2. **Clasificación** (precision/recall/MCC/balanced accuracy en el umbral elegido).
3. **Selección de trades** (embudo de filtros: lado primario, sesión, volatilidad, umbral, riesgo).
4. **Rendimiento financiero neto** (expectativa, profit factor, drawdown, costes) con IC bootstrap.

Ninguna decisión de activación depende de accuracy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .advanced_metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from .config import ActivationConfig
from .strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED

# ---------------------------------------------------------------------------
# Estadísticos por operación
# ---------------------------------------------------------------------------


def profit_factor(pnl: Any) -> float:
    pnl = np.asarray(pnl, dtype=float)
    if pnl.size == 0:
        return 0.0
    gain, loss = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    if loss == 0:
        return math.inf if gain > 0 else 0.0
    return float(gain / loss)


def max_drawdown_from_pnl(pnl: Any, initial: float) -> float:
    """Drawdown máximo (≤ 0) de la curva de balance a nivel de operación."""
    pnl = np.asarray(pnl, dtype=float)
    if pnl.size == 0:
        return 0.0
    equity = initial + np.cumsum(pnl)
    equity = np.concatenate([[initial], equity])
    return float(np.min(equity / np.maximum.accumulate(equity) - 1.0))


def trade_stats(trades: pd.DataFrame, initial_capital: float = 10_000.0) -> dict[str, float]:
    """Estadísticos netos de una lista de operaciones (``pnl`` y ``r_multiple`` obligatorios)."""
    keys = ("n_trades", "win_rate", "avg_win", "avg_loss", "payoff_ratio", "breakeven_win_rate",
            "expectancy_cash", "expectancy_r", "profit_factor", "net_pnl", "gross_pnl", "total_cost",
            "commission", "return", "max_drawdown", "avg_bars_held")
    if trades is None or trades.empty:
        return {**{k: 0.0 for k in keys}, "payoff_ratio": float("nan"), "breakeven_win_rate": float("nan")}
    pnl = trades["pnl"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    avg_win = float(wins.mean()) if wins.size else 0.0
    avg_loss = float(-losses.mean()) if losses.size else 0.0
    payoff = avg_win / avg_loss if avg_loss > 0 else float("nan")
    cost = float(trades["cost_cash"].sum()) if "cost_cash" in trades else 0.0
    r = trades["r_multiple"].to_numpy(float) if "r_multiple" in trades else np.full(pnl.size, np.nan)
    return {
        "n_trades": float(pnl.size),
        "win_rate": float((pnl > 0).mean()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": payoff,
        "breakeven_win_rate": float(1.0 / (1.0 + payoff)) if payoff and np.isfinite(payoff) else float("nan"),
        "expectancy_cash": float(pnl.mean()),
        "expectancy_r": float(np.nanmean(r)) if np.isfinite(r).any() else float("nan"),
        "profit_factor": profit_factor(pnl),
        "net_pnl": float(pnl.sum()),
        "gross_pnl": float(pnl.sum() + cost),
        "total_cost": cost,
        "commission": float(trades["commission"].sum()) if "commission" in trades else 0.0,
        "return": float(pnl.sum() / initial_capital),
        "max_drawdown": max_drawdown_from_pnl(pnl, initial_capital),
        "avg_bars_held": float(trades["bars_held"].mean()) if "bars_held" in trades else float("nan"),
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_matrix(n_items: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


def expectancy_lower_bound(r: Any, level: float = 0.90, n_boot: int = 1000, seed: int = 7) -> float:
    """Límite inferior bootstrap (percentil ``(1−level)/2``) de la expectativa media."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("-inf")
    idx = bootstrap_matrix(r.size, n_boot, seed)
    means = r[idx].mean(axis=1)
    return float(np.quantile(means, (1.0 - level) / 2.0))


def bootstrap_ci(trades: pd.DataFrame, level: float = 0.90, n_boot: int = 1000, seed: int = 7,
                 initial_capital: float = 10_000.0) -> dict[str, tuple[float, float]]:
    """IC bootstrap (por operación) de expectativa, profit factor, win rate y retorno."""
    nan = (float("nan"), float("nan"))
    if trades is None or len(trades) < 2:
        return {k: nan for k in ("expectancy_r", "expectancy_cash", "profit_factor", "win_rate", "return")}
    pnl = trades["pnl"].to_numpy(float)
    r = trades["r_multiple"].to_numpy(float)
    idx = bootstrap_matrix(pnl.size, n_boot, seed)
    lo, hi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
    samples_pnl, samples_r = pnl[idx], r[idx]
    gain = np.where(samples_pnl > 0, samples_pnl, 0.0).sum(axis=1)
    loss = -np.where(samples_pnl < 0, samples_pnl, 0.0).sum(axis=1)
    pf = np.where(loss > 0, gain / np.where(loss > 0, loss, 1.0), np.inf)
    pf = np.where((loss == 0) & (gain == 0), 0.0, pf)
    pf_finite = np.where(np.isfinite(pf), pf, np.nan)
    pf_ci = (float(np.nanquantile(pf_finite, lo)), float(np.nanquantile(pf_finite, hi))) if np.isfinite(pf_finite).any() else nan
    q = lambda arr: (float(np.quantile(arr, lo)), float(np.quantile(arr, hi)))  # noqa: E731
    return {
        "expectancy_r": q(samples_r.mean(axis=1)),
        "expectancy_cash": q(samples_pnl.mean(axis=1)),
        "profit_factor": pf_ci,
        "win_rate": q((samples_pnl > 0).mean(axis=1)),
        "return": q(samples_pnl.sum(axis=1) / initial_capital),
    }


# ---------------------------------------------------------------------------
# Embudo de filtros (selección de trades)
# ---------------------------------------------------------------------------

def funnel_from_diagnostics(diag: dict[str, int]) -> dict[str, float]:
    """Porcentaje de barras/señales retiradas por cada filtro.

    ``pct_*_of_signals`` usa como denominador las señales con lado primario; ``spread`` no
    aplica en backtest (spread fijo del contrato) y solo filtra en live.
    """
    bars = max(int(diag.get("bars", 0)), 1)
    signals = max(int(diag.get("primary_signals", 0)), 1)
    out: dict[str, float] = {
        "bars": float(diag.get("bars", 0)),
        "primary_signals": float(diag.get("primary_signals", 0)),
        "pct_bars_no_primary_side": diag.get("no_primary_side", 0) / bars,
    }
    for key in ("outside_session", "low_volatility", "below_threshold", "position_busy", "risk_blocked",
                "invalid_atr", "no_next_bar", "no_probability", "executed"):
        out[f"pct_{key}_of_signals"] = diag.get(key, 0) / signals
        out[f"n_{key}"] = float(diag.get(key, 0))
    out["pct_spread_filter_of_signals"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Segmentación (diagnóstico exploratorio, nunca para seleccionar)
# ---------------------------------------------------------------------------

def segment_table(trades: pd.DataFrame, features: pd.DataFrame, population: str) -> pd.DataFrame:
    """Expectativa neta por LONG/SHORT, hora UTC, volatilidad, tendencia H4/D1 y régimen."""
    if trades is None or trades.empty:
        return pd.DataFrame(columns=["population", "dimension", "segment", "trades", "win_rate",
                                     "expectancy_r", "profit_factor", "net_pnl"])
    t = trades.copy()
    t["signal_time"] = pd.to_datetime(t["signal_time"], utc=True)
    f = features.reindex(pd.DatetimeIndex(t["signal_time"]))
    seg: dict[str, pd.Series] = {
        "direction": pd.Series(np.where(t["direction"].to_numpy() == 1, "LONG", "SHORT"), index=t.index),
        "hour_utc": pd.Series(t["signal_time"].dt.hour.astype(str).str.zfill(2).to_numpy(), index=t.index),
    }
    if "atr_volatility_ratio" in f:
        seg["atr_vol_ratio"] = pd.Series(pd.cut(f["atr_volatility_ratio"].to_numpy(), [0, 0.9, 1.1, 1.4, 99],
                                                labels=["<0.9", "0.9-1.1", "1.1-1.4", ">1.4"]).astype(str), index=t.index)
    if "atr" in f:
        atr_pips = f["atr"].to_numpy() / 0.0001
        seg["atr_pips"] = pd.Series(pd.qcut(pd.Series(atr_pips), 3, labels=["bajo", "medio", "alto"],
                                            duplicates="drop").astype(str).to_numpy(), index=t.index)
    for tf in ("h4", "d1"):
        col = f"{tf}_sma_50"
        if col in f and "Close" in f:
            above = f["Close"].to_numpy() > f[col].to_numpy()
            seg[f"{tf}_trend_alignment"] = pd.Series(
                np.where(above == (t["direction"].to_numpy() == 1), "a_favor", "en_contra"), index=t.index)
    adx = f["adx_14"] if "adx_14" in f else None
    if adx is not None:
        seg["regime_adx"] = pd.Series(pd.cut(adx.to_numpy(), [0, 18, 25, 100], labels=["lateral<18", "mixto18-25", "tendencial>25"]).astype(str),
                                      index=t.index)
    rows = []
    for dimension, values in seg.items():
        for value, group in t.groupby(values):
            stats = trade_stats(group)
            rows.append({"population": population, "dimension": dimension, "segment": str(value),
                         "trades": int(stats["n_trades"]), "win_rate": stats["win_rate"],
                         "expectancy_r": stats["expectancy_r"], "profit_factor": stats["profit_factor"],
                         "net_pnl": stats["net_pnl"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Política de activación
# ---------------------------------------------------------------------------

def _criterion(name: str, value: float, rule: str, passed: bool) -> dict[str, Any]:
    return {"criterion": name, "value": None if value is None or (isinstance(value, float) and not np.isfinite(value)) else float(value),
            "rule": rule, "passed": bool(passed)}


def evaluate_activation(
    fold_trades: dict[int, pd.DataFrame],
    cost_trades: dict[float, pd.DataFrame],
    chained_equity: pd.Series | None,
    deployable_threshold: float,
    cfg: ActivationConfig,
    initial_capital: float = 10_000.0,
    n_trials: int = 1,
    trials_sr_std: float = 0.0,
    n_folds: int | None = None,
) -> dict[str, Any]:
    """Decide ``VALIDATED`` / ``RESEARCH_ONLY`` / ``ABSTAIN`` solo con evidencia OOS neta.

    Args:
        fold_trades: operaciones OOS (costes 1x) de la estrategia seleccionada por fold.
        cost_trades: mismas operaciones re-simuladas con costes ×m (claves = multiplicadores).
        deployable_threshold: umbral congelado del artefacto desplegable (último fold).
    """
    non_empty = [t for t in fold_trades.values() if t is not None and not t.empty]
    pooled = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
    stats = trade_stats(pooled, initial_capital)
    n_total_folds = n_folds if n_folds is not None else len(fold_trades)
    criteria: list[dict[str, Any]] = []

    criteria.append(_criterion("oos_trades", stats["n_trades"], f">= {cfg.min_oos_trades}", stats["n_trades"] >= cfg.min_oos_trades))
    criteria.append(_criterion("expectancy_net_r", stats["expectancy_r"], "> 0", stats["expectancy_r"] > 0))
    lcb = expectancy_lower_bound(pooled["r_multiple"], cfg.ci_level, cfg.n_bootstrap, cfg.bootstrap_seed) if not pooled.empty else float("-inf")
    criteria.append(_criterion("expectancy_lcb_r", lcb, f"> 0 (IC {cfg.ci_level:.0%}, límite inferior)", lcb > 0))
    criteria.append(_criterion("profit_factor", stats["profit_factor"], f">= {cfg.min_profit_factor}", stats["profit_factor"] >= cfg.min_profit_factor))
    dd = max_drawdown_from_pnl(pooled["pnl"], initial_capital) if not pooled.empty else 0.0
    if chained_equity is not None and len(chained_equity):
        dd = min(dd, float((chained_equity / chained_equity.cummax() - 1.0).min()))
    criteria.append(_criterion("max_drawdown", dd, f">= -{cfg.max_drawdown:.0%}", dd >= -cfg.max_drawdown))

    per_fold = {k: trade_stats(v, initial_capital) for k, v in fold_trades.items()}
    active = {k: s for k, s in per_fold.items() if s["n_trades"] > 0}
    positive = [k for k, s in active.items() if s["net_pnl"] > 0]
    fraction = len(positive) / len(active) if active else 0.0
    criteria.append(_criterion("folds_with_trades", len(active), f">= {cfg.min_folds_with_trades}", len(active) >= cfg.min_folds_with_trades))
    criteria.append(_criterion("positive_fold_fraction", fraction, f">= {cfg.min_positive_fold_fraction:.0%} de los folds con trades",
                               fraction >= cfg.min_positive_fold_fraction))
    # No depender de un solo fold: quitar cada fold debe mantener expectativa > 0.
    loo = []
    for k in active:
        rest = pd.concat([t for kk, t in fold_trades.items() if kk != k and t is not None and not t.empty], ignore_index=True) if len(active) > 1 else pd.DataFrame()
        loo.append(float(rest["r_multiple"].mean()) if not rest.empty else float("-inf"))
    worst_loo = min(loo) if loo else float("-inf")
    criteria.append(_criterion("leave_one_fold_out_min_expectancy_r", worst_loo, "> 0 (no depende de un solo fold)", worst_loo > 0))

    stress_m = cfg.required_cost_multiplier
    stress = cost_trades.get(stress_m)
    stress_exp = float(stress["r_multiple"].mean()) if stress is not None and not stress.empty else float("-inf")
    criteria.append(_criterion(f"expectancy_r_cost_x{stress_m:g}", stress_exp, f"> 0 con costes ×{stress_m:g}", stress_exp > 0))

    returns = pooled["return_pct"].to_numpy(float) if not pooled.empty else np.array([])
    psr = probabilistic_sharpe_ratio(returns, 0.0) if returns.size >= 10 else float("nan")
    criteria.append(_criterion("psr_vs_0", psr, f">= {cfg.min_psr}", bool(np.isfinite(psr) and psr >= cfg.min_psr)))
    dsr = deflated_sharpe_ratio(returns, max(int(n_trials), 1), trials_sr_std) if returns.size >= 10 else float("nan")

    failed = [c for c in criteria if not c["passed"]]
    threshold_finite = math.isfinite(deployable_threshold)
    if not threshold_finite:
        state = ABSTAIN
        reason = ("threshold=+inf: la validación del último fold no encontró un umbral con expectativa neta positiva "
                  "y límite inferior de confianza > 0; el sistema se abstiene")
    elif failed:
        state = RESEARCH_ONLY
        reason = "evidencia OOS insuficiente: " + "; ".join(
            f"{c['criterion']}={c['value'] if c['value'] is None else round(c['value'], 4)} (exigido {c['rule']})" for c in failed)
    else:
        state = VALIDATED
        reason = "todos los criterios OOS netos de costes se cumplen"
    if state == ABSTAIN and failed:
        reason += " | criterios OOS agregados no cumplidos: " + ", ".join(c["criterion"] for c in failed)

    cost_table = {}
    for m, t in sorted(cost_trades.items()):
        s = trade_stats(t, initial_capital)
        cost_table[f"x{m:g}"] = {k: s[k] for k in ("n_trades", "expectancy_r", "expectancy_cash", "profit_factor", "net_pnl", "win_rate")}
    return {
        "state": state,
        "reason": reason,
        "criteria": criteria,
        "pooled": stats,
        "ci": bootstrap_ci(pooled, cfg.ci_level, cfg.n_bootstrap, cfg.bootstrap_seed, initial_capital) if not pooled.empty else {},
        "ci_level": cfg.ci_level,
        "per_fold": {int(k): v for k, v in per_fold.items()},
        "positive_folds": [int(k) for k in positive],
        "n_folds": int(n_total_folds),
        "cost_sensitivity": cost_table,
        "psr_vs_0": psr,
        "dsr": dsr,
        "n_trials": int(n_trials),
        "max_drawdown": dd,
        "threshold": None if not threshold_finite else float(deployable_threshold),
    }
