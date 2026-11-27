# Este archivo: elige el umbral de la senal usando solo validation.
"""Selección de umbral y sesión con el motor de ejecución NETO, solo con datos de validation.

Reglas:

* Cada candidato ``(sesión, umbral)`` se evalúa con el mismo backtester que usan test y live
  (spread, slippage, comisión, salida TIME).
* Se acepta únicamente si cumple **todos** los criterios: nº mínimo de trades, expectativa neta > 0,
  límite inferior bootstrap de la expectativa > 0, profit factor mínimo y drawdown acotado.
* Entre los aceptados se maximiza el **límite inferior bootstrap de la expectativa neta** (robusto y
  penaliza muestras pequeñas por construcción).
* **No existe fallback que opere**: si ningún candidato pasa, el umbral es ``+inf`` (ABSTAIN) y se
  conservan todos los candidatos con su motivo de descarte.
* El resultado se congela antes de tocar test; ``frozen_at`` es la última marca temporal de validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .backtest import ForexBacktester
from .config import PipelineConfig, SessionConfig
from .simulation import contiguous_frame
from .strategy_validation import expectancy_lower_bound, trade_stats


@dataclass
class ThresholdSelection:
    threshold: float
    session: dict[str, Any] | None
    accepted: bool
    reason: str
    candidates: pd.DataFrame
    score: float = float("-inf")
    frozen_at: str | None = None
    n_candidates: int = 0
    candidate_trade_sharpe_std: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def discard_reasons(stats: dict[str, float], lcb: float, cfg: PipelineConfig) -> list[str]:
    act = cfg.activation
    reasons: list[str] = []
    if stats["n_trades"] < act.min_val_trades:
        reasons.append(f"trades<{act.min_val_trades}")
    if not stats["expectancy_r"] > 0:
        reasons.append("expectancy_net<=0")
    if not lcb > 0:
        reasons.append("expectancy_lcb<=0")
    if not stats["profit_factor"] >= act.val_min_profit_factor:
        reasons.append(f"pf<{act.val_min_profit_factor}")
    if stats["max_drawdown"] < -act.val_max_drawdown:
        reasons.append(f"drawdown>{act.val_max_drawdown:.0%}")
    return reasons


def select_net_threshold(
    probabilities: np.ndarray,
    index: pd.DatetimeIndex,
    data: pd.DataFrame,
    features: pd.DataFrame,
    sides: pd.Series,
    config: PipelineConfig,
) -> ThresholdSelection:
    """Busca ``(sesión, umbral)`` con expectativa neta robusta usando solo el bloque validation."""
    act = config.activation
    probabilities = np.asarray(probabilities, dtype=float)
    frozen_at = str(pd.Timestamp(index.max())) if len(index) else None
    if len(probabilities) == 0 or not np.isfinite(probabilities).all():
        return ThresholdSelection(float("inf"), None, False, "validation_probabilities_invalid",
                                  pd.DataFrame(), frozen_at=frozen_at)

    eval_data = contiguous_frame(data, features, index, config.trade.max_holding_bars)
    proba = pd.Series(probabilities, index=index).reindex(eval_data.index)
    eval_sides = sides.reindex(eval_data.index).fillna(0)
    percentiles = np.asarray(act.threshold_percentiles, dtype=float)
    thresholds = np.unique(np.round(np.percentile(probabilities, percentiles), 6))
    pct_for = {t: float(p) for p, t in zip(percentiles, np.round(np.percentile(probabilities, percentiles), 6))}

    rows: list[dict[str, Any]] = []
    for start, end in act.sessions_utc:
        session = SessionConfig(True, int(start), int(end))
        backtester = ForexBacktester(config.risk, session, config.trade)
        for threshold in thresholds:
            trades, _ = backtester.run(eval_data, proba, sides=eval_sides, atr_column="atr", threshold=float(threshold))
            stats = trade_stats(trades, config.risk.initial_capital)
            lcb = (
                expectancy_lower_bound(trades["r_multiple"], act.val_ci_level, act.n_bootstrap // 2, act.bootstrap_seed)
                if len(trades) >= 2 else float("-inf")
            )
            reasons = discard_reasons(stats, lcb, config)
            r = trades["r_multiple"].to_numpy(float) if not trades.empty else np.array([])
            rows.append({
                "session_start": int(start), "session_end": int(end), "threshold": float(threshold),
                "percentile": pct_for.get(float(threshold), float("nan")),
                "n_trades": int(stats["n_trades"]), "win_rate": stats["win_rate"],
                "expectancy_r": stats["expectancy_r"], "expectancy_lcb_r": lcb,
                "profit_factor": stats["profit_factor"], "max_drawdown": stats["max_drawdown"],
                "net_pnl": stats["net_pnl"], "total_cost": stats["total_cost"],
                "trade_sharpe": float(r.mean() / r.std(ddof=1)) if r.size > 2 and r.std(ddof=1) > 0 else float("nan"),
                "accepted": not reasons, "discard_reasons": "|".join(reasons) if reasons else "",
                "score": lcb if not reasons else float("-inf"), "selected": False,
            })
    table = pd.DataFrame(rows)
    sharpe_std = float(np.nanstd(table["trade_sharpe"])) if table["trade_sharpe"].notna().any() else 0.0
    valid = table[table["accepted"]]
    if valid.empty:
        return ThresholdSelection(
            float("inf"), None, False,
            "abstain: ningun candidato (sesion, umbral) cumple trades, expectativa neta, LCB>0, PF y drawdown en validation",
            table, frozen_at=frozen_at, n_candidates=len(table), candidate_trade_sharpe_std=sharpe_std,
        )
    best = valid.sort_values(["score", "n_trades"], ascending=[False, False], kind="stable").iloc[0]
    table.loc[best.name, "selected"] = True
    return ThresholdSelection(
        float(best["threshold"]),
        {"enabled": True, "start_hour_utc": int(best["session_start"]), "end_hour_utc": int(best["session_end"])},
        True, "validated_net_expectancy_lcb", table, score=float(best["score"]), frozen_at=frozen_at,
        n_candidates=len(table), candidate_trade_sharpe_std=sharpe_std,
    )
