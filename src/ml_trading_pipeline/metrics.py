# Este archivo: metricas financieras del backtest (Sharpe, drawdown, etc.).
"""Métricas financieras calculadas sobre el resultado del backtest."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# FX opera ~24h x 252 sesiones efectivas/año. El factor de anualización se
# infiere de la frecuencia real del índice: anualizar velas H1 como si fueran
# M15 (96 x 252) infla el Sharpe por sqrt(4) = 2x.
TRADING_DAYS_PER_YEAR = 252
SECONDS_PER_DAY = 24 * 3600


def infer_periods_per_year(index: pd.Index, default: int = 96 * TRADING_DAYS_PER_YEAR) -> int:
    """Infiere el número de barras por año a partir del paso modal del índice."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return default
    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return default
    step = deltas.mode().iloc[0].total_seconds()
    if step <= 0:
        return default
    return int(round(TRADING_DAYS_PER_YEAR * SECONDS_PER_DAY / step))


class FinancialMetrics:
    @staticmethod
    def cumulative_return(equity: pd.Series) -> float:
        return 0.0 if equity.empty or equity.iloc[0] == 0 else equity.iloc[-1] / equity.iloc[0] - 1

    @staticmethod
    def maximum_drawdown(equity: pd.Series) -> float:
        if equity.empty:
            return 0.0
        return (equity / equity.cummax() - 1).min()

    @staticmethod
    def sharpe_ratio(equity: pd.Series, periods_per_year: int | None = None) -> float:
        """Sharpe anualizado; ``periods_per_year`` se infiere del índice si es None."""
        returns = equity.pct_change().dropna()
        if returns.empty or returns.std() == 0:
            return 0.0
        ppy = periods_per_year or infer_periods_per_year(equity.index)
        return float(returns.mean() / returns.std() * np.sqrt(ppy))

    @staticmethod
    def win_rate(trades: pd.DataFrame) -> float:
        return 0.0 if trades.empty else float((trades["pnl"] > 0).mean())

    @staticmethod
    def profit_factor(trades: pd.DataFrame) -> float:
        if trades.empty:
            return 0.0
        gross_profit = trades.loc[trades["pnl"] > 0, "pnl"].sum()
        gross_loss = abs(trades.loc[trades["pnl"] < 0, "pnl"].sum())
        return float(np.inf if gross_loss == 0 else gross_profit / gross_loss)

    @staticmethod
    def expected_value(trades: pd.DataFrame) -> float:
        """Calcula esperanza matemática neta por operación."""
        if trades.empty:
            return 0.0
        pnl = trades["pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        win_rate = len(wins) / len(pnl)
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = float(abs(losses.mean())) if not losses.empty else 0.0
        avg_cost = float(trades.get("commission", pd.Series(0.0, index=trades.index)).mean())
        return (win_rate * avg_win) - ((1.0 - win_rate) * avg_loss) - avg_cost

    @classmethod
    def report(cls, trades: pd.DataFrame, equity: pd.Series) -> Dict[str, float]:
        return {
            "cumulative_return": cls.cumulative_return(equity),
            "maximum_drawdown": cls.maximum_drawdown(equity),
            "sharpe_ratio": cls.sharpe_ratio(equity),
            "win_rate": cls.win_rate(trades),
            "profit_factor": cls.profit_factor(trades),
            "number_of_trades": len(trades),
            "net_pnl": float(trades["pnl"].sum()) if not trades.empty else 0.0,
            "expected_value": cls.expected_value(trades),
        }

    @staticmethod
    def print_report(metrics: Dict[str, float]) -> None:
        print("=" * 60)
        print("MÉTRICAS FINANCIERAS")
        print("=" * 60)
        for key, value in metrics.items():
            if key in {"cumulative_return", "maximum_drawdown", "win_rate"}:
                print(f"{key:<25}: {value * 100:.2f}%")
            elif isinstance(value, float):
                print(f"{key:<25}: {value:.4f}")
            else:
                print(f"{key:<25}: {value}")
