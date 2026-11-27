# Este archivo: simula las operaciones sobre el historico (backtest).
"""Motor de backtesting event-driven bidireccional.

Usa el contrato único de :mod:`ml_trading_pipeline.execution` (mismos rellenos,
barreras, salida TIME y costes que las etiquetas y el motor paper) y el mismo
``RiskManager`` para el dimensionamiento. Trabaja sobre arreglos NumPy: una
búsqueda de umbral evalúa decenas de candidatos por fold.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .config import RiskConfig, SessionConfig, TradeSpecification
from .execution import ExecutionCosts, barriers, check_exit, entry_fill, settle
from .risk import RiskManager

DIAGNOSTIC_KEYS = (
    "bars", "no_primary_side", "primary_signals", "no_probability", "outside_session", "low_volatility",
    "below_threshold", "position_busy", "invalid_atr", "risk_blocked", "no_next_bar", "executed",
)


class ForexBacktester:
    """Backtester long/short alineado con ``TradeSpecification``.

    Args:
        cost_multiplier: escala spread, slippage y comisión (análisis de sensibilidad).
        enforce_risk_limits: si ``True`` aplica pérdida diaria y drawdown máximos igual
            que el servicio live; por defecto ``False`` para medir el edge sin kill-switch.
    """

    def __init__(
        self,
        risk_config: RiskConfig,
        session_config: SessionConfig,
        trade_specification: TradeSpecification | None = None,
        cost_multiplier: float = 1.0,
        enforce_risk_limits: bool = False,
    ) -> None:
        self.risk = risk_config
        self.session = session_config
        self.trade = trade_specification or TradeSpecification()
        self.costs = ExecutionCosts.from_config(self.trade, self.risk, cost_multiplier)
        self.enforce_risk_limits = enforce_risk_limits
        self.risk_manager = RiskManager(self.risk, self.trade, max_spread_pips=float("inf"))
        self.diagnostics: dict[str, int] = {key: 0 for key in DIAGNOSTIC_KEYS}

    def _is_session_allowed(self, timestamp: pd.Timestamp) -> bool:
        if not self.session.enabled:
            return True
        return self.session.start_hour_utc <= timestamp.hour < self.session.end_hour_utc

    def run(
        self,
        data: pd.DataFrame,
        probabilities: pd.Series,
        sides: pd.Series | None = None,
        atr_column: str = "atr",
        threshold: float = 0.70,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        required = {"Open", "High", "Low", "Close", atr_column}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Faltan columnas para backtest: {sorted(missing)}")
        index = data.index
        n = len(data)
        open_, high, low, close = (data[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
        atr = data[atr_column].to_numpy(float)
        vol_ratio = (
            data["atr_volatility_ratio"].to_numpy(float) if "atr_volatility_ratio" in data.columns else np.ones(n)
        )
        proba = probabilities.reindex(index).to_numpy(float)
        # ``side`` proviene exclusivamente del modelo primario causal.
        side = sides.reindex(index).fillna(0).to_numpy(int) if sides is not None else np.ones(n, dtype=int)
        if self.session.enabled:
            hours = np.asarray(index.hour)
            in_session = (hours >= self.session.start_hour_utc) & (hours < self.session.end_hour_utc)
        else:
            in_session = np.ones(n, dtype=bool)
        next_open = self.trade.entry_price == "next_open"
        horizon = self.trade.max_holding_bars
        costs = self.costs
        pip = costs.pip_size
        diag = {key: 0 for key in DIAGNOSTIC_KEYS}
        diag["bars"] = n

        equity = self.risk.initial_capital
        high_watermark = equity
        daily_date, daily_pnl = None, 0.0
        position: dict | None = None
        trades: list[dict] = []
        equity_values = np.empty(n)

        for i in range(n):
            timestamp = index[i]
            if position is not None and i >= position["first_bar"]:
                direction = position["direction"]
                bars_held = i - position["first_bar"] + 1
                outcome = check_exit(
                    direction, position["stop"], position["take_profit"], high[i], low[i], close[i], bars_held, horizon
                )
                if outcome is not None:
                    reason, raw_exit = outcome
                    settled = settle(direction, position["entry"], raw_exit, position["lots"], position["stop_pips"], costs)
                    equity += settled["pnl"]
                    high_watermark = max(high_watermark, equity)
                    day = timestamp.date()
                    if daily_date != day:
                        daily_date, daily_pnl = day, 0.0
                    daily_pnl += settled["pnl"]
                    trades.append(
                        {
                            "signal_time": position["signal_time"], "entry_time": position["entry_time"],
                            "exit_time": timestamp, "direction": direction,
                            "entry_raw": position["entry_raw"], "entry": position["entry"],
                            "exit_raw": raw_exit, "exit": settled["exit"],
                            "stop": position["stop"], "take_profit": position["take_profit"],
                            "lots": position["lots"], "pnl": settled["pnl"], "result": reason,
                            "commission": settled["commission"], "spread_pips": costs.spread_pips,
                            "slippage_pips": costs.slippage_pips, "cost_pips": settled["cost_pips"],
                            "cost_cash": settled["cost_cash"], "net_pips": settled["net_pips"],
                            "r_multiple": settled["r_multiple"], "bars_held": bars_held,
                            "probability": position["probability"],
                            "return_pct": settled["pnl"] / position["equity_before"],
                            # Riesgo planeado vs efectivo: si el límite de lote recorta la posición, el riesgo efectivo
                            # es < 1R y el PnL en USD ya NO es r_multiple × riesgo planeado (``r_planned`` lo expone).
                            "planned_risk": position["planned_risk"], "effective_risk": position["effective_risk"],
                            "risk_ratio": position["effective_risk"] / position["planned_risk"] if position["planned_risk"] > 0 else 0.0,
                            "lot_capped": position["lot_capped"],
                            "r_planned": settled["pnl"] / position["planned_risk"] if position["planned_risk"] > 0 else 0.0,
                        }
                    )
                    position = None
                    # La posición ya terminó en esta vela. Continuar hacia la lógica de
                    # entrada permite registrar una nueva señal con entrada en el próximo open.
            equity_values[i] = equity

            direction = int(side[i])
            if direction not in (-1, 1):
                diag["no_primary_side"] += 1
                continue
            diag["primary_signals"] += 1
            p = proba[i]
            if np.isnan(p):
                diag["no_probability"] += 1
                continue
            if position is not None:
                diag["position_busy"] += 1
                continue
            if not in_session[i]:
                diag["outside_session"] += 1
                continue
            if p < threshold:
                diag["below_threshold"] += 1
                continue
            if not vol_ratio[i] >= self.trade.min_volatility_ratio:    # ``not >=`` (y no ``<``): un ratio NaN = régimen desconocido → no se opera (igual que ``exec_ok`` del motor alpha)
                diag["low_volatility"] += 1
                continue
            if np.isnan(atr[i]) or atr[i] <= 0:
                diag["invalid_atr"] += 1
                continue
            if next_open:
                entry_index = i + 1
                if entry_index >= n:
                    diag["no_next_bar"] += 1
                    continue
                entry_time, raw_entry, first_bar = index[entry_index], open_[entry_index], entry_index
            else:
                entry_time, raw_entry, first_bar = timestamp, close[i], i + 1
            filled = entry_fill(direction, raw_entry, costs)
            if self.enforce_risk_limits:
                day = timestamp.date()
                realized_today = daily_pnl if daily_date == day else 0.0
                decision = self.risk_manager.build(
                    direction, filled, float(atr[i]), equity, equity, high_watermark, realized_today, costs.spread_pips, float(p)
                )
            else:
                decision = self.risk_manager.build(
                    direction, filled, float(atr[i]), equity, equity, equity, 0.0, costs.spread_pips, float(p)
                )
            if not decision.allowed or decision.lots <= 0:
                diag["risk_blocked"] += 1
                continue
            diag["executed"] += 1
            stop, take_profit = barriers(direction, filled, float(atr[i]), self.trade)
            planned_risk = equity * self.risk.risk_per_trade
            stop_pips_now = abs(filled - stop) / pip
            effective_risk = decision.lots * stop_pips_now * self.risk.pip_value_per_standard_lot
            uncapped_lots = planned_risk / (stop_pips_now * self.risk.pip_value_per_standard_lot) if stop_pips_now > 0 else float("inf")
            position = {
                "planned_risk": planned_risk, "effective_risk": effective_risk, "lot_capped": bool(uncapped_lots > self.risk.max_lot_size + 1e-12),
                "signal_time": timestamp, "entry_time": entry_time, "first_bar": first_bar,
                "entry_raw": float(raw_entry), "entry": filled, "direction": direction,
                "stop": stop, "take_profit": take_profit, "lots": decision.lots,
                "stop_pips": abs(filled - stop) / pip, "equity_before": equity, "probability": float(p),
            }

        self.diagnostics = diag
        trades_df = pd.DataFrame(trades)
        if n == 0:
            equity_df = pd.DataFrame({"equity": [self.risk.initial_capital]}, index=pd.DatetimeIndex([pd.Timestamp("1970-01-01", tz="UTC")]))
        else:
            equity_df = pd.DataFrame({"equity": equity_values}, index=index)
            equity_df.index.name = "timestamp"
        return trades_df, equity_df
