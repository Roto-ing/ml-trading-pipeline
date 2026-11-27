# Este archivo: reglas de riesgo (tamano de posicion, limites de perdida).
# risk.py
"""Gestión de riesgo para backtest y paper trading live."""

from __future__ import annotations

from dataclasses import dataclass

from .config import RiskConfig, TradeSpecification
from .execution import barriers


@dataclass(frozen=True)
class RiskDecision:
    """Resultado inmutable de la validación de riesgo de una señal."""

    allowed: bool
    reason: str
    lots: float = 0.0
    stop: float | None = None
    take_profit: float | None = None
    risk_pct: float = 0.0




class RiskManager:
    """Dimensiona posiciones por pérdida máxima permitida sobre equity."""

    def __init__(
        self,
        config: RiskConfig,
        trade_specification: TradeSpecification | None = None,
        max_spread_pips: float = 1.5,
    ) -> None:
        self.config = config
        self.trade = trade_specification or TradeSpecification()
        self.max_spread_pips = max_spread_pips

    def build(
        self,
        direction: int,
        entry_price: float,
        atr: float,
        balance: float,
        equity: float,
        high_watermark: float,
        daily_realized_pnl: float,
        spread_pips: float,
        probability: float = 0.0,
    ) -> RiskDecision:
        """Construye una posición LONG (+1) o SHORT (-1) usando el mismo riesgo.

        Args:
            entry_price: Precio de entrada ejecutado.
            atr: ATR causal de la vela de señal.
            balance: Balance actual.
            equity: Equity actual, base del riesgo.
            high_watermark: Máximo histórico de equity.
            daily_realized_pnl: PnL realizado del día.
            spread_pips: Spread observado.
            probability: Probabilidad del modelo, registrada pero no usada para
                escalar riesgo.

        Returns:
            Decisión inmutable con lotaje y barreras.
        """
        if direction not in (-1, 1):
            return RiskDecision(False, "invalid_direction")
        if spread_pips > self.max_spread_pips:
            return RiskDecision(False, "max_spread")
        if atr <= 0:
            return RiskDecision(False, "invalid_atr")
        if daily_realized_pnl <= -(balance * self.config.max_daily_loss_pct):
            return RiskDecision(False, "max_daily_loss")

        drawdown = (
            (equity - high_watermark) / high_watermark
            if high_watermark > 0
            else 0.0
        )
        if drawdown <= -self.config.max_drawdown_pct:
            return RiskDecision(False, "max_drawdown")

        stop_distance = atr * self.trade.sl_atr_mult
        stop_pips = stop_distance / self.config.pip_size
        if stop_pips <= 0:
            return RiskDecision(False, "invalid_stop")

        risk_pct = self.config.risk_per_trade
        risk_cash = equity * risk_pct
        lots = min(
            risk_cash / (stop_pips * self.config.pip_value_per_standard_lot),
            self.config.max_lot_size,
        )
        if lots <= 0:
            return RiskDecision(False, "invalid_lot_size")

        stop, take_profit = barriers(direction, entry_price, atr, self.trade)
        return RiskDecision(
            allowed=True,
            reason="allowed",
            lots=lots,
            stop=stop,
            take_profit=take_profit,
            risk_pct=risk_pct,
        )

    def build_long(self, **kwargs) -> RiskDecision:
        """Compatibilidad para integraciones existentes."""
        return self.build(direction=1, **kwargs)

    def build_short(self, **kwargs) -> RiskDecision:
        return self.build(direction=-1, **kwargs)

    
