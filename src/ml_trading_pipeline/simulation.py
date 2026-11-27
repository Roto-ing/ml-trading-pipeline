# Este archivo: simula el resultado financiero barra por barra.
"""Simulación financiera sobre barras contiguas.

Las probabilidades del meta-modelo solo existen en las barras con evento
primario. El backtest, en cambio, debe recorrer **todas** las barras del
intervalo: la entrada ocurre en el ``Open`` de la barra siguiente y SL/TP/tiempo
se evalúan barra a barra. Simular únicamente sobre las filas-evento (como hacía
la versión rf_v001) salta horas o días entre filas y distorsiona entradas,
salidas, duración de las posiciones y la anualización del Sharpe.
"""

from __future__ import annotations

import pandas as pd

from .backtest import ForexBacktester
from .config import PipelineConfig, SessionConfig
from .metrics import FinancialMetrics


def contiguous_frame(
    data: pd.DataFrame,
    features: pd.DataFrame,
    index: pd.Index,
    pad_bars: int,
) -> pd.DataFrame:
    """Barras OHLC desde el primer evento hasta el último + ``pad_bars``."""
    if len(index) == 0:
        return data.iloc[0:0].assign(atr=[], atr_volatility_ratio=[])
    start = data.index.get_loc(index.min())
    stop = min(len(data), data.index.get_loc(index.max()) + pad_bars + 2)
    frame = data.iloc[start:stop].copy()
    frame["atr"] = features["atr"].reindex(frame.index)
    frame["atr_volatility_ratio"] = features["atr_volatility_ratio"].reindex(frame.index)
    return frame


def simulate(
    data: pd.DataFrame,
    features: pd.DataFrame,
    probabilities: pd.Series,
    sides: pd.Series,
    config: PipelineConfig,
    threshold: float,
    session: SessionConfig | None = None,
    cost_multiplier: float = 1.0,
    return_diagnostics: bool = False,
):
    """Backtest contiguo; ``probabilities`` se indexa por timestamp de evento.

    ``session`` sustituye a ``config.session`` (sesión congelada en validation) y
    ``cost_multiplier`` escala spread/slippage/comisión (sensibilidad 1x/1.5x/2x).
    """
    frame = contiguous_frame(data, features, probabilities.index, config.trade.max_holding_bars)
    proba = probabilities.reindex(frame.index)
    backtester = ForexBacktester(config.risk, session or config.session, config.trade, cost_multiplier=cost_multiplier)
    trades, equity = backtester.run(
        frame,
        proba.rename("probability"),
        sides=sides.reindex(frame.index).fillna(0),
        atr_column="atr",
        threshold=threshold,
    )
    if return_diagnostics:
        return trades, equity, dict(backtester.diagnostics)
    return trades, equity


def simulate_report(*args, **kwargs) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    trades, equity = simulate(*args, **kwargs)
    return trades, equity, FinancialMetrics.report(trades, equity["equity"])
