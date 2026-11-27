# Este archivo: prueba de que la etiqueta coincide con el resultado del backtest.
import pandas as pd

from ml_trading_pipeline.backtest import ForexBacktester
from ml_trading_pipeline.config import RiskConfig, SessionConfig, TradeSpecification
from ml_trading_pipeline.targets import TargetBuilder


def test_positive_target_reconciles_to_single_winning_backtest_trade():
    index = pd.date_range("2024-01-01T12:00:00Z", periods=8, freq="15min")
    data = pd.DataFrame(
        {
            "Open": [1.1000, 1.1000, 1.1004, 1.1004, 1.1004, 1.1004, 1.1004, 1.1004],
            "High": [1.1002, 1.1013, 1.1005, 1.1005, 1.1005, 1.1005, 1.1005, 1.1005],
            "Low": [1.0998, 1.0999, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000],
            "Close": [1.1000, 1.1010, 1.1004, 1.1004, 1.1004, 1.1004, 1.1004, 1.1004],
            "Volume": [100] * 8,
            "atr": [0.0010] * 8,
            "atr_volatility_ratio": [1.0] * 8,
        },
        index=index,
    )
    trade = TradeSpecification(
        tp_atr_mult=1.2,
        sl_atr_mult=1.0,
        max_holding_bars=3,
        spread_pips=0.0,
        one_way_commission_per_lot=0.0,
    )
    target = TargetBuilder(trade_specification=trade).build(data)
    probabilities = pd.Series([1.0] + [0.0] * 7, index=index)

    trades, _ = ForexBacktester(
        RiskConfig(),
        SessionConfig(enabled=False),
        trade,
    ).run(data, probabilities, threshold=0.5)

    assert target.iloc[0] == 1
    assert len(trades) == 1
    assert trades.iloc[0]["result"] == "TP"
    assert trades.iloc[0]["pnl"] > 0
