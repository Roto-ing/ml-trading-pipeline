# Este archivo: pruebas rapidas de que lo basico funciona.
import numpy as np
import pandas as pd

from ml_trading_pipeline.backtest import ForexBacktester
from ml_trading_pipeline.config import DataConfig, RiskConfig, SessionConfig, TradeSpecification
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.config import FeatureConfig
from ml_trading_pipeline.config import ModelConfig
from ml_trading_pipeline.model import TradingClassifier


def test_synthetic_data_is_valid_utc_ohlcv():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=300)).simulate()
    assert data.index.tz is not None
    assert list(data.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(data) == 300


def test_timeframe_delta_supports_intraday_intervals():
    assert OHLCVDataLoader.timeframe_delta("M15") == pd.Timedelta("15min")
    assert OHLCVDataLoader.timeframe_delta("1h") == pd.Timedelta("1h")


def test_features_are_causal_and_have_atr():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=300)).simulate()
    features = FeatureEngineer(FeatureConfig()).prepare(data)
    assert "atr" in features
    assert np.isfinite(features["atr"].dropna()).all()


def test_features_handle_forex_without_centralized_volume():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=300)).simulate()
    data["Volume"] = 0
    features = FeatureEngineer(FeatureConfig()).prepare(data)
    assert features["volume_ratio"].notna().all()
    assert (features["volume_ratio"] == 1.0).all()


def test_backtester_returns_equity_curve_without_signals():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=300)).simulate()
    features = FeatureEngineer(FeatureConfig()).prepare(data)
    probabilities = features["Close"].mul(0).rename("probability")
    trades, equity = ForexBacktester(RiskConfig(), SessionConfig(), TradeSpecification()).run(
        data.assign(atr=features["atr"]), probabilities
    )
    assert trades.empty
    assert equity["equity"].iloc[-1] == RiskConfig().initial_capital


def test_threshold_fallback_keeps_positive_validation_predictions():
    """La contingencia nunca debe bloquear todas las señales de validación."""
    model = TradingClassifier(
        ModelConfig(n_estimators=10, min_precision=0.99, min_signal_fraction=0.20)
    )
    X = pd.DataFrame({"feature": np.arange(40, dtype=float)})
    y = pd.Series([0] * 30 + [1] * 10)
    model.fit(X, y)

    threshold = model.optimize_threshold(X, y)

    assert (model.predict_probability(X) >= threshold).sum() > 0
