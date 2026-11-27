# Este archivo: pruebas de las optimizaciones del pipeline.
"""Tests unitarios para las optimizaciones institucionales del pipeline:

1. Filtrado CUSUM / Volatilidad y Triple Barrier asimétrico en targets.py.
2. Rebalanceo físico 50-50 con RandomUnderSampler en train.py y pipeline.py.
3. Optimizador de umbral con restricción estricta de Recall >= 0.35 en model.py.
"""

import numpy as np
import pandas as pd
import pytest
from imblearn.under_sampling import RandomUnderSampler

from ml_trading_pipeline.config import PipelineConfig, TradeSpecification, TargetConfig
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.dataset import TemporalDataset
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.model import optimize_threshold_profit_factor, TradingClassifier
from ml_trading_pipeline.targets import TargetBuilder, cusum_events_filter, identify_active_candles


def test_cusum_and_volatility_filter_identifies_events():
    """Verifica que el filtro CUSUM y volatilidad distinga velas muertas de velas activas."""
    n = 60
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")

    # Serie plana con volatilidad nula (ruido mínimo)
    close = pd.Series(1.1000, index=index)
    high = close + 0.00005
    low = close - 0.00005
    atr = pd.Series(0.0010, index=index)

    df_dead = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "atr": atr}, index=index)
    active_dead = identify_active_candles(df_dead, atr_multiplier=1.0)
    # Casi todas las velas deben ser identificadas como muertas/comprimidas
    assert active_dead.sum() == 0

    # Inyectar desplazamiento grande en vela 30 (+2 * ATR)
    close.iloc[30:] += 0.0025
    high.iloc[30] = close.iloc[30] + 0.0015
    low.iloc[30] = close.iloc[29] - 0.0002

    df_active = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "atr": atr}, index=index)
    active_mask = identify_active_candles(df_active, atr_multiplier=1.0)
    assert active_mask.iloc[30] == True


def test_target_builder_discards_compressed_candles():
    """Verifica que TargetBuilder asigne NaN a velas en compresión y que build_dataset las elimine."""
    n = 60
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")

    close = np.full(n, 1.1000)
    # Primeras 30 velas muertas, velas 30-40 con movimiento
    close[30:40] = 1.1000 + np.linspace(0.0010, 0.0030, 10)
    close[40:] = 1.1030

    high = close + 0.0001
    low = close - 0.0001
    high[30:40] += 0.0020
    atr = np.full(n, 0.0010)

    df = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "atr": atr}, index=index)
    trade = TradeSpecification(tp_atr_mult=1.5, sl_atr_mult=1.0, max_holding_bars=4)
    target = TargetBuilder(trade_specification=trade, filter_events=True).build(df)

    # Las velas muertas deben ser NaN
    assert target.isna().sum() > 0

    # Al pasar por TemporalDataset.build_dataset, las filas NaN deben eliminarse
    dataset = TemporalDataset(PipelineConfig().split)
    X, y = dataset.build_dataset(df, target)
    assert not y.isna().any()
    assert len(y) < n


def test_random_under_sampler_forces_exact_50_50_balance():
    """Verifica que RandomUnderSampler fuerce exactamente el 50.0% / 50.0% de clases en Train."""
    rng = np.random.default_rng(42)
    n = 1000
    # Desbalance inicial 75% Clase 0 y 25% Clase 1
    y_raw = pd.Series([0] * 750 + [1] * 250)
    X_raw = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f_{i}" for i in range(5)])

    rus = RandomUnderSampler(sampling_strategy=1.0, random_state=42)
    X_res, y_res = rus.fit_resample(X_raw, y_raw)

    counts = y_res.value_counts()
    assert counts[0] == counts[1] == 250
    assert len(y_res) == 500
    assert (counts[0] / len(y_res)) == 0.50
    assert (counts[1] / len(y_res)) == 0.50


def test_optimize_threshold_profit_factor_enforces_recall_constraint():
    """Verifica que optimize_threshold_profit_factor respete Recall >= 0.35 y maximice PF * EV."""
    rng = np.random.default_rng(42)
    n = 500

    # 100 positivos reales y 400 negativos
    y_true = np.array([1] * 100 + [0] * 400)
    # Probabilidades correlacionadas con la clase
    y_probs = np.concatenate([
        rng.normal(0.60, 0.08, 100),  # positivos
        rng.normal(0.40, 0.08, 400),  # negativos
    ])
    y_probs = np.clip(y_probs, 0.01, 0.99)

    result = optimize_threshold_profit_factor(
        y_true=y_true,
        y_probs=y_probs,
        returns=None,
        min_recall=0.35,
        threshold_range=(0.45, 0.65, 0.005),
    )

    assert "threshold" in result
    assert "recall" in result
    assert "precision" in result
    assert "profit_factor" in result
    assert "expected_value" in result
    assert "score" in result
    assert "signals" in result

    assert 0.45 <= result["threshold"] <= 0.65
    # La restricción dura de Recall debe cumplirse
    assert result["recall"] >= 0.35
    assert result["fallback"] is False


def test_optimize_threshold_fallback_when_recall_unreachable():
    """Verifica que ante probabilidades colapsadas el optimizador active el fallback adecuadamente."""
    # Todas las probabilidades muy bajas (< 0.40), ningún umbral en [0.45, 0.65] logra Recall >= 0.35
    y_true = np.array([1] * 50 + [0] * 150)
    y_probs = np.full(200, 0.30)

    result = optimize_threshold_profit_factor(
        y_true=y_true,
        y_probs=y_probs,
        min_recall=0.35,
        threshold_range=(0.45, 0.65, 0.005),
    )

    assert result["fallback"] is True
