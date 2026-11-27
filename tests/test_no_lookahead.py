# Este archivo: prueba de que agregar velas nuevas no cambia las features pasadas.
import pandas as pd

from ml_trading_pipeline.config import FeatureConfig
from ml_trading_pipeline.features import FeatureEngineer


def test_adding_future_candles_does_not_change_closed_historical_features(live_candles):
    engineer = FeatureEngineer(FeatureConfig())
    historical = live_candles.iloc[:180]
    features_before = engineer.prepare(historical)
    features_after = engineer.prepare(live_candles)

    pd.testing.assert_frame_equal(features_before, features_after.loc[historical.index])
