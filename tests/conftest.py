# Este archivo: ajustes comunes de las pruebas (datos de ejemplo y sin mandar mensajes reales).
import pandas as pd
import pytest

from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.config import DataConfig, FeatureConfig, ModelConfig
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.dataset import TemporalDataset
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.model import TradingClassifier
from ml_trading_pipeline.targets import TargetBuilder
from ml_trading_pipeline.config import SplitConfig, TargetConfig


@pytest.fixture(autouse=True)
def _isolate_telegram_env(monkeypatch):
    """Ninguna prueba debe poder enviar mensajes reales aunque el shell tenga credenciales."""
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")


@pytest.fixture
def live_candles() -> pd.DataFrame:
    return OHLCVDataLoader(DataConfig(synthetic_rows=5000, synthetic_seed=7)).simulate()


@pytest.fixture
def artifact_dir(tmp_path, live_candles):
    # Use a larger synthetic dataset for training so that multi-timeframe
    # features (d1_sma_50, h4_*) have enough warmup rows after dropna.
    train_candles = OHLCVDataLoader(DataConfig(synthetic_rows=5000, synthetic_seed=7)).simulate()
    feature_config = FeatureConfig()
    engineer = FeatureEngineer(feature_config)
    features = engineer.prepare(train_candles)
    target = TargetBuilder(TargetConfig()).build(features)
    X, y = TemporalDataset(SplitConfig()).build_dataset(features, target)
    names = engineer.fit_feature_selection(X)
    X = engineer.select(X)
    model = TradingClassifier(ModelConfig(n_estimators=15, max_depth=4, min_samples_leaf=2, calibrate=False))
    model.fit(X, y)
    directory = tmp_path / "artifacts" / "model"
    ModelArtifact.save(
        directory,
        model.model,
        X,
        feature_config,
        threshold=0.0,
        timeframe="M15",
        # Fixture de FONTANERÍA: marca el artefacto como VALIDATED para poder ejercitar el
        # flujo de ejecución paper. No representa evidencia de edge (ver tests de activación).
        activation={"state": "VALIDATED", "reason": "test_fixture_plumbing_only"},
    )
    return directory
