# Este archivo: pruebas del servicio paper trading de punta a punta.
import json

import pandas as pd
import pytest

from ml_trading_pipeline.artifacts import FeatureSchemaError, ModelArtifact
from ml_trading_pipeline.cli import main as cli_main
from ml_trading_pipeline.config import RiskConfig, SessionConfig
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.live import MIN_WARMUP_BARS, LiveTradingSystem, main as live_main, seconds_until_next_candle
from ml_trading_pipeline.market import MockMarketDataProvider
from ml_trading_pipeline.runtime import RuntimeStore


def test_closed_candle_is_processed_once_and_state_survives_restart(artifact_dir, live_candles, tmp_path):
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, session_config=SessionConfig(enabled=False))

    assert system.run_once() is True
    assert system.run_once() is False
    provider.advance()
    assert system.run_once() is True

    state = json.loads((tmp_path / "runtime" / "state.json").read_text(encoding="utf-8"))
    assert state["last_processed_candle"] == live_candles.index[4900].isoformat()
    signals = pd.read_csv(tmp_path / "runtime" / "signals.csv")
    assert list(signals["timestamp"]) == [
        live_candles.index[4899].isoformat(),
        live_candles.index[4900].isoformat(),
    ]
    assert (tmp_path / "runtime" / "equity.csv").exists()
    assert (tmp_path / "runtime" / "live.log").exists()

    resumed = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, session_config=SessionConfig(enabled=False))
    assert resumed.run_once() is False


def test_mock_live_flow_opens_closes_and_persists_trade(artifact_dir, live_candles, tmp_path):
    live_candles = live_candles.copy()
    live_candles.iloc[4900, live_candles.columns.get_loc("High")] = 2.0
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(
        provider,
        ModelArtifact.load(artifact_dir),
        store,
        risk_config=RiskConfig(),
        session_config=SessionConfig(enabled=False),
    )

    assert system.run_once() is True  # abre por threshold=0.0
    provider.advance()
    assert system.run_once() is True  # la vela siguiente toca TP y cierra

    trades = pd.read_csv(tmp_path / "runtime" / "trades.csv")
    assert "OPEN" in set(trades["status"].dropna())
    assert "TP" in set(trades["result"].dropna())
    assert {"entry", "exit", "lots", "pnl", "balance", "equity", "drawdown"}.issubset(trades.columns)
    assert "CLOSED" in set(trades["status"].dropna())


def test_cli_paper_starts_mock_listener_once(artifact_dir, tmp_path):
    exit_code = cli_main(
        [
            "--paper",
            "--mock",
            "--once",
            "--timeframe",
            "M15",
            "--artifacts-dir",
            str(artifact_dir),
            "--runtime-dir",
            str(tmp_path / "runtime"),
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "runtime" / "signals.csv").exists()
    assert (tmp_path / "runtime" / "state.json").exists()


def test_scheduler_waits_until_next_utc_candle_boundary():
    now = pd.Timestamp("2024-01-01T12:14:50Z")

    assert seconds_until_next_candle("M15", now=now, grace_seconds=5.0) == 15.0
    assert seconds_until_next_candle("M15", now=now) == 13.0


def test_live_enforces_minimum_warmup_and_rejects_incomplete_latest_features(artifact_dir, live_candles, tmp_path):
    provider = MockMarketDataProvider(live_candles.iloc[:300])
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(
        provider,
        ModelArtifact.load(artifact_dir),
        store,
        history_bars=10,
        session_config=SessionConfig(enabled=False),
    )

    assert system.history_bars >= MIN_WARMUP_BARS
    assert system.history_bars == FeatureEngineer.required_warmup_bars(
        system.artifact.feature_names,
        "M15",
    )
    assert system.run_once() is True
    signal = pd.read_csv(tmp_path / "runtime" / "signals.csv").iloc[0]
    assert signal["reason"].startswith("feature_schema_error")


def test_schema_mismatch_blocks_predict_proba(artifact_dir, live_candles):
    artifact = ModelArtifact.load(artifact_dir)
    features = FeatureEngineer(artifact.feature_config).prepare(live_candles)
    with pytest.raises(FeatureSchemaError):
        artifact.predict_probability(features.drop(columns=artifact.feature_names[0]).tail(1))


def test_live_keeps_atr_for_risk_when_artifact_does_not_use_it(artifact_dir, live_candles, tmp_path):
    artifact = ModelArtifact.load(artifact_dir)
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    # Simula un contrato de estimador que no usa ATR (como el artefacto de
    # producción); la comprobación de esta unidad no llega a predecir.
    model_names = [name for name in artifact.feature_names if name != "atr"]
    risk_only_artifact = ModelArtifact(
        estimator=artifact.estimator,
        feature_names=model_names,
        feature_dtypes={name: artifact.feature_dtypes[name] for name in model_names},
        feature_config=artifact.feature_config,
        threshold=artifact.threshold,
        version=artifact.version,
        timeframe=artifact.timeframe,
    )
    system = LiveTradingSystem(
        provider,
        risk_only_artifact,
        store,
        session_config=SessionConfig(enabled=False),
    )

    all_features = FeatureEngineer(artifact.feature_config).prepare(live_candles.iloc[:4900])
    latest = all_features.index[-1]
    live_row = system._latest_valid_live_features(all_features, latest)

    assert "atr" not in model_names
    assert list(live_row.columns) == model_names + ["atr"]
    assert pd.notna(live_row.loc[latest, "atr"])


def test_schema_failure_logs_available_live_columns(artifact_dir, live_candles, tmp_path):
    artifact = ModelArtifact.load(artifact_dir)
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, artifact, store, session_config=SessionConfig(enabled=False))
    all_features = FeatureEngineer(artifact.feature_config).prepare(live_candles.iloc[:4900])

    with pytest.raises(FeatureSchemaError, match="atr"):
        system._latest_valid_live_features(all_features.drop(columns="atr"), all_features.index[-1])

    assert "available_columns=" in (tmp_path / "runtime" / "live.log").read_text(encoding="utf-8")


def test_spread_above_limit_blocks_paper_trade(artifact_dir, live_candles, tmp_path):
    provider = MockMarketDataProvider(live_candles, bid=1.1000, ask=1.1003, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(
        provider,
        ModelArtifact.load(artifact_dir),
        store,
        session_config=SessionConfig(enabled=False),
    )

    assert system.run_once() is True
    signal = pd.read_csv(tmp_path / "runtime" / "signals.csv").iloc[0]
    assert signal["reason"] == "max_spread"
    assert not system.paper.open_positions


def test_real_execution_is_hard_disabled():
    with pytest.raises(RuntimeError, match="Real execution is disabled in research mode"):
        live_main(["--mode", "real"])
