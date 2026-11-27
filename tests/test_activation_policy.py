# Este archivo: pruebas de la politica de activacion: si no hay evidencia, se abstiene.
"""Política de activación financiera: selección temporal de umbral, ABSTAIN sin fallback y bloqueo de operaciones."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.config import ActivationConfig, PipelineConfig, SessionConfig
from ml_trading_pipeline.labeling import label_events_serial
from ml_trading_pipeline.live import LiveTradingSystem
from ml_trading_pipeline.market import MockMarketDataProvider
from ml_trading_pipeline.pipeline import _select_financial_threshold
from ml_trading_pipeline.runtime import RuntimeStore
from ml_trading_pipeline.strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED, may_open_positions, resolve_state
from ml_trading_pipeline.strategy_validation import (
    bootstrap_ci, evaluate_activation, expectancy_lower_bound, profit_factor, trade_stats,
)
from ml_trading_pipeline.thresholding import select_net_threshold

PIP = 0.0001


# ---------------------------------------------------------------------------
# Estados
# ---------------------------------------------------------------------------
def test_state_resolution_never_assumes_an_unproven_edge():
    assert resolve_state(None, 0.4)[0] == RESEARCH_ONLY  # artefacto legado sin validación
    assert resolve_state({"state": "VALIDATED"}, float("inf"))[0] == ABSTAIN  # umbral +inf manda siempre
    assert resolve_state({"state": "VALIDATED"}, 0.4)[0] == VALIDATED
    assert resolve_state({"state": "RESEARCH_ONLY"}, 0.4)[0] == RESEARCH_ONLY
    assert resolve_state({"state": "algo-raro"}, 0.4)[0] == RESEARCH_ONLY
    assert may_open_positions(VALIDATED, 0.4) and not may_open_positions(VALIDATED, math.inf)
    assert not may_open_positions(RESEARCH_ONLY, 0.0) and not may_open_positions(ABSTAIN, 0.0)


# ---------------------------------------------------------------------------
# Prohibición de operar fuera de VALIDATED (servicio live en paper)
# ---------------------------------------------------------------------------
def _run_candles(artifact, live_candles, tmp_path, n=40, **kwargs):
    provider = MockMarketDataProvider(live_candles, visible_count=4800)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, artifact, store, session_config=SessionConfig(enabled=False), **kwargs)
    for _ in range(n):
        system.run_once()
        provider.advance()
    return system, store


@pytest.mark.parametrize("activation,threshold,expected_reason", [
    ({"state": "RESEARCH_ONLY", "reason": "x"}, 0.0, "research_only_no_validated_edge"),
    (None, 0.0, "research_only_no_validated_edge"),  # artefacto legado
    ({"state": "ABSTAIN", "reason": "x"}, float("inf"), "abstain_threshold_inf"),
    ({"state": "VALIDATED", "reason": "x"}, float("inf"), "abstain_threshold_inf"),  # +inf siempre abstiene
])
def test_live_never_opens_positions_unless_validated(artifact_dir, live_candles, tmp_path, activation, threshold,
                                                     expected_reason):
    artifact = ModelArtifact.load(artifact_dir)
    artifact.activation, artifact.threshold = activation, threshold
    system, store = _run_candles(artifact, live_candles, tmp_path)
    signals = pd.read_csv(store.signals_path)
    assert len(signals) >= 30
    assert (signals["signal"] == "NO_TRADE").all()
    assert (signals["reason"] == expected_reason).all()
    assert not system.paper.open_positions
    trades = pd.read_csv(store.trades_path)
    assert trades.empty
    assert not artifact.may_trade


def test_research_only_still_produces_diagnostic_signals_but_no_trades(artifact_dir, live_candles, tmp_path):
    artifact = ModelArtifact.load(artifact_dir)
    artifact.activation = {"state": "RESEARCH_ONLY", "reason": "evidencia insuficiente"}
    system, store = _run_candles(artifact, live_candles, tmp_path, n=80)
    signals = pd.read_csv(store.signals_path)
    assert signals["diagnostic_signal"].isin(["LONG", "SHORT"]).any()  # señal diagnóstica registrada
    assert (signals["signal"] == "NO_TRADE").all() and (signals["strategy_status"] == "RESEARCH_ONLY").all()


def test_always_on_policy_cannot_force_trades_when_not_validated(artifact_dir, live_candles, tmp_path):
    artifact = ModelArtifact.load(artifact_dir)
    artifact.activation, artifact.threshold = {"state": "ABSTAIN"}, float("inf")
    system, store = _run_candles(artifact, live_candles, tmp_path, signal_policy="always-on", forced_paper_confirmed=True)
    assert not system.paper.open_positions
    assert (pd.read_csv(store.signals_path)["signal"] == "NO_TRADE").all()


def test_validated_artifact_with_finite_threshold_can_trade(artifact_dir, live_candles, tmp_path):
    artifact = ModelArtifact.load(artifact_dir)  # fixture de fontanería: VALIDATED, umbral 0
    assert artifact.may_trade and artifact.state == VALIDATED
    system, store = _run_candles(artifact, live_candles, tmp_path, n=60)
    assert not pd.read_csv(store.trades_path).empty


def test_artifact_roundtrip_keeps_state_session_and_frozen_threshold(artifact_dir, tmp_path):
    loaded = ModelArtifact.load(artifact_dir)
    saved = ModelArtifact.save(
        tmp_path / "again", loaded.estimator, pd.DataFrame(columns=loaded.feature_names, dtype=float).astype(
            {n: d for n, d in loaded.feature_dtypes.items()}), loaded.feature_config, 0.42, timeframe="H1",
        activation={"state": "RESEARCH_ONLY", "reason": "r", "frozen_at": "2024-01-01T00:00:00+00:00",
                    "session": {"enabled": True, "start_hour_utc": 7, "end_hour_utc": 16}})
    again = ModelArtifact.load(tmp_path / "again")
    assert again.state == RESEARCH_ONLY and again.threshold == 0.42
    assert again.session == {"enabled": True, "start_hour_utc": 7, "end_hour_utc": 16}
    assert saved.activation["frozen_at"] == "2024-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Selección temporal de umbral (solo validation, sin fallback)
# ---------------------------------------------------------------------------
def _market(seed=0, n=3500, edge=False):
    """Mercado sintético H1 con señales primarias frecuentes; devuelve data, features, sides, cfg, labels."""
    rng = np.random.default_rng(seed)
    close = 1.10 + np.cumsum(rng.normal(0, 4 * PIP, n))
    spread = rng.uniform(1, 5, n) * PIP
    index = pd.date_range("2022-01-03", periods=n, freq="h", tz="UTC")
    data = pd.DataFrame({"Open": close + rng.normal(0, PIP, n), "High": close + spread, "Low": close - spread,
                         "Close": close, "Volume": 100.0}, index=index)
    features = data.assign(atr=8 * PIP, atr_volatility_ratio=1.0)
    sides = pd.Series(np.where(rng.random(n) < 0.35, rng.choice([-1, 1], n), 0), index=index, dtype="int8")
    cfg = PipelineConfig()
    cfg.activation = ActivationConfig(min_val_trades=20, sessions_utc=((0, 24),), n_bootstrap=300)
    labels = label_events_serial(features, sides, cfg.trade)
    return data, features, sides, cfg, labels


def _val_block(labels):
    events = labels.index[labels["target"].notna()]
    return events[: int(len(events) * 0.6)]  # bloque de validation


def test_noise_probabilities_abstain_with_infinite_threshold_and_audit_table():
    data, features, sides, cfg, labels = _market(seed=1)
    val = _val_block(labels)
    p = np.random.default_rng(9).random(len(val))  # sin información
    sel = select_net_threshold(p, val, data, features, sides, cfg)
    assert sel.threshold == float("inf") and not sel.accepted and sel.session is None
    assert "abstain" in sel.reason
    table = sel.candidates
    assert len(table) > 5 and not table["accepted"].any() and not table["selected"].any()
    assert (table["discard_reasons"] != "").all()  # cada candidato queda con su motivo de descarte
    # El wrapper legado jamás devuelve un umbral finito de rescate (sin fallback p75).
    thr, search = _select_financial_threshold(p, val, labels.loc[val, "target"], data, features, cfg, sides)
    assert thr == float("inf")
    assert not search.get("fallback", pd.Series([False])).any()


def test_informative_probabilities_select_a_net_positive_threshold_using_validation_only():
    data, features, sides, cfg, labels = _market(seed=2)
    val = _val_block(labels)
    y = labels.loc[val, "target"].to_numpy()
    p = np.clip(0.3 + 0.5 * y + np.random.default_rng(4).normal(0, 0.08, len(val)), 0.01, 0.99)
    sel = select_net_threshold(p, val, data, features, sides, cfg)
    assert sel.accepted and math.isfinite(sel.threshold)
    best = sel.candidates[sel.candidates["selected"]].iloc[0]
    assert best["expectancy_r"] > 0 and best["expectancy_lcb_r"] > 0 and best["n_trades"] >= cfg.activation.min_val_trades
    assert sel.frozen_at == str(val.max())  # congelado al final de validation


def test_threshold_selection_is_idempotent_and_blind_to_data_after_validation():
    data, features, sides, cfg, labels = _market(seed=3)
    val = _val_block(labels)
    y = labels.loc[val, "target"].to_numpy()
    p = np.clip(0.3 + 0.5 * y + np.random.default_rng(5).normal(0, 0.1, len(val)), 0.01, 0.99)
    first = select_net_threshold(p, val, data, features, sides, cfg)
    again = select_net_threshold(p, val, data, features, sides, cfg)
    pd.testing.assert_frame_equal(first.candidates, again.candidates)  # idempotente

    # Alterar TODO lo posterior al embargo (test) no puede cambiar la decisión de validation.
    cut = data.index.get_loc(val.max()) + cfg.trade.max_holding_bars + 3
    future = data.copy()
    rng = np.random.default_rng(99)
    future.iloc[cut:] = future.iloc[cut:] * (1 + rng.normal(0, 0.01, (len(future) - cut, 5)))
    future_features = future.assign(atr=features["atr"], atr_volatility_ratio=1.0)
    other = select_net_threshold(p, val, future, future_features, sides, cfg)
    pd.testing.assert_frame_equal(first.candidates, other.candidates)
    assert (first.threshold, first.session) == (other.threshold, other.session)


def test_candidates_below_minimum_trades_are_penalised_and_discarded():
    data, features, sides, cfg, labels = _market(seed=4)
    cfg.activation = ActivationConfig(min_val_trades=10_000, sessions_utc=((0, 24),), n_bootstrap=100)
    val = _val_block(labels)
    y = labels.loc[val, "target"].to_numpy()
    p = np.clip(0.3 + 0.6 * y, 0.01, 0.99)
    sel = select_net_threshold(p, val, data, features, sides, cfg)
    assert sel.threshold == float("inf")
    assert sel.candidates["discard_reasons"].str.contains("trades<10000").all()


# ---------------------------------------------------------------------------
# Evaluación de activación OOS
# ---------------------------------------------------------------------------
def _trades(n, mean_r, sd=1.0, seed=0, cost=0.15):
    rng = np.random.default_rng(seed)
    r = rng.normal(mean_r, sd, n)
    pnl = r * 100.0
    return pd.DataFrame({"pnl": pnl, "r_multiple": r, "return_pct": pnl / 10_000.0, "cost_cash": cost * 100.0,
                         "commission": 7.0, "bars_held": 3})


def _evaluate(fold_trades, stress_trades=None, threshold=0.4, cfg=None):
    pooled = pd.concat(fold_trades.values(), ignore_index=True)
    stress = stress_trades if stress_trades is not None else pooled
    return evaluate_activation(fold_trades, {1.0: pooled, 1.5: stress, 2.0: stress}, None, threshold,
                               cfg or ActivationConfig(n_bootstrap=400))


def test_strong_consistent_edge_is_validated():
    folds = {k: _trades(70, 0.45, seed=k) for k in range(1, 7)}
    out = _evaluate(folds)
    assert out["state"] == VALIDATED, out["reason"]
    assert all(c["passed"] for c in out["criteria"])


def test_no_edge_is_research_only_with_exact_failed_criteria():
    folds = {k: _trades(70, -0.30, seed=10 + k) for k in range(1, 7)}
    out = _evaluate(folds)
    assert out["state"] == RESEARCH_ONLY
    assert "expectancy_net_r" in out["reason"] and "profit_factor" in out["reason"]


def test_edge_driven_by_a_single_fold_is_rejected():
    folds = {k: _trades(70, -0.10, seed=20 + k) for k in range(1, 6)}
    folds[6] = _trades(400, 1.2, seed=99)  # un fold excepcional sostiene todo el agregado
    out = _evaluate(folds)
    assert out["state"] == RESEARCH_ONLY
    failed = {c["criterion"] for c in out["criteria"] if not c["passed"]}
    assert "leave_one_fold_out_min_expectancy_r" in failed or "positive_fold_fraction" in failed


def test_edge_that_disappears_with_realistic_costs_is_rejected():
    folds = {k: _trades(70, 0.30, seed=30 + k) for k in range(1, 7)}
    stressed = pd.concat(folds.values(), ignore_index=True).assign(r_multiple=lambda d: d["r_multiple"] - 0.5)
    out = _evaluate(folds, stress_trades=stressed)
    assert out["state"] == RESEARCH_ONLY
    assert any(c["criterion"].startswith("expectancy_r_cost_x") and not c["passed"] for c in out["criteria"])


def test_too_few_trades_cannot_validate_even_with_perfect_results():
    folds = {k: _trades(10, 1.0, sd=0.2, seed=40 + k) for k in range(1, 7)}
    out = _evaluate(folds)
    assert out["state"] == RESEARCH_ONLY
    assert any(c["criterion"] == "oos_trades" and not c["passed"] for c in out["criteria"])


def test_infinite_deployable_threshold_forces_abstain_whatever_the_aggregate_says():
    folds = {k: _trades(70, 0.5, seed=50 + k) for k in range(1, 7)}
    out = _evaluate(folds, threshold=float("inf"))
    assert out["state"] == ABSTAIN and "threshold=+inf" in out["reason"] and out["threshold"] is None


def test_bootstrap_helpers_and_net_trade_stats():
    t = _trades(300, 0.3, seed=1)
    lo = expectancy_lower_bound(t["r_multiple"], 0.9, 500, 1)
    assert lo < t["r_multiple"].mean() and lo > 0
    ci = bootstrap_ci(t, 0.9, 500, 1)
    assert ci["profit_factor"][0] < profit_factor(t["pnl"]) < ci["profit_factor"][1]
    stats = trade_stats(t)
    assert stats["breakeven_win_rate"] == pytest.approx(1 / (1 + stats["payoff_ratio"]))
    assert stats["gross_pnl"] == pytest.approx(stats["net_pnl"] + stats["total_cost"])
