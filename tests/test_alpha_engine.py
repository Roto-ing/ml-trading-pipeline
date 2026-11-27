# Este archivo: pruebas del motor de busqueda de senal.
"""Motor de búsqueda: equivalencia con el backtester, aislamiento del holdout, reproducibilidad, puertas y multiplicidad."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import alpha_research as ar
from ml_trading_pipeline.alpha_data import (
    EMBARGO, Barrier, Market, compute_outcomes, final_fold, make_bar_folds, trade_spec,
)
from ml_trading_pipeline.alpha_features import build_features
from ml_trading_pipeline.backtest import ForexBacktester
from ml_trading_pipeline.config import RiskConfig, SessionConfig
from ml_trading_pipeline.multiple_testing import reality_check
from ml_trading_pipeline.strategy_state import ABSTAIN, VALIDATED, may_open_positions


def _bars(n: int, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=int(n * 1.5), freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5][:n]
    close = 1.10 + np.cumsum(rng.normal(0, 5e-4, len(idx)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 3e-4, len(idx)))
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) + spread, "Low": np.minimum(open_, close) - spread, "Close": close,
                         "Volume": rng.integers(50, 500, len(idx))}, index=idx)


def _market(data: pd.DataFrame, primary_seed: int = 3) -> Market:
    feats = build_features(data, None)
    n = len(data)
    hold = int(n * 0.8)
    primary = np.random.default_rng(primary_seed).choice([-1, 0, 1], size=n, p=[0.05, 0.9, 0.05]).astype(np.int8)
    return Market(data=data, feats=feats, data_hashes={}, n=n, n_dev=hold - EMBARGO, hold_start=hold, cut_time=data.index[hold], primary=primary)


@pytest.fixture(scope="module")
def market() -> Market:
    return _market(_bars(16000))


def test_engine_selection_matches_forex_backtester_trade_by_trade(market):
    b = Barrier(8, 1.5, 1.0)
    o = compute_outcomes(market, b)
    rng = np.random.default_rng(5)
    rows = np.flatnonzero(o.exec_ok & np.isfinite(o.r[1.0][0]) & np.isfinite(o.r[1.0][1]))
    rows = rows[rng.random(rows.size) < 0.08]
    sides = rng.choice([-1, 1], size=rows.size)
    eL, eS = np.where(sides == 1, 1.0, -1.0), np.where(sides == -1, 1.0, -1.0)
    sel = ar._select(rows, eL, eS, market, o, ar.Cand(0.0, (0.0, 24.0), 0.0))
    engine_r = ar._trade_arrays(rows, eL, eS, sel, o)

    frame = market.data.assign(atr=market.feats["atr"], atr_volatility_ratio=market.feats["atr_volatility_ratio"])
    side_series = pd.Series(0, index=market.index, dtype="int8")
    side_series.iloc[rows] = sides.astype(np.int8)
    bt = ForexBacktester(RiskConfig(), SessionConfig(enabled=False), trade_spec(b))
    trades, _ = bt.run(frame, pd.Series(1.0, index=market.index), sides=side_series, threshold=0.5)
    assert len(trades) == len(engine_r["i"]) > 20
    np.testing.assert_array_equal(pd.DatetimeIndex(trades["signal_time"]).to_numpy(), market.index[engine_r["i"]].to_numpy())
    np.testing.assert_array_equal(trades["direction"].to_numpy(), engine_r["side"])
    np.testing.assert_allclose(trades["r_multiple"].to_numpy(), engine_r["r1"], atol=1e-9)
    np.testing.assert_array_equal(trades["bars_held"].to_numpy(), engine_r["bars"])  # mismas barras de tenencia (salida − señal)


def test_cost_sensitivity_only_changes_costs_not_entries(market):
    o = compute_outcomes(market, Barrier(8, 1.5, 1.0))
    ok = np.isfinite(o.r[1.0][0]) & np.isfinite(o.r[2.0][0])
    assert (o.r[2.0][0][ok] <= o.r[1.0][0][ok] + 1e-9).mean() > 0.999  # costes ×2 nunca mejoran el resultado de la misma entrada
    assert np.nanmean(o.r[1.5][0]) < np.nanmean(o.r[1.0][0])


def test_folds_are_purged_and_ordered(market):
    for h in (3, 12, 24):
        for f in make_bar_folds(market.n_dev, h, 4):
            assert f.train[1] + h + 2 <= f.val[0] and f.val[1] + h + 2 <= f.test[0]
            assert f.test[1] <= market.n_dev
    ff = final_fold(market, 12)
    assert ff.val[1] == market.n_dev and ff.test[0] == market.hold_start and ff.train[1] + 14 <= ff.val[0]
    assert market.hold_start - market.n_dev >= 24 + 2


@pytest.mark.parametrize("spec", [
    ar.Spec(Barrier(8, 1.5, 1.0), "clf", "logreg", "core"),
    ar.Spec(Barrier(8, 1.5, 1.0), "rule", "hour_bias", "none"),
    ar.Spec(Barrier(8, 1.5, 1.0), "reg", "hgb", "core"),
])
def test_development_results_do_not_depend_on_holdout_prices(market, spec):
    """Perturbar (muchísimo) los precios del holdout no puede alterar ningún resultado del desarrollo."""
    data2 = market.data.copy()
    cols = ["Open", "High", "Low", "Close"]
    data2.iloc[market.hold_start:, [data2.columns.get_loc(c) for c in cols]] *= 1.35
    m2 = _market(data2)
    out = []
    for m in (market, m2):
        ar._SHARED.clear()
        ar._SHARED["m"] = m
        out.append(ar.run_barrier((spec.barrier, [spec], []))[0])
    for fa, fb in zip(out[0]["folds"], out[1]["folds"]):
        assert fa["accepted"] == fb["accepted"] and fa["candidate"] == fb["candidate"]
        if fa["trades"] is not None:
            for k in fa["trades"]:
                np.testing.assert_allclose(fa["trades"][k], fb["trades"][k])


def test_same_inputs_same_registry_rows(market):
    spec = ar.Spec(Barrier(8, 1.5, 1.0), "clf", "logreg", "core")
    runs = []
    for _ in range(2):
        ar._SHARED.clear()
        ar._SHARED["m"] = market
        runs.append(ar.run_barrier((spec.barrier, [spec], [])))
    a, b = runs
    assert [f["candidate"] for f in a[0]["folds"]] == [f["candidate"] for f in b[0]["folds"]]
    fp = {"hashes": {}}
    assert ar.spec_hash(spec, fp, []) == ar.spec_hash(spec, fp, [])
    assert ar.spec_hash(spec, fp, []) != ar.spec_hash(ar.Spec(Barrier(12, 1.5, 1.0), "clf", "logreg", "core"), fp, [])


def test_grid_is_preregistered_and_bounded():
    grid = ar.build_grid(("core", "cross"))
    assert len({s.exp_id for s in grid}) == len(grid)
    assert len(ar.barriers()) == 30 and {b.horizon for b in ar.barriers()} == set(ar.HORIZONS)
    assert {(b.tp / b.sl) for b in ar.barriers() if b.sl == 1.0} == {1.0, 1.25, 1.5, 2.0}
    assert len(grid) < 1000  # tamaño acotado: el número de pruebas se declara y se corrige en el DSR


def test_holdout_gate_requires_every_condition():
    good = {"n_trades": 120, "expectancy_r": 0.05, "profit_factor": 1.2, "max_drawdown": -0.05}
    ok, fails = ar.holdout_gate(good, 0.01, {"x1.5": 0.02, "x2": 0.01}, 0.15)
    assert ok and not fails
    for patch, token in [({"n_trades": 10}, "holdout_trades"), ({"expectancy_r": -0.01}, "expectancy<=0"), ({"profit_factor": 0.9}, "profit_factor"),
                         ({"max_drawdown": -0.3}, "drawdown")]:
        ok, fails = ar.holdout_gate({**good, **patch}, 0.01, {"x1.5": 0.02, "x2": 0.01}, 0.15)
        assert not ok and any(token in f for f in fails)
    ok, fails = ar.holdout_gate(good, -0.02, {"x1.5": 0.02, "x2": 0.01}, 0.15)
    assert not ok and any("lcb95" in f for f in fails)
    ok, fails = ar.holdout_gate(good, 0.01, {"x1.5": 0.02, "x2": -0.01}, 0.15)
    assert not ok and any("cost_x2" in f for f in fails)


def test_only_validated_state_may_open_paper_positions():
    assert may_open_positions(VALIDATED, 0.55) and not may_open_positions(ABSTAIN, 0.55)
    assert not may_open_positions("RESEARCH_ONLY", 0.55) and not may_open_positions(VALIDATED, float("inf"))


def test_reality_check_does_not_reject_pure_noise_and_detects_a_planted_edge():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (400, 120))
    assert reality_check(noise, n_boot=400, seed=1)["rc_p"] > 0.10
    planted = noise.copy()
    planted[:, 7] += 0.35  # edge de 0.35 desviaciones/día
    r = reality_check(planted, n_boot=400, seed=1)
    assert r["rc_p"] < 0.05 and r["spa_p"] < 0.05


def test_noise_market_produces_no_validated_candidate(market):
    """Sobre un camino aleatorio (sin edge) con costes reales ningún experimento supera las puertas del desarrollo."""
    act_cfg = ar._activation_cfg()
    o = compute_outcomes(market, Barrier(8, 1.5, 1.0))
    spec = ar.Spec(Barrier(8, 1.5, 1.0), "clf", "logreg", "core")
    ar._SHARED.clear()
    ar._SHARED["m"] = market
    res = ar.run_barrier((spec.barrier, [spec], []))[0]
    act = ar.dev_activation(res, market, n_trials=100, trials_sr_std=0.05, rc_p=0.5)
    assert act["decision"] != "VALIDATED_DEV"
    assert act_cfg.ci_level == 0.95 and act_cfg.required_cost_multiplier == 1.5
    assert o.cost_r[np.isfinite(o.cost_r)].min() > 0
