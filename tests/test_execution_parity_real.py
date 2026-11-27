# Este archivo: pruebas de paridad de ejecucion con datos reales.
"""Paridad de ejecución con DATOS REALES de desarrollo (nunca el holdout): referencia independiente ↔ etiquetas ↔ backtest ↔ paper ↔ alpha."""

from __future__ import annotations

import numpy as np
import pytest

from ml_trading_pipeline import execution_parity_audit as epa
from ml_trading_pipeline.alpha_data import RAW_DIR, PRIMARY_FILE, Barrier, compute_outcomes, load_market

pytestmark = pytest.mark.skipif(not (RAW_DIR / PRIMARY_FILE).exists(), reason="datos reales EUR/USD M15 no disponibles")


@pytest.fixture(scope="module")
def dev():
    m = epa.dev_market(load_market())
    samples, sample_df = epa.sample_signals(m, per_side_per_barrier=24, pool=400, seed=3)
    return m, samples, sample_df


def test_audit_never_reads_the_sealed_holdout():
    full = load_market()
    m = epa.dev_market(full)
    assert m.n == full.n_dev < full.hold_start and m.index[-1] < full.cut_time


def test_sample_is_stratified_with_both_sides_and_same_bar_ties(dev):
    _, samples, df = dev
    assert {1, -1} == set(df["side"]) and set(df["barrier"]) == {b.key for b in epa.AUDIT_BARRIERS}
    assert {"SL", "TP", "TIME"} <= set(df["reason"]) and df["tie_sl_tp_same_bar"].any()
    assert set(df["spread"]) == set(epa.SPREADS) and df["session"].nunique() == 4 and df["atr_tercile"].nunique() == 3


def test_all_implementations_match_the_independent_reference_trade_by_trade(dev):
    m, samples, _ = dev
    tables = epa.build_alpha_tables(m, epa.AUDIT_BARRIERS, epa.SPREADS)
    summary, details = epa.compare(m, samples, tables)
    assert summary["n_compared"].sum() > 5_000
    assert summary["n_mismatch"].sum() == 0, details.head(10).to_string()
    assert summary.attrs["missing_trades"] == {"backtest": 0, "paper": 0}
    assert {"label", "alpha", "backtest", "paper"} == set(summary["impl"])


def test_parity_audit_detects_an_injected_cost_fault(dev, monkeypatch):
    """Prueba de mutación: si la referencia usara otro spread, la comparación tiene que fallar (la auditoría no es vacua)."""
    m, samples, _ = dev
    tables = epa.build_alpha_tables(m, epa.AUDIT_BARRIERS, epa.SPREADS)
    original = epa.reference_trade
    monkeypatch.setattr(epa, "reference_trade", lambda o, h, lo, c, atr, i, side, b, spread, slip=0.0: original(o, h, lo, c, atr, i, side, b, spread + 0.5, slip))
    summary, _ = epa.compare(m, samples[:40], tables)
    assert summary["n_mismatch"].sum() > 0


@pytest.mark.parametrize("density, barrier_index", [(0.05, 1), (0.50, 3)])
def test_alpha_engine_equals_backtester_for_every_cost_multiplier(density, barrier_index):
    m = epa.dev_market(load_market())
    res = epa.engine_vs_backtester(m, epa.AUDIT_BARRIERS[barrier_index], density, seed=5, label="t")
    assert res["passed"], res
    for k in ("x1", "x1.5", "x2"):
        assert res[f"{k}_same_trades"] and res[f"{k}_max_abs_r_diff"] < 1e-9
    assert res["max_one_open_position"] and res["tail_ok"]


def test_lot_cap_separates_planned_and_effective_risk():
    m, _ = epa._patch_atr(epa.dev_market(load_market()), 0.02, 0.15e-4, 9)
    res = epa.engine_vs_backtester(m, epa.AUDIT_BARRIERS[1], 0.15, seed=5, label="tiny_atr")
    assert res["lot_capped_trades"] > 0 and res["max_lots"] == pytest.approx(5.0)
    assert res["min_risk_ratio"] < 1.0
    assert res["identity_pnl_eq_r_x_effective_risk"]                   # PnL = R × riesgo EFECTIVO
    assert res["pnl_if_r_were_pnl_usd"] != pytest.approx(res["pnl_usd_total"])   # R × riesgo planeado sería un PnL falso


def test_cost_stress_schedule_is_recomputed_not_reused():
    """Falla observada: el calendario sin solapamiento de ×1 se reutilizaba en ×1.5/×2 aunque otro coste cambia las salidas."""
    m = epa.dev_market(load_market())
    o = compute_outcomes(m, Barrier(8, 1.5, 1.0))
    base, stress = o.exit_by_mult[1.0], o.exit_by_mult[2.0]
    assert np.array_equal(base, o.exit_idx)
    assert (base != stress).any()                                       # las salidas SÍ dependen del coste
