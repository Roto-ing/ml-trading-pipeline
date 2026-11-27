# Este archivo: pruebas de la auditoria de costes.
"""Modelos de coste, comparación mid/bid-ask y regla «no reducir costes sin evidencia»."""

from __future__ import annotations

import numpy as np
import pytest

from ml_trading_pipeline import cost_audit as ca
from ml_trading_pipeline.alpha_data import RAW_DIR, PRIMARY_FILE, Barrier, load_market
from ml_trading_pipeline.execution_parity_audit import dev_market

needs_data = pytest.mark.skipif(not (RAW_DIR / PRIMARY_FILE).exists(), reason="datos reales no disponibles")


def _ticks(session_means: dict[str, float], n: int = 4000, rollover_mean: float = 1.0) -> dict:
    return {"by_session": {s: {"n_ticks": n, "mean": v, "median": 0.0, "p99": 2.0 if v else 0.0} for s, v in session_means.items()},
            "by_hour": [{"hour": h, "n_ticks": 600, "mean": rollover_mean, "p99": 3.0} for h in ca.ROLLOVER_HOURS],
            "by_vol_tercile": [{"n_ticks": 3000, "mean": x, "p99": 1.0} for x in (0.02, 0.01, 0.04)]}


def test_without_tick_evidence_empirical_models_degrade_to_the_contract_not_to_zero():
    models = {m.name: m for m in ca.build_cost_models(None)}
    assert set(models) == {"fixed", "empirical_by_session", "empirical_by_volatility", "worst_case"}
    for name in ("empirical_by_session", "empirical_by_volatility"):
        assert models[name].evidence == "none"
        assert set(models[name].by_session.values() or models[name].by_vol_tercile) == {ca.CONTRACT_SPREAD}
    assert models["worst_case"].evidence == "assumption"
    assert max(models["worst_case"].by_session.values()) >= 2 * ca.CONTRACT_SPREAD and models["worst_case"].rollover_spread >= 4 * ca.CONTRACT_SPREAD


def test_measured_models_use_the_mean_not_the_median_and_keep_the_rollover():
    sess = {"asia": 0.0, "londres": 0.0, "solape_ny": 0.0, "tarde": 0.07}
    models = {m.name: m for m in ca.build_cost_models(_ticks(sess))}
    emp = models["empirical_by_session"]
    assert emp.evidence == "measured" and emp.by_session == sess and emp.rollover_spread == pytest.approx(1.0)
    assert models["empirical_by_volatility"].by_vol_tercile == (0.02, 0.01, 0.04)


def test_insufficient_ticks_in_one_session_keeps_the_contract():
    ticks = _ticks({"asia": 0.0, "londres": 0.0, "solape_ny": 0.0, "tarde": 0.07})
    ticks["by_session"]["asia"]["n_ticks"] = 10
    assert {m.name: m for m in ca.build_cost_models(ticks)}["empirical_by_session"].evidence == "none"


@needs_data
def test_spread_vector_follows_session_rollover_and_worst_case_never_below_contract():
    m = dev_market(load_market())
    hours = m.index.hour.to_numpy()
    wc = {x.name: x for x in ca.build_cost_models(None)}["worst_case"].spread_vector(m)
    assert (wc >= ca.CONTRACT_SPREAD).all() and (wc[np.isin(hours, ca.ROLLOVER_HOURS)] >= 4 * ca.CONTRACT_SPREAD).all()
    fx = {x.name: x for x in ca.build_cost_models(None)}["fixed"].spread_vector(m)
    assert set(np.unique(fx)) == {ca.CONTRACT_SPREAD}


@needs_data
def test_composed_outcomes_equal_the_single_level_table_when_the_model_is_constant():
    m = dev_market(load_market())
    b = Barrier(8, 1.5, 1.0)
    fixed = {x.name: x for x in ca.build_cost_models(None)}["fixed"]
    composed = ca.outcomes_for_model(m, b, fixed, (1.0, 1.5))
    from ml_trading_pipeline.alpha_data import compute_outcomes
    ref = compute_outcomes(m, b, (1.0, 1.5))
    for mult in (1.0, 1.5):
        assert np.allclose(composed.r[mult], ref.r[mult], equal_nan=True)
        assert np.array_equal(composed.exit_by_mult[mult], ref.exit_by_mult[mult])


@needs_data
def test_vector_contract_mode_reproduces_the_label_kernel_and_quote_mode_stays_close():
    m = dev_market(load_market())
    b = Barrier(8, 1.5, 1.0)
    assert max(ca.verify_vector_matches_kernel(m, b).values()) < 1e-9
    cq = ca.contract_vs_quote(m, b, (0.8,))
    assert (cq["delta_pips_quote_minus_contract"].abs() < 0.2).all()        # el contrato no es optimista ni pesimista en más de 0.2 pip
    assert (cq["pct_tp_quote"] < cq["pct_tp_contract"]).all()               # con bid/ask el TP se toca menos veces


@needs_data
def test_baselines_lose_money_under_the_contract_cost():
    m = dev_market(load_market())
    fixed = {x.name: x for x in ca.build_cost_models(None)}["fixed"]
    res = ca.baselines_under_models(m, [fixed], (Barrier(8, 1.5, 1.0),))
    assert (res[res.cost_mult == 1.0]["mean_r"] < 0).all()
    assert (res[res.cost_mult == 1.5]["mean_r"] < res[res.cost_mult == 1.0]["mean_r"].min()).all()
