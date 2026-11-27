# Este archivo: pruebas de las metricas avanzadas.
import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import advanced_metrics as am
from ml_trading_pipeline.metrics import FinancialMetrics, infer_periods_per_year


def test_madl_rewards_correct_direction():
    r = np.array([0.01, -0.02, 0.03])
    assert am.madl(r, r) == pytest.approx(-np.mean(np.abs(r)))
    assert am.madl(r, -r) == pytest.approx(np.mean(np.abs(r)))


def test_gmadl_bounded_by_madl_and_tail_weighting():
    r = np.array([0.01, -0.02, 0.03, -0.05])
    assert am.gmadl(r, r, b=1) < 0
    assert abs(am.gmadl(r, r, a=1e6, b=1)) == pytest.approx(0.5 * np.mean(np.abs(r)), rel=1e-6)
    # En puntos básicos (|R| > 1), b=2 pondera más las colas que b=1.
    bps = r * 1e4
    assert am.gmadl(bps, bps, b=2) < am.gmadl(bps, bps, b=1) < 0


def test_wei_is_magnitude_weighted_error():
    r = np.array([1.0, -3.0, 1.0])
    f = np.array([1.0, 1.0, 0.0])  # el tercero no está activo
    assert am.weighted_error_index(r, f) == pytest.approx(3.0 / 4.0)


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert am.expected_calibration_error(y, p) < 0.02
    assert am.brier_skill_score(y, p) > 0.2
    assert am.brier_skill_score(y, np.full(p.size, y.mean())) == pytest.approx(0.0, abs=1e-12)


def test_psr_and_cvar():
    rng = np.random.default_rng(1)
    good = rng.normal(0.001, 0.01, 5000)
    assert am.probabilistic_sharpe_ratio(good) > 0.95
    assert am.probabilistic_sharpe_ratio(-good) < 0.05
    assert am.conditional_value_at_risk(good, 0.05) <= am.value_at_risk(good, 0.05)


def test_sharpe_annualisation_uses_real_frequency():
    idx_h1 = pd.date_range("2024-01-01", periods=500, freq="1h", tz="UTC")
    idx_m15 = pd.date_range("2024-01-01", periods=500, freq="15min", tz="UTC")
    assert infer_periods_per_year(idx_h1) == 24 * 252
    assert infer_periods_per_year(idx_m15) == 96 * 252
    rng = np.random.default_rng(3)
    values = 10_000 * np.cumprod(1 + rng.normal(1e-4, 1e-3, 500))
    s_h1 = FinancialMetrics.sharpe_ratio(pd.Series(values, index=idx_h1))
    s_m15 = FinancialMetrics.sharpe_ratio(pd.Series(values, index=idx_m15))
    assert s_m15 / s_h1 == pytest.approx(2.0)
