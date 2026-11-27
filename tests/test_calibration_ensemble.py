# Este archivo: pruebas de la calibracion y del ensamble.
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.calibration import MonotoneSplineCalibrator
from ml_trading_pipeline.config import FeatureConfig, ModelConfig
from ml_trading_pipeline.ensemble import ProbabilityEnsemble
from ml_trading_pipeline.model import TradingClassifier


def _miscalibrated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.beta(2, 5, n)
    y = (rng.uniform(size=n) < true_p).astype(int)
    raw = np.clip(true_p ** 0.4, 0, 1)  # sobreconfianza sistemática
    return raw, y


def test_monotone_spline_improves_brier_and_preserves_ranking():
    raw, y = _miscalibrated()
    cal = MonotoneSplineCalibrator().fit(raw[:3000], y[:3000])
    p = cal.predict(raw[3000:])
    assert brier_score_loss(y[3000:], p) < brier_score_loss(y[3000:], raw[3000:])
    grid = np.linspace(0.001, 0.999, 500)
    assert np.all(np.diff(cal.predict(grid)) >= -1e-12)  # monótona
    # Monótona ⇒ el AUC solo puede variar por empates introducidos en mesetas.
    assert abs(roc_auc_score(y[3000:], p) - roc_auc_score(y[3000:], raw[3000:])) < 5e-3
    assert cal.describe()["method"] in {"platt", "cubic_bspline_monotone"}


def _dataset(n=1500, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)], index=idx)
    logits = 1.2 * X["f0"] - 0.8 * X["f1"] + 0.3 * X["f2"] * X["f3"] - 1.0
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(int), index=idx)
    return X, y


def test_probability_ensemble_weights_on_simplex():
    X, y = _dataset()
    ens = ProbabilityEnsemble(members=("rf", "et", "hgb"), n_estimators=60, n_jobs=1).fit(X, y)
    assert abs(sum(ens.weights_.values()) - 1.0) < 1e-9
    assert all(w >= -1e-12 for w in ens.weights_.values())
    p = ens.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1.0)


def test_trading_classifier_ensemble_robust_calibration_roundtrip(tmp_path):
    X, y = _dataset(2000)
    cfg = ModelConfig(model_type="ensemble", robust_calibration=True, n_estimators=60,
                      ensemble_members=("rf", "hgb"), n_jobs=1)
    model = TradingClassifier(cfg)
    model.fit(X.iloc[:1200], y.iloc[:1200], X_val=X.iloc[1200:1600], y_val=y.iloc[1200:1600])
    assert model.calibration_report_["val_brier_calibrated"] <= model.calibration_report_["val_brier_raw"] + 1e-9
    p = model.predict_probability(X.iloc[1600:])
    assert np.isfinite(p).all() and p.std() > 0
    art = ModelArtifact.save(tmp_path / "m", model.model, X.iloc[:1200], FeatureConfig(), 0.4, timeframe="H1")
    row = X.iloc[[1700]]
    assert abs(art.predict_probability(row) - model.predict_probability(row)[0]) < 1e-12
