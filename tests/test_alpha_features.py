# Este archivo: pruebas de que las variables no usan datos del futuro.
"""Causalidad de las variables: recalcular con la serie truncada no cambia ninguna fila ya observada."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_trading_pipeline.alpha_features import FAMILIES_ALL, build_features, family_columns, family_of


def _synthetic(n: int = 2500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    idx = idx[(idx.dayofweek < 5)]
    n = len(idx)
    close = 1.10 + np.cumsum(rng.normal(0, 4e-4, n))
    high = close + np.abs(rng.normal(0, 2e-4, n))
    low = close - np.abs(rng.normal(0, 2e-4, n))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"Open": open_, "High": np.maximum.reduce([high, open_, close]), "Low": np.minimum.reduce([low, open_, close]),
                         "Close": close, "Volume": rng.integers(50, 500, n)}, index=idx)


def test_features_are_causal_under_truncation():
    data = _synthetic()
    others = {"gbpusd": _synthetic(seed=4), "usdjpy": _synthetic(seed=5), "dxy": _synthetic(seed=6)}
    full = build_features(data, others)
    cut = len(data) // 2 + 7
    part = build_features(data.iloc[:cut], {k: v[v.index <= data.index[cut - 1]] for k, v in others.items()})
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-9, atol=1e-9)


def test_levels_use_only_completed_previous_days_and_no_bfill():
    data = _synthetic()
    feats = build_features(data, None)
    first_day = data.index[0].normalize()
    in_first_day = feats.index.normalize() == first_day
    assert feats.loc[in_first_day, "dist_prev_day_high"].isna().all()  # no existe día previo completo
    # Un cambio futuro no altera el pasado.
    data2 = data.copy()
    data2.iloc[-50:, data2.columns.get_loc("High")] += 0.05
    f2 = build_features(data2, None)
    pd.testing.assert_frame_equal(feats.iloc[:-60], f2.iloc[:-60])


def test_every_feature_belongs_to_one_family():
    feats = build_features(_synthetic(), {"gbpusd": _synthetic(seed=4), "usdjpy": _synthetic(seed=5), "dxy": _synthetic(seed=6)})
    fam = {c: family_of(c) for c in feats.columns}
    assert "other" not in set(fam.values()), [c for c, f in fam.items() if f == "other"]
    assert set(family_columns(feats.columns, FAMILIES_ALL)) == {c for c, f in fam.items() if f != "contract"}
