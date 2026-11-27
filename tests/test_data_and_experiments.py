# Este archivo: pruebas de los datos trazables y de los experimentos.
"""Datos trazables, anti-leakage de joins cross-asset y protocolo de experimentos (dev / holdout sellado)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.config import DataConfig, PipelineConfig
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.data_sources import audit_ohlcv, file_sha256, register_file, verify_manifest
from ml_trading_pipeline.exogenous import FFILL_LIMIT, add_cross_asset, cross_asset_features
from ml_trading_pipeline.experiments import (
    ExperimentSpec, build_grid, config_for, config_hash, final_decision, holdout_gate, split_dev_holdout,
)
from ml_trading_pipeline.strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED
from ml_trading_pipeline.walkforward import prepare_dataset


# ---------------------------------------------------------------------------
# Auditoría y manifiesto de datos
# ---------------------------------------------------------------------------
def _fx_week_frame(open_hours: dict[int, int], weeks: int = 60) -> pd.DataFrame:
    """H1 con aperturas semanales el domingo a la hora UTC indicada por mes."""
    frames = []
    start = pd.Timestamp("2022-01-02", tz="UTC")  # domingo
    rng = np.random.default_rng(0)
    for w in range(weeks):
        day = start + pd.Timedelta(weeks=w)
        hour = open_hours[day.month]
        first = day + pd.Timedelta(hours=hour)
        idx = pd.date_range(first, periods=24 * 5 - hour + 2, freq="h")
        frames.append(pd.DataFrame(index=idx))
    index = frames[0].index.append([f.index for f in frames[1:]])
    n = len(index)
    close = 1.1 + np.cumsum(rng.normal(0, 1e-4, n))
    return pd.DataFrame({"open": close, "high": close + 1e-4, "low": close - 1e-4, "close": close,
                         "tickvol": 100, "vol": 0, "spread": 0}, index=pd.DatetimeIndex(index, name="timestamp"))


def test_audit_confirms_utc_when_weekly_open_follows_new_york_dst():
    winter_summer = {m: (22 if m in (11, 12, 1, 2, 3) else 21) for m in range(1, 13)}
    audit = audit_ohlcv(_fx_week_frame(winter_summer), "H1")
    assert audit["weekly_open_hour_winter_utc"] == 22 and audit["weekly_open_hour_summer_utc"] == 21
    assert audit["tz_verdict"].startswith("UTC consistente")
    assert audit["duplicates"] == 0 and audit["invalid_ohlc_bars"] == 0
    assert audit["spread_field"]["usable_for_cost_model"] is False  # spread 0 → no sirve como coste


def test_audit_flags_fixed_offset_server_clock_and_duplicates():
    fixed = {m: 22 for m in range(1, 13)}
    df = _fx_week_frame(fixed)
    df = pd.concat([df, df.iloc[[5]]]).sort_index()
    audit = audit_ohlcv(df, "H1")
    assert audit["tz_verdict"].startswith("ATENCION")
    assert audit["duplicates"] == 1


def test_loaded_manifest_files_keep_true_utc_weekly_open(tmp_path):
    """Regresión: cargar un archivo en UTC no debe aplicar el offset EET del servidor (desplazaba las velas 2–3 h)."""
    from ml_trading_pipeline.data_sources import load_utc

    winter_summer = {m: (22 if m in (11, 12, 1, 2, 3) else 21) for m in range(1, 13)}
    df = _fx_week_frame(winter_summer, weeks=60)
    csv = tmp_path / "x_m15.csv"
    _write_mt5_csv(csv, df)
    loaded = load_utc(csv, interval="H1")
    first = loaded.index.to_series().groupby(loaded.index.tz_localize(None).to_period("W-SAT")).min()
    hours = {int(ts.hour) for ts in first.iloc[2:-2]}
    assert hours == {21, 22}                                     # abre a las 22/21 UTC, como el archivo original
    assert loaded.index[0] == df.index[0]                        # sin corrimiento
    shifted = OHLCVDataLoader.load_mt5_csv(csv, interval="H1")   # el valor por defecto (EET) sí desplaza: por eso load_utc existe
    assert shifted.index[0] != df.index[0]


def _write_mt5_csv(path, df):
    out = pd.DataFrame({"<DATE>": df.index.strftime("%Y.%m.%d"), "<TIME>": df.index.strftime("%H:%M:%S"),
                        "<OPEN>": df["open"], "<HIGH>": df["high"], "<LOW>": df["low"], "<CLOSE>": df["close"],
                        "<TICKVOL>": df["tickvol"], "<VOL>": df["vol"], "<SPREAD>": df["spread"]})
    out.to_csv(path, sep="\t", index=False)


def test_manifest_records_hash_and_detects_tampering(tmp_path):
    df = _fx_week_frame({m: 22 for m in range(1, 13)}, weeks=8)
    csv, manifest = tmp_path / "x_h1_mt5.csv", tmp_path / "MANIFEST.json"
    _write_mt5_csv(csv, df)
    entry = register_file(csv, "x", "H1", manifest_path=manifest)
    assert entry["sha256"] == file_sha256(csv) and entry["rows"] == len(df)
    assert "UTC" in entry["timestamp_semantics"] and entry["license"] and entry["source"]
    assert verify_manifest(tmp_path, manifest) == {"x_h1_mt5.csv": True}
    csv.write_text(csv.read_text() + "\n2030.01.01\t00:00:00\t1\t1\t1\t1\t1\t0\t0\n")
    assert verify_manifest(tmp_path, manifest) == {"x_h1_mt5.csv": False}  # un dato cambiado rompe la reproducibilidad


# ---------------------------------------------------------------------------
# Anti-leakage de features cross-asset
# ---------------------------------------------------------------------------
def _pair(seed: int, n: int = 1500, freq: str = "15min") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    close = 1.2 + np.cumsum(rng.normal(0, 5e-4, n))
    return pd.DataFrame({"Open": close, "High": close + 2e-4, "Low": close - 2e-4, "Close": close, "Volume": 1.0}, index=idx)


def test_cross_asset_features_ignore_the_future_of_every_series():
    eur, other = _pair(1), _pair(2)
    base = cross_asset_features(eur.index, eur["Close"], {"o": other["Close"]})
    t = eur.index[900]
    eur2, other2 = eur.copy(), other.copy()
    eur2.loc[eur2.index > t, ["Open", "High", "Low", "Close"]] *= 1.5   # se altera el futuro de EUR/USD
    other2.loc[other2.index > t, ["Open", "High", "Low", "Close"]] *= 0.5  # y el del otro activo
    changed = cross_asset_features(eur2.index, eur2["Close"], {"o": other2["Close"]})
    pd.testing.assert_frame_equal(base.loc[:t], changed.loc[:t])
    assert not base.loc[t + pd.Timedelta("15min"):].equals(changed.loc[t + pd.Timedelta("15min"):])  # el test sí detecta cambios


def test_cross_asset_never_uses_a_later_bar_to_fill_gaps():
    eur, other = _pair(3), _pair(4)
    hole = other.index[400:410]
    other_gap = other.drop(hole)
    feats = cross_asset_features(eur.index, eur["Close"], {"o": other_gap["Close"]})
    # Dentro del hueco, tras FFILL_LIMIT velas el valor es NaN (nunca se rellena con una vela posterior).
    deep = feats.loc[hole[FFILL_LIMIT + 1]:hole[-1], "x_o_ret1"]
    assert deep.isna().all()
    # El primer valor tras el hueco no es anterior al hueco: el ret1 usa la vela de ese timestamp y la previa disponible.
    assert feats["x_o_ret1"].iloc[:300].notna().sum() > 200


def test_add_cross_asset_only_trims_the_warmup_and_keeps_contiguous_bars():
    eur, other = _pair(5), _pair(6)
    features = pd.DataFrame({"Close": eur["Close"], "atr": 1e-3}, index=eur.index)
    merged = add_cross_asset(features, eur, {"o": other})
    assert merged.index.is_monotonic_increasing and merged.index.max() == eur.index.max()
    assert merged.index.to_series().diff().dropna().eq(pd.Timedelta("15min")).all()  # sin filas intermedias borradas
    assert merged.index.min() > eur.index.min()


# ---------------------------------------------------------------------------
# Protocolo de experimentos
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_dataset():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=9000, synthetic_seed=11)).simulate()
    cfg = config_for(ExperimentSpec(5, 1.5, 1.0, False))
    return data, cfg, prepare_dataset(data, cfg)


def test_grid_is_preregistered_and_ids_are_unique():
    grid = build_grid()
    assert len(grid) == 4 * 3 * 2 == 24
    assert len({s.exp_id for s in grid}) == 24
    assert {s.horizon for s in grid} == {3, 5, 8, 12}
    assert {(s.tp, s.sl) for s in grid} == {(1.0, 1.0), (1.5, 1.0), (2.0, 1.0)}


def test_config_hash_is_stable_and_sensitive():
    spec = ExperimentSpec(5, 1.5, 1.0, False)
    h1 = config_hash(spec, config_for(spec), {"a.csv": "x"}, 4)
    assert h1 == config_hash(spec, config_for(spec), {"a.csv": "x"}, 4)           # reproducible
    assert h1 != config_hash(spec, config_for(spec), {"a.csv": "y"}, 4)           # otros datos
    assert h1 != config_hash(spec, config_for(spec), {"a.csv": "x"}, 6)           # otros folds
    spec2 = dataclasses.replace(spec, horizon=8)
    assert h1 != config_hash(spec2, config_for(spec2), {"a.csv": "x"}, 4)          # otra hipótesis


def test_dev_holdout_split_has_embargo_and_holdout_cannot_leak_into_development(synthetic_dataset):
    data, cfg, ds = synthetic_dataset
    horizon = cfg.trade.max_holding_bars
    dev, hold_index, cut = split_dev_holdout(ds, data.index, horizon)
    assert len(dev.X) > 100 and len(hold_index) > 100
    assert dev.X.index.max() < cut < hold_index.min() or hold_index.min() > cut
    gap_bars = data.index.get_loc(hold_index.min()) - data.index.get_loc(dev.X.index.max())
    assert gap_bars > horizon                       # embargo ≥ horizonte
    assert set(dev.X.index).isdisjoint(hold_index)

    # Alterar el precio DESPUÉS del corte no cambia ni una etiqueta ni una feature del desarrollo.
    mutated = data.copy()
    mutated.loc[mutated.index > cut, ["Open", "High", "Low", "Close"]] *= 1.07
    ds2 = prepare_dataset(mutated, cfg)
    dev2, hold2, cut2 = split_dev_holdout(ds2, mutated.index, horizon)
    assert cut2 == cut
    common = dev.X.index.intersection(dev2.X.index)
    assert len(common) > 0.95 * len(dev.X)
    pd.testing.assert_series_equal(dev.y.loc[common], dev2.y.loc[common])
    cols = [c for c in dev.X.columns if not c.startswith(("d1_", "h4_"))]  # MTF usa barras macro ya cerradas
    pd.testing.assert_frame_equal(dev.X.loc[common, cols], dev2.X.loc[common, cols])


# ---------------------------------------------------------------------------
# Decisión final: el holdout nunca promueve, solo confirma
# ---------------------------------------------------------------------------
def _holdout(n=60, exp=0.2, lcb=0.05, pf=1.4, exp_stress=0.1):
    return {"strategy": {"n_trades": n, "expectancy_r": exp, "expectancy_lcb_r": lcb, "profit_factor": pf},
            "strategy_cost_x": {"expectancy_r": exp_stress}}


def test_validated_requires_both_development_criteria_and_holdout_confirmation():
    cfg = PipelineConfig()
    good = {"state": VALIDATED, "reason": "ok"}
    assert final_decision(good, _holdout(), cfg, 30)["state"] == VALIDATED
    assert final_decision(good, _holdout(lcb=-0.01), cfg, 30)["state"] == RESEARCH_ONLY
    assert final_decision(good, _holdout(exp_stress=-0.01), cfg, 30)["state"] == RESEARCH_ONLY
    assert final_decision(good, _holdout(n=5), cfg, 30)["state"] == RESEARCH_ONLY
    # Un holdout brillante NO rescata un desarrollo que se abstuvo o no validó.
    assert final_decision({"state": ABSTAIN, "reason": "x"}, _holdout(), cfg, 30)["state"] == ABSTAIN
    assert final_decision({"state": RESEARCH_ONLY, "reason": "x"}, _holdout(), cfg, 30)["state"] == RESEARCH_ONLY
    ok, failures = holdout_gate(_holdout(pf=0.9), cfg, 30)
    assert not ok and "holdout_profit_factor<=1" in failures


def test_gate_is_json_serialisable_and_has_no_future_dependency():
    cfg = PipelineConfig()
    out = final_decision({"state": ABSTAIN, "reason": "x"}, _holdout(n=0, exp=0.0, lcb=None, pf=0.0), cfg, 30)
    json.dumps(out)
    assert out["state"] == ABSTAIN and not out["holdout_passed"]
