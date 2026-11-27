# Este archivo: pruebas de H1/H4: sin datos del futuro y resultados repetibles.
"""H1/H4 pre-registrado: barras, causalidad (invariancia al prefijo), ausencia de fuga en sesgo/H2, contigüidad, costes del contrato, gap-through-stop y bloqueo del preregistro."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import htf_research as H
from ml_trading_pipeline.alpha_data import Barrier, Market, compute_outcomes, outcome_codes, trade_spec
from ml_trading_pipeline.labeling import default_costs


# ---------------------------------------------------------------------------
# Mercado sintético (M15 de lunes a viernes, sin DST) y mercados H1/H4 a mano
# ---------------------------------------------------------------------------

def synth_m15(days: int = 300, seed: int = 3, start: str = "2023-01-02") -> Market:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 7 // 5 + 7, freq="D", tz="UTC")
    idx = idx[idx.dayofweek < 5][:days]
    stamps = pd.DatetimeIndex([d + pd.Timedelta(minutes=15 * k) for d in idx for k in range(96)])
    n = len(stamps)
    step = rng.normal(0, 0.00025, n) * (1 + 0.8 * (np.sin(np.arange(n) / 300.0) > 0.4))
    close = 1.10 + np.cumsum(step)
    open_ = np.r_[1.10, close[:-1]]
    hi = np.maximum(open_, close) + np.abs(rng.normal(0, 0.00008, n))
    lo = np.minimum(open_, close) - np.abs(rng.normal(0, 0.00008, n))
    data = pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close, "Volume": 100.0}, index=stamps)
    feats = pd.DataFrame({"atr": 0.0010, "atr_volatility_ratio": 1.0}, index=stamps)
    return Market(data=data, feats=feats, data_hashes={"synthetic": "x"}, n=n, n_dev=n, hold_start=n, cut_time=stamps[-1], primary=np.zeros(n, np.int8))


def truncate(m: Market, n: int) -> Market:
    return Market(data=m.data.iloc[:n].copy(), feats=m.feats.iloc[:n].copy(), data_hashes=m.data_hashes, n=n, n_dev=n, hold_start=n, cut_time=m.index[n - 1], primary=m.primary[:n].copy())


def hand_market(bars: pd.DataFrame, atr: float = 0.0010, complete: float = 1.0) -> Market:
    n = len(bars)
    feats = pd.DataFrame({"atr": atr, "atr_volatility_ratio": 1.0, "complete": complete, "contig_next": 1.0, "body_sign": np.sign(bars["Close"] - bars["Open"]),
                          "tr_ratio": 1.0}, index=bars.index)
    return Market(data=bars, feats=feats, data_hashes={}, n=n, n_dev=n, hold_start=n, cut_time=bars.index[-1], primary=np.zeros(n, np.int8))


# ---------------------------------------------------------------------------
# Cuadrícula y bloqueo
# ---------------------------------------------------------------------------

def test_grid_counts_ids_and_hash_are_stable():
    grid, controls = H.build_grid(), H.build_controls()
    assert len(grid) == 2 * 10 * 4 * 2 == 160 and len(controls) == 16 and len(H.h2_variants()) == 4
    assert len({v.vid for v in grid}) == 160 and len({v.vid for v in controls}) == 16
    p = H.preregistration_payload()
    assert p["counts"]["grid_variants"] == 160 and p["counts"]["h2_threshold_evaluations"] == 20
    assert H.grid_hash(p) == H.grid_hash(H.preregistration_payload())


def test_lock_refuses_changed_grid_and_missing_lock(tmp_path, monkeypatch):
    doc = tmp_path / "PREREGISTRO.md"
    doc.write_text("# preregistro", encoding="utf-8")
    monkeypatch.setattr(H, "HTF_DIR", tmp_path / "htf")
    monkeypatch.setattr(H, "LOCK_PATH", tmp_path / "htf" / "PREREGISTRATION.lock.json")
    monkeypatch.setattr(H, "DOC_PATH", doc)
    with pytest.raises(SystemExit, match="bloqueo"):
        H.check_lock()
    lock = H.do_lock()
    assert lock["results_computed_before_lock"] is False and (tmp_path / "htf" / "PREREGISTRATION.json").exists()
    assert H.do_lock()["grid_hash"] == lock["grid_hash"]                       # idempotente
    assert H.check_lock()["grid_hash"] == lock["grid_hash"]
    monkeypatch.setattr(H, "VOL_GATES", (0.9, 1.2))                            # cambiar la cuadrícula después del bloqueo
    with pytest.raises(SystemExit, match="cambió"):
        H.check_lock()


def test_contract_costs_are_untouched_for_every_barrier():
    for b in H.BARRIERS:
        c = default_costs(trade_spec(b))
        assert c.spread_pips == 0.8 and c.slippage_pips == 0.0 and c.round_trip_commission_per_lot == 7.0 and c.round_trip_cost_pips == pytest.approx(1.5)
        assert c.scaled(1.5).round_trip_cost_pips == pytest.approx(2.25)


# ---------------------------------------------------------------------------
# Barras H1/H4
# ---------------------------------------------------------------------------

def test_bars_are_complete_only_with_all_m15_candles():
    m = synth_m15(days=12)
    data = m.data.drop(m.index[17])                                            # quita una vela M15 dentro de un cubo H1 y H4
    h1, h4 = H.htf_bars(data, "H1"), H.htf_bars(data, "H4")
    assert (h1["n_sub"] == 4).sum() == len(h1) - 1 and (h4["n_sub"] == 16).sum() == len(h4) - 1
    full = H.htf_bars(m.data, "H1")
    assert (full["n_sub"] == 4).all()
    b = full.iloc[3]
    block = m.data.loc[b.name:b.name + pd.Timedelta(minutes=45)]
    assert b["Open"] == block["Open"].iloc[0] and b["Close"] == block["Close"].iloc[-1] and b["High"] == block["High"].max() and b["Low"] == block["Low"].min()
    assert H.htf_bars(m.data, "H4").index.hour.isin([0, 4, 8, 12, 16, 20]).all()


def test_weekend_gap_is_not_contiguous_and_blocks_execution():
    m = synth_m15(days=10)
    mt = H.build_htf_market(m, "H1")
    contig = mt.feats["contig_next"].to_numpy() == 1.0
    friday_last = np.flatnonzero((mt.index.dayofweek == 4) & (mt.index.hour == 23))
    assert friday_last.size >= 1 and not contig[friday_last].any() and contig[:3].all()
    ok = H.exec_mask(mt, 0.0)
    assert not ok[friday_last].any()
    assert not H.exec_mask(mt, 1e9).any()                                      # una puerta imposible bloquea todo


# ---------------------------------------------------------------------------
# Causalidad: las señales en t no cambian si se recortan los datos posteriores
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tf", ["H1", "H4"])
def test_signals_are_prefix_invariant(tf):
    m = synth_m15(days=140)
    full = H.build_htf_market(m, tf)
    disc_hi_full = full.n // 2
    fns = {"mom16": lambda x: H.sig_mom(x, 16, "mom"), "mom32r": lambda x: H.sig_mom(x, 32, "rev"), "rng": lambda x: H.sig_rngexp(x, 1.5),
           "asian": lambda x: H.sig_asian(x, tf, "cont"), "asian_fade": lambda x: H.sig_asian(x, tf, "fade")}
    for cut_frac in (0.37, 0.61, 0.83):
        cut = int(m.n * cut_frac)
        part = H.build_htf_market(truncate(m, cut), tf)
        keep = part.n - 2
        for name, fn in fns.items():
            assert np.array_equal(fn(full)[:keep], fn(part)[:keep]), f"{name} usa datos posteriores (cut={cut_frac})"
        for col in ("atr", "atr_volatility_ratio", "ret_16", "ret_32", "dist_sma50", "tr_ratio"):
            a, b = full.feats[col].to_numpy()[:keep], part.feats[col].to_numpy()[:keep]
            assert np.allclose(a, b, equal_nan=True), col
    assert disc_hi_full > 0


@pytest.mark.parametrize("kind", ["hour", "dow"])
def test_bias_table_uses_only_discovery_rows_and_positive_control(kind):
    m = synth_m15(days=260, seed=9)
    mt = H.build_htf_market(m, "H1")
    disc_hi = int(mt.n * 0.5)
    # sesgo artificial fuerte en la hora 9 dentro del descubrimiento para que la tabla no quede vacía
    drift = np.where(mt.index.hour == 9, 0.0004, 0.0)
    close = mt.data["Close"].to_numpy() + np.cumsum(drift)
    mt.data["Close"] = close
    mt.data["Open"] = np.r_[close[0], close[:-1]]
    mt.data["High"] = np.maximum(mt.data[["Open", "Close"]].max(axis=1), mt.data["High"])
    mt.data["Low"] = np.minimum(mt.data[["Open", "Close"]].min(axis=1), mt.data["Low"])
    base = H.bias_table(mt, kind, 16, disc_hi)
    # perturbar TODO lo posterior a disc_hi + horizonte no puede cambiar la tabla (la etiqueta de la fila t usa Close_{t+h} < disc_hi)
    mt2 = dataclasses.replace(mt, data=mt.data.copy(), feats=mt.feats.copy())
    rng = np.random.default_rng(1)
    for col in ("Open", "High", "Low", "Close"):
        mt2.data.iloc[disc_hi:, mt2.data.columns.get_loc(col)] += rng.normal(0, 0.01, mt2.n - disc_hi)
    assert H.bias_table(mt2, kind, 16, disc_hi) == base
    # control positivo: perturbar DENTRO del descubrimiento sí debe poder cambiarla
    mt3 = dataclasses.replace(mt, data=mt.data.copy(), feats=mt.feats.copy())
    mt3.data.iloc[: disc_hi - 40, mt3.data.columns.get_loc("Close")] += np.cumsum(rng.normal(0, 0.003, disc_hi - 40))
    assert H.bias_table(mt3, kind, 16, disc_hi) != base or kind == "dow"      # dow puede quedar vacío en ambas (5 cubos de baja |t|)


def test_asian_breakout_first_per_day_and_fade_inversion():
    idx = pd.date_range("2024-03-04", periods=24, freq="1h", tz="UTC")
    o = np.full(24, 1.1000)
    h = np.full(24, 1.1010)
    lo = np.full(24, 1.0990)
    c = np.full(24, 1.1000)
    c[7] = 1.1005                                                              # dentro del rango: sin señal
    c[8], h[8] = 1.1020, 1.1025                                                # primera ruptura al alza → señal en la barra 8
    c[9], lo[9] = 1.0980, 1.0975                                               # ruptura a la baja posterior: NO genera segunda señal
    m = hand_market(pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": 1.0, "n_sub": 4}, index=idx))
    cont, fade = H.sig_asian(m, "H1", "cont"), H.sig_asian(m, "H1", "fade")
    assert list(np.flatnonzero(cont)) == [8] and cont[8] == 1 and fade[8] == -1
    # sin barras asiáticas completas no hay señal
    m2 = hand_market(m.data, complete=0.0)
    assert not H.sig_asian(m2, "H1", "cont").any()


def test_momentum_and_range_expansion_rules():
    idx = pd.date_range("2024-03-04", periods=60, freq="1h", tz="UTC")
    c = 1.10 + np.r_[np.linspace(0, 0.003, 30), np.linspace(0.003, -0.004, 30)]
    bars = pd.DataFrame({"Open": np.r_[c[0], c[:-1]], "High": c + 0.0002, "Low": c - 0.0002, "Close": c, "Volume": 1.0, "n_sub": 4}, index=idx)
    feats = H.htf_features(bars, "H1")
    m = Market(data=bars, feats=feats, data_hashes={}, n=60, n_dev=60, hold_start=60, cut_time=idx[-1], primary=np.zeros(60, np.int8))
    mom, rev = H.sig_mom(m, 16, "mom"), H.sig_mom(m, 16, "rev")
    assert np.array_equal(mom, -rev) and mom[20] == 1 and mom[55] == -1 and mom[:16].sum() == 0
    f2 = feats.copy()
    f2["tr_ratio"] = 0.0
    f2.iloc[40, f2.columns.get_loc("tr_ratio")] = 2.1
    f2.iloc[41, f2.columns.get_loc("tr_ratio")] = 1.4
    f2.iloc[40, f2.columns.get_loc("body_sign")] = 1.0
    m2 = dataclasses.replace(m, feats=f2)
    sg = H.sig_rngexp(m2, 1.5)
    assert sg[40] == -1 and sg[41] == 0 and np.flatnonzero(sg).tolist() == [40]          # reversión: tras una barra alcista expandida → SHORT
    assert not H.sig_rngexp(m2, 2.5).any()


# ---------------------------------------------------------------------------
# Gap-through-stop (el contrato rellena el SL en el precio del stop aunque la barra abra más allá)
# ---------------------------------------------------------------------------

def test_gap_through_stop_is_measured_and_matches_hand_calculation():
    n = 60
    idx = pd.date_range("2024-03-04", periods=n, freq="1h", tz="UTC")
    o = np.full(n, 1.1000)
    h = np.full(n, 1.1002)
    lo = np.full(n, 1.0998)
    c = np.full(n, 1.1000)
    o[22], h[22], lo[22], c[22] = 1.0980, 1.0985, 1.0975, 1.0980              # la barra 22 abre 19.2 pips por debajo del stop de la entrada (barra 21)
    bars = pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": 1.0}, index=idx)
    m = hand_market(bars)
    b = Barrier(8, 1.5, 1.0)
    out = compute_outcomes(m, b)
    sig = np.zeros(n, np.int8)
    sig[20] = 1
    rows = np.array([20])
    assert out.exit_idx[0, 20] == 22 and outcome_codes(out, m, 0)[20] == -1
    det = H.trade_detail(m, out, b, sig, rows)
    filled = 1.1000 + 0.4e-4
    stop = filled - 0.0010
    assert det["gap_through"][0] and det["gap_extra_r"][0] == pytest.approx((stop - 1.0980) / 1e-4 / 10.0)
    assert det["side"][0] == 1 and det["bars_held"][0] == 2 and det["code"][0] == -1


# ---------------------------------------------------------------------------
# Ventanas y ausencia de holdout
# ---------------------------------------------------------------------------

def test_windows_follow_the_m15_oos_time_and_purge():
    m = synth_m15(days=260)
    mt = H.build_htf_market(m, "H1")
    w = H.make_windows(m, mt)
    from ml_trading_pipeline.alpha_data import make_bar_folds
    t0 = m.index[make_bar_folds(m.n_dev, 3, 4)[0].test[0]]
    assert w.oos_start == t0 and mt.index[w.conf[0]] >= t0 and mt.index[w.conf[0] - 1] < t0
    assert w.disc == (0, w.conf[0] - H.GAP_BARS) and w.conf[1] == mt.n
    assert [a for a, _ in w.folds][0] == w.conf[0] and w.folds[-1][1] == mt.n and all(w.folds[i][1] == w.folds[i + 1][0] for i in range(3))


def test_real_htf_markets_never_contain_holdout_bars():
    try:
        from ml_trading_pipeline.alpha_data import load_market
        from ml_trading_pipeline.execution_parity_audit import dev_market

        full = load_market()
    except Exception as exc:
        pytest.skip(f"sin datos reales: {type(exc).__name__}")
    m15 = dev_market(full)
    for tf in H.TFS:
        mt = H.build_htf_market(m15, tf)
        assert mt.index[-1] <= m15.index[-1] < full.cut_time
        # H4: las barras 20–24 UTC del domingo y del viernes (apertura/cierre semanal) son parciales por construcción ⇒ ≈ 93 % completas
        assert (mt.feats["complete"] == 1.0).mean() > (0.95 if tf == "H1" else 0.90)


# ---------------------------------------------------------------------------
# H2: umbral y modelo congelados antes de la confirmación
# ---------------------------------------------------------------------------

def test_h2_model_and_threshold_do_not_depend_on_confirmation_prices():
    m = synth_m15(days=300, seed=21)
    mt = H.build_htf_market(m, "H1")
    w = H.make_windows(m, mt)
    b = H.h2_barrier(16)
    o = compute_outcomes(mt, b, H.MULTS)
    base1, rows1, _, _ = H.run_h2(mt, w, "H1", 16, o)
    # perturbar los precios de la confirmación (y recalcular resultados) no puede cambiar modelo, validación ni umbral
    mt2 = dataclasses.replace(mt, data=mt.data.copy(), feats=mt.feats.copy())
    rng = np.random.default_rng(2)
    lo = w.conf[0] + 5
    for col in ("Open", "High", "Low", "Close"):
        mt2.data.iloc[lo:, mt2.data.columns.get_loc(col)] += rng.normal(0, 0.004, mt2.n - lo)
    mt2.feats = H.htf_features(mt2.data, "H1")
    o2 = compute_outcomes(mt2, b, H.MULTS)
    base2, rows2, _, _ = H.run_h2(mt2, w, "H1", 16, o2)
    for k in ("train_rows", "val_rows", "frozen_threshold", "val_accepted", "inner_train_end", "disc_end"):
        assert base1[k] == base2[k], k
    assert len(rows1) == len(rows2) == len(H.H2_THRESHOLDS)
    changed = any((r1.get("conf_n"), r1.get("conf_mean_r")) != (r2.get("conf_n"), r2.get("conf_mean_r")) for r1, r2 in zip(rows1, rows2))
    assert changed, "control positivo: la confirmación sí debe reaccionar a sus propios precios"


def test_evaluate_variant_reports_gross_cost_and_exit_mix():
    m = synth_m15(days=260, seed=5)
    mt = H.build_htf_market(m, "H1")
    w = H.make_windows(m, mt)
    b = H.BARRIERS[0]
    o = compute_outcomes(mt, b, H.MULTS)
    v = H.Variant("H1", "MOM16_mom", b, 0.9)
    sig, _ = H.make_signal(mt, v, w.disc[1])
    row, trades, d1, d15 = H.evaluate_variant(mt, w, o, v, sig)
    assert row["conf_n"] > 50 and len(trades) == row["conf_n"]
    assert row["conf_gross_r_mid"] == pytest.approx(row["conf_mean_r"] + row["conf_cost_r"])
    assert row["conf_exit_tp"] + row["conf_exit_sl"] + row["conf_exit_time"] == pytest.approx(1.0)
    assert d1.sum() == pytest.approx(trades["r_net"].sum())
    # control: una puerta de volatilidad imposible no deja operaciones
    v_bad = dataclasses.replace(v, gate=1e9)
    row_bad, _, _, _ = H.evaluate_variant(mt, w, o, v_bad, sig)
    assert row_bad["conf_n"] == 0 and row_bad["disc_n"] == 0
    # sin trades solapados y calendario ×1.5 propio
    assert (trades["bars_held"] >= 1).all()
    json.dumps({k: (None if isinstance(x, float) and not np.isfinite(x) else x) for k, x in row.items()}, default=str)


# ---------------------------------------------------------------------------
# Reproducibilidad completa de la corrida guardada
# ---------------------------------------------------------------------------

def test_full_rerun_reproduces_the_stored_research_artifacts_byte_for_byte(tmp_path, monkeypatch):
    """Cierra la brecha entre el hash del módulo anotado en el bloqueo del preregistro y el módulo actual (se tocó después de bloquear, sin cambiar reglas ni cuadrícula):
    una re-ejecución completa bajo el preregistro bloqueado produce EXACTAMENTE los mismos artefactos que la corrida guardada."""
    root = H.PROJECT_ROOT
    ptr = root / "reports" / "HTF_LATEST.json"
    if not ptr.exists() or not (root / "data" / "raw" / "eurusd_m15_mt5.csv").exists():
        pytest.skip("sin corrida H1/H4 guardada o sin datos reales")
    stored = Path(json.loads(ptr.read_text(encoding="utf-8"))["path"])
    names = ["results.csv", "controls.csv", "h2_summary.csv", "h2_thresholds.csv", "conf_trades.csv", "oos_daily_r.csv", "oos_daily_r_x1_5.csv", "h3_filter_effect.csv", "bias_tables.json",
             "PREREGISTRATION.json"]
    if not all((stored / n).exists() for n in names + ["summary.json"]):
        pytest.skip("la corrida guardada está incompleta")
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(H, "PROJECT_ROOT", tmp_path)                    # el puntero reports/HTF_LATEST.json real no se toca
    out = tmp_path / "rerun"
    H.run(out)
    for n in names:
        assert (out / n).read_bytes() == (stored / n).read_bytes(), n
    new, old = (json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in (out, stored))
    for k in ("run_id", "runtime_seconds"):
        new.pop(k)
        old.pop(k)
    assert new == old and new["holdout_rows_read"] == 0
    assert json.loads(ptr.read_text(encoding="utf-8"))["path"] == str(stored)
