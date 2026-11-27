# Este archivo: pruebas del estudio de eventos del FOMC.
"""Estudio de eventos FOMC (ruta de eventos programados): alineación ET→UTC con cambio horario, ausencia de futuro, controles sin días de evento,
control positivo/negativo sintético de volatilidad, detección de desalineación horaria y decisión M3 con cálculo a mano bajo el contrato único."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import macro_event_study as E
from ml_trading_pipeline.alpha_data import Market, compute_outcomes
from ml_trading_pipeline.hypotheses import run_signal
from ml_trading_pipeline.macro import event_offsets
from ml_trading_pipeline.macro_data import MACRO_DIR, et_to_utc

CALENDAR = MACRO_DIR / "economic_calendar_first_release.csv"


# ---------------------------------------------------------------------------
# Constructores sintéticos
# ---------------------------------------------------------------------------

def schedule(times) -> pd.DataFrame:
    rel = pd.to_datetime(list(times), utc=True)
    return pd.DataFrame({"event": E.EVENT, "release_time": rel, "available_at": rel + pd.Timedelta(minutes=1), "coverage_start": "2019-01-01",
                         "coverage_end": "2027-12-31", "source": "test", "scheduled": True})


def m15_frame(days: int = 400, start: str = "2023-01-02", seed: int = 1, events=None, factor_during: float = 1.0, factor_before: float = 1.0, shift_hours: float = 0.0) -> pd.DataFrame:
    """Barras M15 lunes–viernes (24 h). El paso de cada barra se multiplica en las ventanas [0, +1 h) / [−4 h, 0) alrededor de ``events + shift_hours``."""
    rng = np.random.default_rng(seed)
    day_idx = pd.date_range(start, periods=days * 7 // 5 + 7, freq="D", tz="UTC")
    day_idx = day_idx[day_idx.dayofweek < 5][:days]
    stamps = pd.DatetimeIndex(np.repeat(day_idx.as_unit("ns").asi8, 96) + np.tile(np.arange(96) * 15 * 60 * 10**9, len(day_idx))).tz_localize("UTC")
    n = len(stamps)
    scale = np.ones(n)
    ns = stamps.as_unit("ns").asi8
    for t in events or []:
        t = t + pd.Timedelta(hours=shift_hours)
        for (a, b), f in (((0.0, 1.0), factor_during), ((-4.0, 0.0), factor_before)):
            lo, hi = (t + pd.Timedelta(hours=a)).as_unit("ns").value, (t + pd.Timedelta(hours=b)).as_unit("ns").value
            scale[(ns >= lo) & (ns < hi)] = f
    step = rng.normal(0, 2.0e-4, n) * scale
    close = 1.10 + np.cumsum(step)
    open_ = np.r_[1.10, close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.5e-4, n)) * scale
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.5e-4, n)) * scale
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=stamps)


def wednesdays_14et(index: pd.DatetimeIndex, every: int = 8, offset: int = 3) -> list[pd.Timestamp]:
    days = pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D")
    weds = [d for d in days if d.dayofweek == 2]
    return [et_to_utc(d.strftime("%Y-%m-%d"), "14:00") for d in weds[offset::every]]


def event_market(first_hour_pips: list[float], drift_pips: float, drop: tuple[int, ...] = ()) -> tuple[Market, int, pd.Timestamp]:
    """Lun–mié de M15. Comunicado el miércoles 2024-07-31 18:00 UTC (14:00 EDT). Cierre 1.1000 hasta la barra anterior; la primera hora termina en
    ``1.1000 + first_hour_pips[k]``; después, ``drift_pips`` por barra. ``drop`` elimina barras (posiciones relativas al comunicado) para simular huecos."""
    stamps = pd.date_range("2024-07-29", periods=3 * 96, freq="15min", tz="UTC")
    rel = pd.Timestamp("2024-07-31 18:00", tz="UTC")
    e = int(stamps.get_loc(rel))
    close = np.full(len(stamps), 1.1000)
    for k, pips in enumerate(first_hour_pips):
        close[e + k] = 1.1000 + pips * 1e-4
    close[e + 4:] = close[e + 3] + np.arange(1, len(stamps) - (e + 4) + 1) * drift_pips * 1e-4
    open_ = np.r_[1.1000, close[:-1]]
    data = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) + 0.1e-4, "Low": np.minimum(open_, close) - 0.1e-4, "Close": close, "Volume": 1.0}, index=stamps)
    if drop:
        data = data.drop(index=[stamps[e + k] for k in drop])
    feats = pd.DataFrame({"atr": 0.0010, "atr_volatility_ratio": 1.0}, index=data.index)
    n = len(data)
    return Market(data=data, feats=feats, data_hashes={}, n=n, n_dev=n, hold_start=n, cut_time=data.index[-1], primary=np.zeros(n, np.int8)), e, rel


# ---------------------------------------------------------------------------
# Hora UTC del comunicado (14:00 ET con cambio horario) y controles
# ---------------------------------------------------------------------------

def test_et_to_utc_documented_examples():
    assert et_to_utc("2024-07-31", "14:00") == pd.Timestamp("2024-07-31 18:00", tz="UTC")        # EDT
    assert et_to_utc("2026-01-28", "14:00") == pd.Timestamp("2026-01-28 19:00", tz="UTC")        # EST


@pytest.mark.parametrize("date,hour", [("2023-01-11", 19), ("2023-03-08", 19), ("2023-03-15", 18), ("2023-07-12", 18), ("2023-11-01", 18), ("2023-11-08", 19)])
def test_controls_follow_new_york_dst_including_us_eu_mismatch_weeks(date, hour):
    """EE. UU. cambia el 12-mar y el 5-nov de 2023 (la UE el 26-mar y el 29-oct): una hora UTC fija o la de Londres fallaría en estas semanas."""
    index = pd.DatetimeIndex(["2022-12-26", "2023-12-31"], tz="UTC")
    ctrl = E.control_times(schedule(["2030-01-01 19:00"]), index)
    row = ctrl[ctrl["et_date"] == pd.Timestamp(date)]
    assert len(row) == 1
    t = row["release_time"].iloc[0]
    assert t.hour == hour and t.minute == 0
    assert t.tz_convert("America/New_York").hour == 14


def test_controls_are_non_event_wednesdays_and_exclude_one_day_around_every_event():
    index = pd.DatetimeIndex(["2023-01-02", "2023-09-29"], tz="UTC")
    evs = ["2023-03-22 18:00", "2023-04-11 18:00", "2023-05-04 18:00", "2023-07-26 18:00"]       # miércoles, martes, jueves, miércoles
    ctrl = E.control_times(schedule(evs), index)
    event_days = pd.DatetimeIndex(pd.to_datetime(evs, utc=True).tz_convert("America/New_York").tz_localize(None).normalize())
    assert (ctrl["et_date"].dt.dayofweek == 2).all() and len(ctrl) > 30
    for d in ctrl["et_date"]:
        assert (np.abs((event_days - d).days) > 1).all()
    dates = set(ctrl["et_date"].dt.strftime("%Y-%m-%d"))
    assert {"2023-03-22", "2023-04-12", "2023-05-03", "2023-07-26"}.isdisjoint(dates)          # día del evento, +1 día de un martes, −1 día de un jueves
    assert {"2023-03-29", "2023-03-15", "2023-04-19"} <= dates                                  # miércoles normales permanecen


def test_dev_events_keep_only_complete_windows_at_the_edges():
    index = pd.date_range("2023-01-02", "2023-01-06 23:45", freq="15min", tz="UTC")
    sch = schedule(["2023-01-02 03:45", "2023-01-02 04:00", "2023-01-06 18:45", "2023-01-06 19:00"])
    got = E.dev_events(sch, index)["release_time"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    assert got == ["2023-01-02 04:00", "2023-01-06 18:45"]


@pytest.mark.skipif(not CALENDAR.exists(), reason="calendario macro no descargado")
def test_real_fomc_release_times_are_14_et_with_dst_and_one_minute_latency():
    sch = E.load_fomc_schedule()
    et = sch["release_time"].dt.tz_convert("America/New_York")
    assert len(sch) >= 40 and (et.dt.hour == 14).all() and (et.dt.minute == 0).all()
    assert ((sch["available_at"] - sch["release_time"]) == pd.Timedelta(minutes=1)).all()
    dst = et.map(lambda t: bool(t.dst()))
    hour = sch["release_time"].dt.hour
    assert (hour[dst] == 18).all() and (hour[~dst] == 19).all()


# ---------------------------------------------------------------------------
# Ventanas de rango, pruebas M1/M2 y sanidad horaria (controles positivo y negativo sintéticos)
# ---------------------------------------------------------------------------

def test_bars_return_nan_for_incomplete_or_misaligned_windows():
    frame = m15_frame(days=5)
    bars = E.Bars(frame.drop(index=[frame.index[100]]))
    t = frame.index[96]                                                       # martes 00:00
    assert np.isfinite(bars.range_pips(t, t + pd.Timedelta(hours=1)))            # ventana completa
    assert np.isnan(bars.range_pips(frame.index[98], frame.index[102]))          # contiene la barra eliminada (posición 100)
    assert np.isnan(bars.range_pips(t + pd.Timedelta(minutes=5), t + pd.Timedelta(hours=1, minutes=5)))   # inicio no alineado a una vela
    assert np.isnan(bars.range_pips(frame.index[-1], frame.index[-1] + pd.Timedelta(hours=1)))             # fuera de datos


def test_log_ratio_test_signs_and_direction():
    ctrl = np.full(60, 10.0)
    up = E.log_ratio_test(np.full(12, 20.0) * np.linspace(0.9, 1.1, 12), ctrl, "greater")
    assert up["median_ratio"] == pytest.approx(2.0, rel=0.05) and up["wilcoxon_p"] < 0.001 and up["median_log_ratio_ci95"][0] > 0
    wrong_side = E.log_ratio_test(np.full(12, 20.0) * np.linspace(0.9, 1.1, 12), ctrl, "less")
    assert wrong_side["wilcoxon_p"] > 0.99
    down = E.log_ratio_test(np.full(12, 5.0) * np.linspace(0.9, 1.1, 12), ctrl, "less")
    assert down["median_ratio"] == pytest.approx(0.5, rel=0.05) and down["wilcoxon_p"] < 0.001


def test_m2_and_alignment_detect_a_volatility_spike_and_m1_detects_compression():
    base = m15_frame(events=None)
    evs = wednesdays_14et(base.index)
    assert len(evs) == 10
    frame = m15_frame(events=evs, factor_during=6.0, factor_before=0.35)
    bars, sch = E.Bars(frame), schedule(evs)
    ctrl = E.control_times(sch, frame.index)
    ev_r, ct_r = E.window_ranges(sch["release_time"], bars), E.window_ranges(ctrl["release_time"], bars)
    m2 = E.log_ratio_test(ev_r["during"].to_numpy(), ct_r["during"].to_numpy(), "greater")
    m1 = E.log_ratio_test(ev_r["before"].to_numpy(), ct_r["before"].to_numpy(), "less")
    assert m2["n_events"] == 10 and m2["median_ratio"] > 2.5 and m2["wilcoxon_p"] < 0.01
    assert m1["median_ratio"] < 0.6 and m1["wilcoxon_p"] < 0.01
    al = E.alignment_summary(E.profile_table(E.bar_profile(sch["release_time"], bars), E.bar_profile(ctrl["release_time"], bars)))
    assert al["passes"] and abs(al["best_hour_start_offset_bars"]) <= 1 and al["best_hour_mean_ratio"] > 2.5 and al["hour_at_release_mean_ratio"] > 2.5
    assert al["ratio_bar_before_release"] < 0.7                                    # la hora previa está comprimida (factor 0.35)


def test_null_data_gives_no_effect_and_placebo_windows_are_flat_when_only_the_announcement_spikes():
    null = m15_frame(events=None, seed=7)
    evs = wednesdays_14et(null.index)
    sch = schedule(evs)
    ctrl = E.control_times(sch, null.index)
    b0 = E.Bars(null)
    ev0, ct0 = E.window_ranges(sch["release_time"], b0), E.window_ranges(ctrl["release_time"], b0)
    n2 = E.log_ratio_test(ev0["during"].to_numpy(), ct0["during"].to_numpy(), "greater")
    assert abs(n2["median_log_ratio"]) < 0.35 and n2["wilcoxon_p"] > 0.001
    spike = m15_frame(events=evs, factor_during=6.0, seed=7)
    b1 = E.Bars(spike)
    ev1, ct1 = E.window_ranges(sch["release_time"], b1), E.window_ranges(ctrl["release_time"], b1)
    for name in E.PLACEBOS:                                                                 # ventanas desplazadas ±2 h: sin efecto
        p = E.log_ratio_test(ev1[name].to_numpy(), ct1[name].to_numpy(), "greater")
        assert 0.7 < p["median_ratio"] < 1.4, name
    assert E.log_ratio_test(ev1["during"].to_numpy(), ct1["during"].to_numpy(), "greater")["wilcoxon_p"] < 0.01


@pytest.mark.parametrize("shift_hours,expected", [(1.0, range(3, 6)), (-1.0, range(-5, -2))])
def test_one_hour_calendar_misalignment_is_detected_by_the_profile_and_fails_m2(shift_hours, expected):
    """Si el calendario estuviera 1 h desplazado (p. ej. un error de horario de verano), la hora más volátil dejaría de empezar en el comunicado y M2 desaparecería."""
    base = m15_frame(events=None)
    evs = wednesdays_14et(base.index)
    frame = m15_frame(events=evs, factor_during=6.0, shift_hours=shift_hours)                # el efecto real ocurre en evs + shift
    bars, sch = E.Bars(frame), schedule(evs)
    ctrl = E.control_times(sch, frame.index)
    al = E.alignment_summary(E.profile_table(E.bar_profile(sch["release_time"], bars), E.bar_profile(ctrl["release_time"], bars)))
    assert not al["passes"] and al["best_hour_start_offset_bars"] in expected
    ev_r, ct_r = E.window_ranges(sch["release_time"], bars), E.window_ranges(ctrl["release_time"], bars)
    assert E.log_ratio_test(ev_r["during"].to_numpy(), ct_r["during"].to_numpy(), "greater")["wilcoxon_p"] > 0.01


# ---------------------------------------------------------------------------
# M3: decisión en release + 60 min sin información posterior, y cálculo a mano bajo el contrato único
# ---------------------------------------------------------------------------

def test_m3_decision_side_prices_and_hand_computed_r_under_the_contract():
    m, e, rel = event_market([5, 10, 15, 20], drift_pips=1.0)
    sch = schedule([rel])
    dec = E.m3_decisions(sch, m.index, m.data["Close"].to_numpy())
    assert len(dec) == 1
    d = dec.iloc[0]
    assert d["decision_pos"] == e + 3 and d["release_time"] == rel and d["decision_time"] == rel + pd.Timedelta(minutes=60) and d["side_first_hour"] == 1
    assert d["pre_close"] == pytest.approx(1.1000) and d["dec_close"] == pytest.approx(1.1020)
    assert d["decision_time"] >= sch["available_at"].iloc[0]                       # la publicación ya estaba disponible
    o = compute_outcomes(m, E.M3_BARRIER, E.MULTS)
    p = e + 3
    # entrada en Open[p+1] = 1.1020 (+0.4 pip de medio spread); salida TIME en Close[p+16] = 1.1036 (−0.4 pip): bruto 16 pips; costes 1.5 / 2.25 / 3.0 pips; parada 2 ATR = 20 pips
    for mult, cost in ((1.0, 1.5), (1.5, 2.25), (2.0, 3.0)):
        rows, r = run_signal(o, E.m3_signal(dec, m.n, "cont"), 0, m.n, mult)
        assert rows.tolist() == [p] and r[0] == pytest.approx((16 - cost) / 20.0, abs=1e-9)
        rows_f, r_f = run_signal(o, E.m3_signal(dec, m.n, "fade"), 0, m.n, mult)
        assert rows_f.tolist() == [p] and r_f[0] == pytest.approx((-16 - cost) / 20.0, abs=1e-9)
    assert o.exit_idx[0, p] == p + 16                                              # salida TIME al cierre de la barra entrada + horizonte − 1


def test_m3_down_move_and_flat_hour():
    m, e, rel = event_market([-5, -10, -15, -20], drift_pips=-1.0)
    dec = E.m3_decisions(schedule([rel]), m.index, m.data["Close"].to_numpy())
    assert dec["side_first_hour"].tolist() == [-1]
    assert E.m3_signal(dec, m.n, "cont")[e + 3] == -1 and E.m3_signal(dec, m.n, "fade")[e + 3] == 1
    m0, e0, rel0 = event_market([0, 0, 0, 0], drift_pips=0.0)                       # primera hora plana ⇒ sin dirección ⇒ sin decisión
    assert len(E.m3_decisions(schedule([rel0]), m0.index, m0.data["Close"].to_numpy())) == 0


@pytest.mark.parametrize("drop", [(1,), (0,), (-1,), (2,), (3,)])
def test_m3_skips_events_with_a_data_gap_in_the_decision_hour(drop):
    m, e, rel = event_market([5, 10, 15, 20], drift_pips=1.0, drop=drop)
    dec = E.m3_decisions(schedule([rel]), m.index, m.data["Close"].to_numpy())
    assert len(dec) == 0


def test_latest_available_event_never_returns_a_later_available_at_and_is_the_latest():
    rng = np.random.default_rng(0)
    rel = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(np.sort(rng.choice(10_000, 30, replace=False)), unit="h")
    sch = schedule(rel)
    dec = pd.Timestamp("2023-12-30", tz="UTC") + pd.to_timedelta(np.sort(rng.choice(11_000 * 60, 800, replace=False)), unit="min")
    got = E.latest_available_event(pd.Series(dec), sch)
    assert (got["available_at"].isna() | (got["available_at"] <= got["decision_time"])).all()
    avail = sch["available_at"].to_numpy("datetime64[ns]")
    for t, a in zip(got["decision_time"].to_numpy("datetime64[ns]"), got["available_at"].to_numpy("datetime64[ns]")):
        ok = avail[avail <= t]
        assert (np.isnat(a) and ok.size == 0) or (not np.isnat(a) and a == ok.max())
    edge = E.latest_available_event(pd.Series(pd.to_datetime(["2024-03-01 18:00:00", "2024-03-01 18:00:59", "2024-03-01 18:01:00", "2024-03-01 18:01:01"], utc=True)), schedule(["2024-03-01 18:00"]))
    assert edge["available_at"].isna().tolist() == [True, True, False, False]


def test_future_publications_never_change_past_windows_or_decisions():
    frame = m15_frame(days=200, seed=4)
    close = frame["Close"].to_numpy()
    evs = wednesdays_14et(frame.index, every=5, offset=2)
    k = 3
    past, future = evs[:k], evs[k:]
    assert len(future) >= 3
    cutoff = past[-1] + pd.Timedelta(hours=6)
    full = schedule(evs)
    deleted = schedule(past)
    moved = schedule(past + [t + pd.Timedelta(days=2, hours=3) for t in future])
    edited = schedule(past + [t - pd.Timedelta(days=1) for t in future])
    base = E.m3_decisions(full, frame.index, close)
    base = base[base["decision_time"] <= cutoff].reset_index(drop=True)
    assert len(base) == k
    bars = E.Bars(frame)
    w_base = E.window_ranges(full["release_time"].iloc[:k], bars)
    for variant in (deleted, moved, edited):
        got = E.m3_decisions(variant, frame.index, close)
        got = got[got["decision_time"] <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, base)
        pd.testing.assert_frame_equal(E.window_ranges(variant["release_time"].iloc[:k], bars), w_base)
        off_v = event_offsets(frame.index, variant, E.EVENT)
        off_f = event_offsets(frame.index, full, E.EVENT)
        past_bars = frame.index <= cutoff
        pd.testing.assert_series_equal(off_v[past_bars], off_f[past_bars])


# ---------------------------------------------------------------------------
# Datos reales: lanza el estudio de extremo a extremo (sin tocar el puntero ni el holdout)
# ---------------------------------------------------------------------------

def test_real_study_end_to_end_reads_no_holdout_and_is_deterministic(tmp_path):
    if not CALENDAR.exists():
        pytest.skip("calendario macro no descargado")
    try:
        from ml_trading_pipeline.alpha_data import load_market

        load_market()
        E.check_lock()
    except Exception as exc:
        pytest.skip(f"sin datos reales o sin preregistro bloqueado: {type(exc).__name__}")
    s1 = E.run(tmp_path / "a", write_pointer=False)
    s2 = E.run(tmp_path / "b", write_pointer=False)
    assert s1["holdout_rows_read"] == 0 and s1["events_used"] >= 15 and s1["controls_valid"] >= 80
    assert s1["all_exploratory"] == (s1["events_used"] < s1["min_events_for_inference"])
    assert "no se inventa consenso" in s1["surprise_route"]
    strip = lambda s: {k: v for k, v in s.items() if k not in {"run_id", "runtime_seconds"}}                  # noqa: E731
    assert json.dumps(strip(s1), sort_keys=True, default=str) == json.dumps(strip(s2), sort_keys=True, default=str)
    ev = pd.read_csv(tmp_path / "a" / "events.csv")
    et = pd.to_datetime(ev["release_time"], utc=True).dt.tz_convert("America/New_York")
    assert (et.dt.hour == 14).all()
