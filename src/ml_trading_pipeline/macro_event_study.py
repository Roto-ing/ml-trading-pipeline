# Este archivo: estudia que pasa con el precio alrededor de los comunicados del FOMC.
"""Estudio de eventos FOMC (macro, ruta de EVENTOS PROGRAMADOS) — preregistro ``docs/PREREGISTRO_H1_H4_MACRO.md`` §9.

Solo se usa la hora conocida de antemano del comunicado (calendario oficial, ``available_at`` = ``release_time`` + 1 min); no hay consenso ni valores publicados (la ruta de sorpresa está desactivada).
Pruebas (4): ``M1`` compresión previa, ``M2`` expansión en el anuncio (+ sanidad de la hora UTC), ``M3`` continuación/reversión tras la primera hora (2 variantes).

* Controles: las mismas horas ET (14:00 America/New_York → UTC con cambio horario) en miércoles sin evento a ±1 día, solo desarrollo.
* ``M3`` decide en ``release_time + 60 min`` con ``available_at ≤ decisión`` (unión ``merge_asof(..., direction="backward")``) y usa el contrato único en M15 (barrera h16, SL 2 ATR, sin TP).
* Con < 30 eventos de desarrollo todo es exploratorio: se reporta, no se promueve. El holdout no se lee (``dev_market``).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .alpha_data import PROJECT_ROOT, Barrier, compute_outcomes, load_market
from .alpha_research import _jsonable
from .execution_parity_audit import dev_market
from .htf_research import MACRO, MULTS, NO_TP, check_lock
from .hypotheses import run_signal, window_stats, windows_for
from .macro import event_offsets, load_schedule
from .macro_data import MACRO_DIR, et_to_utc

EVENT = "US_FOMC_DECISION"
BAR = pd.Timedelta(minutes=15)
PIP = 1e-4
WINDOWS = {"before": (-4.0, 0.0), "during": (0.0, 1.0), "after": (1.0, 5.0)}      # horas relativas al comunicado
PLACEBOS = {"placebo_minus3h": (-3.0, -2.0), "placebo_plus2h": (2.0, 3.0)}         # ventanas de 1 h desplazadas (prueba de sanidad horaria)
PROFILE_OFFSETS = tuple(range(-8, 13))                                              # barras M15 respecto de la que CONTIENE el comunicado (0)
HOUR_BARS, ALIGN_TOLERANCE_BARS = 4, 2
CONTROL_WEEKDAY, CONTROL_EXCLUDE_DAYS, CONTROL_HHMM = 2, 1, "14:00"
M3_BARRIER = Barrier(16, NO_TP, 2.0)
DECISION_DELAY = pd.Timedelta(minutes=60)
LOCAL_CONTROLS = 10                                                                 # sensibilidad: mediana de los 10 controles más próximos en fecha
MIN_EVENTS_FOR_INFERENCE = MACRO["min_events_for_inference"]
SEED = 7


def _ns(x: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(x).as_unit("ns").asi8


class Bars:
    """Acceso rápido a velas M15 por hora de apertura (UTC)."""

    def __init__(self, data: pd.DataFrame) -> None:
        self.index = data.index
        self.ns = _ns(self.index)
        self.high = data["High"].to_numpy(float)
        self.low = data["Low"].to_numpy(float)
        self.close = data["Close"].to_numpy(float)

    def pos(self, t: pd.Timestamp) -> int:
        return int(np.searchsorted(self.ns, int(t.as_unit("ns").value), side="left"))

    def range_pips(self, start: pd.Timestamp, end: pd.Timestamp) -> float:
        """Rango (máx High − mín Low) de las velas con apertura en [start, end); NaN si la ventana no está completa y alineada."""
        i0, i1 = self.pos(start), self.pos(end)
        want = int((end - start) / BAR)
        if i1 - i0 != want or i0 >= self.index.size or self.index[i0] != start:
            return float("nan")
        return float((self.high[i0:i1].max() - self.low[i0:i1].min()) / PIP)

    def bar_range_pips(self, open_time: pd.Timestamp) -> float:
        i = self.pos(open_time)
        if i >= self.index.size or self.index[i] != open_time:
            return float("nan")
        return float((self.high[i] - self.low[i]) / PIP)


# ---------------------------------------------------------------------------
# Eventos y controles
# ---------------------------------------------------------------------------

def load_fomc_schedule(path: Path | str | None = None) -> pd.DataFrame:
    sch = load_schedule(path or MACRO_DIR / "economic_calendar_first_release.csv")
    return sch[sch["event"] == EVENT].reset_index(drop=True)


def dev_events(sch: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Eventos cuya ventana completa (−4 h … +5 h) cae dentro del desarrollo."""
    lo, hi = index[0] + pd.Timedelta(hours=4), index[-1] - pd.Timedelta(hours=5)
    return sch[(sch["release_time"] >= lo) & (sch["release_time"] <= hi)].reset_index(drop=True)


def control_times(sch: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Miércoles sin evento a ±1 día a la misma hora ET que el comunicado (14:00 ET → UTC con DST). ``et_date`` es la fecha local de Nueva York."""
    event_dates = pd.DatetimeIndex(sch["release_time"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
    days = pd.date_range(index[0].tz_convert("America/New_York").tz_localize(None).normalize(), index[-1].tz_convert("America/New_York").tz_localize(None).normalize(), freq="D")
    rows = []
    for d in days:
        if d.dayofweek != CONTROL_WEEKDAY:
            continue
        if (np.abs((event_dates - d).days) <= CONTROL_EXCLUDE_DAYS).any():
            continue
        rows.append({"et_date": d, "release_time": et_to_utc(d.strftime("%Y-%m-%d"), CONTROL_HHMM)})
    return pd.DataFrame(rows)


def window_ranges(times: pd.Series, bars: Bars) -> pd.DataFrame:
    out = {}
    for name, (a, b) in {**WINDOWS, **PLACEBOS}.items():
        out[name] = [bars.range_pips(t + pd.Timedelta(hours=a), t + pd.Timedelta(hours=b)) for t in times]
    return pd.DataFrame(out, index=times.index)


def bar_profile(times: pd.Series, bars: Bars) -> pd.DataFrame:
    return pd.DataFrame({k: [bars.bar_range_pips(t + BAR * k) for t in times] for k in PROFILE_OFFSETS}, index=times.index)


def profile_table(ev_prof: pd.DataFrame, ct_prof: pd.DataFrame) -> pd.DataFrame:
    """Mediana del rango por barra M15 (relativa al comunicado) en eventos / mediana en controles."""
    return pd.DataFrame({"offset_bars": list(PROFILE_OFFSETS),
                         "median_ratio_vs_controls": [float(np.nanmedian(ev_prof[k]) / np.nanmedian(ct_prof[k])) for k in PROFILE_OFFSETS],
                         "n_events": [int(ev_prof[k].notna().sum()) for k in PROFILE_OFFSETS], "n_controls": [int(ct_prof[k].notna().sum()) for k in PROFILE_OFFSETS]})


def alignment_summary(profile: pd.DataFrame) -> dict[str, Any]:
    """Diagnóstico de alineación horaria (solo informativo; enmienda A2): la ventana de 1 h (4 barras M15 consecutivas) con mayor volatilidad relativa a los controles debe EMPEZAR
    en el comunicado (offset 0) con una tolerancia de ±``ALIGN_TOLERANCE_BARS`` barras (la rueda de prensa a las 14:30 ET puede desplazar el máximo hasta 30 min).
    Un error de horario de verano o de huso desplaza ±4 barras (1 h) y queda fuera de la tolerancia. Es un diagnóstico, no una de las 4 pruebas."""
    prof = profile.set_index("offset_bars")["median_ratio_vs_controls"]
    starts = [s for s in PROFILE_OFFSETS if all((s + k) in prof.index for k in range(HOUR_BARS))]
    means = {s: float(np.nanmean([prof[s + k] for k in range(HOUR_BARS)])) for s in starts}
    best = max(means, key=lambda s: means[s])
    peak = int(prof.idxmax())
    return {"best_hour_start_offset_bars": int(best), "best_hour_mean_ratio": means[best], "hour_at_release_mean_ratio": means.get(0, float("nan")),
            "peak_bar_offset": peak, "peak_bar_ratio": float(prof.max()), "ratio_bar_before_release": float(prof.get(-1, float("nan"))), "tolerance_bars": ALIGN_TOLERANCE_BARS,
            "passes": bool(abs(best) <= ALIGN_TOLERANCE_BARS), "meaning": "la hora de mayor volatilidad relativa a los controles debe empezar en el comunicado (|offset| ≤ tolerancia)"}


# ---------------------------------------------------------------------------
# Pruebas M1 / M2
# ---------------------------------------------------------------------------

def log_ratio_test(event_vals: np.ndarray, control_vals: np.ndarray, alternative: str, seed: int = SEED, local: np.ndarray | None = None) -> dict[str, Any]:
    """Mediana del log-ratio rango_evento / mediana(rango en controles) y Wilcoxon de rangos con signo (unilateral). ``local`` = mediana de controles por evento (sensibilidad)."""
    ev = np.asarray(event_vals, float)
    ctrl = np.asarray(control_vals, float)
    ctrl = ctrl[np.isfinite(ctrl) & (ctrl > 0)]
    base = float(np.median(ctrl)) if ctrl.size else float("nan")
    ok = np.isfinite(ev) & (ev > 0)
    denom = base if local is None else np.asarray(local, float)[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(ev[ok] / denom)
    L = L[np.isfinite(L)]
    out: dict[str, Any] = {"n_events": int(L.size), "n_controls": int(ctrl.size), "control_median_pips": base, "median_log_ratio": float(np.median(L)) if L.size else float("nan"),
                           "mean_log_ratio": float(L.mean()) if L.size else float("nan"), "median_ratio": float(np.exp(np.median(L))) if L.size else float("nan"), "alternative": alternative}
    if L.size >= 6 and np.any(L != 0):
        out["wilcoxon_p"] = float(stats.wilcoxon(L, alternative=alternative).pvalue)
        rng = np.random.default_rng(seed)
        meds = np.median(rng.choice(L, size=(2000, L.size), replace=True), axis=1)
        out["median_log_ratio_ci95"] = [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]
    else:
        out["wilcoxon_p"] = float("nan")
        out["median_log_ratio_ci95"] = [float("nan"), float("nan")]
    return out


def local_control_median(ev_dates: pd.Series, ctrl_dates: pd.Series, ctrl_vals: np.ndarray, k: int = LOCAL_CONTROLS) -> np.ndarray:
    """Para cada evento, la mediana de los ``k`` controles válidos más próximos en fecha (controla el régimen de volatilidad)."""
    cd = pd.DatetimeIndex(ctrl_dates).as_unit("ns").asi8
    ok = np.isfinite(ctrl_vals) & (ctrl_vals > 0)
    out = []
    for d in pd.DatetimeIndex(ev_dates).as_unit("ns").asi8:
        dist = np.where(ok, np.abs(cd - d), np.iinfo(np.int64).max)
        idx = np.argsort(dist)[:k]
        out.append(float(np.median(ctrl_vals[idx])))
    return np.array(out)


# ---------------------------------------------------------------------------
# M3: decisión en release + 60 min con available_at ≤ decisión
# ---------------------------------------------------------------------------

def latest_available_event(decision_times: pd.Series, sch: pd.DataFrame) -> pd.DataFrame:
    """Última publicación DISPONIBLE (``available_at ≤ decisión``) para cada decisión: ``merge_asof`` hacia atrás. Nunca mira publicaciones posteriores."""
    left = pd.DataFrame({"decision_time": pd.DatetimeIndex(decision_times).as_unit("ns")}).reset_index(drop=True)
    right = sch[["available_at", "release_time"]].copy()
    right["available_at"] = pd.DatetimeIndex(right["available_at"]).as_unit("ns")
    right = right.sort_values("available_at")
    merged = pd.merge_asof(left.sort_values("decision_time"), right, left_on="decision_time", right_on="available_at", direction="backward")
    if (merged["available_at"].notna() & (merged["available_at"] > merged["decision_time"])).any():
        raise AssertionError("available_at posterior a la decisión: filtración de futuro")
    return merged


def m3_decisions(sch: pd.DataFrame, index: pd.DatetimeIndex, close: np.ndarray) -> pd.DataFrame:
    """Barras de decisión de M3 (apertura = release + 45 min ⇒ cierre = release + 60 min): lado = signo de ``Close_{+60m} − Close_{0}`` (cierre de la vela anterior al comunicado)."""
    off = event_offsets(index, sch, EVENT, 15)
    cand = np.flatnonzero((off.to_numpy() == 3.0))
    rows = []
    for p in cand:
        rel = index[p] - pd.Timedelta(minutes=45)
        pre = p - 4
        if pre < 0 or index[pre] != rel - BAR or (index[p] - index[pre]) != pd.Timedelta(minutes=60):
            continue                                                       # hueco de datos dentro de la primera hora: se excluye (y se cuenta)
        side = int(np.sign(close[p] - close[pre]))
        if side != 0:
            rows.append({"release_time": rel, "decision_pos": int(p), "decision_time": index[p] + BAR, "pre_close": float(close[pre]), "dec_close": float(close[p]), "side_first_hour": side})
    df = pd.DataFrame(rows)
    if len(df):
        chk = latest_available_event(df["decision_time"], sch)
        assert (chk["release_time"].to_numpy() == df.sort_values("decision_time")["release_time"].to_numpy()).all(), "la última publicación disponible no es la del evento esperado"
    return df


def m3_signal(dec: pd.DataFrame, n: int, mode: str) -> np.ndarray:
    """Señal de M3 en la barra de decisión: ``cont`` = lado de la primera hora, ``fade`` = el contrario."""
    sig = np.zeros(n, np.int8)
    if len(dec):
        sig[dec["decision_pos"].to_numpy()] = (dec["side_first_hour"].to_numpy() * (1 if mode == "cont" else -1)).astype(np.int8)
    return sig


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def run(out_dir: Path, write_pointer: bool = True) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    lock = check_lock()
    t0 = time.perf_counter()
    m15_full = load_market()
    m15 = dev_market(m15_full)
    assert m15.index[-1] < m15_full.cut_time
    bars = Bars(m15.data)
    sch_all = load_fomc_schedule()
    ev = dev_events(sch_all, m15.index)
    ctrl = control_times(sch_all, m15.index)
    n_total_dev = int(((sch_all["release_time"] >= m15.index[0]) & (sch_all["release_time"] <= m15.index[-1])).sum())
    ev_ranges = window_ranges(ev["release_time"], bars)
    ct_ranges = window_ranges(ctrl["release_time"], bars)
    ev_prof, ct_prof = bar_profile(ev["release_time"], bars), bar_profile(ctrl["release_time"], bars)
    events = pd.concat([ev[["release_time", "available_at"]], ev_ranges.add_prefix("range_")], axis=1)
    events["et_date"] = ev["release_time"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    tests: list[dict[str, Any]] = []
    for tid, win, alt in (("M1_compresion_previa", "before", "less"), ("M2_expansion_en_el_anuncio", "during", "greater")):
        prim = log_ratio_test(ev_ranges[win].to_numpy(), ct_ranges[win].to_numpy(), alt)
        loc = local_control_median(ev["release_time"], ctrl["release_time"], ct_ranges[win].to_numpy())
        sens = log_ratio_test(ev_ranges[win].to_numpy(), ct_ranges[win].to_numpy(), alt, local=loc)
        tests.append({"test": tid, "window_hours": WINDOWS[win], **prim, "local_control_median_log_ratio": sens["median_log_ratio"], "local_control_wilcoxon_p": sens["wilcoxon_p"],
                      "exploratory": bool(prim["n_events"] < MIN_EVENTS_FOR_INFERENCE)})
    placebo = {name: log_ratio_test(ev_ranges[name].to_numpy(), ct_ranges[name].to_numpy(), "greater") for name in PLACEBOS}
    after = log_ratio_test(ev_ranges["after"].to_numpy(), ct_ranges["after"].to_numpy(), "greater")        # descriptivo (no es una de las 4 pruebas)
    profile = profile_table(ev_prof, ct_prof)
    alignment = alignment_summary(profile)

    # --- M3 -----------------------------------------------------------------------------------------------------------------------------------------------
    dec = m3_decisions(sch_all, m15.index, bars.close)
    o = compute_outcomes(m15, M3_BARRIER, MULTS)
    w, _ = windows_for(m15, M3_BARRIER.horizon)
    windows = {"disc": w["disc"], "conf": w["conf"], "all_dev": (0, m15.n)}
    m3_rows, m3_daily, m3_trades = [], {}, []
    for mode in ("cont", "fade"):
        sig = m3_signal(dec, m15.n, mode)
        row: dict[str, Any] = {"test": f"M3_{mode}", "decisions_in_dev": int(len(dec)), "signals": int((sig != 0).sum()), "signals_exec_ok": int(((sig != 0) & o.exec_ok).sum())}
        for name, (lo, hi) in windows.items():
            per = {mm: run_signal(o, sig, lo, hi, mm) for mm in MULTS}
            rows_, r = per[1.0]
            st = window_stats(rows_, r)
            row.update({f"{name}_{k}": v for k, v in st.items()})
            row[f"{name}_mean_r_x1_5"] = float(per[1.5][1].mean()) if per[1.5][1].size else float("nan")
            row[f"{name}_mean_r_x2"] = float(per[2.0][1].mean()) if per[2.0][1].size else float("nan")
            if name == "conf" and rows_.size:
                idx = m15.index[rows_]
                m3_daily[f"macro|M3_{mode}"] = pd.Series(r, index=pd.DatetimeIndex(idx).tz_convert("UTC").normalize()).groupby(level=0).sum()
                m3_trades.append(pd.DataFrame({"test": f"M3_{mode}", "signal_time": idx, "r_net": r}))
        row["exploratory"] = True
        row["underpowered"] = bool(row.get("conf_n", 0) < 100)
        m3_rows.append(row)
    res_tests = pd.DataFrame(tests)
    out_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(out_dir / "events.csv", index=False)
    ctrl.assign(**{f"range_{k}": v for k, v in ct_ranges.to_dict("list").items()}).to_csv(out_dir / "controls.csv", index=False)
    res_tests.to_csv(out_dir / "tests_m1_m2.csv", index=False)
    pd.DataFrame(m3_rows).to_csv(out_dir / "tests_m3.csv", index=False)
    profile.to_csv(out_dir / "profile.csv", index=False)
    if m3_trades:
        pd.concat(m3_trades, ignore_index=True).to_csv(out_dir / "m3_trades.csv", index=False)
    days = pd.DatetimeIndex(m15.index[windows["conf"][0]:].normalize().unique())
    daily = pd.DataFrame({k: v.reindex(days).fillna(0.0) for k, v in m3_daily.items()}) if m3_daily else pd.DataFrame(index=days)
    daily.index.name = "date"
    daily.to_csv(out_dir / "oos_daily_r.csv")
    summary = {"run_id": out_dir.name, "grid_hash": lock["grid_hash"], "calendar": str(MACRO_DIR / "economic_calendar_first_release.csv"), "events_total_in_dev_span": n_total_dev,
               "events_used": int(len(ev)), "controls_valid": int(ct_ranges["during"].notna().sum()), "controls_candidates": int(len(ctrl)), "m1_m2": tests, "after_window_descriptive": after,
               "placebos": placebo, "alignment": alignment, "m3": m3_rows, "min_events_for_inference": MIN_EVENTS_FOR_INFERENCE, "all_exploratory": bool(len(ev) < MIN_EVENTS_FOR_INFERENCE),
               "surprise_route": "disabled (no consensus / first-release verification): no se inventa consenso", "holdout_rows_read": 0, "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1, ensure_ascii=False), encoding="utf-8")
    if write_pointer:
        (PROJECT_ROOT / "reports" / "MACRO_EVENTS_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "macro_events" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    s = run(out)
    print(json.dumps(_jsonable(s), indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
