# Este archivo: une datos macro a las velas mirando solo hacia atras.
"""Variables macroeconómicas con unión *as-of* hacia atrás y garantía anti-futuro. Tres rutas SEPARADAS (nunca se mezclan):

1. ``scheduled_event_features`` — **tipo y hora de evento conocidos de antemano** (calendario oficial). No usa ningún valor publicado ni consenso. Se limita a eventos
   anunciados con ≥ ``schedule_known_lead_days_min`` días de antelación y devuelve **NaN fuera de la cobertura** del calendario (ausencia de datos ≠ ausencia de evento).
2. ``release_surprise_features`` (y su alias ``asof_features``) — sorpresa ``actual − consensus`` estandarizada con la desviación **expansiva**. Exige actual, consenso, hora exacta
   y primera publicación verificada; **no inventa consenso**: las filas sin él se descartan y, si no queda ninguna, lanza :class:`SurpriseUnavailable`.
3. ``asof_series`` — series lentas (tasas) con ``available_at`` y unión backward; etiquetadas ``slow_regime_only`` (variables diarias/semanales, nunca decisión intradía
   alrededor de un anuncio).

Una vela con hora de apertura ``t`` se decide en su cierre ``t + bar_minutes``; solo se pueden usar publicaciones con ``available_at <= t + bar_minutes``.
Cualquier otra cosa sería filtración de futuro. Las pruebas (``tests/test_macro_asof.py`` y ``tests/test_macro_data.py``) modifican y borran publicaciones futuras y
comprueban que ninguna característica del pasado cambia.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("event", "release_time", "actual", "consensus", "source")
SCHEDULE_COLUMNS = ("event", "release_time", "available_at", "coverage_start", "coverage_end", "source")
SURPRISE_REQUIRED = ("actual", "consensus", "first_release_verified", "consensus_available")


class SurpriseUnavailable(RuntimeError):
    """La ruta de sorpresa no puede ejecutarse: falta consenso histórico o primera publicación verificable (no se inventan)."""


# ---------------------------------------------------------------------------
# Validación y carga
# ---------------------------------------------------------------------------

def _utc(series: pd.Series, name: str) -> pd.Series:
    out = pd.to_datetime(series, utc=True, errors="coerce")
    if out.isna().any():
        raise ValueError(f"{name} contiene fechas no válidas o sin zona horaria interpretable")
    return out


def _ns(x: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    """Enteros en nanosegundos UTC, independientemente de la resolución interna de pandas (ns/us/s)."""
    idx = pd.DatetimeIndex(x)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.as_unit("ns").asi8


def _ts_ns(ts: pd.Timestamp) -> int:
    return int(ts.as_unit("ns").value)


def load_calendar(path: str | Path) -> pd.DataFrame:
    """Ruta de sorpresa (histórico con ``actual`` y ``consensus``). Mantiene el esquema original."""
    cal = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in cal.columns]
    if missing:
        raise ValueError(f"Calendario macro sin columnas obligatorias: {missing}")
    cal["release_time"] = pd.to_datetime(cal["release_time"], utc=True)
    return validate_calendar(cal)


def validate_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    if cal["release_time"].dt.tz is None:
        raise ValueError("release_time debe tener zona horaria (UTC)")
    if cal.duplicated(["event", "release_time"]).any():
        raise ValueError("Publicaciones duplicadas (event, release_time)")
    return cal.sort_values("release_time").reset_index(drop=True)


def validate_schedule(sch: pd.DataFrame) -> pd.DataFrame:
    """Calendario de eventos programados: UTC con zona, ``available_at ≥ release_time``, sin duplicados y con ventana de cobertura."""
    missing = [c for c in SCHEDULE_COLUMNS if c not in sch.columns]
    if missing:
        raise ValueError(f"Calendario programado sin columnas obligatorias: {missing}")
    out = sch.copy()
    for col in ("release_time", "available_at"):
        out[col] = _utc(out[col], col)
    out["coverage_start"] = _utc(out["coverage_start"], "coverage_start")
    out["coverage_end"] = _utc(out["coverage_end"], "coverage_end") + pd.Timedelta(days=1)   # fin de día inclusive
    if (out["available_at"] < out["release_time"]).any():
        raise ValueError("available_at no puede ser anterior a release_time")
    if out.duplicated(["event", "release_time"]).any():
        raise ValueError("Eventos duplicados (event, release_time)")
    if "scheduled" in out.columns and not out["scheduled"].astype(bool).all():
        raise ValueError("El calendario programado solo puede contener eventos conocidos de antemano (scheduled=True)")
    return out.sort_values("release_time").reset_index(drop=True)


def load_schedule(path: str | Path) -> pd.DataFrame:
    return validate_schedule(pd.read_csv(path))


# ---------------------------------------------------------------------------
# Ruta 1: eventos programados (tipo y hora conocidos de antemano)
# ---------------------------------------------------------------------------

def scheduled_event_features(bar_open: pd.DatetimeIndex, schedule: pd.DataFrame, bar_minutes: int = 15, lead_cap_hours: float = 168.0, max_age_hours: float = 72.0) -> pd.DataFrame:
    """Para cada vela (decisión en su cierre) y cada tipo de evento:

    * ``{ev}_hours_to_next``: horas hasta la próxima publicación programada (solo si cae dentro de ``lead_cap_hours`` ≤ antelación mínima del calendario).
    * ``{ev}_hours_since``: horas desde la última publicación **ya disponible** (``available_at ≤`` decisión), NaN si supera ``max_age_hours``.
    * ``{ev}_event_day``: 1 si el día UTC de la decisión contiene una publicación programada, 0 si no.

    Fuera de la ventana de cobertura del tipo de evento todas valen NaN: la ausencia de datos no se interpreta como ausencia de evento.
    """
    sch = validate_schedule(schedule)
    if bar_open.tz is None:
        raise ValueError("bar_open debe tener zona horaria")
    decision = (bar_open + pd.Timedelta(minutes=bar_minutes)).tz_convert("UTC")
    dec_ns = _ns(decision)
    out = pd.DataFrame(index=bar_open)
    for ev, grp in sch.groupby("event"):
        rel = _ns(grp["release_time"])
        avl = _ns(grp["available_at"])
        order = np.argsort(rel)
        rel, avl = rel[order], avl[order]
        if np.any(np.diff(avl) < 0):
            raise ValueError(f"available_at debe ser monótono con release_time para el evento {ev}")
        cov = (dec_ns >= _ts_ns(grp["coverage_start"].min())) & (dec_ns < _ts_ns(grp["coverage_end"].max()))
        # próxima publicación estrictamente posterior a la decisión
        j = np.searchsorted(rel, dec_ns, side="right")
        has_next = j < rel.size
        to_next = np.where(has_next, (rel[np.minimum(j, rel.size - 1)] - dec_ns) / 3.6e12, np.nan)
        to_next = np.where(to_next <= lead_cap_hours, to_next, np.nan)
        # última publicación disponible (available_at <= decisión); available_at está ordenado igual que release_time
        k = np.searchsorted(avl, dec_ns, side="right") - 1
        has_last = k >= 0
        since = np.where(has_last, (dec_ns - rel[np.maximum(k, 0)]) / 3.6e12, np.nan)
        since = np.where(since <= max_age_hours, since, np.nan)
        day_ns = _ns(decision.normalize())
        days = set(_ns(pd.DatetimeIndex(pd.to_datetime(rel, utc=True)).normalize()).tolist())
        event_day = np.fromiter((d in days for d in day_ns.tolist()), dtype=float, count=len(day_ns))
        for name, arr in ((f"{ev}_hours_to_next", to_next), (f"{ev}_hours_since", since), (f"{ev}_event_day", event_day)):
            out[name] = np.where(cov, arr, np.nan)
    return out


def event_offsets(bar_open: pd.DatetimeIndex, schedule: pd.DataFrame, event: str, bar_minutes: int = 15) -> pd.Series:
    """Posición de cada vela respecto de la publicación **más reciente ya disponible** de ``event``: 0 = la vela que contiene la publicación, 1 = la siguiente, …

    Solo mira hacia atrás (para estudios de evento y reglas posteriores a la publicación); NaN antes de la primera publicación o fuera de cobertura.
    """
    sch = validate_schedule(schedule)
    grp = sch[sch["event"] == event]
    if grp.empty:
        raise ValueError(f"El calendario no contiene el evento {event}")
    rel = np.sort(_ns(grp["release_time"]))
    open_ns = _ns(bar_open)
    step = bar_minutes * 60 * 10**9
    k = np.searchsorted(rel, open_ns + step, side="left") - 1           # última publicación con release_time < cierre de la vela
    off = np.where(k >= 0, np.floor((open_ns - rel[np.maximum(k, 0)]) / step), np.nan)
    cov = (open_ns >= _ts_ns(grp["coverage_start"].min())) & (open_ns < _ts_ns(grp["coverage_end"].max()))
    return pd.Series(np.where(cov, off, np.nan), index=bar_open, name=f"{event}_bar_offset")


# ---------------------------------------------------------------------------
# Ruta 2: sorpresa (actual − consenso). Solo con consenso y primera publicación verificados.
# ---------------------------------------------------------------------------

def release_surprise_features(bar_open: pd.DatetimeIndex, calendar: pd.DataFrame, bar_minutes: int = 15, latency_minutes: int = 1, max_age_hours: float = 72.0) -> pd.DataFrame:
    """Ruta de sorpresa estricta. Descarta filas sin consenso/actual/primera publicación verificada y lanza :class:`SurpriseUnavailable` si no queda ninguna."""
    cal = calendar.copy()
    need = [c for c in SURPRISE_REQUIRED if c in cal.columns]
    usable = cal.dropna(subset=["actual", "consensus"]) if {"actual", "consensus"} <= set(cal.columns) else cal.iloc[0:0]
    if "first_release_verified" in cal.columns:
        usable = usable[usable["first_release_verified"].astype(bool)]
    if "consensus_available" in cal.columns:
        usable = usable[usable["consensus_available"].astype(bool)]
    if usable.empty:
        raise SurpriseUnavailable("No hay publicaciones con actual, consenso y primera publicación verificada: la ruta release_surprise_features está desactivada "
                                  f"(columnas presentes: {need}). No se inventa consenso.")
    return asof_features(bar_open, validate_calendar(usable), bar_minutes, latency_minutes, max_age_hours)


def asof_features(bar_open: pd.DatetimeIndex, calendar: pd.DataFrame, bar_minutes: int = 15, latency_minutes: int = 1,
                  max_age_hours: float = 72.0) -> pd.DataFrame:
    """Para cada vela, la última sorpresa publicada de cada evento disponible en su cierre (backward, sin rellenar el futuro).

    Columnas por evento: ``{event}_surprise`` (actual − consensus, estandarizada con la desviación EXPANSIVA de sorpresas ya publicadas)
    y ``{event}_hours_since``. Si la publicación es más vieja que ``max_age_hours`` el valor es NaN (no se arrastra indefinidamente).
    """
    decision = pd.Series(bar_open + pd.Timedelta(minutes=bar_minutes), index=bar_open, name="decision_time")
    out = pd.DataFrame(index=bar_open)
    base = decision.reset_index(drop=True).to_frame()
    for event, grp in calendar.groupby("event"):
        g = grp.sort_values("release_time").copy()
        g["available_at"] = g["release_time"] + pd.Timedelta(minutes=latency_minutes)
        surprise = (g["actual"] - g["consensus"]).astype(float)
        # desviación expansiva usando SOLO sorpresas anteriores o iguales a la actual (min 3 observaciones)
        sd = surprise.expanding(min_periods=3).std()
        g["surprise_z"] = (surprise / sd.replace(0, np.nan)).to_numpy()
        merged = pd.merge_asof(base, g[["available_at", "surprise_z"]], left_on="decision_time", right_on="available_at", direction="backward")
        age = (merged["decision_time"] - merged["available_at"]).dt.total_seconds() / 3600.0
        z = merged["surprise_z"].where(age <= max_age_hours)
        out[f"{event}_surprise"] = z.to_numpy()
        out[f"{event}_hours_since"] = age.where(age <= max_age_hours).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Ruta 3: series lentas (tasas) — slow_regime_only
# ---------------------------------------------------------------------------

def load_rate_series(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("series_id", "observation_date", "value", "available_at"):
        if col not in df.columns:
            raise ValueError(f"Serie de tasas sin columna obligatoria: {col}")
    df["available_at"] = _utc(df["available_at"], "available_at")
    df["observation_date"] = pd.to_datetime(df["observation_date"], utc=True)
    if (df["available_at"] < df["observation_date"]).any():
        raise ValueError("available_at no puede ser anterior a observation_date")
    if "slow_regime_only" in df.columns and not df["slow_regime_only"].astype(bool).all():
        raise ValueError("Solo se admiten series marcadas slow_regime_only")
    return df.sort_values(["series_id", "available_at"]).reset_index(drop=True)


def asof_series(bar_open: pd.DatetimeIndex, series: pd.DataFrame, bar_minutes: int = 15, max_age_days: float | None = None, lag_days: float = 0.0) -> pd.DataFrame:
    """Último valor **ya disponible** de cada serie en el cierre de la vela (``available_at ≤ decisión − lag_days``), unión backward.

    ``max_age_days`` descarta valores obsoletos (NaN); ``lag_days`` permite calcular el valor «hace k días» con la misma garantía (para cambios a k días).
    """
    if bar_open.tz is None:
        raise ValueError("bar_open debe tener zona horaria")
    base = pd.DataFrame({"decision_time": (bar_open + pd.Timedelta(minutes=bar_minutes) - pd.Timedelta(days=lag_days)).tz_convert("UTC")})
    base["__row"] = np.arange(len(base))
    order = np.argsort(base["decision_time"].to_numpy(), kind="stable")
    out = pd.DataFrame(index=bar_open)
    for sid, grp in series.groupby("series_id"):
        g = grp.sort_values("available_at")[["available_at", "value"]]
        merged = pd.merge_asof(base.iloc[order].sort_values("decision_time"), g, left_on="decision_time", right_on="available_at", direction="backward")
        merged = merged.sort_values("__row")
        age = (merged["decision_time"] - merged["available_at"]).dt.total_seconds() / 86400.0
        val = merged["value"] if max_age_days is None else merged["value"].where(age <= max_age_days)
        out[f"{sid}_value"] = val.to_numpy()
        out[f"{sid}_age_days"] = age.to_numpy()
    return out


def asof_change(bar_open: pd.DatetimeIndex, series: pd.DataFrame, days: float, bar_minutes: int = 15, max_age_days: float | None = None) -> pd.DataFrame:
    """Cambio a ``days`` días: valor disponible ahora menos valor disponible hace ``days`` días (ambos con su propio ``available_at``)."""
    now = asof_series(bar_open, series, bar_minutes, max_age_days)
    then = asof_series(bar_open, series, bar_minutes, max_age_days, lag_days=days)
    cols = [c for c in now.columns if c.endswith("_value")]
    return pd.DataFrame({c.replace("_value", f"_chg_{days:g}d"): now[c] - then[c] for c in cols}, index=bar_open)
