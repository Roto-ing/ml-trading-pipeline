# Este archivo: trae los datos reales de MetaTrader 5, los registra con hash y revisa su calidad.
"""Datos reales trazables: exportación desde MetaTrader 5, manifiesto y auditoría de calidad.

Cada archivo en ``data/raw`` queda descrito en ``data/raw/MANIFEST.json`` (fuente, rango, hash SHA-256,
semántica del timestamp, retraso de disponibilidad y licencia). ``audit_ohlcv`` comprueba duplicados,
huecos, zona horaria (patrón de apertura semanal frente al horario de verano), velas degeneradas y la
utilidad del campo ``spread``. Nada de esto usa información futura: solo describe datos históricos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"

SOURCE_DESCRIPTION = (
    "Terminal MetaTrader 5 local, servidor demo Exness-MT5Trial12 (Exness Technologies Ltd), cuenta tipo Zero; "
    "función copy_rates_range."
)
LICENSE_NOTE = (
    "Cotizaciones históricas del bróker obtenidas con una cuenta demo para uso académico/de investigación. "
    "No se redistribuyen: el repositorio versiona el manifiesto y el hash, no una copia pública de los datos."
)
TIMESTAMP_SEMANTICS = (
    "Timestamp = hora de APERTURA de la vela en UTC (verificado con el patrón de apertura semanal: ver audit.tz_verdict). "
    "La vela solo está disponible para decidir en timestamp + duración del timeframe."
)

FREQ = {"M5": "5min", "M15": "15min", "H1": "1h"}


@dataclass(frozen=True)
class ExportSpec:
    broker_symbol: str
    alias: str
    timeframe: str
    start_year: int = 2020

    @property
    def filename(self) -> str:
        return f"{self.alias.lower()}_{self.timeframe.lower()}_mt5.csv"


DEFAULT_SPECS = (
    ExportSpec("EURUSDz", "eurusd", "M15"),
    ExportSpec("EURUSDz", "eurusd", "M5"),
    ExportSpec("GBPUSDz", "gbpusd", "M15"),
    ExportSpec("USDJPYz", "usdjpy", "M15"),
    ExportSpec("DXYz", "dxy", "M15"),
)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def export_mt5_history(spec: ExportSpec, out_dir: Path = RAW_DIR, end: datetime | None = None) -> Path:
    """Descarga el histórico disponible del terminal local y lo guarda en el formato de export de MT5."""
    import MetaTrader5 as mt5  # noqa: PLC0415 - dependencia opcional (solo Windows + terminal abierto)

    if not mt5.initialize():
        raise RuntimeError(f"No se pudo inicializar MetaTrader 5: {mt5.last_error()}")
    try:
        mt5.symbol_select(spec.broker_symbol, True)
        tf = getattr(mt5, f"TIMEFRAME_{spec.timeframe}")
        end = end or datetime.now(timezone.utc)
        chunks = []
        for year in range(spec.start_year, end.year + 1):
            for month in (1, 4, 7, 10):
                a = datetime(year, month, 1, tzinfo=timezone.utc)
                b = datetime(year + (month == 10), 1 if month == 10 else month + 3, 1, tzinfo=timezone.utc)
                if a >= end:
                    continue
                rates = mt5.copy_rates_range(spec.broker_symbol, tf, a, min(b, end))
                if rates is not None and len(rates):
                    chunks.append(pd.DataFrame(rates))
        if not chunks:
            raise RuntimeError(f"Sin datos para {spec.broker_symbol} {spec.timeframe}: {mt5.last_error()}")
        df = pd.concat(chunks, ignore_index=True).drop_duplicates("time").sort_values("time")
        # Se descarta la última vela, que puede estar en formación.
        df = df.iloc[:-1]
        stamp = pd.to_datetime(df["time"], unit="s", utc=True)
        out = pd.DataFrame({
            "<DATE>": stamp.dt.strftime("%Y.%m.%d"), "<TIME>": stamp.dt.strftime("%H:%M:%S"),
            "<OPEN>": df["open"], "<HIGH>": df["high"], "<LOW>": df["low"], "<CLOSE>": df["close"],
            "<TICKVOL>": df["tick_volume"], "<VOL>": df["real_volume"], "<SPREAD>": df["spread"],
        })
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / spec.filename
        out.to_csv(path, sep="\t", index=False, float_format="%.6f")
        return path
    finally:
        mt5.shutdown()


def load_raw(path: str | Path) -> pd.DataFrame:
    """Lee un export de MT5 sin validar (para auditar tal cual llega)."""
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip("<>").lower() for c in df.columns]
    if "time" in df.columns:
        stamp = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), format="%Y.%m.%d %H:%M:%S")
    else:  # export diario sin hora
        stamp = pd.to_datetime(df["date"].astype(str), format="%Y.%m.%d")
    df.index = pd.DatetimeIndex(stamp, tz="UTC", name="timestamp")
    return df.drop(columns=[c for c in ("date", "time") if c in df.columns])


def load_utc(path: str | Path, interval: str = "M15") -> pd.DataFrame:
    """Carga un archivo del manifiesto como OHLCV validado con índice UTC.

    Los archivos de ``data/raw`` se escriben en UTC (``MANIFEST.json → timestamp_semantics``; la auditoría lo confirma con la
    apertura semanal 22:00/21:00 UTC según el horario de Nueva York). ``OHLCVDataLoader.load_mt5_csv`` asume por defecto hora
    de servidor EET para exports manuales del terminal; aplicarlo aquí desplazaría todas las velas 2–3 h (error corregido el
    2026-11-08, ver ``tests/test_data_and_experiments.py::test_loaded_manifest_files_keep_true_utc_weekly_open``).
    """
    from .data import OHLCVDataLoader

    return OHLCVDataLoader.load_mt5_csv(str(path), source_timezone="UTC", interval=interval)


def audit_ohlcv(df: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    """Calidad de datos: duplicados, huecos, zona horaria, velas degeneradas y utilidad del spread."""
    delta = pd.Timedelta(FREQ[timeframe])
    idx = df.index
    dup = int(idx.duplicated().sum())
    ordered = bool(idx.is_monotonic_increasing)
    gaps = idx.to_series().diff().dropna()
    long_gaps = gaps[gaps > delta]
    # Un fin de semana de FX dura ≈ 48 h; cualquier hueco intradía > 4 h dentro de lunes-viernes es anómalo.
    weekend = long_gaps[(long_gaps >= pd.Timedelta("40h")) & (long_gaps <= pd.Timedelta("72h"))]
    intraweek = long_gaps[(long_gaps < pd.Timedelta("40h")) & (long_gaps > delta * 4)]
    gap_summary = [{"after": str(ts - g), "gap_hours": round(g / pd.Timedelta("1h"), 2)}
                   for ts, g in intraweek.sort_values(ascending=False).head(10).items()]

    # Zona horaria: la primera vela de cada semana abre el domingo a las 22:00 UTC en invierno y a las 21:00 UTC en verano
    # (el mercado FX sigue la hora de Nueva York). Si el reloj fuese fijo GMT+2/+3 abriría siempre a la misma hora local.
    weeks = idx.to_series().groupby(idx.tz_localize(None).to_period("W-SAT")).min()
    opens = weeks[(weeks.dt.dayofweek == 6)]
    winter = opens[opens.dt.month.isin([12, 1, 2])].dt.hour
    summer = opens[opens.dt.month.isin([6, 7, 8])].dt.hour
    w_hour = int(winter.mode().iloc[0]) if len(winter) else None
    s_hour = int(summer.mode().iloc[0]) if len(summer) else None
    if w_hour is not None and s_hour is not None and w_hour - s_hour == 1:
        tz_verdict = f"UTC consistente: apertura semanal {w_hour}:00 en invierno y {s_hour}:00 en verano (patrón de Nueva York)"
    elif w_hour is not None and s_hour is not None and w_hour == s_hour:
        tz_verdict = f"ATENCION: apertura semanal fija a las {w_hour}:00 todo el año (reloj de servidor con offset fijo, no UTC)"
    else:
        tz_verdict = "indeterminado (muestra insuficiente)"

    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    invalid = int(((h < np.maximum(o, c) - 1e-9) | (lo > np.minimum(o, c) + 1e-9) | (h < lo)).sum())
    flat = int(((h == lo)).sum())
    spread = df["spread"].to_numpy(float) if "spread" in df else np.array([])
    expected = int((idx.max() - idx.min()) / delta) + 1
    return {
        "rows": int(len(df)), "first": str(idx.min()), "last": str(idx.max()), "timeframe": timeframe,
        "duplicates": dup, "monotonic": ordered,
        "weekend_gaps": int(len(weekend)), "unexpected_intraweek_gaps": int(len(intraweek)),
        "largest_intraweek_gaps": gap_summary,
        "coverage_vs_calendar": round(len(df) / expected, 4),
        "weekly_open_hour_winter_utc": w_hour, "weekly_open_hour_summer_utc": s_hour, "tz_verdict": tz_verdict,
        "invalid_ohlc_bars": invalid, "flat_bars_high_eq_low": flat,
        "zero_tick_volume_bars": int((df["tickvol"] == 0).sum()) if "tickvol" in df else None,
        "spread_field": {
            "zero_share": round(float((spread == 0).mean()), 4) if spread.size else None,
            "median": float(np.median(spread)) if spread.size else None,
            "usable_for_cost_model": bool(spread.size and (spread == 0).mean() < 0.5),
            "note": "El campo SPREAD de la barra es el spread al abrir la vela; con cuenta Zero casi siempre es 0 y no "
                    "representa el coste real (spread efectivo + comisión). El coste se modela de forma fija y conservadora.",
        },
        "hour_utc_distribution_max_share": round(float(idx.hour.value_counts(normalize=True).max()), 4),
    }


def _load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path or MANIFEST_PATH
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"version": 1, "files": {}}


def register_file(path: Path, alias: str, timeframe: str, source: str = SOURCE_DESCRIPTION,
                  broker_symbol: str | None = None, notes: str = "",
                  manifest_path: Path | None = None) -> dict[str, Any]:
    df = load_raw(path)
    entry = {
        "file": path.name, "alias": alias, "broker_symbol": broker_symbol, "timeframe": timeframe,
        "sha256": file_sha256(path), "bytes": path.stat().st_size, "rows": int(len(df)),
        "first_timestamp": str(df.index.min()), "last_timestamp": str(df.index.max()),
        "source": source, "license": LICENSE_NOTE, "timestamp_semantics": TIMESTAMP_SEMANTICS,
        "availability_lag": f"0 barras: la vela con apertura t se usa en el cierre t+{timeframe}; "
                            "las features de otros activos se alinean por el mismo timestamp de apertura (vela ya cerrada).",
        "registered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "audit": audit_ohlcv(df, timeframe), "notes": notes,
    }
    manifest_path = manifest_path or MANIFEST_PATH
    manifest = _load_manifest(manifest_path)
    manifest["files"][path.name] = entry
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(manifest_path)
    return entry


def verify_manifest(directory: Path = RAW_DIR, manifest_path: Path | None = None) -> dict[str, bool]:
    """Comprueba que cada archivo registrado conserva su hash (reproducibilidad de los datos)."""
    manifest = _load_manifest(manifest_path)
    return {name: (directory / name).exists() and file_sha256(directory / name) == e["sha256"]
            for name, e in manifest["files"].items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exporta datos reales de MT5, registra el manifiesto y audita calidad")
    parser.add_argument("--only", nargs="*", help="alias_timeframe a exportar (p. ej. eurusd_M15); por defecto todos")
    parser.add_argument("--register-only", action="store_true", help="solo (re)registrar los archivos existentes")
    args = parser.parse_args(argv)
    specs = [s for s in DEFAULT_SPECS if not args.only or f"{s.alias}_{s.timeframe}" in args.only]
    for spec in specs:
        path = RAW_DIR / spec.filename
        if not args.register_only:
            path = export_mt5_history(spec)
        entry = register_file(path, spec.alias, spec.timeframe, broker_symbol=spec.broker_symbol)
        print(f"{path.name}: {entry['rows']:,} filas · {entry['bytes'] / 1e6:.1f} MB · {entry['first_timestamp'][:10]} → "
              f"{entry['last_timestamp'][:10]} · {entry['audit']['tz_verdict']}", flush=True)
    legacy = RAW_DIR / "eurusd.csv"
    if legacy.exists():
        e = register_file(legacy, "eurusd", "H1", broker_symbol="EURUSDz",
                          notes="Export original del proyecto (H1). Mismo origen que los demás archivos.")
        print(f"{legacy.name}: {e['rows']:,} filas · {e['audit']['tz_verdict']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
