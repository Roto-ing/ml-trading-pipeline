# Este archivo: compara el precio de entrada esperado con el que se observo en paper.
"""Monitor de ejecución OBSERVADA (paper): Open[t+1] histórico vs fill observado, spread por hora y coste observado vs asumido.

Lee ``runtime/execution_audit.csv`` (una fila ``EXECUTION`` por orden y, cuando ``Open[t+1]`` ya es histórico, una fila ``RECONCILED``). No inventa
nada: sin filas observadas devuelve tablas vacías y el informe lo dice. Lo usan el dashboard, el observador de paper forward y la auditoría V2.

Convención de signos: ``adverse_mid_vs_open_pips > 0`` = el primer mid live fue PEOR que el Open[t+1] histórico para esa dirección.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COLUMNS = [
    "order_id", "stage", "signal_time", "expected_entry_time", "direction", "status", "reason", "quote_time", "delay_seconds", "bid", "ask",
    "spread_observed_pips", "spread_assumed_pips", "signal_close", "first_mid", "entry_fill", "dev_mid_vs_close_pips", "executed_candle",
    "candle_matches_plan", "open_hist", "adverse_mid_vs_open_pips", "entry_slippage_vs_contract_pips",
]
NUMERIC = ["delay_seconds", "bid", "ask", "spread_observed_pips", "spread_assumed_pips", "signal_close", "first_mid", "entry_fill",
           "dev_mid_vs_close_pips", "open_hist", "adverse_mid_vs_open_pips", "entry_slippage_vs_contract_pips"]
DAILY_COLUMNS = ["date", "orders", "filled", "cancelled", "fill_rate", "cancel_reasons", "reconciled", "mean_dev_pips", "median_abs_dev_pips",
                 "p95_abs_dev_pips", "max_abs_dev_pips", "mean_entry_slippage_vs_contract_pips", "mean_spread_observed", "spread_assumed",
                 "mean_delay_s", "max_delay_s", "candle_mismatches"]
HOUR_COLUMNS = ["hour_utc", "n", "mean_spread", "median_spread", "p95_spread", "max_spread", "spread_assumed", "mean_excess_vs_assumed"]


def load_execution_audit(path: Path | str) -> pd.DataFrame:
    """Carga el CSV tolerando archivos antiguos (sin las columnas nuevas) o inexistentes (devuelve un marco vacío con el esquema)."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(p)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["expected_entry_time"] = pd.to_datetime(df["expected_entry_time"], utc=True, errors="coerce")
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Esquema completo, numéricos coaccionados (columnas con ``None`` llegan como ``object``) y hora esperada en UTC."""
    out = df.copy()
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["expected_entry_time"] = pd.to_datetime(out["expected_entry_time"], utc=True, errors="coerce")
    return out


def _day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.strftime("%Y-%m-%d")


def _pcts(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna()
    if x.empty:
        return float("nan"), float("nan"), float("nan")
    a = x.abs()
    return float(a.median()), float(a.quantile(0.95)), float(a.max())


def daily_open_vs_fill(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por día UTC de la vela de entrada esperada: órdenes, tasa de ejecución, motivos de cancelación y desviación en pips del
    primer mid live frente al Open[t+1] histórico (más el coste de entrada observado frente al del contrato)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    df = prepare(df)
    ex = df[df["stage"] == "EXECUTION"].copy()
    rec = df[df["stage"] == "RECONCILED"].copy()
    ex["date"], rec["date"] = _day(ex["expected_entry_time"]), _day(rec["expected_entry_time"])
    rows: list[dict[str, Any]] = []
    for date, g in ex.groupby("date"):
        filled = g[g["status"] == "FILLED"]
        r = rec[rec["date"] == date]
        med, p95, mx = _pcts(r["adverse_mid_vs_open_pips"])
        reasons = g[g["status"] != "FILLED"]["reason"].value_counts().to_dict()
        match = filled["candle_matches_plan"].dropna()
        rows.append({
            "date": date, "orders": int(len(g)), "filled": int(len(filled)), "cancelled": int(len(g) - len(filled)),
            "fill_rate": float(len(filled) / len(g)) if len(g) else float("nan"),
            "cancel_reasons": "; ".join(f"{k}={v}" for k, v in sorted(reasons.items())) or "—",
            "reconciled": int(len(r)), "mean_dev_pips": float(r["adverse_mid_vs_open_pips"].mean()) if len(r) else float("nan"),
            "median_abs_dev_pips": med, "p95_abs_dev_pips": p95, "max_abs_dev_pips": mx,
            "mean_entry_slippage_vs_contract_pips": float(r["entry_slippage_vs_contract_pips"].mean()) if len(r) else float("nan"),
            "mean_spread_observed": float(filled["spread_observed_pips"].mean()) if len(filled) else float("nan"),
            "spread_assumed": float(filled["spread_assumed_pips"].mean()) if len(filled) else float("nan"),
            "mean_delay_s": float(filled["delay_seconds"].mean()) if len(filled) else float("nan"),
            "max_delay_s": float(filled["delay_seconds"].max()) if len(filled) else float("nan"),
            "candle_mismatches": int((match.astype(str).str.lower() == "false").sum()),
        })
    return pd.DataFrame(rows, columns=DAILY_COLUMNS)


def spread_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Spread observado por hora UTC de la vela de entrada (solo órdenes con quote válido)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=HOUR_COLUMNS)
    df = prepare(df)
    ex = df[(df["stage"] == "EXECUTION") & df["spread_observed_pips"].notna()].copy()
    if ex.empty:
        return pd.DataFrame(columns=HOUR_COLUMNS)
    ex["hour_utc"] = pd.to_datetime(ex["expected_entry_time"], utc=True).dt.hour
    rows = []
    for h, g in ex.groupby("hour_utc"):
        s, a = g["spread_observed_pips"], g["spread_assumed_pips"]
        rows.append({"hour_utc": int(h), "n": int(len(g)), "mean_spread": float(s.mean()), "median_spread": float(s.median()),
                     "p95_spread": float(s.quantile(0.95)), "max_spread": float(s.max()), "spread_assumed": float(a.mean()) if a.notna().any() else float("nan"),
                     "mean_excess_vs_assumed": float((s - a).mean()) if a.notna().any() else float("nan")})
    return pd.DataFrame(rows, columns=HOUR_COLUMNS)


def observed_vs_assumed(df: pd.DataFrame, assumed_round_trip_pips: float = 1.5) -> dict[str, Any]:
    """Resumen del coste de ENTRADA observado frente al asumido. El coste de salida no se observa en esta tabla: la estimación del round-trip
    supone una salida simétrica y se rotula como estimación, no como medición."""
    df = prepare(df) if df is not None and not df.empty else pd.DataFrame(columns=COLUMNS)
    ex, rec = df[df["stage"] == "EXECUTION"], df[df["stage"] == "RECONCILED"]
    filled = ex[ex["status"] == "FILLED"]
    out: dict[str, Any] = {"orders": int(len(ex)), "filled": int(len(filled)), "cancelled": int(len(ex) - len(filled)), "reconciled": int(len(rec)),
                           "assumed_round_trip_pips": float(assumed_round_trip_pips)}
    if filled.empty:
        out.update(mean_spread_observed=float("nan"), mean_spread_assumed=float("nan"), mean_entry_slippage_vs_contract_pips=float("nan"),
                   implied_round_trip_pips_estimate=float("nan"), note="sin fills observados: no hay coste observado que comparar")
        return out
    spread_obs, spread_ass = float(filled["spread_observed_pips"].mean()), float(filled["spread_assumed_pips"].mean())
    slip = float(rec["entry_slippage_vs_contract_pips"].mean()) if len(rec) else float("nan")
    out.update(mean_spread_observed=spread_obs, mean_spread_assumed=spread_ass, mean_entry_slippage_vs_contract_pips=slip,
               implied_round_trip_pips_estimate=float(assumed_round_trip_pips + 2.0 * slip) if np.isfinite(slip) else float("nan"),
               note="el round-trip implícito es una estimación (salida simétrica a la entrada); solo la entrada está medida")
    return out
