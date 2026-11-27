# Este archivo: exporta tablas en formato estrella para Power BI y Tableau.
"""Exportación de un modelo estrella (star schema) para Power BI / Tableau / Streamlit.

Una sola fuente de datos alimenta los tres front-ends, de modo que los KPIs
coinciden exactamente entre herramientas.

Tablas
------
* ``dim_date``            – calendario (año, trimestre, mes, semana, día).
* ``dim_network``         – subredes VLSM (página de infraestructura).
* ``fact_market_daily``   – OHLC diario real + volatilidad + régimen.
* ``fact_trades``         – operaciones OOS por variante/fold con sesión y régimen.
* ``fact_equity``         – curva OOS encadenada + drawdown por variante.
* ``fact_predictions``    – probabilidades OOS (bruta/calibrada) y etiqueta.
* ``fact_folds``          – métricas por fold walk-forward.
* ``fact_montecarlo``     – distribución por camino bootstrap.
* ``fact_performance``    – speedup/eficiencia (multiprocessing + Spark).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .eda import session_of

REGIME_LABELS = ["Baja", "Media", "Alta"]


def volatility_regime(data: pd.DataFrame, window: int = 120) -> pd.Series:
    """Régimen descriptivo (terciles de vol. realizada); solo para filtrar en BI."""
    rv = np.log(data["Close"]).diff().rolling(window, min_periods=window // 2).std()
    q = rv.quantile([1 / 3, 2 / 3]).to_numpy()
    return pd.Series(np.select([rv <= q[0], rv <= q[1]], REGIME_LABELS[:2], default=REGIME_LABELS[2]),
                     index=data.index, name="vol_regime").where(rv.notna(), "Media")


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def build_tables(
    data: pd.DataFrame,
    wf: dict[str, Any],
    montecarlo: pd.DataFrame | None,
    performance: pd.DataFrame | None,
    network: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    regime = volatility_regime(data)
    tables: dict[str, pd.DataFrame] = {}

    daily = data.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last",
                                      "Volume": "sum"}).dropna()
    daily["range_pips"] = (daily["High"] - daily["Low"]) * 1e4
    daily["return_pct"] = daily["Close"].pct_change() * 100
    daily["vol_regime"] = regime.resample("1D").agg(lambda s: s.mode().iloc[0] if len(s) else "Media").reindex(daily.index)
    daily = daily.reset_index().rename(columns={"index": "date", "timestamp": "date"})
    daily.columns = [c.lower() for c in daily.columns]
    daily["date"] = pd.to_datetime(daily["date"]).dt.date
    tables["fact_market_daily"] = daily

    dates = pd.date_range(data.index.min().normalize(), data.index.max().normalize(), freq="D")
    tables["dim_date"] = pd.DataFrame({
        "date": dates.date, "year": dates.year, "quarter": dates.quarter, "month": dates.month,
        "month_name": dates.strftime("%b"), "year_month": dates.strftime("%Y-%m"),
        "week": dates.isocalendar().week.to_numpy(), "day_of_week": dates.dayofweek, "day_name": dates.strftime("%a"),
    })

    trades, equity, preds, folds = [], [], [], []
    for variant, res in wf.items():
        t = res["trades"].copy()
        if not t.empty:
            t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
            t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True)
            t["variant"] = variant
            t["date"] = t["entry_time"].dt.date
            t["hour"] = t["entry_time"].dt.hour
            t["session"] = session_of(t["hour"])
            t["vol_regime"] = regime.reindex(t["entry_time"].dt.tz_convert("UTC")).to_numpy()
            t["direction_label"] = np.where(t["direction"] > 0, "LONG", "SHORT")
            t["win"] = t["pnl"] > 0
            trades.append(t)
        e = res["equity"].rename("equity").to_frame()
        e["drawdown_pct"] = (e["equity"] / e["equity"].cummax() - 1) * 100
        e["variant"] = variant
        e = e.reset_index().rename(columns={"index": "timestamp"})
        equity.append(e)
        p = res["predictions"].copy()
        preds.append(p)
        folds.append(res["folds"])
    if trades:
        tt = pd.concat(trades, ignore_index=True)
        tt.insert(0, "trade_id", np.arange(1, len(tt) + 1))
        tables["fact_trades"] = tt
    else:
        tables["fact_trades"] = pd.DataFrame(columns=["trade_id", "variant", "entry_time", "pnl"])
    tables["fact_equity"] = pd.concat(equity, ignore_index=True)
    tables["fact_predictions"] = pd.concat(preds, ignore_index=True)
    tables["fact_folds"] = pd.concat(folds, ignore_index=True)
    if montecarlo is not None:
        tables["fact_montecarlo"] = montecarlo
    if performance is not None:
        tables["fact_performance"] = performance
    if network is not None:
        tables["dim_network"] = network
    return tables


def write_tables(tables: dict[str, pd.DataFrame], *dirs: str | Path) -> list[str]:
    written = []
    for d in dirs:
        out = Path(d)
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            path = out / f"{name}.csv"
            _atomic_csv(frame, path)
            written.append(str(path))
    return written
