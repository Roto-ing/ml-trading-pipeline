# Este archivo: genera escenarios de mercado con bootstrap por bloques.
"""Generación de escenarios de mercado por *stationary block bootstrap* estacional.

Politis & Romano (1994): se remuestrean bloques de barras consecutivas de
longitud geométrica (media ``mean_block``) para preservar la autocorrelación
local (clustering de volatilidad). Variante estacional: el inicio de cada
bloque se elige entre barras con **la misma hora UTC** que la posición destino,
de modo que la estacionalidad intradía (sesiones Asia/Londres/NY) se conserva.

Cada barra se codifica relativa al cierre previo
``(log O/C₋₁, log H/C₋₁, log L/C₋₁, log C/C₋₁)``; al reconstruir, la
consistencia OHLC (``L ≤ min(O,C) ≤ max(O,C) ≤ H``) se hereda de la barra
original. Los timestamps del calendario real se conservan.

Usos en el proyecto:
* Dataset masivo para Spark (R4): N caminos × 35k barras > 1M registros.
* Monte Carlo fuera de muestra: caminos remuestreados **solo del bloque TEST**
  para estimar la distribución del Sharpe/PF del modelo congelado.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _relative_bars(data: pd.DataFrame) -> pd.DataFrame:
    prev = data["Close"].shift(1)
    rel = pd.DataFrame({
        "lo": np.log(data["Open"] / prev),
        "lh": np.log(data["High"] / prev),
        "ll": np.log(data["Low"] / prev),
        "lc": np.log(data["Close"] / prev),
        "vol": data["Volume"].astype(float),
    }, index=data.index).iloc[1:]
    return rel


def bootstrap_path(
    data: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    start_price: float,
    mean_block: int = 48,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Un camino OHLCV sobre ``target_index`` remuestreando barras de ``data``."""
    rng = rng or np.random.default_rng()
    rel = _relative_bars(data)
    src_hours = rel.index.hour.to_numpy()
    by_hour = {h: np.flatnonzero(src_hours == h) for h in range(24)}
    all_pos = np.arange(len(rel))
    tgt_hours = target_index.hour.to_numpy()
    n = len(target_index)
    picks = np.empty(n, dtype=np.int64)
    p_new = 1.0 / max(1, mean_block)
    j = -1
    for t in range(n):
        h = tgt_hours[t]
        need_new = j < 0 or rng.random() < p_new or j + 1 >= len(rel) or src_hours[j + 1] != h
        if need_new:
            pool = by_hour.get(h)
            pool = pool if pool is not None and pool.size else all_pos
            j = int(pool[rng.integers(pool.size)])
        else:
            j += 1
        picks[t] = j
    lo, lh, ll, lc, vol = (rel[c].to_numpy()[picks] for c in ("lo", "lh", "ll", "lc", "vol"))
    close = start_price * np.exp(np.cumsum(lc))
    prev_close = np.r_[start_price, close[:-1]]
    return pd.DataFrame({
        "Open": prev_close * np.exp(lo),
        "High": prev_close * np.exp(lh),
        "Low": prev_close * np.exp(ll),
        "Close": close,
        "Volume": vol,
    }, index=target_index)


def generate_scenarios(
    data: pd.DataFrame,
    n_paths: int,
    mean_block: int = 48,
    seed: int = 2026,
    include_real: bool = True,
) -> pd.DataFrame:
    """Largo/tidy: ``path_id, timestamp, open, high, low, close, volume``."""
    frames = []
    if include_real:
        frames.append(data.assign(path_id=0))
    root = np.random.SeedSequence(seed)
    for k, child in enumerate(root.spawn(n_paths), start=1):
        rng = np.random.default_rng(child)
        path = bootstrap_path(data, data.index[1:], float(data["Close"].iloc[0]), mean_block, rng)
        frames.append(path.assign(path_id=k))
    out = pd.concat(frames)
    out.index.name = "timestamp"
    out = out.reset_index().rename(columns=str.lower)
    return out[["path_id", "timestamp", "open", "high", "low", "close", "volume"]]


def write_scenarios_csv(frame: pd.DataFrame, path: str | Path) -> dict[str, float]:
    """Escritura atómica (tmp + os.replace) y metadatos de tamaño."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, path)
    return {"rows": int(len(frame)), "paths": int(frame["path_id"].nunique()),
            "size_mb": round(path.stat().st_size / 2**20, 2)}
