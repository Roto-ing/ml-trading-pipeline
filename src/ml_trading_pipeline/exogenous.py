# Este archivo: agrega variables de otros pares (GBPUSD, USDJPY, DXY) sin mirar el futuro.
"""Features cross-asset causales (otros pares, índice dólar) alineadas sin fuga temporal.

Regla de disponibilidad: la vela de otro activo con apertura ``t`` está cerrada en ``t + timeframe``, el mismo
instante en que se cierra la vela EUR/USD con apertura ``t``. Por eso la fila ``t`` solo usa velas externas con
timestamp ``<= t`` (``reindex`` exacto + ``ffill(limit)`` hacia adelante; jamás ``bfill`` ni timestamps futuros).
Todas las ventanas son hacia atrás.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RETURN_WINDOWS = (1, 4, 16)
CORR_WINDOW = 96
ZSCORE_WINDOW = 96
FFILL_LIMIT = 2  # como máximo 2 velas de antigüedad (30 min en M15); más allá, NaN (se descarta, no se inventa)


def _one(index: pd.DatetimeIndex, eur_close: pd.Series, other_close: pd.Series, name: str) -> pd.DataFrame:
    aligned = other_close.reindex(other_close.index.union(index)).sort_index().ffill(limit=FFILL_LIMIT).reindex(index)
    log_c = np.log(aligned.where(aligned > 0))
    out: dict[str, pd.Series] = {}
    for w in RETURN_WINDOWS:
        out[f"x_{name}_ret{w}"] = log_c.diff(w)
    r1 = log_c.diff(1)
    out[f"x_{name}_vol_z16"] = log_c.diff(16) / (r1.rolling(ZSCORE_WINDOW).std() * np.sqrt(16))
    eur_r1 = np.log(eur_close).diff(1)
    out[f"x_{name}_corr96"] = eur_r1.rolling(CORR_WINDOW).corr(r1)
    # Fuerza relativa: movimiento del activo externo menos el de EUR/USD en 4 velas (mismo horizonte, hacia atrás).
    out[f"x_{name}_rel4"] = log_c.diff(4) - np.log(eur_close).diff(4)
    return pd.DataFrame(out, index=index)


def cross_asset_features(index: pd.DatetimeIndex, eur_close: pd.Series, others: dict[str, pd.Series]) -> pd.DataFrame:
    """Devuelve las columnas ``x_<alias>_*`` indexadas por ``index`` (sin NaN rellenado hacia atrás)."""
    frames = [_one(index, eur_close.reindex(index), series, alias) for alias, series in others.items()]
    return pd.concat(frames, axis=1) if frames else pd.DataFrame(index=index)


def add_cross_asset(features: pd.DataFrame, data: pd.DataFrame, others: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Añade las features cross-asset; solo recorta el calentamiento inicial (nunca borra filas intermedias).

    Los NaN intermedios (huecos del otro activo) quedan como NaN: el evento correspondiente se excluye aguas abajo
    y las barras siguen siendo contiguas para la simulación de etiquetas.
    """
    closes = {alias: df["Close"].astype(float) for alias, df in others.items()}
    cross = cross_asset_features(features.index, data["Close"].astype(float), closes)
    merged = pd.concat([features, cross], axis=1)
    valid = cross.dropna()
    return merged.loc[valid.index.min():] if len(valid) else merged.iloc[0:0]
