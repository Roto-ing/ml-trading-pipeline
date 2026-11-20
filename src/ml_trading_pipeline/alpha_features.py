"""Variables causales por familia para la búsqueda de señal EUR/USD M15.

Convención de tiempo (idéntica a ``execution.py``): el índice es la hora de APERTURA de la vela; la fila ``t`` solo usa
barras ``<= t`` (disponibles al cierre de ``t``) y la entrada ocurre en el Open de ``t+1``. Ninguna estadística usa
la muestra completa: todas las ventanas son hacia atrás. ``tests/test_alpha_features.py`` verifica la causalidad
recalculando sobre series truncadas.

Familias (cada una puede medirse y eliminarse de forma aislada en ``signal_audit``):

* ``ret``      retornos multihorizonte 1,2,4,8,16,32,96 velas en unidades de ATR.
* ``vol``      ATR, volatilidad realizada, rango, Parkinson, volumen de ticks.
* ``trend``    distancia a EMA, pendiente, eficiencia, RSI, z-score (tendencia / reversión a la media).
* ``session``  hora/día cíclicos y ventanas de apertura de Londres, solape Londres-NY, cierre de NY, Asia.
* ``levels``   distancia a máximos/mínimos del día, del día previo y de la semana previa, apertura del día.
* ``cross``    GBP/USD, USD/JPY, DXY y EUR/GBP sintético: retornos, diferenciales, correlación y volatilidad relativa.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FeatureEngineer

PIP = 1e-4
RET_LAGS = (1, 2, 4, 8, 16, 32, 96)
CROSS_LAGS = (1, 4, 16, 96)
CROSS_ALIASES = ("gbpusd", "usdjpy", "dxy")
FAMILIES_BASE = ("ret", "vol", "trend", "session", "levels")
FAMILIES_ALL = FAMILIES_BASE + ("cross",)


def _rsi(close: pd.Series, period: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _vol_normalised_ret(close: pd.Series, k: int, sigma1: pd.Series) -> pd.Series:
    """Retorno logarítmico a ``k`` velas dividido por ``sigma1·√k`` (z-score comparable entre pares)."""
    lc = np.log(close)
    return (lc - lc.shift(k)) / (sigma1 * np.sqrt(k))


def atr_series(data: pd.DataFrame, period: int) -> pd.Series:
    """ATR del contrato operativo (misma definición que ``FeatureEngineer`` → barreras y etiquetas)."""
    return FeatureEngineer.atr(data["High"], data["Low"], data["Close"], period)


def build_features(data: pd.DataFrame, others: dict[str, pd.DataFrame] | None = None, atr_period: int = 56) -> pd.DataFrame:
    """Matriz de variables (float32) indexada por la apertura de cada vela, más ``atr`` y ``atr_volatility_ratio``."""
    if data.index.tz is None:
        raise ValueError("El índice debe incluir timezone UTC")
    d = data.sort_index()
    o, h, l, c = d["Open"], d["High"], d["Low"], d["Close"]
    vol = d["Volume"].astype(float)
    atr = atr_series(d, atr_period)
    f: dict[str, pd.Series] = {}

    # --- contrato operativo (no son variables del modelo: las usan barreras y filtro de ejecución) -----------------
    f["atr"] = atr
    f["atr_volatility_ratio"] = atr / atr.rolling(100, min_periods=100).mean().replace(0, np.nan)

    # --- ret ------------------------------------------------------------------------------------------------------
    for k in RET_LAGS:
        f[f"ret_{k}"] = (c - c.shift(k)) / atr

    # --- vol ------------------------------------------------------------------------------------------------------
    r1 = np.log(c).diff()
    rv16, rv96 = r1.rolling(16).std(), r1.rolling(96).std()
    f["atr_pips"] = atr / PIP
    f["atr_vol_ratio"] = f["atr_volatility_ratio"]
    f["rv_16"] = rv16 / (atr / c)
    f["rv_96"] = rv96 / (atr / c)
    f["rv_ratio_16_96"] = rv16 / rv96.replace(0, np.nan)
    f["range_atr"] = (h - l) / atr
    f["abs_ret_1"] = r1.abs() / (atr / c)
    park = np.log(h / l) ** 2
    f["parkinson_16"] = np.sqrt(park.rolling(16).mean() / (4 * np.log(2))) / (atr / c)
    lv = np.log1p(vol)
    f["tickvol_z96"] = (lv - lv.rolling(96).mean()) / lv.rolling(96).std().replace(0, np.nan)
    f["tickvol_chg_4"] = lv - lv.shift(4)

    # --- trend / reversión ------------------------------------------------------------------------------------------
    emas = {n: c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (12, 20, 26, 50, 200)}
    for n in (20, 50, 200):
        f[f"dist_ema_{n}"] = (c - emas[n]) / atr
    f["ema20_slope"] = (emas[20] - emas[20].shift(4)) / atr
    f["macd_atr"] = (emas[12] - emas[26]) / atr
    f["ema20_50"] = (emas[20] - emas[50]) / atr
    net32 = (c - c.shift(32)).abs()
    path32 = c.diff().abs().rolling(32).sum()
    f["efficiency_32"] = net32 / path32.replace(0, np.nan)
    f["rsi_14"] = (_rsi(c, 14) - 50.0) / 50.0
    mean96, std96 = c.rolling(96).mean(), c.rolling(96).std()
    f["zscore_96"] = (c - mean96) / std96.replace(0, np.nan)

    # --- session --------------------------------------------------------------------------------------------------
    idx = d.index
    hour = idx.hour + idx.minute / 60.0
    f["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24.0), index=idx)
    f["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24.0), index=idx)
    f["dow_sin"] = pd.Series(np.sin(2 * np.pi * idx.dayofweek / 5.0), index=idx)
    f["dow_cos"] = pd.Series(np.cos(2 * np.pi * idx.dayofweek / 5.0), index=idx)
    hs = pd.Series(hour, index=idx)
    f["is_asia"] = ((hs >= 0) & (hs < 7)).astype(float)
    f["is_london_open"] = ((hs >= 7) & (hs < 9)).astype(float)
    f["is_overlap"] = ((hs >= 12) & (hs < 16)).astype(float)
    f["is_ny_close"] = ((hs >= 19) & (hs < 22)).astype(float)

    # --- levels (día UTC / semana) --------------------------------------------------------------------------------------
    day = pd.Series(idx.normalize(), index=idx)
    day_high, day_low = h.groupby(day).cummax(), l.groupby(day).cummin()
    day_open = o.groupby(day).transform("first")
    f["dist_day_high"] = (c - day_high) / atr
    f["dist_day_low"] = (c - day_low) / atr
    f["dist_day_open"] = (c - day_open) / atr
    rng = (day_high - day_low).replace(0, np.nan)
    f["pos_day_range"] = (c - day_low) / rng
    d_hi, d_lo, d_cl = h.groupby(day).max(), l.groupby(day).min(), c.groupby(day).last()
    for name, daily in (("high", d_hi), ("low", d_lo), ("close", d_cl)):
        prev = day.map(daily.shift(1))  # solo días COMPLETOS anteriores
        f[f"dist_prev_day_{name}"] = (c - prev.astype(float)) / atr
    iso = idx.isocalendar()
    week = pd.Series(iso["year"].astype(int).to_numpy() * 100 + iso["week"].astype(int).to_numpy(), index=idx)
    w_hi, w_lo = h.groupby(week).max(), l.groupby(week).min()
    f["dist_prev_week_high"] = (c - week.map(w_hi.shift(1)).astype(float)) / atr
    f["dist_prev_week_low"] = (c - week.map(w_lo.shift(1)).astype(float)) / atr

    # --- cross ----------------------------------------------------------------------------------------------------
    if others:
        sig_eur = r1.rolling(96).std()
        eur_z = {k: _vol_normalised_ret(c, k, sig_eur) for k in CROSS_LAGS}
        z: dict[str, dict[int, pd.Series]] = {}
        closes: dict[str, pd.Series] = {}
        for alias in CROSS_ALIASES:
            if alias not in others:
                continue
            oc = others[alias]["Close"].reindex(idx).ffill(limit=2)  # backward-only, sin bfill
            closes[alias] = oc
            r_o = np.log(oc).diff()
            sig = r_o.rolling(96).std()
            z[alias] = {k: _vol_normalised_ret(oc, k, sig) for k in CROSS_LAGS}
            for k in CROSS_LAGS:
                f[f"x_{alias}_ret_{k}"] = z[alias][k]
            f[f"x_{alias}_corr_96"] = r1.rolling(96).corr(r_o)
            f[f"x_{alias}_rv_ratio"] = rv96 / sig.replace(0, np.nan)
        for k in (4, 16, 96):
            if "dxy" in z:
                f[f"x_eur_vs_dxy_{k}"] = eur_z[k] + z["dxy"][k]
            if "gbpusd" in z:
                f[f"x_eur_vs_gbp_{k}"] = eur_z[k] - z["gbpusd"][k]
            if "usdjpy" in z:
                f[f"x_eur_vs_jpy_{k}"] = eur_z[k] + z["usdjpy"][k]
        if "gbpusd" in closes:
            eg = np.log(c / closes["gbpusd"])  # EUR/GBP sintético
            sig_eg = eg.diff().rolling(96).std()
            for k in (4, 16, 96):
                f[f"x_eurgbp_ret_{k}"] = (eg - eg.shift(k)) / (sig_eg * np.sqrt(k))

    out = pd.DataFrame(f, index=idx).replace([np.inf, -np.inf], np.nan)
    return out.astype("float64")


def family_of(name: str) -> str:
    if name in ("atr", "atr_volatility_ratio"):
        return "contract"
    if name.startswith("x_"):
        return "cross"
    for fam, prefixes in {
        "ret": ("ret_",), "vol": ("atr_pips", "atr_vol_ratio", "rv_", "range_atr", "abs_ret", "parkinson", "tickvol"),
        "trend": ("dist_ema", "ema20", "macd", "efficiency", "rsi", "zscore"),
        "session": ("hour_", "dow_", "is_"), "levels": ("dist_day", "dist_prev", "pos_day"),
    }.items():
        if name.startswith(prefixes):
            return fam
    return "other"


def family_columns(columns, families) -> list[str]:
    fams = set(families)
    return [c for c in columns if family_of(c) in fams]
