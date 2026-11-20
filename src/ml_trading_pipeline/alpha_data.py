"""Datos, partición temporal y resultados netos por barra para la búsqueda de señal.

* Resultado por barra y dirección con **el mismo kernel** que etiqueta/backtest/paper (``labeling.triple_barrier_kernel``):
  entrada en el Open siguiente con spread/2 + slippage, SL antes que TP, salida TIME, comisión round-trip.
* Partición: desarrollo = primer 80 % de las velas menos un embargo fijo de ``MAX_HORIZON + 2`` velas; **holdout sellado** =
  último 20 %. Es la misma fecha de corte que ``experiments.py`` (``DEV_FRACTION``) para no mover el holdout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .alpha_features import build_features
from .config import PipelineConfig, TradeSpecification
from .data_sources import MANIFEST_PATH, RAW_DIR, file_sha256, load_utc
from .execution import ExecutionCosts
from .features import FeatureEngineer
from .labeling import LabelArrays, default_costs, triple_barrier_kernel
from .targets import generate_primary_sides

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "alpha"
PRIMARY_FILE = "eurusd_m15_mt5.csv"
CROSS_FILES = {"gbpusd": "gbpusd_m15_mt5.csv", "usdjpy": "usdjpy_m15_mt5.csv", "dxy": "dxy_m15_mt5.csv"}
DEV_FRACTION = 0.80
MAX_HORIZON = 24
EMBARGO = MAX_HORIZON + 2
COST_MULTS = (1.0, 1.5, 2.0)
FEATURE_VERSION = "alpha-features-v2"


@dataclass(frozen=True)
class Barrier:
    horizon: int
    tp: float
    sl: float

    @property
    def key(self) -> str:
        return f"h{self.horizon}_tp{self.tp:g}_sl{self.sl:g}"


@dataclass
class Market:
    """Todo lo que necesita un experimento, alineado por posición de barra."""

    data: pd.DataFrame
    feats: pd.DataFrame
    data_hashes: dict[str, str]
    n: int
    n_dev: int          # barras [0, n_dev) = desarrollo (con embargo)
    hold_start: int     # barras [hold_start, n) = holdout sellado
    cut_time: pd.Timestamp
    primary: np.ndarray  # lado primario causal del pipeline actual (+1/-1/0), para el target ``meta``

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.data.index

    @property
    def hour(self) -> np.ndarray:
        return (self.index.hour + self.index.minute / 60.0).to_numpy(float)


@dataclass
class Outcomes:
    """Resultado neto por barra para LONG (fila 0) y SHORT (fila 1) y por multiplicador de coste."""

    barrier: Barrier
    r: dict[float, np.ndarray]
    net_pips: dict[float, np.ndarray]
    exit_idx: np.ndarray
    cost_r: np.ndarray
    stop_pips: np.ndarray
    exec_ok: np.ndarray
    # Índice de salida por multiplicador de coste: con otro coste el relleno de entrada cambia, las barreras (calculadas desde el precio
    # rellenado) se desplazan y la salida puede ocurrir en otra barra. Sin esto, el calendario sin solapamiento de ×1 se reutilizaba en ×1.5/×2.
    exit_by_mult: dict[float, np.ndarray] | None = None


def trade_spec(b: Barrier) -> TradeSpecification:
    return dataclasses.replace(PipelineConfig().trade, max_holding_bars=b.horizon, tp_atr_mult=b.tp, sl_atr_mult=b.sl)


def _data_hashes() -> dict[str, str]:
    files = {PRIMARY_FILE, *CROSS_FILES.values()}
    hashes = {name: file_sha256(RAW_DIR / name) for name in sorted(files)}
    if MANIFEST_PATH.exists():
        recorded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
        bad = [n for n, h in hashes.items() if recorded.get(n, {}).get("sha256") != h]
        if bad:
            raise RuntimeError(f"Los datos no coinciden con data/raw/MANIFEST.json: {bad}")
    return hashes


def load_market(with_cross: bool = True, use_cache: bool = True) -> Market:
    hashes = _data_hashes()
    key = hashlib.sha256(json.dumps({"h": hashes, "v": FEATURE_VERSION, "cross": with_cross}, sort_keys=True).encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"market_{key}.joblib"
    if use_cache and cache.exists():
        return joblib.load(cache)
    data = load_utc(RAW_DIR / PRIMARY_FILE)
    others = {a: load_utc(RAW_DIR / f) for a, f in CROSS_FILES.items()} if with_cross else None
    feats = build_features(data, others, PipelineConfig().features.atr_period)
    n = len(data)
    hold_start = int(n * DEV_FRACTION)
    legacy = FeatureEngineer(PipelineConfig().features).prepare(data)
    primary = generate_primary_sides(legacy, legacy).reindex(data.index).fillna(0).to_numpy(np.int8)
    market = Market(data=data, feats=feats, data_hashes=hashes, n=n, n_dev=hold_start - EMBARGO, hold_start=hold_start,
                    cut_time=data.index[hold_start], primary=primary)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(market, cache, compress=0)
    return market


def compute_outcomes(m: Market, b: Barrier, mults: tuple[float, ...] = COST_MULTS, base_costs: ExecutionCosts | None = None) -> Outcomes:
    """Resultado neto de abrir LONG y SHORT en cada barra (contrato único de ejecución).

    ``base_costs`` permite auditar otros spreads/comisiones sin tocar el contrato por defecto (0.8 pip + 7 USD/lote).
    """
    trade = trade_spec(b)
    frame = m.data.assign(atr=m.feats["atr"])
    n = m.n
    r: dict[float, np.ndarray] = {}
    net: dict[float, np.ndarray] = {}
    exit_idx = np.full((2, n), -1, dtype=np.int64)
    exit_by_mult: dict[float, np.ndarray] = {}
    base = base_costs or default_costs(trade)
    for mult in mults:
        costs = base.scaled(mult)
        r_m = np.full((2, n), np.nan)
        n_m = np.full((2, n), np.nan)
        x_m = np.full((2, n), -1, dtype=np.int64)
        for row, side in enumerate((1, -1)):
            arr = LabelArrays.from_frame(frame, pd.Series(side, index=frame.index, dtype="int8"))
            _, _, xi, npips, rm = triple_barrier_kernel(arr, trade, costs)
            r_m[row], n_m[row], x_m[row] = rm, npips, xi
            if mult == 1.0:
                exit_idx[row] = xi
        r[mult], net[mult], exit_by_mult[mult] = r_m, n_m, x_m
    atr = m.feats["atr"].to_numpy(float)
    stop_pips = atr * b.sl / base.pip_size
    with np.errstate(divide="ignore", invalid="ignore"):
        cost_r = np.where(stop_pips > 0, base.round_trip_cost_pips / stop_pips, np.nan)
    ratio = m.feats["atr_volatility_ratio"].to_numpy(float)
    exec_ok = np.isfinite(ratio) & (ratio >= trade.min_volatility_ratio) & np.isfinite(atr) & (atr > 0)
    return Outcomes(b, r, net, exit_idx, cost_r, stop_pips, exec_ok, exit_by_mult)


def outcome_codes(o: Outcomes, m: Market, row: int = 0, costs: ExecutionCosts | None = None) -> np.ndarray:
    """+1 TP, -1 SL, 0 TIME para LONG (row=0) / SHORT (row=1), inferido del R neto exacto (para auditoría)."""
    b = o.barrier
    costs = costs or default_costs(trade_spec(b))
    # En una salida por barrera el relleno de entrada ya absorbió la mitad del spread: coste = spread/2 + slippage + comisión.
    barrier_cost_r = (costs.spread_pips / 2.0 + costs.slippage_pips + costs.commission_pips) / o.stop_pips
    r = o.r[1.0][row]
    r_tp, r_sl = b.tp / b.sl - barrier_cost_r, -1.0 - barrier_cost_r
    code = np.zeros(m.n)
    code[np.isclose(r, r_tp, atol=1e-6)] = 1
    code[np.isclose(r, r_sl, atol=1e-6)] = -1
    code[~np.isfinite(r)] = np.nan
    return code


@dataclass
class FoldSpec:
    fold: int
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]


def make_bar_folds(n_dev: int, horizon: int, n_folds: int = 4, test_fraction: float = 0.5, val_fraction: float = 0.2) -> list[FoldSpec]:
    """Walk-forward expansivo con purga/embargo = horizonte (+2) entre train→val y val→test."""
    gap = horizon + 2
    test_size = int(n_dev * test_fraction / n_folds)
    val_size = int(n_dev * val_fraction)
    folds = []
    for k in range(n_folds):
        te_e = n_dev - (n_folds - 1 - k) * test_size
        te_s = te_e - test_size
        va_e = te_s - gap
        va_s = va_e - val_size
        tr_e = va_s - gap
        if tr_e < 2000:
            continue
        folds.append(FoldSpec(k + 1, (0, tr_e), (va_s, va_e), (te_s, te_e)))
    return folds


def final_fold(m: Market, horizon: int, val_fraction: float = 0.2) -> FoldSpec:
    """Entrenamiento final (mismo procedimiento que un fold): train→val→embargo→HOLDOUT como test."""
    gap = horizon + 2
    val_size = int(m.n_dev * val_fraction)
    va_e = m.n_dev
    va_s = va_e - val_size
    return FoldSpec(0, (0, va_s - gap), (va_s, va_e), (m.hold_start, m.n))


def data_fingerprint(m: Market) -> dict[str, Any]:
    return {"rows": m.n, "n_dev": m.n_dev, "hold_start": m.hold_start, "cut_time": str(m.cut_time), "hashes": m.data_hashes,
            "feature_version": FEATURE_VERSION}
