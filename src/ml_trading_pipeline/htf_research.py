"""H1/H4 (+ H2 dirección, H3 filtro de volatilidad): reglas simples pre-registradas sobre barras agregadas de M15 de DESARROLLO.

Protocolo (fijado ANTES de ejecutar; ``docs/PREREGISTRO_H1_H4_MACRO.md`` + ``reports/htf/PREREGISTRATION.lock.json`` guardan el hash de la cuadrícula y
``--run`` se niega a ejecutar si la cuadrícula cambió después del bloqueo):

* Datos: SOLO las barras M15 de desarrollo (``dev_market``: el holdout histórico, ``HOLDOUT_LOOKS_BEFORE = 1``, no se lee ni se agrega). H1 = 4 velas M15, H4 = 16 velas M15,
  cubos de reloj UTC (00,04,08,…); una barra es *completa* si tiene todas sus velas M15; solo las barras completas con siguiente barra contigua emiten señal.
* Contrato único de ejecución (``compute_outcomes``): entrada en el Open siguiente, spread 0.8 pip + 7 USD/lote (0.7 pip), SL antes que TP, salida TIME, un trade abierto,
  filtro de volatilidad relativa. El coste NO se toca; ×1.5 y ×2 se re-ejecutan con su propio calendario.
* Descubrimiento = desarrollo anterior a la ventana OOS de M15 (menos purga); confirmación = ventana OOS del desarrollo (2024-06 → fin de desarrollo, la misma que usan todas las
  búsquedas previas, para que Reality Check/SPA comparen en la misma ventana). Todas las variantes se confirman y se reportan (sin elegir la mejor de la confirmación).
* La confirmación ya fue vista de forma agregada por las búsquedas anteriores en M15: NO es evidencia independiente. Solo el paper forward (barras posteriores a 2026-11-06) lo es.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alpha_data import PROJECT_ROOT, Barrier, Market, Outcomes, compute_outcomes, load_market, make_bar_folds, outcome_codes, trade_spec
from .alpha_features import atr_series
from .alpha_research import _jsonable, non_overlap
from .execution_parity_audit import dev_market
from .hypotheses import run_signal, window_stats
from .labeling import default_costs
from .multiple_testing import block_bootstrap_ci, reality_check
from .strategy_validation import expectancy_lower_bound, max_drawdown_from_pnl, profit_factor

VERSION = "htf-prereg-v1"
HTF_DIR = PROJECT_ROOT / "reports" / "htf"
DOC_PATH = PROJECT_ROOT / "docs" / "PREREGISTRO_H1_H4_MACRO.md"
LOCK_PATH = HTF_DIR / "PREREGISTRATION.lock.json"

TFS = ("H1", "H4")
TF_FREQ = {"H1": "1h", "H4": "4h"}
TF_SECONDS = {"H1": 3600, "H4": 14400}
TF_SUB = {"H1": 4, "H4": 16}                          # velas M15 por barra completa
ATR_PERIOD = 14
NO_TP = 99.0                                          # «sin TP»: salida por tiempo con stop de desastre
MULTS = (1.0, 1.5, 2.0)
BARRIERS = (Barrier(16, 1.5, 1.0), Barrier(16, NO_TP, 2.0), Barrier(32, 2.0, 1.0), Barrier(32, NO_TP, 2.0))
VOL_GATES = (0.9, 1.1)                                # F0 = contrato (ratio ≥ 0.9); F1 = más estricto
MOM_LAGS = (16, 32)
RNG_K = (1.5, 2.0)
BIAS_MIN_T, BIAS_MIN_N = 2.0, 100
ASIAN = {"H1": {"asia_hours": tuple(range(0, 7)), "break_hours": tuple(range(7, 12))}, "H4": {"asia_hours": (0, 4), "break_hours": (8, 12)}}
RULES = ("MOM16_mom", "MOM16_rev", "MOM32_mom", "MOM32_rev", "RNGEXP1.5_fade", "RNGEXP2_fade", "ASIAN_cont", "ASIAN_fade", "BIAS_hour", "BIAS_dow")
CONTROL_RULE = "RANDOM_p5"                            # control: 5 % de las barras con lado aleatorio (semilla fija)
CONTROL_P, CONTROL_SEED = 0.05, 5
GAP_BARS = max(b.horizon for b in BARRIERS) + 2       # purga entre descubrimiento y confirmación
MIN_SELECT_TRADES = 30                                # el «candidato por descubrimiento» exige al menos esto en descubrimiento
MIN_CONF_TRADES = 100                                 # G1: por debajo no puede validarse (se etiqueta «sin potencia»)
SEED = 7
H2_FEATURES = ("ret_1", "ret_4", "ret_16", "ret_32", "dist_sma50", "atr_volatility_ratio", "tr_ratio")
H2_THRESHOLDS = (0.52, 0.54, 0.56, 0.58, 0.60)
H2_HORIZONS = (16, 32)
H2_INNER_TRAIN = 0.70
H2_VAL = {"min_trades": 30, "min_pf": 1.10, "max_dd": 0.20, "ci_level": 0.80}

# Macro (H4 del enunciado): SOLO eventos programados de hora conocida de antemano (calendario oficial); la ruta de sorpresa está desactivada (no hay consenso ni primera publicación verificada).
MACRO = {
    "events": ["US_FOMC_DECISION"], "calendar": "data/external/macro/economic_calendar_first_release.csv (ruta scheduled_event_features; surprise_route_eligible = False)",
    "not_used": {"US_GDP/US_PCE": "cobertura desde 2025 (< 20 eventos de desarrollo por tipo)", "NFP/CPI": "calendario BLS no descargable (HTTP 403, no se elude)",
                 "tasas FRED/BCE": "series lentas (slow_regime_only): no se usan para decisiones intradía alrededor de anuncios"},
    "windows_before_during_after_hours": {"before": [-4, 0], "during": [0, 1], "after": [1, 5]}, "controls": "mismas horas ET en miércoles sin evento a ±1 día (solo desarrollo)",
    "hypotheses": {
        "M1_compresion_previa": "rango M15 realizado en [-4h, 0) antes del comunicado < rango en controles (mediana del log-ratio < 0; Wilcoxon unilateral)",
        "M2_expansion_en_el_anuncio": "rango en [0, +1h) > controles (mediana del log-ratio > 0). También es la PRUEBA DE SANIDAD de la hora UTC del calendario: con ventanas desplazadas ±2 h (placebo) no debe haber efecto",
        "M3_continuacion_o_reversion": "decisión en release_time + 60 min (available_at ≤ decisión): lado = signo de (Close_{+60m} − Close_{0}); variantes cont y fade; M15 con el contrato único, barrera h16/SL2 ATR sin TP; exploratoria (n < 30)",
    },
    "n_tests": 4, "min_events_for_inference": 30,
}


# ---------------------------------------------------------------------------
# Cuadrícula pre-registrada
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    tf: str
    rule: str
    barrier: Barrier
    gate: float

    @property
    def vid(self) -> str:
        return f"{self.tf}|{self.rule}|{self.barrier.key}|F{self.gate:g}"


def build_grid() -> list[Variant]:
    return [Variant(tf, r, b, g) for tf, r, b, g in itertools.product(TFS, RULES, BARRIERS, VOL_GATES)]


def build_controls() -> list[Variant]:
    return [Variant(tf, CONTROL_RULE, b, g) for tf, b, g in itertools.product(TFS, BARRIERS, VOL_GATES)]


def h2_variants() -> list[tuple[str, int]]:
    return [(tf, h) for tf in TFS for h in H2_HORIZONS]


def h2_barrier(horizon: int) -> Barrier:
    return Barrier(horizon, NO_TP, 2.0)


RULE_DEFINITIONS = {
    "MOM{16,32}_{mom,rev}": "ret_N = (Close_t − Close_{t−N}) / ATR_t; lado = sign(ret_N) (mom) o −sign(ret_N) (rev); sin umbral de intensidad; N ∈ {16, 32} barras",
    "RNGEXP{1.5,2}_fade": "TR_t / ATR_{t−1} ≥ k (k ∈ {1.5, 2.0}); lado = −sign(Close_t − Open_t) (reversión tras expansión de rango)",
    "ASIAN_{cont,fade}": "rango asiático UTC del día (H1: barras 00–06; H4: barras 00 y 04; deben existir y ser completas); la primera barra de la ventana de ruptura (H1: 07–11; H4: 08 y 12) cuyo "
                          "cierre supera el máximo (o rompe el mínimo) emite una señal por día: continuación (cont) o fallo de ruptura (fade)",
    "BIAS_{hour,dow}": "tabla de sesgo estimada SOLO con descubrimiento: para cada hora UTC de apertura (hour) o día de la semana (dow), media de (Close_{t+h} − Open_{t+1}) / ATR_t, con h = horizonte de "
                        "la barrera; se opera el signo de la media si n ≥ 100 y |t| ≥ 2 (t con n/h observaciones efectivas); la tabla se congela antes de la confirmación",
    CONTROL_RULE: "CONTROL: 5 % de las barras con lado aleatorio (semilla 5): si pasara los criterios, el canal (filtros, costes, calendario) tendría un defecto",
}


def preregistration_payload() -> dict[str, Any]:
    grid, controls = build_grid(), build_controls()
    return {
        "version": VERSION, "timeframes": list(TFS), "tf_seconds": TF_SECONDS, "tf_sub_bars_m15": TF_SUB, "atr_period": ATR_PERIOD,
        "barriers": [{"key": b.key, "horizon": b.horizon, "tp_atr": b.tp, "sl_atr": b.sl} for b in BARRIERS], "no_tp_value": NO_TP,
        "vol_gates_atr_ratio_min": list(VOL_GATES), "rules": list(RULES), "rule_definitions": RULE_DEFINITIONS, "mom_lags": list(MOM_LAGS), "rng_k": list(RNG_K),
        "bias": {"min_t": BIAS_MIN_T, "min_n": BIAS_MIN_N, "n_eff": "n / horizonte"}, "asian": {k: {kk: list(vv) for kk, vv in v.items()} for k, v in ASIAN.items()},
        "control": {"rule": CONTROL_RULE, "p": CONTROL_P, "seed": CONTROL_SEED, "n": len(controls)},
        "windows": {"discovery": "barras con apertura < inicio OOS de M15 − purga", "gap_bars": GAP_BARS, "confirmation": "ventana OOS del desarrollo (4 folds de test de M15 en tiempo)",
                    "holdout": "no se lee"},
        "selection": {"min_select_trades": MIN_SELECT_TRADES, "rule": "por TF: el máximo de expectativa neta ×1 en descubrimiento entre variantes con ≥ min_select_trades; se congela y se mide una vez"},
        "min_conf_trades": MIN_CONF_TRADES, "costs": {"spread_pips": 0.8, "round_trip_commission_usd_per_lot": 7.0, "slippage_pips": 0.0, "stress": list(MULTS)},
        "h2": {"features": list(H2_FEATURES), "thresholds": list(H2_THRESHOLDS), "horizons": list(H2_HORIZONS), "inner_train": H2_INNER_TRAIN, "validation_rule": H2_VAL,
               "model": "StandardScaler + LogisticRegression(C=0.05)", "label": "1[Close_{t+h} > Open_{t+1}]", "barrier": "tiempo con stop de desastre 2 ATR", "n_variants": len(h2_variants())},
        "h3": {"design": "comparación pareada F1 vs F0 sobre las mismas reglas × barreras (sin variantes nuevas)"}, "macro": MACRO,
        "counts": {"grid_variants": len(grid), "per_timeframe": len(grid) // len(TFS), "control_variants": len(controls), "h2_variants": len(h2_variants()),
                   "h2_threshold_evaluations": len(h2_variants()) * len(H2_THRESHOLDS), "macro_tests": MACRO["n_tests"], "rules": len(RULES), "barriers": len(BARRIERS),
                   "vol_gates": len(VOL_GATES), "primary_tests_total": len(grid) + len(h2_variants()) + MACRO["n_tests"]},
        "grid_ids": [v.vid for v in grid], "control_ids": [v.vid for v in controls],
    }


def grid_hash(payload: dict[str, Any] | None = None) -> str:
    p = payload or preregistration_payload()
    return hashlib.sha256(json.dumps(_jsonable(p), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Barras H1/H4 desde M15 de desarrollo
# ---------------------------------------------------------------------------

def htf_bars(m15: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Agrega velas M15 (cubos de reloj UTC). ``n_sub`` = nº de velas M15 presentes: la barra es completa si ``n_sub == TF_SUB[tf]``."""
    d = m15[["Open", "High", "Low", "Close", "Volume"]]
    r = d.resample(TF_FREQ[tf], label="left", closed="left")
    bars = r.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    bars["n_sub"] = r["Close"].count()
    return bars[bars["n_sub"] > 0]


def htf_features(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Variables causales (la fila ``t`` solo usa barras ≤ t). ``complete`` y ``contig_next`` son banderas de ejecución, no variables de modelo."""
    o, h, lo, c = bars["Open"], bars["High"], bars["Low"], bars["Close"]
    atr = atr_series(bars, ATR_PERIOD)
    prev = c.shift(1)
    tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    f: dict[str, pd.Series] = {"atr": atr, "atr_volatility_ratio": atr / atr.rolling(100, min_periods=100).mean().replace(0, np.nan)}
    for k in (1, 4, 16, 32):
        f[f"ret_{k}"] = (c - c.shift(k)) / atr
    f["dist_sma50"] = (c - c.rolling(50).mean()) / atr
    f["tr_ratio"] = tr / atr.shift(1)
    f["body_sign"] = np.sign(c - o)
    f["complete"] = (bars["n_sub"] == TF_SUB[tf]).astype(float)
    pos = bars.index.to_series()
    f["contig_next"] = ((pos.shift(-1) - pos) == pd.Timedelta(seconds=TF_SECONDS[tf])).astype(float)
    return pd.DataFrame(f, index=bars.index).replace([np.inf, -np.inf], np.nan).astype("float64")


def build_htf_market(base_dev: Market, tf: str) -> Market:
    """Mercado H1/H4 construido SOLO con las velas M15 de desarrollo (``base_dev`` ya recortado: el holdout no entra)."""
    bars = htf_bars(base_dev.data, tf)
    feats = htf_features(bars, tf)
    n = len(bars)
    return Market(data=bars, feats=feats, data_hashes=base_dev.data_hashes, n=n, n_dev=n, hold_start=n, cut_time=bars.index[-1], primary=np.zeros(n, np.int8))


@dataclass
class Windows:
    disc: tuple[int, int]
    conf: tuple[int, int]
    folds: list[tuple[int, int]]
    oos_start: pd.Timestamp


def make_windows(m15_dev: Market, mtf: Market) -> Windows:
    """Descubrimiento y confirmación en TIEMPO (los 4 folds de test de M15), mapeadas a posiciones de la barra H1/H4."""
    folds15 = make_bar_folds(m15_dev.n_dev, 3, 4)
    edges_t = [m15_dev.index[f.test[0]] for f in folds15]
    edges = [int(mtf.index.searchsorted(t)) for t in edges_t] + [mtf.n]
    return Windows(disc=(0, edges[0] - GAP_BARS), conf=(edges[0], mtf.n), folds=list(zip(edges[:-1], edges[1:])), oos_start=edges_t[0])


def exec_mask(m: Market, gate: float) -> np.ndarray:
    """Barra de señal completa, siguiente barra contigua (como la capa de órdenes pendientes: un fill en otra vela se cancela) y ratio de volatilidad ≥ puerta."""
    ratio = m.feats["atr_volatility_ratio"].to_numpy(float)
    return (m.feats["complete"].to_numpy() == 1.0) & (m.feats["contig_next"].to_numpy() == 1.0) & np.isfinite(ratio) & (ratio >= gate)


# ---------------------------------------------------------------------------
# Señales: solo con datos hasta el cierre de la barra t (+1 compra / −1 venta)
# ---------------------------------------------------------------------------

def sig_mom(m: Market, lag: int, mode: str) -> np.ndarray:
    s = np.sign(np.nan_to_num(m.feats[f"ret_{lag}"].to_numpy(float), nan=0.0)).astype(np.int8)
    return s if mode == "mom" else -s


def sig_rngexp(m: Market, k: float) -> np.ndarray:
    tr = np.nan_to_num(m.feats["tr_ratio"].to_numpy(float), nan=0.0)
    body = m.feats["body_sign"].to_numpy(float)
    return np.where(tr >= k, -body, 0).astype(np.int8)


def sig_asian(m: Market, tf: str, mode: str) -> np.ndarray:
    cfg = ASIAN[tf]
    h, lo, c = (m.data[k].to_numpy(float) for k in ("High", "Low", "Close"))
    complete = m.feats["complete"].to_numpy() == 1.0
    hours = m.index.hour.to_numpy()
    day = pd.factorize(m.index.normalize())[0]
    starts = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, m.n]
    sig = np.zeros(m.n, np.int8)
    for a, b in zip(starts[:-1], starts[1:]):
        hh = hours[a:b]
        asia = np.flatnonzero(np.isin(hh, cfg["asia_hours"])) + a
        if asia.size != len(cfg["asia_hours"]) or not complete[asia].all():
            continue
        hi, low = h[asia].max(), lo[asia].min()
        for t in np.flatnonzero(np.isin(hh, cfg["break_hours"])) + a:
            if complete[t] and (c[t] > hi or c[t] < low):
                d = 1 if c[t] > hi else -1
                sig[t] = d if mode == "cont" else -d
                break                                                     # una sola señal por día
    return sig


def bias_keys(m: Market, kind: str) -> np.ndarray:
    return (m.index.hour.to_numpy() if kind == "hour" else m.index.dayofweek.to_numpy()).astype(int)


def bias_stats(m: Market, kind: str, horizon: int, disc_hi: int) -> dict[int, dict[str, float]]:
    """Por cubo (hora/día): n, media de ``(Close_{t+h} − Open_{t+1}) / ATR_t`` y t con n/h observaciones efectivas. SOLO filas cuya etiqueta (Close_{t+h}) cae dentro del descubrimiento."""
    c, o, atr = m.data["Close"].to_numpy(float), m.data["Open"].to_numpy(float), m.feats["atr"].to_numpy(float)
    n = m.n
    t = np.arange(0, n - horizon)
    fwd = (c[t + horizon] - o[t + 1]) / atr[t]
    ok = (t + horizon < disc_hi) & (m.feats["complete"].to_numpy()[t] == 1.0) & (m.feats["contig_next"].to_numpy()[t] == 1.0) & np.isfinite(fwd) & (atr[t] > 0)
    keys = bias_keys(m, kind)[t]
    out: dict[int, dict[str, float]] = {}
    for key in np.unique(keys[ok]):
        x = fwd[ok & (keys == key)]
        if x.size >= BIAS_MIN_N and x.std(ddof=1) > 0:
            out[int(key)] = {"n": int(x.size), "mean_atr": float(x.mean()), "t": float(x.mean() / (x.std(ddof=1) / np.sqrt(x.size / horizon)))}
    return out


def bias_table(m: Market, kind: str, horizon: int, disc_hi: int) -> dict[int, int]:
    """Sesgo por hora/día congelado con el descubrimiento: se opera el signo de la media si n ≥ 100 y |t| ≥ 2."""
    return {k: int(np.sign(v["mean_atr"])) for k, v in bias_stats(m, kind, horizon, disc_hi).items() if abs(v["t"]) >= BIAS_MIN_T}


def sig_bias(m: Market, kind: str, horizon: int, disc_hi: int) -> tuple[np.ndarray, dict[int, int]]:
    table = bias_table(m, kind, horizon, disc_hi)
    keys = bias_keys(m, kind)
    return np.array([table.get(int(k), 0) for k in keys], dtype=np.int8), table


def sig_random(m: Market, seed: int, p: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.random(m.n) < p, rng.choice(np.array([-1, 1], np.int8), size=m.n), 0).astype(np.int8)


def make_signal(m: Market, v: Variant, disc_hi: int) -> tuple[np.ndarray, dict[str, Any]]:
    r, info = v.rule, {}
    if r.startswith("MOM"):
        lag, mode = int(r[3:5]), r.split("_")[1]
        sig = sig_mom(m, lag, mode)
    elif r.startswith("RNGEXP"):
        sig = sig_rngexp(m, float(r[6:].split("_")[0]))
    elif r.startswith("ASIAN"):
        sig = sig_asian(m, v.tf, r.split("_")[1])
    elif r.startswith("BIAS"):
        sig, table = sig_bias(m, r.split("_")[1], v.barrier.horizon, disc_hi)
        info["bias_table"] = table
    elif r == CONTROL_RULE:
        sig = sig_random(m, CONTROL_SEED, CONTROL_P)
    else:
        raise ValueError(r)
    return sig, info


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------

def outcomes_with_gate(o: Outcomes, m: Market, gate: float) -> Outcomes:
    return dataclasses.replace(o, exec_ok=o.exec_ok & exec_mask(m, gate))


def trade_detail(m: Market, o: Outcomes, b: Barrier, sig: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Lado, barras en posición, coste en R, causa de salida y *gap-through-stop* (el contrato rellena el SL en el precio del stop aunque la barra abra más allá: se mide cuánto cuesta)."""
    d = np.where(sig[rows] > 0, 1, -1)
    row = np.where(d > 0, 0, 1)
    exit_i = o.exit_idx[row, rows]
    codes = np.where(row == 0, outcome_codes(o, m, 0)[rows], outcome_codes(o, m, 1)[rows])
    costs = default_costs(trade_spec(b))
    open_ = m.data["Open"].to_numpy(float)
    atr = m.feats["atr"].to_numpy(float)
    filled = open_[rows + 1] + d * costs.half_cost_price
    stop = filled - d * atr[rows] * b.sl
    gap = d * (stop - open_[np.maximum(exit_i, 0)])
    through = (codes == -1) & (exit_i > rows + 1) & (gap > 0)
    stop_pips = o.stop_pips[rows]
    return {"side": d, "bars_held": exit_i - rows, "cost_r": o.cost_r[rows], "code": codes, "gap_through": through,
            "gap_extra_r": np.where(through, gap / costs.pip_size / stop_pips, 0.0), "exit_i": exit_i}


def _window_row(prefix: str, rows: np.ndarray, r: np.ndarray, r15: np.ndarray, r2: np.ndarray) -> dict[str, Any]:
    st = window_stats(rows, r)
    out = {f"{prefix}_{k}": v for k, v in st.items()}
    out[f"{prefix}_mean_r_x1_5"] = float(r15.mean()) if r15.size else np.nan
    out[f"{prefix}_mean_r_x2"] = float(r2.mean()) if r2.size else np.nan
    out[f"{prefix}_n_x1_5"] = int(r15.size)
    return out


def evaluate_variant(m: Market, w: Windows, o: Outcomes, v: Variant, sig: np.ndarray) -> tuple[dict[str, Any], pd.DataFrame, pd.Series, pd.Series]:
    ov = outcomes_with_gate(o, m, v.gate)
    row: dict[str, Any] = {"variant": v.vid, "tf": v.tf, "rule": v.rule, "barrier": v.barrier.key, "gate": v.gate, "signals": int((sig != 0).sum())}
    trades = pd.DataFrame()
    daily1 = daily15 = pd.Series(dtype=float)
    for name, (lo, hi) in (("disc", w.disc), ("conf", w.conf)):
        per = {mm: run_signal(ov, sig, lo, hi, mm) for mm in MULTS}
        rows, r = per[1.0]
        row.update(_window_row(name, rows, r, per[1.5][1], per[2.0][1]))
        if name != "conf":
            continue
        det = trade_detail(m, ov, v.barrier, sig, rows) if rows.size else None
        cost_r = float(det["cost_r"].mean()) if det is not None else np.nan
        row["conf_cost_r"] = cost_r
        row["conf_gross_r_mid"] = float(r.mean() + cost_r) if r.size else np.nan
        if det is not None:
            for k, nm in ((1, "tp"), (-1, "sl"), (0, "time")):
                row[f"conf_exit_{nm}"] = float((det["code"] == k).mean())
            row["conf_gap_through_n"] = int(det["gap_through"].sum())
            row["conf_gap_extra_r_per_trade"] = float(det["gap_extra_r"].mean())
            row["conf_mean_r_gap_aware"] = float(r.mean() - det["gap_extra_r"].mean())
            row["conf_mean_bars_held"] = float(det["bars_held"].mean())
        fold_n, fold_mean, fold_sum = [], [], []
        for a, z in w.folds:
            sel = (rows >= a) & (rows < z)
            fold_n.append(int(sel.sum()))
            fold_mean.append(float(r[sel].mean()) if sel.any() else np.nan)
            fold_sum.append(float(r[sel].sum()))
        row["conf_fold_n"], row["conf_fold_mean_r"] = json.dumps(fold_n), json.dumps(fold_mean)
        row["conf_positive_folds"] = int(sum(1 for x in fold_mean if np.isfinite(x) and x > 0))
        tot = sum(fold_sum)
        row["conf_best_fold_share_of_net_r"] = float(max(fold_sum) / tot) if tot > 0 else np.nan
        row["underpowered"] = bool(r.size < MIN_CONF_TRADES)
        if rows.size:
            idx = m.index[rows]
            trades = pd.DataFrame({"variant": v.vid, "signal_time": idx, "side": det["side"], "r_net": r, "cost_r": det["cost_r"], "bars_held": det["bars_held"],
                                   "exit_code": det["code"], "gap_through": det["gap_through"]})
            daily1 = pd.Series(r, index=pd.DatetimeIndex(idx).tz_convert("UTC").normalize()).groupby(level=0).sum()
        r15_rows, r15 = per[1.5]
        if r15_rows.size:
            daily15 = pd.Series(r15, index=pd.DatetimeIndex(m.index[r15_rows]).tz_convert("UTC").normalize()).groupby(level=0).sum()
    row["candidate_by_discovery"] = bool(row["disc_n"] >= MIN_SELECT_TRADES and row["disc_mean_r"] > 0)
    return row, trades, daily1, daily15


def _val_stats(r: np.ndarray) -> dict[str, float]:
    if r.size == 0:
        return {"n": 0, "mean": np.nan, "lcb": -np.inf, "pf": 0.0, "dd": 0.0}
    lcb = expectancy_lower_bound(r, H2_VAL["ci_level"], 300, SEED) if r.size >= H2_VAL["min_trades"] and r.mean() > 0 else -np.inf
    return {"n": int(r.size), "mean": float(r.mean()), "lcb": float(lcb), "pf": profit_factor(r), "dd": max_drawdown_from_pnl(r * 100.0, 10_000.0)}


def run_h2(m: Market, w: Windows, tf: str, horizon: int, o: Outcomes) -> tuple[dict[str, Any], list[dict[str, Any]], pd.Series, pd.Series]:
    """H2: dirección a ``horizonte`` barras. Modelo entrenado con el 70 % inicial del descubrimiento; umbral elegido SOLO con el 30 % final (validation) y congelado; confirmación una vez.
    No se decide por AUC (se reporta como diagnóstico)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n, h = m.n, horizon
    c, op = m.data["Close"].to_numpy(float), m.data["Open"].to_numpy(float)
    X = m.feats[list(H2_FEATURES)].to_numpy(float)
    t = np.arange(n)
    y = np.full(n, np.nan)
    y[: n - h] = (c[h:] > op[1: n - h + 1]).astype(float)            # 1[Close_{t+h} > Open_{t+1}]
    elig = exec_mask(m, 0.0) & np.isfinite(X).all(axis=1) & np.isfinite(y)
    disc_hi = w.disc[1]
    a = int(H2_INNER_TRAIN * disc_hi)
    tr = elig & (t + h < a)
    va = elig & (t >= a + GAP_BARS) & (t < disc_hi)
    ov = outcomes_with_gate(o, m, VOL_GATES[0])
    base = {"tf": tf, "horizon": h, "variant": f"H2|{tf}|h{h}", "train_rows": int(tr.sum()), "val_rows": int(va.sum()), "inner_train_end": int(a),
            "disc_end": int(disc_hi), "frozen_threshold": None, "val_accepted": False}
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300))
    pipe.fit(X[tr], y[tr])
    p = np.full(n, np.nan)
    p[elig] = pipe.predict_proba(X[elig])[:, 1]

    def sig_at(th: float) -> np.ndarray:
        return np.where(p >= th, 1, np.where(p <= 1 - th, -1, 0)).astype(np.int8)

    val_table = []
    best = None
    for th in H2_THRESHOLDS:
        rows, r = run_signal(ov, sig_at(th), a + GAP_BARS, disc_hi, 1.0)
        st = _val_stats(r)
        ok = bool(st["n"] >= H2_VAL["min_trades"] and st["mean"] > 0 and st["lcb"] > 0 and st["pf"] >= H2_VAL["min_pf"] and st["dd"] >= -H2_VAL["max_dd"])
        val_table.append({"variant": base["variant"], "threshold": th, **{f"val_{k}": v for k, v in st.items()}, "accepted": ok})
        if ok and (best is None or st["lcb"] > best[1]):
            best = (th, st["lcb"])
    if best is not None:
        base.update(frozen_threshold=best[0], val_accepted=True)
    conf = elig & (t >= w.conf[0])
    if conf.sum() > 50 and np.unique(y[conf]).size > 1:
        base["conf_auc_diagnostic"] = float(roc_auc_score(y[conf], p[conf]))
    rng = np.random.default_rng(SEED)
    rows_out: list[dict[str, Any]] = []
    daily1, daily15 = pd.Series(dtype=float), pd.Series(dtype=float)
    for th in H2_THRESHOLDS:
        sg = sig_at(th)
        per = {mm: run_signal(ov, sg, w.conf[0], w.conf[1], mm) for mm in MULTS}
        rows, r = per[1.0]
        rec = {**base, "threshold": th, "is_decision": bool(best is not None and th == best[0]), **_window_row("conf", rows, r, per[1.5][1], per[2.0][1])}
        if rows.size:
            rl, rs = ov.r[1.0][0, rows], ov.r[1.0][1, rows]
            coin = rng.integers(0, 2, size=(2000, rows.size)).astype(bool)
            rand = np.where(coin, rl, rs).mean(axis=1)
            rec.update(drift_long_mean_r=float(rl.mean()), drift_short_mean_r=float(rs.mean()), random_side_mean_r=float(rand.mean()),
                       random_side_p_value=float((1 + (rand >= r.mean()).sum()) / 2001), no_trade_r=0.0)
        rows_out.append(rec)
        if rec["is_decision"] and rows.size:
            daily1 = pd.Series(r, index=pd.DatetimeIndex(m.index[rows]).tz_convert("UTC").normalize()).groupby(level=0).sum()
            if per[1.5][0].size:
                daily15 = pd.Series(per[1.5][1], index=pd.DatetimeIndex(m.index[per[1.5][0]]).tz_convert("UTC").normalize()).groupby(level=0).sum()
    base["decision_trades"] = int(next((x["conf_n"] for x in rows_out if x["is_decision"]), 0))
    return base, rows_out, daily1, daily15


# ---------------------------------------------------------------------------
# H3: efecto pareado del filtro de volatilidad
# ---------------------------------------------------------------------------

def h3_filter_effect(res: pd.DataFrame, daily: dict[str, pd.Series], days: pd.DatetimeIndex) -> pd.DataFrame:
    """Para cada TF: diferencia F1 − F0 sobre las mismas reglas × barreras: expectativa neta, bruta (mid) y coste en R, más IC bootstrap por bloques de la diferencia diaria media."""
    rows = []
    for tf in TFS:
        sub = res[res["tf"] == tf]
        a = sub[sub["gate"] == VOL_GATES[0]].set_index(["rule", "barrier"])
        b = sub[sub["gate"] == VOL_GATES[1]].set_index(["rule", "barrier"])
        keys = a.index.intersection(b.index)
        d_net = (b.loc[keys, "conf_mean_r"] - a.loc[keys, "conf_mean_r"]).dropna()
        d_gross = (b.loc[keys, "conf_gross_r_mid"] - a.loc[keys, "conf_gross_r_mid"]).dropna()
        d_cost = (b.loc[keys, "conf_cost_r"] - a.loc[keys, "conf_cost_r"]).dropna()
        d0 = np.column_stack([daily[f"{tf}|{r}|{bk}|F{VOL_GATES[0]:g}"].reindex(days).fillna(0.0).to_numpy(float) for r, bk in keys])
        d1 = np.column_stack([daily[f"{tf}|{r}|{bk}|F{VOL_GATES[1]:g}"].reindex(days).fillna(0.0).to_numpy(float) for r, bk in keys])
        diff = (d1 - d0).mean(axis=1)
        lo, hi = block_bootstrap_ci(diff, 0.95, 2000, 10.0, seed=SEED)
        rows.append({"tf": tf, "pairs": int(len(keys)), "mean_delta_net_r_per_trade": float(d_net.mean()), "mean_delta_gross_r_mid": float(d_gross.mean()),
                     "mean_delta_cost_r": float(d_cost.mean()), "pairs_net_improved": int((d_net > 0).sum()), "mean_trades_F0": float(a.loc[keys, "conf_n"].mean()),
                     "mean_trades_F1": float(b.loc[keys, "conf_n"].mean()), "mean_daily_delta_r": float(diff.mean()), "daily_delta_ci95_lo": lo, "daily_delta_ci95_hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def check_lock() -> dict[str, Any]:
    if not LOCK_PATH.exists():
        raise SystemExit("No existe el bloqueo del preregistro (reports/htf/PREREGISTRATION.lock.json): ejecute --lock ANTES de calcular resultados.")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    now = grid_hash()
    if lock["grid_hash"] != now:
        raise SystemExit(f"La cuadrícula cambió después del bloqueo ({lock['grid_hash']} → {now}). Cualquier cambio debe registrarse como enmienda con motivo ANTES de ejecutar.")
    if DOC_PATH.exists() and lock.get("doc_sha256") and file_sha256(DOC_PATH) != lock["doc_sha256"]:
        print("AVISO: el documento de preregistro cambió desde el bloqueo (enmienda). Se registra en el resumen.", flush=True)
        lock["doc_changed_since_lock"] = True
    return lock


def do_lock() -> dict[str, Any]:
    payload = preregistration_payload()
    HTF_DIR.mkdir(parents=True, exist_ok=True)
    h = grid_hash(payload)
    if LOCK_PATH.exists():
        old = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if old["grid_hash"] == h:
            return old
        raise SystemExit(f"Ya existe un bloqueo con otro hash ({old['grid_hash']} ≠ {h}); no se sobrescribe.")
    if not DOC_PATH.exists():
        raise SystemExit("Falta docs/PREREGISTRO_H1_H4_MACRO.md: se escribe y se revisa ANTES del bloqueo.")
    lock = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "grid_hash": h, "version": VERSION, "doc_sha256": file_sha256(DOC_PATH),
            "module_sha256_at_lock": file_sha256(Path(__file__)), "n_grid": len(payload["grid_ids"]), "n_controls": len(payload["control_ids"]),
            "results_computed_before_lock": False, "holdout": "sealed_not_read"}
    (HTF_DIR / "PREREGISTRATION.json").write_text(json.dumps(_jsonable(payload), indent=1, ensure_ascii=False), encoding="utf-8")
    LOCK_PATH.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    return lock


def describe_design() -> dict[str, Any]:
    """Descriptivos de DISEÑO (sin retornos ni PnL): tamaños de ventana, completitud y frecuencia de disparo de las reglas sin entrenamiento."""
    m15_full = load_market()
    m15 = dev_market(m15_full)
    out: dict[str, Any] = {"m15_dev_bars": m15.n, "m15_first": str(m15.index[0]), "m15_last_dev": str(m15.index[-1]), "holdout_first_bar": str(m15_full.cut_time)}
    for tf in TFS:
        mt = build_htf_market(m15, tf)
        w = make_windows(m15, mt)
        comp = mt.feats["complete"].to_numpy() == 1.0
        contig = mt.feats["contig_next"].to_numpy() == 1.0
        d: dict[str, Any] = {"bars": mt.n, "complete_bars": int(comp.sum()), "pct_complete": float(comp.mean()), "pct_contiguous_next": float(contig.mean()),
                             "first": str(mt.index[0]), "last": str(mt.index[-1]),
                             "discovery": [str(mt.index[0]), str(mt.index[w.disc[1] - 1]), w.disc[1] - w.disc[0]],
                             "confirmation": [str(mt.index[w.conf[0]]), str(mt.index[-1]), w.conf[1] - w.conf[0]],
                             "folds": [[str(mt.index[a]), str(mt.index[z - 1]), z - a] for a, z in w.folds], "gap_bars": GAP_BARS, "oos_start": str(w.oos_start)}
        ok = exec_mask(mt, 0.0)
        trig = {}
        for lag in MOM_LAGS:
            trig[f"MOM{lag}"] = int(((sig_mom(mt, lag, "mom") != 0) & ok).sum())
        for k in RNG_K:
            trig[f"RNGEXP{k:g}"] = int(((sig_rngexp(mt, k) != 0) & ok).sum())
        trig["ASIAN"] = int(((sig_asian(mt, tf, "cont") != 0) & ok).sum())
        d["rule_trigger_counts_all_dev"] = trig
        d["conf_trigger_counts"] = {k: int(((fn(mt) != 0) & ok)[w.conf[0]:].sum()) for k, fn in (("MOM16", lambda x: sig_mom(x, 16, "mom")), ("MOM32", lambda x: sig_mom(x, 32, "mom")),
                                                                                       ("RNGEXP1.5", lambda x: sig_rngexp(x, 1.5)), ("RNGEXP2", lambda x: sig_rngexp(x, 2.0)),
                                                                                       ("ASIAN", lambda x: sig_asian(x, tf, "cont")))}
        d["max_nonoverlap_trades_conf"] = {f"h{h}": int((w.conf[1] - w.conf[0]) // h) for h in (16, 32)}
        costs = default_costs(trade_spec(BARRIERS[0]))
        atr = mt.feats["atr"].to_numpy(float)
        d["cost_r_median_sl1atr"] = float(np.nanmedian(costs.round_trip_cost_pips / (atr[np.isfinite(atr)] / costs.pip_size)))
        out[tf] = d
    return out


def run(out_dir: Path, quick: bool = False) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    lock = check_lock()
    t0 = time.perf_counter()
    m15_full = load_market()
    m15 = dev_market(m15_full)
    assert m15.index[-1] < m15_full.cut_time, "el mercado de desarrollo no debe incluir el holdout"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "PREREGISTRATION.json").write_text(json.dumps(_jsonable(preregistration_payload()), indent=1, ensure_ascii=False), encoding="utf-8")
    rows, ctrl_rows, trades_all, daily, daily15, bias_tables, bias_diag = [], [], [], {}, {}, {}, {}
    h2_summary, h2_rows, h2_daily, h2_daily15 = [], [], {}, {}
    days = None
    for tf in TFS:
        mt = build_htf_market(m15, tf)
        assert mt.index[-1] <= m15.index[-1], "una barra H1/H4 no puede abarcar velas posteriores al desarrollo"
        w = make_windows(m15, mt)
        days = pd.DatetimeIndex(m15.index[make_bar_folds(m15.n_dev, 3, 4)[0].test[0]:].normalize().unique()) if days is None else days
        outs = {b: compute_outcomes(mt, b, MULTS) for b in BARRIERS}
        print(f"[{time.perf_counter() - t0:.0f}s] {tf}: {mt.n} barras, descubrimiento {w.disc}, confirmación {w.conf}", flush=True)
        for v in (build_grid() + build_controls()):
            if v.tf != tf or (quick and v.rule not in ("MOM16_mom", "ASIAN_cont", "BIAS_hour", CONTROL_RULE)):
                continue
            sig, info = make_signal(mt, v, w.disc[1])
            row, trades, d1, d15 = evaluate_variant(mt, w, outs[v.barrier], v, sig)
            if "bias_table" in info:
                bias_tables[v.vid] = info["bias_table"]
                row["bias_table"] = json.dumps(info["bias_table"])
                st = bias_stats(mt, v.rule.split("_")[1], v.barrier.horizon, w.disc[1])          # solo reporte (enmienda A1): no cambia señales
                top = max(st.items(), key=lambda kv: abs(kv[1]["t"]), default=None)
                bias_diag[v.vid] = {"eligible_buckets": len(st), "max_abs_t": None if top is None else abs(top[1]["t"]), "argmax_bucket": None if top is None else top[0],
                                    "frozen_buckets": len(info["bias_table"]), "min_t_required": BIAS_MIN_T}
            (ctrl_rows if v.rule == CONTROL_RULE else rows).append(row)
            if v.rule != CONTROL_RULE:
                trades_all.append(trades)
                daily[v.vid], daily15[v.vid] = d1, d15
        for tfh, h in [x for x in h2_variants() if x[0] == tf]:
            base, table, d1, d15 = run_h2(mt, w, tf, h, outs[h2_barrier(h)])
            h2_summary.append(base)
            h2_rows += table
            if base["val_accepted"]:
                h2_daily[base["variant"]], h2_daily15[base["variant"]] = d1, d15
        print(f"[{time.perf_counter() - t0:.0f}s] {tf}: variantes evaluadas {len(rows)}", flush=True)
    res = pd.DataFrame(rows)
    ctrl = pd.DataFrame(ctrl_rows)
    res.to_csv(out_dir / "results.csv", index=False)
    ctrl.to_csv(out_dir / "controls.csv", index=False)
    pd.DataFrame(h2_summary).to_csv(out_dir / "h2_summary.csv", index=False)
    pd.DataFrame(h2_rows).to_csv(out_dir / "h2_thresholds.csv", index=False)
    pd.concat([t for t in trades_all if len(t)], ignore_index=True).to_csv(out_dir / "conf_trades.csv", index=False)
    x1 = pd.DataFrame({k: v.reindex(days).fillna(0.0) for k, v in {**daily, **h2_daily}.items()})
    x15 = pd.DataFrame({k: v.reindex(days).fillna(0.0) for k, v in {**daily15, **h2_daily15}.items()})
    x1.index.name = x15.index.name = "date"
    x1.to_csv(out_dir / "oos_daily_r.csv")
    x15.to_csv(out_dir / "oos_daily_r_x1_5.csv")
    h3 = h3_filter_effect(res, daily, days) if not quick else pd.DataFrame()
    h3.to_csv(out_dir / "h3_filter_effect.csv", index=False)
    # Reality Check / SPA solo de la familia nueva (la multiplicidad acumulada con todas las corridas previas se calcula en ``htf_multiplicity``)
    D = x1[[c for c in x1.columns if not c.startswith("H2|")]].to_numpy(float)
    rc = reality_check(D, n_boot=1000, mean_block=10.0, seed=SEED)
    # selección por descubrimiento (una por TF): máximo de expectativa neta en descubrimiento entre las variantes elegibles
    picks = {}
    for tf in TFS:
        el = res[(res["tf"] == tf) & (res["disc_n"] >= MIN_SELECT_TRADES) & res["disc_mean_r"].notna()]
        if len(el):
            best = el.sort_values("disc_mean_r", ascending=False).iloc[0]
            picks[tf] = {"variant": best["variant"], "disc_n": int(best["disc_n"]), "disc_mean_r": float(best["disc_mean_r"]), "conf_n": int(best["conf_n"]),
                         "conf_mean_r": float(best["conf_mean_r"]) if np.isfinite(best["conf_mean_r"]) else None,
                         "conf_ci_lo": float(best["conf_ci_lo"]) if np.isfinite(best["conf_ci_lo"]) else None,
                         "conf_mean_r_x1_5": float(best["conf_mean_r_x1_5"]) if np.isfinite(best["conf_mean_r_x1_5"]) else None}
    summary = {"run_id": out_dir.name, "grid_hash": lock["grid_hash"], "n_variants": len(res), "n_controls": len(ctrl), "n_h2": len(h2_summary), "quick": quick,
               "reality_check_new_family": rc, "selected_by_discovery": picks, "holdout_rows_read": 0, "runtime_seconds": round(time.perf_counter() - t0, 1),
               "doc_changed_since_lock": bool(lock.get("doc_changed_since_lock", False)), "windows_note": "confirmación = ventana OOS del desarrollo (vista de forma agregada por búsquedas previas: no independiente)"}
    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1), encoding="utf-8")
    (out_dir / "bias_tables.json").write_text(json.dumps(_jsonable({"frozen_tables": bias_tables, "diagnostics": bias_diag}), indent=1), encoding="utf-8")
    if not quick:
        (PROJECT_ROOT / "reports" / "HTF_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--describe", action="store_true", help="descriptivos de diseño (sin retornos) para el preregistro")
    ap.add_argument("--lock", action="store_true", help="fija el hash de la cuadrícula ANTES de calcular resultados")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if a.describe:
        print(json.dumps(describe_design(), indent=1, default=str))
    if a.lock:
        print(json.dumps(do_lock(), indent=1))
    if a.run:
        out = Path(a.out_dir) if a.out_dir else HTF_DIR / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        print(json.dumps(run(out, a.quick), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
