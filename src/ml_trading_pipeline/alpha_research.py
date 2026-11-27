# Este archivo: corre la busqueda de estrategias pre-registradas (muchos experimentos) y decide si alguna sirve.
"""Fases 3-5: búsqueda pre-registrada de estrategia (target × modelo × barrera × variables × sesión × umbral).

Protocolo (fijado ANTES de ejecutar; ``reports/alpha/PREREGISTRATION.json`` guarda la cuadrícula y su hash):

1. Datos: EUR/USD M15 real. Desarrollo = primer 80 % (menos embargo); **holdout sellado** = último 20 %. Todo el ajuste ocurre en desarrollo.
2. Walk-forward expansivo de 4 folds con purga/embargo = horizonte + 2 velas entre train→validation→test. En cada fold el modelo se entrena
   solo con train, se calibra (Platt) solo con validation y el umbral/sesión/puerta de coste se eligen solo con validation.
3. Contrato único de ejecución (``labeling.triple_barrier_kernel``): spread 0.8 pip, comisión 7 USD/lote, entrada en el Open siguiente,
   SL antes que TP, salida TIME, un solo trade abierto, filtro de volatilidad relativa. Costes ×1.5 y ×2 se reevalúan sobre las mismas entradas.
4. Selección entre experimentos: SOLO evidencia de validation. Los tramos test del desarrollo son OOS para las puertas de activación;
   ningún tramo test ni el holdout se usa para elegir hiperparámetros.
5. Multiplicidad: DSR con ``n_trials`` = nº de experimentos, PSR, bootstrap estacionario, White Reality Check y Hansen SPA sobre el resultado
   diario OOS de TODOS los experimentos.
6. El holdout se abre UNA vez, solo si algún experimento supera todas las puertas del desarrollo, y con un único candidato congelado.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numba import njit

from .advanced_metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from .alpha_data import (
    COST_MULTS, PROJECT_ROOT, Barrier, FoldSpec, Market, Outcomes, compute_outcomes, data_fingerprint, final_fold, load_market,
    make_bar_folds,
)
from .alpha_features import FAMILIES_ALL, FAMILIES_BASE, family_columns
from .config import ActivationConfig
from .multiple_testing import block_bootstrap_ci, reality_check
from .parallel.executor import parallel_map
from .strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED
from .strategy_validation import (
    evaluate_activation, expectancy_lower_bound, max_drawdown_from_pnl, profit_factor, trade_stats,
)

# ---------------------------------------------------------------------------
# Cuadrícula pre-registrada
# ---------------------------------------------------------------------------

HORIZONS = (3, 5, 8, 12, 16, 24)
TP_ATR_SL1 = (1.0, 1.25, 1.5, 2.0)                              # TP:SL = 1:1, 1.25:1, 1.5:1, 2:1 con SL = 1 ATR
WIDE_SL = ((8, 2.0), (8, 3.0), (16, 2.0), (16, 3.0), (24, 2.0), (24, 3.0))  # SL = 2 ATR (H1 de coste: menos R perdido en costes)
RULES = ("mom16", "mom96", "rev_z96", "mom16_trend", "rev_z96_range", "hour_bias", "primary_all")
# hour_bias: sesgo direccional por hora UTC estimado solo con train; primary_all: señal primaria actual SIN ML (baseline explícito)
MODEL_FAMILIES = {                        # familia de target → modelos
    "clf": ("logreg", "hgb", "et"), "clf_m": ("hgb",), "reg": ("hgb",), "tri": ("hgb",), "meta": ("logreg",),
}
ENSEMBLE = ("clf", "ens")
SESSIONS = ((0.0, 24.0), (7.0, 16.0), (12.0, 16.0))
GATES_MIN_STOP_PIPS = (0.0, 8.0, 12.0)
DELTAS = {"clf": (0.0, 0.02, 0.04, 0.06, 0.08, 0.10), "clf_m": (0.0, 0.02, 0.04, 0.06, 0.08, 0.10), "meta": (0.0, 0.02, 0.04, 0.06, 0.08, 0.10),
          "ens": (0.0, 0.02, 0.04, 0.06, 0.08, 0.10), "reg": (0.0, 0.05, 0.10, 0.15, 0.20, 0.30), "tri": (0.0, 0.03, 0.06, 0.09, 0.12, 0.15),
          "rule": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)}
MARGIN_R = 0.15           # target clf_m: R neto > margen
N_FOLDS = 4
TRAIN_STRIDE = 2
SEED = 7
N_TRIALS_BONF_NOTE = "DSR usa n_trials = nº de experimentos; las candidatas umbral×sesión×puerta se cuentan aparte (n_candidates)"
HOLDOUT_LOOKS_BEFORE = 1  # el protocolo de experiments.py ya abrió una vez este holdout (hipótesis distinta): se declara en el registro

# Puertas de activación de ESTA etapa (más estrictas que las de la etapa anterior donde el enunciado lo exige)
EXTRA_GATES = {"min_dsr": 0.90, "max_rc_p": 0.10, "min_holdout_trades": 30}


@dataclass(frozen=True)
class Spec:
    barrier: Barrier
    family: str       # clf | clf_m | reg | tri | meta | rule
    model: str        # logreg | hgb | et | ens | <regla>
    fset: str         # core | cross | audit | none (reglas)

    @property
    def exp_id(self) -> str:
        return f"{self.barrier.key}|{self.family}-{self.model}|{self.fset}"


def barriers() -> list[Barrier]:
    return [Barrier(h, tp, 1.0) for h in HORIZONS for tp in TP_ATR_SL1] + [Barrier(h, tp, 2.0) for h, tp in WIDE_SL]


def build_grid(fsets: tuple[str, ...] = ("core", "cross"), bars: list[Barrier] | None = None, include_rules: bool = True) -> list[Spec]:
    grid: list[Spec] = []
    for b in bars or barriers():
        if include_rules:
            grid += [Spec(b, "rule", r, "none") for r in RULES]
        for fs in fsets:
            for fam, models in MODEL_FAMILIES.items():
                grid += [Spec(b, fam, mdl, fs) for mdl in models]
            grid.append(Spec(b, ENSEMBLE[0], ENSEMBLE[1], fs))
    return grid


def fset_families(fset: str, audit_kept: list[str]) -> tuple[str, ...]:
    # "nested": superconjunto; en cada fold solo se conservan las familias elegidas con el TRAIN de ESE fold (ver ``nested_family_selection``).
    return {"core": FAMILIES_BASE, "cross": FAMILIES_ALL, "audit": tuple(audit_kept), "nested": FAMILIES_ALL, "none": ()}[fset]


# ---------------------------------------------------------------------------
# Selección de variables ANIDADA: dentro del train de cada fold (nunca validation, test ni holdout)
# ---------------------------------------------------------------------------

NESTED_INNER_TRAIN = 0.70


def nested_family_selection(m: Market, n_folds: int = N_FOLDS) -> dict[int, dict[str, Any]]:
    """Elige familias de variables por fold con el mismo criterio fijado a priori que ``signal_audit`` pero **solo con el train del fold**.

    Para cada fold: universo y exclusión de niveles de precio con el segmento de train; ablación en [0, 70 % del train) → [70 % + purga, final del
    train − embargo). El train de referencia usa el mayor horizonte (24): es un subconjunto del train de cualquier barrera, de modo que la selección
    es válida para todas. Devuelve ``{fold: {kept, dropped, verdicts, train_end, inner}}``.
    """
    from .signal_audit import REF_BARRIER, build_universe, ablation_table, family_verdicts
    from .alpha_data import EMBARGO

    out: dict[int, dict[str, Any]] = {}
    for spec in make_bar_folds(m.n_dev, max(HORIZONS), n_folds):
        t1 = spec.train[1]
        seg = slice(0, t1 - EMBARGO)
        F_all, family, _ = build_universe(m, seg)
        a = int(NESTED_INNER_TRAIN * seg.stop)
        gap = REF_BARRIER.horizon + 2
        inner = FoldSpec(spec.fold, (0, a), (a + gap, seg.stop), (0, 0))
        verdict = family_verdicts(ablation_table(m, F_all, family, inner))
        kept = [r["family"] for r in verdict.to_dict("records") if r["keep"] and r["family"] in FAMILIES_ALL]
        out[spec.fold] = {"kept": kept, "dropped": [f for f in FAMILIES_ALL if f not in kept], "train_end": int(t1), "inner": {"train": [0, a], "val": [a + gap, seg.stop]},
                          "verdicts": verdict.to_dict("records")}
    return out


def _canonical(o: Any) -> Any:
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return _canonical(dataclasses.asdict(o))
    if isinstance(o, dict):
        return {str(k): _canonical(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [_canonical(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def _jsonable(o: Any) -> Any:
    return json.loads(json.dumps(_canonical(o), default=str))


def spec_hash(spec: Spec, fp: dict[str, Any], audit_kept: list[str]) -> str:
    payload = {"spec": dataclasses.asdict(spec), "fingerprint": fp, "audit_kept": audit_kept, "sessions": SESSIONS,
               "gates": GATES_MIN_STOP_PIPS, "deltas": DELTAS, "folds": N_FOLDS, "stride": TRAIN_STRIDE, "margin": MARGIN_R,
               "activation": dataclasses.asdict(_activation_cfg()), "version": "alpha-research-v1"}
    return hashlib.sha256(json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _activation_cfg() -> ActivationConfig:
    return dataclasses.replace(ActivationConfig(), ci_level=0.95, min_oos_trades=100, min_profit_factor=1.15)


# ---------------------------------------------------------------------------
# Selección de operaciones sin solapamiento (un trade abierto, contrato max_open_trades=1)
# ---------------------------------------------------------------------------

@njit(cache=True)
def non_overlap(rows: np.ndarray, exits: np.ndarray) -> np.ndarray:
    keep = np.zeros(rows.shape[0], dtype=np.bool_)
    busy = -1
    for k in range(rows.shape[0]):
        if rows[k] >= busy:      # como ForexBacktester: la salida se procesa antes que la señal de la misma barra
            keep[k] = True
            busy = exits[k]
    return keep


@dataclass
class Cand:
    gate: float
    session: tuple[float, float]
    delta: float


def _exits(o: Outcomes, mult: float) -> np.ndarray:
    """Índices de salida bajo el multiplicador de coste ``mult`` (el calendario de un solo trade abierto depende del coste)."""
    if mult == 1.0 or not o.exit_by_mult or mult not in o.exit_by_mult:
        return o.exit_idx
    return o.exit_by_mult[mult]


def _select(rows: np.ndarray, eL: np.ndarray, eS: np.ndarray, m: Market, o: Outcomes, cand: Cand, mult: float = 1.0) -> np.ndarray:
    """Posiciones (índices en ``rows``) de las señales que se ejecutan, con un solo trade abierto.

    ``mult`` ≠ 1 re-ejecuta la selección con las salidas que producen esos costes (lo que haría ``ForexBacktester(cost_multiplier=mult)``).
    """
    left = eL >= eS
    e = np.where(left, eL, eS)
    mask = (e > cand.delta) & np.isfinite(e)
    if mask.any():
        hr = m.hour[rows]
        mask &= (hr >= cand.session[0]) & (hr < cand.session[1]) & (o.stop_pips[rows] >= cand.gate)
    sel = np.flatnonzero(mask)
    if sel.size == 0:
        return sel
    side = np.where(left[sel], 0, 1)
    keep = non_overlap(rows[sel], _exits(o, mult)[side, rows[sel]])
    return sel[keep]


def _trade_arrays(rows, eL, eS, sel, o: Outcomes, mult: float = 1.0) -> dict[str, np.ndarray]:
    left = eL[sel] >= eS[sel]
    side = np.where(left, 0, 1)
    i = rows[sel]
    out = {"i": i, "side": np.where(left, 1, -1), "bars": _exits(o, mult)[side, i] - i, "cost_r": o.cost_r[i]}
    for mm in COST_MULTS:
        out[f"r{mm:g}"] = o.r[mm][side, i]
    return out


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

class Platt:
    """Calibración logística monótona (2 parámetros) ajustada SOLO con validation."""

    def __init__(self, p_val: np.ndarray, y_val: np.ndarray) -> None:
        from sklearn.linear_model import LogisticRegression

        self.ok = np.unique(y_val).size > 1
        if self.ok:
            self.lr = LogisticRegression(C=1e6, max_iter=200).fit(self._z(p_val)[:, None], y_val)

    @staticmethod
    def _z(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._z(p)[:, None])[:, 1] if self.ok else p


def _estimator(kind: str, task: str):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300))
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=3000.0))
    common = dict(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=300, l2_regularization=10.0, random_state=SEED)
    if kind == "hgb":
        return HistGradientBoostingRegressor(**common) if task == "reg" else HistGradientBoostingClassifier(**common)
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=100, max_depth=6, min_samples_leaf=300, max_features=0.5, n_jobs=1, random_state=SEED)
    raise ValueError(kind)


def _proba(est, X: np.ndarray) -> np.ndarray:
    p = est.predict_proba(X)
    return p[:, 1] if p.shape[1] == 2 else p


@dataclass
class Predictor:
    """Objeto congelado: da (edge_long, edge_short) para un bloque de filas. Es lo que se serializa como artefacto."""

    spec: Spec
    cols: list[str]
    fitted: dict[str, Any] = field(default_factory=dict)   # side/modelo → (estimador, calibrador, tasa base)
    scale: float = 1.0                                      # solo reglas: desviación típica de entrenamiento

    def edges(self, m: Market, X: np.ndarray | None, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp = self.spec
        if sp.family == "rule":
            if sp.model == "hour_bias":
                z = self.fitted["hour_t"][np.floor(m.hour[rows]).astype(int) % 24]
            else:
                z = _rule_signal(sp.model, m, rows) / self.scale
            return z, -z
        Xr = X[rows]
        if sp.family == "tri":
            est, base = self.fitted["tri"]
            p = est.predict_proba(Xr)
            return p[:, 1] - base[1], p[:, 2] - base[2]
        if sp.family == "reg":
            return self.fitted["L"][0].predict(Xr), self.fitted["S"][0].predict(Xr)
        if sp.family == "meta":
            side = m.primary[rows]
            est, cal, base = self.fitted["meta"]
            e = cal(_proba(est, np.c_[Xr, side])) - base
            return np.where(side == 1, e, -np.inf), np.where(side == -1, e, -np.inf)
        # clf / clf_m / ens: media de probabilidades calibradas por lado
        out = []
        for side in ("L", "S"):
            ps, base = [], 0.0
            for key, (est, cal, b) in ((k, v) for k, v in self.fitted.items() if k.endswith(f":{side}")):
                ps.append(cal(_proba(est, Xr)))
                base = b
            out.append(np.mean(ps, axis=0) - base)
        return out[0], out[1]


def _rule_signal(rule: str, m: Market, rows: np.ndarray) -> np.ndarray:
    f = m.feats
    if rule == "mom16":
        return f["ret_16"].to_numpy(float)[rows]
    if rule == "mom96":
        return f["ret_96"].to_numpy(float)[rows]
    if rule == "rev_z96":
        return -f["zscore_96"].to_numpy(float)[rows]
    if rule == "primary_all":
        return m.primary[rows].astype(float) * 20.0
    er = f["efficiency_32"].to_numpy(float)[rows]
    if rule == "mom16_trend":
        return np.where(er >= 0.35, f["ret_16"].to_numpy(float)[rows], 0.0)
    if rule == "rev_z96_range":
        return np.where(er <= 0.25, -f["zscore_96"].to_numpy(float)[rows], 0.0)
    raise ValueError(rule)


def _eligible_rows(m: Market, o: Outcomes, X: np.ndarray | None, lo: int, hi: int, meta: bool = False) -> np.ndarray:
    ok = o.exec_ok[lo:hi] & np.isfinite(o.r[1.0][0, lo:hi]) & np.isfinite(o.r[1.0][1, lo:hi])
    if X is not None:
        ok &= np.isfinite(X[lo:hi]).all(axis=1)
    if meta:
        ok &= m.primary[lo:hi] != 0
    return np.flatnonzero(ok) + lo


def fit_predictor(spec: Spec, m: Market, o: Outcomes, X: np.ndarray | None, cols: list[str], fold: FoldSpec) -> tuple[Predictor, dict[str, Any]]:
    """Entrena SOLO con train, calibra SOLO con validation. Devuelve el predictor congelado y filas val/test elegibles."""
    meta = spec.family == "meta"
    rows_tr = _eligible_rows(m, o, X, *fold.train, meta=meta)[::TRAIN_STRIDE if not meta else 1]
    rows_va = _eligible_rows(m, o, X, *fold.val, meta=meta)
    r1 = o.r[1.0]
    pred = Predictor(spec, cols)
    if spec.family == "rule" and spec.model == "hour_bias":
        # t-stat por hora UTC de la ventaja LONG−SHORT (R_long − R_short), con muestra efectiva = n / horizonte
        spread = r1[0, rows_tr] - r1[1, rows_tr]
        hrs = np.floor(m.hour[rows_tr]).astype(int) % 24
        table = np.zeros(24)
        for h in range(24):
            s = spread[hrs == h]
            if s.size >= 100 and s.std(ddof=1) > 0:
                table[h] = s.mean() / (s.std(ddof=1) / np.sqrt(max(s.size / spec.barrier.horizon, 1.0)))
        pred.fitted["hour_t"] = table
        return pred, {"rows_val": rows_va}
    if spec.family == "rule":
        sig = _rule_signal(spec.model, m, rows_tr)
        pred.scale = float(np.nanstd(sig[sig != 0])) if np.any(sig != 0) else 1.0
        pred.scale = pred.scale if pred.scale > 0 else 1.0
        return pred, {"rows_val": rows_va}
    Xtr, Xva = X[rows_tr], X[rows_va]
    if spec.family == "tri":
        rL, rS = r1[0, rows_tr], r1[1, rows_tr]
        y = np.where((rL > 0) & (rL >= rS), 1, np.where((rS > 0) & (rS > rL), 2, 0))
        est = _estimator("hgb", "clf").fit(Xtr, y)
        yv = np.where((r1[0, rows_va] > 0) & (r1[0, rows_va] >= r1[1, rows_va]), 1, np.where((r1[1, rows_va] > 0) & (r1[1, rows_va] > r1[0, rows_va]), 2, 0))
        pred.fitted["tri"] = (est, {1: float((yv == 1).mean()), 2: float((yv == 2).mean())})
        return pred, {"rows_val": rows_va}
    if spec.family == "reg":
        for side, k in (("L", 0), ("S", 1)):
            est = _estimator(spec.model, "reg").fit(Xtr, np.clip(r1[k, rows_tr], -1.5, 4.0))
            pred.fitted[side] = (est,)
        return pred, {"rows_val": rows_va}
    if meta:
        side_tr = m.primary[rows_tr]
        y = (r1[np.where(side_tr == 1, 0, 1), rows_tr] > 0).astype(int)
        est = _estimator(spec.model, "clf").fit(np.c_[Xtr, side_tr], y)
        side_va = m.primary[rows_va]
        yv = (r1[np.where(side_va == 1, 0, 1), rows_va] > 0).astype(int)
        pv = _proba(est, np.c_[Xva, side_va])
        pred.fitted["meta"] = (est, Platt(pv, yv), float(yv.mean()))
        return pred, {"rows_val": rows_va}
    kinds = ("logreg", "hgb", "et") if spec.model == "ens" else (spec.model,)
    for side, k in (("L", 0), ("S", 1)):
        thr = MARGIN_R if spec.family == "clf_m" else 0.0
        y = (r1[k, rows_tr] > thr).astype(int)
        yv = (r1[k, rows_va] > thr).astype(int)
        for kind in kinds:
            est = _estimator(kind, "clf").fit(Xtr, y)
            pv = _proba(est, Xva)
            pred.fitted[f"{kind}:{side}"] = (est, Platt(pv, yv), float(yv.mean()))
    return pred, {"rows_val": rows_va}


# ---------------------------------------------------------------------------
# Un fold de un experimento
# ---------------------------------------------------------------------------

def _val_stats(r: np.ndarray, act: ActivationConfig) -> dict[str, float]:
    if r.size == 0:
        return {"n": 0, "mean": np.nan, "lcb": -np.inf, "pf": 0.0, "dd": 0.0}
    lcb = expectancy_lower_bound(r, act.val_ci_level, 300, SEED) if r.size >= act.min_val_trades and r.mean() > 0 else -np.inf
    return {"n": int(r.size), "mean": float(r.mean()), "lcb": float(lcb), "pf": profit_factor(r),
            "dd": max_drawdown_from_pnl(r * 100.0, 10_000.0)}


def choose_candidate(spec: Spec, rows, eL, eS, m: Market, o: Outcomes, act: ActivationConfig) -> dict[str, Any]:
    deltas = DELTAS["ens" if spec.model == "ens" else spec.family]
    best, best_closest, table = None, -np.inf, []
    for gate, sess, delta in itertools.product(GATES_MIN_STOP_PIPS, SESSIONS, deltas):
        c = Cand(gate, sess, delta)
        sel = _select(rows, eL, eS, m, o, c)
        left = eL[sel] >= eS[sel]
        r = o.r[1.0][np.where(left, 0, 1), rows[sel]]
        st = _val_stats(r, act)
        accepted = bool(st["n"] >= act.min_val_trades and st["mean"] > 0 and st["lcb"] > 0 and st["pf"] >= act.val_min_profit_factor
                        and st["dd"] >= -act.val_max_drawdown)
        table.append({"gate": gate, "session": sess, "delta": delta, **st, "accepted": accepted})
        if st["n"] >= act.min_val_trades and st["lcb"] > best_closest:
            best_closest = st["lcb"]
        if accepted and (best is None or st["lcb"] > best[1]["lcb"]):
            best = (c, st)
    return {"cand": best[0] if best else None, "val": best[1] if best else None, "closest_lcb": best_closest, "table": table,
            "n_candidates": len(table)}


def run_fold(spec: Spec, m: Market, o: Outcomes, X: np.ndarray | None, cols: list[str], fold: FoldSpec, act: ActivationConfig,
             keep_predictor: bool = False) -> dict[str, Any]:
    pred, aux = fit_predictor(spec, m, o, X, cols, fold)
    rows_va = aux["rows_val"]
    eL_v, eS_v = pred.edges(m, X, rows_va)
    ch = choose_candidate(spec, rows_va, eL_v, eS_v, m, o, act)
    out: dict[str, Any] = {"fold": fold.fold, "accepted": ch["cand"] is not None, "closest_lcb": ch["closest_lcb"], "val": ch["val"],
                           "n_candidates": ch["n_candidates"], "candidate": dataclasses.asdict(ch["cand"]) if ch["cand"] else None,
                           "trades": None, "val_table": ch["table"]}
    if keep_predictor:
        out["predictor"] = pred
    if ch["cand"] is not None:
        rows_te = _eligible_rows(m, o, X, *fold.test, meta=spec.family == "meta")
        eL_t, eS_t = pred.edges(m, X, rows_te)
        sel = _select(rows_te, eL_t, eS_t, m, o, ch["cand"])
        out["trades"] = _trade_arrays(rows_te, eL_t, eS_t, sel, o)
        # Calendario exacto bajo costes ×1.5/×2 (no se reutiliza el de ×1): lo que mediría ForexBacktester(cost_multiplier=…).
        out["trades_by_mult"] = {mm: _trade_arrays(rows_te, eL_t, eS_t, _select(rows_te, eL_t, eS_t, m, o, ch["cand"], mm), o, mm)
                                 for mm in COST_MULTS if mm != 1.0}
    return out


# ---------------------------------------------------------------------------
# Worker: todos los experimentos de una barrera
# ---------------------------------------------------------------------------

_SHARED: dict[str, Any] = {}


def init_worker(path: str) -> None:
    os.environ["MLTP_N_JOBS"] = "1"
    _SHARED.clear()
    _SHARED["m"] = joblib.load(path)
    _SHARED["X"] = {}


def _matrix(m: Market, fset: str, audit_kept: list[str]) -> tuple[np.ndarray | None, list[str]]:
    if fset == "none":
        return None, []
    key = (fset, tuple(audit_kept))
    cache = _SHARED.setdefault("X", {})
    if key not in cache:
        cols = family_columns(m.feats.columns, fset_families(fset, audit_kept))
        cache[key] = (m.feats[cols].to_numpy(np.float64), cols)
    return cache[key]


def _empty_fold(fold: int, why: str) -> dict[str, Any]:
    return {"fold": fold, "accepted": False, "closest_lcb": -np.inf, "val": None, "n_candidates": 0, "candidate": None, "trades": None, "val_table": [], "note": why}


def run_barrier(task: tuple) -> list[dict[str, Any]]:
    warnings.filterwarnings("ignore")
    barrier, specs, audit_kept, *rest = task
    nested: dict[int, dict[str, Any]] | None = rest[0] if rest else None
    m: Market = _SHARED["m"]
    act = _activation_cfg()
    o = compute_outcomes(m, barrier)
    folds = make_bar_folds(m.n_dev, barrier.horizon, N_FOLDS)
    results = []
    for spec in specs:
        t0 = time.perf_counter()
        X, cols = _matrix(m, spec.fset, audit_kept)
        per_fold, n_feat = [], []
        for f in folds:
            if spec.fset == "nested":
                kept = (nested or {}).get(f.fold, {}).get("kept", [])
                keep_cols = set(family_columns(m.feats.columns, tuple(kept))) if kept else set()
                idx = [i for i, c in enumerate(cols) if c in keep_cols]
                n_feat.append(len(idx))
                if not idx:
                    per_fold.append(_empty_fold(f.fold, "nested_selection_kept_no_family"))
                    continue
                per_fold.append(run_fold(spec, m, o, X[:, idx], [cols[i] for i in idx], f, act))
            else:
                n_feat.append(len(cols))
                per_fold.append(run_fold(spec, m, o, X, cols, f, act))
        results.append({"spec": spec, "folds": per_fold, "cols": cols, "n_features_by_fold": n_feat, "seconds": round(time.perf_counter() - t0, 1)})
    return results


# ---------------------------------------------------------------------------
# Agregación por experimento
# ---------------------------------------------------------------------------

def trades_frame(fold_out: list[dict[str, Any]], m: Market, mult: float = 1.0, risk_cash: float = 100.0) -> dict[int, pd.DataFrame]:
    """DataFrames de operaciones por fold con las columnas que exige ``strategy_validation`` (pnl, r_multiple, return_pct, cost_cash…)."""
    out: dict[int, pd.DataFrame] = {}
    for fo in fold_out:
        t = fo["trades"]
        if mult != 1.0 and fo.get("trades_by_mult") and mult in fo["trades_by_mult"]:
            t = fo["trades_by_mult"][mult]          # selección re-ejecutada con las salidas de ese coste
        if t is None or len(t["i"]) == 0:
            out[fo["fold"]] = pd.DataFrame(columns=["pnl", "r_multiple", "return_pct", "cost_cash", "bars_held", "signal_time", "direction"])
            continue
        r = t[f"r{mult:g}"]
        out[fo["fold"]] = pd.DataFrame({
            "signal_time": m.index[t["i"]], "direction": t["side"], "r_multiple": r, "pnl": r * risk_cash, "return_pct": r * risk_cash / 10_000.0,
            "cost_cash": t["cost_r"] * mult * risk_cash, "bars_held": t["bars"]})
    return out


def daily_series(trades_by_fold: dict[int, pd.DataFrame], days: pd.DatetimeIndex) -> np.ndarray:
    frames = [t for t in trades_by_fold.values() if len(t)]
    if not frames:
        return np.zeros(len(days))
    t = pd.concat(frames)
    s = t.groupby(pd.DatetimeIndex(t["signal_time"]).normalize())["r_multiple"].sum()
    return s.reindex(days).fillna(0.0).to_numpy(float)


def per_trade_sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1)) if r.size > 5 and r.std(ddof=1) > 0 else float("nan")


def dev_activation(res: dict[str, Any], m: Market, n_trials: int, trials_sr_std: float, rc_p: float | None) -> dict[str, Any]:
    act = _activation_cfg()
    f1 = trades_frame(res["folds"], m, 1.0)
    cost = {mm: pd.concat([t for t in trades_frame(res["folds"], m, mm).values() if len(t)], ignore_index=True) if any(len(t) for t in f1.values())
            else pd.DataFrame(columns=["pnl", "r_multiple"]) for mm in COST_MULTS}
    last_accepted = res["folds"][-1]["accepted"]
    activation = evaluate_activation(f1, cost, None, 0.0 if last_accepted else float("inf"), act, 10_000.0, n_trials=n_trials,
                                     trials_sr_std=trials_sr_std, n_folds=len(res["folds"]))
    crit = list(activation["criteria"])
    s2 = cost[2.0]
    e2 = float(s2["r_multiple"].mean()) if len(s2) else float("-inf")
    crit.append({"criterion": "expectancy_r_cost_x2", "value": e2 if np.isfinite(e2) else None, "rule": "> 0 con costes ×2", "passed": e2 > 0})
    dsr = activation.get("dsr", float("nan"))
    crit.append({"criterion": "dsr", "value": None if not np.isfinite(dsr) else float(dsr), "rule": f">= {EXTRA_GATES['min_dsr']} (n_trials={n_trials})",
                 "passed": bool(np.isfinite(dsr) and dsr >= EXTRA_GATES["min_dsr"])})
    crit.append({"criterion": "reality_check_p", "value": rc_p, "rule": f"<= {EXTRA_GATES['max_rc_p']} (White RC sobre todos los experimentos)",
                 "passed": bool(rc_p is not None and np.isfinite(rc_p) and rc_p <= EXTRA_GATES["max_rc_p"])})
    failed = [c for c in crit if not c["passed"]]
    activation["criteria"] = crit
    if activation["state"] == ABSTAIN:
        decision = "ABSTAIN"
    elif failed:
        decision = "REJECTED"
    else:
        decision = "VALIDATED_DEV"
    reason = ("; ".join(f"{c['criterion']}={'n/a' if c['value'] is None else round(c['value'], 4)} (exigido {c['rule']})" for c in failed)
              if failed else "todas las puertas del desarrollo OOS superadas")
    if activation["state"] == ABSTAIN:
        reason = "la validación del último fold no aceptó ningún umbral | " + reason
    activation["decision"], activation["decision_reason"] = decision, reason
    return activation


def experiment_row(res: dict[str, Any], act: dict[str, Any], m: Market, fp: dict[str, Any], audit_kept: list[str], run_id: str) -> dict[str, Any]:
    spec: Spec = res["spec"]
    folds = res["folds"]
    closest = [f["closest_lcb"] for f in folds if np.isfinite(f["closest_lcb"])]
    pooled = act["pooled"]
    ci = act.get("ci", {}).get("expectancy_r", (np.nan, np.nan))
    last = folds[-1]
    cost_tab = act["cost_sensitivity"]
    return {
        "run_id": run_id, "experiment_id": spec.exp_id, "config_hash": spec_hash(spec, fp, audit_kept),
        "horizon": spec.barrier.horizon, "tp_atr": spec.barrier.tp, "sl_atr": spec.barrier.sl, "target": spec.family, "model": spec.model,
        "feature_set": spec.fset, "n_features": (float(np.mean(res["n_features_by_fold"])) if res.get("n_features_by_fold") else len(res["cols"])),
        "feature_families": ",".join(fset_families(spec.fset, audit_kept)),
        "data_sha256": json.dumps(fp["hashes"], sort_keys=True), "dev_range": f"{m.index[0]}→{m.index[m.n_dev - 1]}",
        "oos_range": f"{m.index[make_bar_folds(m.n_dev, spec.barrier.horizon, N_FOLDS)[0].test[0]]}→{m.index[m.n_dev - 1]}",
        "n_candidates": int(sum(f["n_candidates"] for f in folds)),
        "val_folds_accepted": int(sum(f["accepted"] for f in folds)), "val_rank_lcb_r": float(np.mean(closest)) if closest else float("-inf"),
        "last_fold_threshold": None if not last["candidate"] else last["candidate"], "last_fold_accepted": bool(last["accepted"]),
        "oos_trades": pooled["n_trades"], "oos_expectancy_r": pooled["expectancy_r"], "oos_ci_lo": ci[0], "oos_ci_hi": ci[1],
        "oos_profit_factor": pooled["profit_factor"], "oos_max_drawdown": act["max_drawdown"], "oos_win_rate": pooled["win_rate"],
        "positive_folds": len(act["positive_folds"]), "folds_with_trades": int(sum(1 for v in act["per_fold"].values() if v["n_trades"] > 0)),
        "cost_x1_5_expectancy_r": cost_tab.get("x1.5", {}).get("expectancy_r"), "cost_x2_expectancy_r": cost_tab.get("x2", {}).get("expectancy_r"),
        "psr": act["psr_vs_0"], "dsr": act["dsr"], "decision": act["decision"], "decision_reason": act["decision_reason"],
        "holdout_status": "sealed_not_opened", "seconds": res["seconds"],
    }


# ---------------------------------------------------------------------------
# Holdout (una sola vez) y artefacto
# ---------------------------------------------------------------------------

def holdout_gate(stats: dict[str, Any], lcb: float, cost: dict[str, float], dd_limit: float) -> tuple[bool, list[str]]:
    fails = []
    if stats["n_trades"] < EXTRA_GATES["min_holdout_trades"]:
        fails.append(f"holdout_trades={int(stats['n_trades'])}<{EXTRA_GATES['min_holdout_trades']}")
    if not stats["expectancy_r"] > 0:
        fails.append("holdout_expectancy<=0")
    if not lcb > 0:
        fails.append("holdout_expectancy_lcb95<=0")
    if not stats["profit_factor"] > 1.0:
        fails.append("holdout_profit_factor<=1")
    for k in ("x1.5", "x2"):
        if not (cost.get(k) is not None and cost[k] > 0):
            fails.append(f"holdout_expectancy_cost_{k}<=0")
    if stats["max_drawdown"] < -dd_limit:
        fails.append(f"holdout_drawdown<{-dd_limit:.0%}")
    return not fails, fails


def evaluate_on_holdout(spec: Spec, m: Market, audit_kept: list[str]) -> dict[str, Any]:
    """Entrena el candidato congelado (mismo procedimiento que un fold, test = holdout) y lo mide UNA vez."""
    act = _activation_cfg()
    o = compute_outcomes(m, spec.barrier)
    X, cols = _matrix(m, spec.fset, audit_kept) if spec.fset != "none" else (None, [])
    fold = final_fold(m, spec.barrier.horizon)
    out = run_fold(spec, m, o, X, cols, fold, act, keep_predictor=True)
    res: dict[str, Any] = {"period": {"start": str(m.index[m.hold_start]), "end": str(m.index[-1])}, "fold": dataclasses.asdict(fold),
                           "accepted_in_final_validation": out["accepted"], "candidate": out["candidate"], "val": out["val"]}
    if not out["accepted"]:
        res.update(n_trades=0, state="ABSTAIN", reason="la validación final (últimos 20 % del desarrollo) no aceptó ningún umbral: no se opera")
        return {"result": res, "predictor": out["predictor"], "outcomes": o, "trades": None}
    frames = {mm: trades_frame([out], m, mm)[0] for mm in COST_MULTS}
    t1 = frames[1.0]
    stats = trade_stats(t1, 10_000.0)
    r = t1["r_multiple"].to_numpy(float)
    lcb = expectancy_lower_bound(r, 0.95, 2000, SEED) if len(r) > 1 else float("-inf")
    cost = {f"x{mm:g}": (float(frames[mm]["r_multiple"].mean()) if len(frames[mm]) else None) for mm in COST_MULTS}
    passed, fails = holdout_gate(stats, lcb, cost, _activation_cfg().max_drawdown)
    days = t1.groupby(pd.DatetimeIndex(t1["signal_time"]).normalize())["r_multiple"].sum()
    res.update(n_trades=int(stats["n_trades"]), stats=stats, expectancy_lcb95=lcb, cost_sensitivity=cost, passed=passed, failures=fails,
               block_bootstrap_ci95=block_bootstrap_ci(days.to_numpy(float), 0.95), state="VALIDATED" if passed else "RESEARCH_ONLY")
    return {"result": res, "predictor": out["predictor"], "outcomes": o, "trades": t1}


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def load_audit_families(path: Path) -> list[str]:
    if path.exists():
        return list(json.loads(path.read_text(encoding="utf-8")).get("families_kept", []))
    return []


def run(args: argparse.Namespace) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    reports = Path(args.reports_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging, final_dir = reports / "alpha" / f"{run_id}.staging", reports / "alpha" / run_id
    staging.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        m = load_market()
        fp = data_fingerprint(m)
        nested_only = bool(getattr(args, "nested_only", False))
        keep_sealed = bool(getattr(args, "keep_sealed", False))
        audit_kept = [] if nested_only else load_audit_families(reports / "alpha" / "audit" / "audit_summary.json")
        fsets = ("nested",) if nested_only else ("core", "cross") + (("audit",) if audit_kept and set(audit_kept) not in (set(FAMILIES_BASE), set(FAMILIES_ALL)) else ())
        bars = barriers()
        if args.quick:
            bars = [Barrier(8, 1.5, 1.0), Barrier(16, 2.0, 2.0)]
        grid = build_grid(fsets, bars, include_rules=not nested_only)
        nested = None
        if nested_only:
            nested = nested_family_selection(m)
            fp = {**fp, "nested_families": {str(k): v["kept"] for k, v in nested.items()}}
            print("selección anidada (solo train de cada fold): " + "; ".join(f"fold {k}: {v['kept'] or 'ninguna'}" for k, v in nested.items()), flush=True)
            (staging / "nested_selection.json").write_text(json.dumps(_jsonable(nested), indent=2, ensure_ascii=False), encoding="utf-8")
        prereg = {"run_id": run_id, "protocol": __doc__, "fingerprint": fp, "feature_sets": list(fsets), "audit_families_kept": audit_kept,
                  "nested_only": nested_only, "keep_sealed": keep_sealed,
                  "barriers": [b.key for b in bars], "n_experiments": len(grid), "experiment_ids": [s.exp_id for s in grid],
                  "sessions": SESSIONS, "gates_min_stop_pips": GATES_MIN_STOP_PIPS, "deltas": DELTAS, "n_folds": N_FOLDS,
                  "activation": dataclasses.asdict(_activation_cfg()), "extra_gates": EXTRA_GATES, "holdout_looks_before": HOLDOUT_LOOKS_BEFORE}
        prereg["grid_hash"] = hashlib.sha256(json.dumps(_canonical(prereg["experiment_ids"])).encode()).hexdigest()[:16]
        (staging / "PREREGISTRATION.json").write_text(json.dumps(_jsonable(prereg), indent=2, ensure_ascii=False), encoding="utf-8")
        workers = args.workers or max(1, (os.cpu_count() or 2) // 2)
        print(f"datos: {m.n:,} velas · dev {m.n_dev:,} · holdout sellado desde {m.cut_time} · {len(grid)} experimentos · {len(bars)} barreras · "
              f"{workers} procesos · familias auditoría: {audit_kept or 'ninguna'}", flush=True)

        shared = Path(tempfile.gettempdir()) / f"mltp_alpha_{run_id}.joblib"
        joblib.dump(m, shared, compress=0)
        by_barrier: dict[Barrier, list[Spec]] = {}
        for s in grid:
            by_barrier.setdefault(s.barrier, []).append(s)
        tasks = [(b, specs, audit_kept, nested) for b, specs in by_barrier.items()]
        try:
            raw = parallel_map(run_barrier, tasks, n_workers=min(workers, len(tasks)), initializer=init_worker, initargs=(str(shared),))
        finally:
            shared.unlink(missing_ok=True)
        failed = [tr for tr in raw if not tr.ok]
        if failed:
            raise RuntimeError(f"{len(failed)} tareas fallaron: {failed[0].error}")
        results = [r for tr in raw for r in tr.value]
        print(f"[{time.perf_counter() - t0:.0f}s] {len(results)} experimentos ejecutados", flush=True)

        # --- multiplicidad: serie diaria OOS de todos los experimentos --------------------------------------------------
        oos_start = min(make_bar_folds(m.n_dev, s.barrier.horizon, N_FOLDS)[0].test[0] for s in grid)
        days = pd.DatetimeIndex(m.index[oos_start:m.n_dev].normalize().unique())
        D = np.column_stack([daily_series(trades_frame(r["folds"], m, 1.0), days) for r in results])
        rc = reality_check(D, n_boot=args.rc_boot, mean_block=10.0, seed=SEED)
        print(f"Reality Check: p_RC={rc['rc_p']:.3f}  p_SPA={rc['spa_p']:.3f}  ({rc['n_strategies']} estrategias con operaciones, T={rc['T']} días)", flush=True)
        sharpes = []
        for r in results:
            tr = [t["r_multiple"].to_numpy(float) for t in trades_frame(r["folds"], m, 1.0).values() if len(t)]
            sharpes.append(per_trade_sharpe(np.concatenate(tr)) if tr else np.nan)
        sr_std = float(np.nanstd(sharpes)) if np.isfinite(sharpes).any() else 0.0
        n_trials = len(results)

        rows, activations = [], []
        for r in results:
            act = dev_activation(r, m, n_trials, sr_std, rc["rc_p"])
            activations.append(act)
            rows.append(experiment_row(r, act, m, fp, audit_kept, run_id))
        registry = pd.DataFrame(rows)

        # --- ranking por evidencia de VALIDATION y elección del candidato -----------------------------------------------
        order = registry.sort_values(["val_folds_accepted", "val_rank_lcb_r"], ascending=False).index
        registry["validation_rank"] = pd.Series(np.arange(1, len(order) + 1), index=order).reindex(registry.index)
        passing = registry[registry["decision"] == "VALIDATED_DEV"].sort_values("validation_rank")
        holdout_res, chosen_id, artifact = None, None, None
        if len(passing) and keep_sealed:
            chosen_id = passing.iloc[0]["experiment_id"]
            print(f"Candidato congelado (solo validation): {chosen_id}. --keep-sealed: el holdout NO se abre.", flush=True)
        elif len(passing):
            chosen_id = passing.iloc[0]["experiment_id"]
            spec = next(r["spec"] for r in results if r["spec"].exp_id == chosen_id)
            print(f"Candidato congelado (solo validation): {chosen_id}. Abriendo el holdout sellado UNA vez…", flush=True)
            _SHARED["m"] = m
            ho = evaluate_on_holdout(spec, m, audit_kept)
            holdout_res = ho["result"]
            registry.loc[registry.experiment_id == chosen_id, "holdout_status"] = f"opened_once:{holdout_res['state']}"
            if holdout_res["state"] == "VALIDATED":
                artifact = {"spec": spec, "predictor": ho["predictor"], "result": holdout_res, "fingerprint": fp, "run_id": run_id}
        else:
            print("Ningún experimento supera todas las puertas del desarrollo: el holdout NO se abre.", flush=True)

        if holdout_res is None and chosen_id is not None:
            state = RESEARCH_ONLY
            reason = f"{chosen_id} supera las puertas del desarrollo OOS, pero el holdout sigue sellado (--keep-sealed): NO validado"
        elif holdout_res is None:
            state = ABSTAIN
            reason = ("ningún experimento supera todas las puertas OOS del desarrollo (expectativa neta, límite inferior 95 %, PF, folds, costes ×1.5/×2, "
                      "DSR, Reality Check); el holdout sellado no se abrió")
        elif holdout_res["state"] == "VALIDATED":
            state, reason = VALIDATED, "desarrollo OOS + multiplicidad + confirmación única en el holdout sellado"
        else:
            state, reason = RESEARCH_ONLY, "el candidato pasó el desarrollo pero el holdout no confirma: " + "; ".join(holdout_res.get("failures", [holdout_res.get("reason", "")]))
        decision = {"state": state, "reason": reason, "chosen": chosen_id}

        # --- salidas ----------------------------------------------------------------------------------------------------
        registry.to_csv(staging / "registry.csv", index=False)
        fold_rows = []
        for r in results:
            for f in r["folds"]:
                tf = trades_frame([f], m, 1.0)[f["fold"]]
                fold_rows.append({"experiment_id": r["spec"].exp_id, "fold": f["fold"], "accepted": f["accepted"],
                                  "candidate": json.dumps(f["candidate"]), "val_n": (f["val"] or {}).get("n"), "val_mean_r": (f["val"] or {}).get("mean"),
                                  "val_lcb_r": (f["val"] or {}).get("lcb"), "closest_val_lcb_r": f["closest_lcb"], "oos_trades": len(tf),
                                  "oos_expectancy_r": float(tf["r_multiple"].mean()) if len(tf) else np.nan,
                                  "oos_net_r": float(tf["r_multiple"].sum()) if len(tf) else 0.0})
        pd.DataFrame(fold_rows).to_csv(staging / "experiment_folds.csv", index=False)
        tr_all = []
        for r in results:
            for f in r["folds"]:
                if f["trades"] is not None and len(f["trades"]["i"]):
                    d = pd.DataFrame({"experiment_id": r["spec"].exp_id, "fold": f["fold"], "signal_time": m.index[f["trades"]["i"]],
                                      "direction": f["trades"]["side"], "r_net": f["trades"]["r1"], "r_x1_5": f["trades"]["r1.5"],
                                      "r_x2": f["trades"]["r2"], "bars_held": f["trades"]["bars"]})
                    tr_all.append(d)
        pd.concat(tr_all, ignore_index=True).to_csv(staging / "oos_trades.csv", index=False) if tr_all else None
        cand = pd.DataFrame([{"experiment_id": r["spec"].exp_id, "fold": f["fold"], **row} for r in results for f in r["folds"] for row in f["val_table"]])
        cand.to_csv(staging / "validation_candidates.csv", index=False)
        crit_rows = [{"experiment_id": r["spec"].exp_id, **{k: c[k] for k in ("criterion", "value", "rule", "passed")}}
                     for r, a in zip(results, activations) for c in a["criteria"]]
        pd.DataFrame(crit_rows).to_csv(staging / "gate_criteria.csv", index=False)
        summary = {"run_id": run_id, "fingerprint": fp, "n_experiments": len(results), "n_candidates_tested": int(registry["n_candidates"].sum()),
                   "audit_families_kept": audit_kept, "reality_check": rc, "trials_sr_std": sr_std, "decision": decision, "holdout": holdout_res,
                   "decision_counts": registry["decision"].value_counts().to_dict(), "holdout_looks_total": HOLDOUT_LOOKS_BEFORE + (1 if holdout_res else 0),
                   "runtime_seconds": round(time.perf_counter() - t0, 1)}
        (staging / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")
        if artifact is not None:
            joblib.dump(artifact, staging / "frozen_strategy.joblib")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(staging, final_dir)
        (reports / "ALPHA_LATEST.json").write_text(json.dumps({"run_id": run_id, "path": f"reports/alpha/{run_id}", "state": state, "chosen": chosen_id}, indent=2),
                                                   encoding="utf-8")
        with open(reports / "alpha" / "registry.jsonl", "a", encoding="utf-8") as fh:
            for rec in registry.to_dict("records"):
                fh.write(json.dumps(_jsonable(rec), ensure_ascii=False) + "\n")
        print(f"\nESTADO FINAL: {state}\n{reason}\nReporte: {final_dir}", flush=True)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Búsqueda pre-registrada de estrategia EUR/USD con holdout sellado")
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--rc-boot", type=int, default=1000)
    p.add_argument("--quick", action="store_true", help="2 barreras para pruebas")
    p.add_argument("--nested-only", action="store_true", help="solo experimentos con selección de familias anidada por fold (sin reglas)")
    p.add_argument("--keep-sealed", action="store_true", help="no abrir el holdout aunque un candidato supere las puertas del desarrollo")
    return p


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
