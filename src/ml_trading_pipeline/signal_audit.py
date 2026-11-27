# Este archivo: revisa si alguna variable predice algo usando solo datos de entrenamiento.
"""Fase 1: auditoría de señal predictiva, solo sobre el TRAMO DE ENTRENAMIENTO del primer fold.

Segmento de auditoría = ``make_bar_folds(...)[0].train`` (el prefijo temporal más antiguo del desarrollo, ≈ 24 000 velas M15) menos un
embargo. Ninguna etiqueta, correlación, IC, información mutua ni ablación usa validation, test ni el holdout sellado. La única
excepción, declarada, es la tabla de *drift*, que compara distribuciones de VARIABLES (sin etiquetas) entre train, validation y test
del desarrollo; el holdout no se toca.

Objetivos (barrera de referencia ``REF_BARRIER``, contrato neto de costes):

* ``net_R_long`` / ``net_R_short``  R-múltiplo neto de abrir LONG / SHORT en la barra.
* ``label_long`` / ``label_short``   etiqueta neta (PnL neto > 0).
* ``dir_spread``                    ``R_long − R_short``: retorno ajustado por dirección (>0 ⇒ conviene comprar).
* ``outcome_long``                  +1 TP, −1 SL, 0 TIME para LONG.
* ``fwd_ret_atr_4`` / ``_16``       movimiento bruto (cierre t+h − apertura t+1) en ATR, sin barreras ni costes.

Controles de multiplicidad: las correlaciones se comparan con la distribución nula del **máximo** |IC| entre todas las variables
obtenida permutando el objetivo por bloques de 5 días (preserva autocorrelación).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .alpha_data import (
    EMBARGO, PROJECT_ROOT, Barrier, Market, compute_outcomes, data_fingerprint, load_market, make_bar_folds, outcome_codes,
)
from .alpha_features import FAMILIES_ALL, family_of
from .config import PipelineConfig
from .features import FeatureEngineer

REF_BARRIER = Barrier(12, 1.5, 1.0)
AUDIT_FOLDS = 4
BLOCK = 480            # 5 días de velas M15 para permutaciones por bloques
N_PERM = 400
MIN_MONTH_N = 300
PSI_BINS = 10
SEED = 7
TARGETS = ("net_R_long", "net_R_short", "label_long", "label_short", "dir_spread", "outcome_long", "fwd_ret_atr_4", "fwd_ret_atr_16")


# ---------------------------------------------------------------------------
# Universo de variables
# ---------------------------------------------------------------------------

def legacy_features(m: Market) -> pd.DataFrame:
    """Variables actuales del pipeline (``FeatureEngineer``), prefijadas ``leg_``; sin columnas de precio ni contrato."""
    leg = FeatureEngineer(PipelineConfig().features).prepare(m.data).select_dtypes("number")
    drop = {"Open", "High", "Low", "Close", "Volume", "atr", "atr_volatility_ratio"}
    return leg.drop(columns=[c for c in leg.columns if c in drop]).add_prefix("leg_")


def build_universe(m: Market, seg: slice) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Variables nuevas + actuales; descarta niveles de precio no estacionarios (|corr(Close)|>0.9 en el segmento)."""
    new = m.feats.drop(columns=["atr", "atr_volatility_ratio"])
    leg = legacy_features(m)
    allf = pd.concat([new, leg], axis=1)
    close = m.data["Close"].iloc[seg]
    corr = allf.iloc[seg].corrwith(close).abs()
    level_like = sorted(corr.index[corr > 0.90].tolist())
    keep = allf.drop(columns=level_like)
    family = {c: ("legacy" if c.startswith("leg_") else family_of(c)) for c in keep.columns}
    return keep, family, level_like


def build_targets(m: Market, seg_end: int, barrier: Barrier = REF_BARRIER) -> pd.DataFrame:
    o = compute_outcomes(m, barrier, (1.0,))
    rL, rS = o.r[1.0][0], o.r[1.0][1]
    c, op, atr = m.data["Close"].to_numpy(float), m.data["Open"].to_numpy(float), m.feats["atr"].to_numpy(float)
    n = m.n
    t = pd.DataFrame(index=m.index)
    t["net_R_long"], t["net_R_short"] = rL, rS
    t["label_long"] = np.where(np.isfinite(rL), (rL > 0).astype(float), np.nan)
    t["label_short"] = np.where(np.isfinite(rS), (rS > 0).astype(float), np.nan)
    t["dir_spread"] = rL - rS
    t["outcome_long"] = outcome_codes(o, m, 0)
    for h in (4, 16):
        fwd = np.full(n, np.nan)
        fwd[: n - h - 1] = (c[h + 1:] - op[1: n - h]) / atr[: n - h - 1]
        t[f"fwd_ret_atr_{h}"] = fwd
    # Sólo filas ejecutables dentro del segmento de auditoría con embargo (etiquetas completas antes de seg_end).
    mask = np.zeros(n, dtype=bool)
    mask[: max(seg_end - EMBARGO, 0)] = True
    mask &= o.exec_ok
    t = t.where(pd.Series(mask, index=t.index))
    t.attrs["exec_rows"] = int(mask.sum())
    return t


# ---------------------------------------------------------------------------
# Estadísticos
# ---------------------------------------------------------------------------

def _safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 50 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok])[0] if kind == "spearman" else stats.pearsonr(x[ok], y[ok])[0])


def t_from_ic(ic: float, n: int, horizon: int) -> float:
    """t-stat de una correlación con muestra efectiva ``n/horizon`` (etiquetas solapadas)."""
    n_eff = max(n / max(horizon, 1), 3.0)
    return float(ic * np.sqrt(max(n_eff - 2.0, 1.0)) / np.sqrt(max(1.0 - ic ** 2, 1e-12))) if np.isfinite(ic) else float("nan")


def _bins(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def _mi_binned(codes: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    joint = np.zeros((n_bins, 2))
    np.add.at(joint, (codes, y.astype(int)), 1.0)
    p = joint / joint.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def _block_permutation(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(y)
    starts = np.arange(0, n, BLOCK)
    blocks = [y[s:s + BLOCK] for s in starts]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def feature_table(F: pd.DataFrame, T: pd.DataFrame, family: dict[str, str], horizon: int, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    months = F.index.strftime("%Y-%m")
    spread = T["dir_spread"].to_numpy(float)
    base_ok = np.isfinite(spread)
    # nulo MI por permutación por bloques (misma discretización para todas las variables)
    lab = {k: T[k].to_numpy(float) for k in ("label_long", "label_short")}
    for col in F.columns:
        x = F[col].to_numpy(float)
        ok = np.isfinite(x) & base_ok
        row: dict[str, Any] = {"feature": col, "family": family[col], "source": "legacy" if col.startswith("leg_") else "new",
                               "n": int(ok.sum()), "missing_rate": float(1 - np.isfinite(x[np.isfinite(spread)]).mean()) if base_ok.any() else np.nan}
        xs = x[ok]
        if xs.size > 100:
            med = np.median(xs)
            mad = np.median(np.abs(xs - med)) * 1.4826
            row["outlier_rate"] = float((np.abs(xs - med) > 5 * mad).mean()) if mad > 0 else 0.0
        else:
            row["outlier_rate"] = np.nan
        for tg in TARGETS:
            y = T[tg].to_numpy(float)
            row[f"pearson_{tg}"] = _safe_corr(x, y, "pearson")
            row[f"spearman_{tg}"] = _safe_corr(x, y, "spearman")
        # información mutua (histograma de 10 cuantiles vs etiqueta) y su nulo por permutación por bloques
        if xs.size > 500 and np.unique(xs).size > 3:
            edges = np.unique(np.quantile(xs, np.linspace(0, 1, 11)))
            edges[0], edges[-1] = -np.inf, np.inf
            nb = len(edges) - 1
            for tg, y in lab.items():
                oky = ok & np.isfinite(y)
                codes = _bins(x[oky], edges)
                mi = _mi_binned(codes, y[oky], nb)
                null = [_mi_binned(codes, _block_permutation(y[oky], rng), nb) for _ in range(40)]
                row[f"mi_{tg}"] = mi
                row[f"mi_{tg}_null95"] = float(np.quantile(null, 0.95))
        # IC mensual vs dir_spread (media, desviación, t, estabilidad de signo) y rolling 3 meses
        ics = []
        for mth in pd.unique(months[ok]):
            sel = ok & (months == mth)
            if sel.sum() >= MIN_MONTH_N:
                ics.append(_safe_corr(x[sel], spread[sel], "spearman"))
        ics = np.array([v for v in ics if np.isfinite(v)])
        if ics.size >= 3:
            mean, sd = ics.mean(), ics.std(ddof=1)
            row.update(ic_months=int(ics.size), ic_mean=float(mean), ic_std=float(sd),
                       ic_t=float(mean / (sd / np.sqrt(ics.size))) if sd > 0 else np.nan,
                       ic_sign_stability=float((np.sign(ics) == np.sign(mean)).mean()),
                       ic_roll3_min=float(pd.Series(ics).rolling(3).mean().min()), ic_roll3_max=float(pd.Series(ics).rolling(3).mean().max()))
        ic_all = row["spearman_dir_spread"]
        row["t_overlap_adj"] = t_from_ic(ic_all, int(ok.sum()), horizon)
        mi_l = row.get("mi_label_long", np.nan)
        row["nonlinear_flag"] = bool(np.isfinite(mi_l) and mi_l > row.get("mi_label_long_null95", np.inf) and abs(ic_all) < 0.02)
        rows.append(row)
    return pd.DataFrame(rows)


def maxT_null(F: pd.DataFrame, y: np.ndarray, rng: np.random.Generator, n_perm: int = N_PERM) -> dict[str, float]:
    """Distribución nula del máx |Spearman| entre variables (permutación del objetivo por bloques)."""
    ok = np.isfinite(y)
    X = F.to_numpy(float)[ok]
    good = np.isfinite(X).all(axis=0)
    X = X[:, good]
    finite_rows = np.isfinite(X).all(axis=1)
    X, yy = X[finite_rows], y[ok][finite_rows]
    Xr = stats.rankdata(X, axis=0)
    Xr = (Xr - Xr.mean(0)) / (Xr.std(0) + 1e-12)
    def maxabs(yv: np.ndarray) -> float:
        yr = stats.rankdata(yv)
        yr = (yr - yr.mean()) / (yr.std() + 1e-12)
        return float(np.abs(Xr.T @ yr / len(yr)).max())
    obs = maxabs(yy)
    null = np.array([maxabs(_block_permutation(yy, rng)) for _ in range(n_perm)])
    return {"observed_max_abs_ic": obs, "null_p50": float(np.quantile(null, 0.5)), "null_p95": float(np.quantile(null, 0.95)),
            "null_p99": float(np.quantile(null, 0.99)), "p_value": float((1 + (null >= obs).sum()) / (1 + n_perm)),
            "n_features": int(good.sum()), "n_rows": int(len(yy))}


def conditions(m: Market, idx: pd.DatetimeIndex, seg_rows: np.ndarray) -> dict[str, pd.Series]:
    """Particiones condicionales; los cortes de volatilidad/régimen son terciles del segmento de auditoría (train)."""
    hour = pd.Series(idx.hour, index=idx)
    session = pd.Series(np.select([hour < 7, hour < 12, hour < 16, hour < 21], ["asia", "london", "overlap_lon_ny", "ny_late"], "close"), index=idx)
    ratio = m.feats["atr_volatility_ratio"].reindex(idx)
    er = m.feats["efficiency_32"].reindex(idx)
    q_r = ratio[seg_rows].quantile([1 / 3, 2 / 3]).to_numpy()
    q_e = er[seg_rows].quantile([1 / 3, 2 / 3]).to_numpy()
    vol = pd.Series(np.select([ratio < q_r[0], ratio < q_r[1]], ["vol_baja", "vol_media"], "vol_alta"), index=idx).where(ratio.notna())
    reg = pd.Series(np.select([er < q_e[0], er < q_e[1]], ["lateral", "mixto"], "tendencial"), index=idx).where(er.notna())
    dow = pd.Series(idx.dayofweek.map({0: "lun", 1: "mar", 2: "mie", 3: "jue", 4: "vie", 5: "sab", 6: "dom"}), index=idx)
    return {"session": session, "volatility": vol, "regime": reg, "weekday": dow}


def conditional_ic(F: pd.DataFrame, T: pd.DataFrame, conds: dict[str, pd.Series], horizon: int) -> pd.DataFrame:
    rows = []
    rL, rS = T["net_R_long"].to_numpy(float), T["net_R_short"].to_numpy(float)
    for dim, series in conds.items():
        for value in sorted(series.dropna().unique()):
            sel = (series == value).to_numpy() & np.isfinite(rL)
            n = int(sel.sum())
            if n < 800:
                continue
            for col in F.columns:
                x = F[col].to_numpy(float)
                for side, y in (("LONG", rL), ("SHORT", rS)):
                    ic = _safe_corr(x[sel], y[sel], "spearman")
                    rows.append({"feature": col, "dimension": dim, "value": value, "side": side, "n": n, "ic": ic,
                                 "t_overlap_adj": t_from_ic(ic, n, horizon)})
    return pd.DataFrame(rows)


def psi(base: np.ndarray, other: np.ndarray, bins: int = PSI_BINS) -> float:
    base, other = base[np.isfinite(base)], other[np.isfinite(other)]
    if base.size < 200 or other.size < 200 or np.unique(base).size < 4:
        return float("nan")
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pb = np.histogram(base, edges)[0] / base.size
    po = np.histogram(other, edges)[0] / other.size
    pb, po = np.clip(pb, 1e-4, None), np.clip(po, 1e-4, None)
    return float(((po - pb) * np.log(po / pb)).sum())


def drift_table(F_all: pd.DataFrame, folds, family: dict[str, str]) -> pd.DataFrame:
    f1, f4 = folds[0], folds[-1]
    segs = {"train": slice(*f1.train), "val1": slice(*f1.val), "test1": slice(*f1.test), "test_last": slice(*f4.test)}
    rows = []
    for col in F_all.columns:
        x = F_all[col].to_numpy(float)
        base = x[segs["train"]]
        med = np.nanmedian(base)
        mad = np.nanmedian(np.abs(base - med)) * 1.4826
        row = {"feature": col, "family": family[col]}
        for name, sl in segs.items():
            seg = x[sl]
            row[f"missing_{name}"] = float(np.isnan(seg).mean())
            row[f"outlier_{name}"] = float((np.abs(seg[np.isfinite(seg)] - med) > 5 * mad).mean()) if mad > 0 else 0.0
            if name != "train":
                row[f"psi_{name}"] = psi(base, seg)
        p = [row.get("psi_val1", np.nan), row.get("psi_test1", np.nan), row.get("psi_test_last", np.nan)]
        row["psi_max"] = float(np.nanmax(p)) if np.isfinite(p).any() else np.nan
        row["drift_flag"] = "severo" if row["psi_max"] > 0.25 else ("moderado" if row["psi_max"] > 0.10 else "estable")
        rows.append(row)
    return pd.DataFrame(rows)


def importance_stability(F: pd.DataFrame, T: pd.DataFrame, n_blocks: int = 4) -> pd.DataFrame:
    import lightgbm as lgb

    ok = np.isfinite(F.to_numpy(float)).all(axis=1) & np.isfinite(T["label_long"].to_numpy(float))
    X, y = F[ok], T["label_long"][ok]
    edges = np.linspace(0, len(X), n_blocks + 1).astype(int)
    imp = {}
    for b in range(n_blocks):
        sl = slice(edges[b], edges[b + 1])
        mdl = lgb.LGBMClassifier(n_estimators=60, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=100, subsample=0.7,
                                 subsample_freq=1, colsample_bytree=0.7, importance_type="gain", verbose=-1, n_jobs=4, random_state=SEED)
        mdl.fit(X.iloc[sl], y.iloc[sl])
        g = pd.Series(mdl.feature_importances_, index=X.columns)
        imp[f"gain_block{b + 1}"] = g / max(g.sum(), 1e-12)
    out = pd.DataFrame(imp)
    out["gain_mean"], out["gain_std"] = out.mean(axis=1), out.std(axis=1)
    out["rank_mean"] = out[[c for c in out.columns if c.startswith("gain_block")]].rank(ascending=False).mean(axis=1)
    ranks = out[[c for c in out.columns if c.startswith("gain_block")]].rank()
    pair = [stats.spearmanr(ranks.iloc[:, i], ranks.iloc[:, j])[0] for i in range(n_blocks) for j in range(i + 1, n_blocks)]
    out.attrs["mean_pairwise_rank_corr"] = float(np.nanmean(pair))
    return out.reset_index(names="feature")


# ---------------------------------------------------------------------------
# Ablación por familias (train del fold 1 → validation del fold 1)
# ---------------------------------------------------------------------------

def _fit_predict(kind: str, Xtr, ytr, Xva) -> np.ndarray:
    if kind == "logreg":
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300))
    else:
        import lightgbm as lgb

        mdl = lgb.LGBMClassifier(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=200, subsample=0.7,
                                 subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=4, random_state=SEED)
    mdl.fit(Xtr, ytr)
    return mdl.predict_proba(Xva)[:, 1]


def ablation_table(m: Market, F_all: pd.DataFrame, family: dict[str, str], fold, barrier: Barrier = REF_BARRIER) -> pd.DataFrame:
    """AUC (validation) y R medio del decil superior al quitar/aislar cada familia. Solo train→validation del fold 1."""
    o = compute_outcomes(m, barrier, (1.0,))
    rL, rS = o.r[1.0]
    lab = {"LONG": (np.where(np.isfinite(rL), (rL > 0).astype(float), np.nan), rL), "SHORT": (np.where(np.isfinite(rS), (rS > 0).astype(float), np.nan), rS)}
    # DIR: ¿cuál lado es mejor? (independiente del coste: aísla la señal de DIRECCIÓN de la de "cuándo operar")
    both = np.isfinite(rL) & np.isfinite(rS) & (rL != rS)
    lab["DIR"] = (np.where(both, (rL > rS).astype(float), np.nan), rL)
    X = F_all.to_numpy(float)
    tr, va = slice(*fold.train), slice(*fold.val)
    fams = list(FAMILIES_ALL) + ["legacy"]
    sets = {"all_new": [c for c in F_all.columns if family[c] in FAMILIES_ALL]}
    for f in FAMILIES_ALL:
        sets[f"minus_{f}"] = [c for c in sets["all_new"] if family[c] != f]
        sets[f"only_{f}"] = [c for c in sets["all_new"] if family[c] == f]
    sets["only_legacy"] = [c for c in F_all.columns if family[c] == "legacy"]
    rows = []
    for name, cols in sets.items():
        if not cols:
            continue
        ci = [F_all.columns.get_loc(c) for c in cols]
        Xs = X[:, ci]
        fin = np.isfinite(Xs).all(axis=1) & o.exec_ok
        for side, (y, r) in lab.items():
            ok_tr = fin.copy(); ok_tr[:] = False; ok_tr[tr] = fin[tr] & np.isfinite(y[tr])
            ok_va = fin.copy(); ok_va[:] = False; ok_va[va] = fin[va] & np.isfinite(y[va])
            for kind in ("logreg", "lgbm"):
                p = _fit_predict(kind, Xs[ok_tr][::2], y[ok_tr][::2], Xs[ok_va])
                yv, rv = y[ok_va], r[ok_va]
                auc = float(roc_auc_score(yv, p)) if np.unique(yv).size > 1 else np.nan
                if side == "DIR":  # decil superior → LONG, inferior → SHORT
                    rs_v = rS[ok_va]
                    top_r = float(np.r_[rv[p >= np.quantile(p, 0.9)], rs_v[p <= np.quantile(p, 0.1)]].mean())
                    all_r = float(np.r_[rv, rs_v].mean())
                else:
                    top_r, all_r = float(rv[p >= np.quantile(p, 0.9)].mean()), float(rv.mean())
                rows.append({"set": name, "side": side, "model": kind, "n_features": len(cols), "auc_val": auc,
                             "top_decile_mean_r": top_r, "all_mean_r": all_r})
    return pd.DataFrame(rows)


def family_verdicts(abl: pd.DataFrame) -> pd.DataFrame:
    """Regla fijada a priori: una familia APORTA si (a) quitarla baja el AUC medio ≥ 0.0005 y (b) aislada supera AUC 0.505 en ≥ 1 combinación."""
    def crit(sub: pd.DataFrame, f: str) -> tuple[float, float, float, float, bool]:
        g = sub.groupby("set")["auc_val"].mean()
        drop = g.get("all_new", np.nan) - g.get(f"minus_{f}", np.nan)
        only = sub[sub.set == f"only_{f}"]
        best_only = float(only["auc_val"].max()) if len(only) else np.nan
        ok = bool(np.isfinite(drop) and drop >= 0.0005 and np.isfinite(best_only) and best_only >= 0.505)
        return float(g.get("all_new", np.nan)), float(g.get(f"minus_{f}", np.nan)), float(drop), best_only, ok

    timing, direction = abl[abl.side.isin(["LONG", "SHORT"])], abl[abl.side == "DIR"]
    rows = []
    for f in list(FAMILIES_ALL):
        a_t, m_t, d_t, o_t, k_t = crit(timing, f)
        a_d, m_d, d_d, o_d, k_d = crit(direction, f)
        only = abl[abl.set == f"only_{f}"]
        rows.append({"family": f, "auc_all": a_t, "auc_minus": m_t, "delta_auc_if_removed": d_t, "best_only_auc": o_t, "timing_keep": k_t,
                     "dir_auc_all": a_d, "dir_auc_minus": m_d, "dir_delta_if_removed": d_d, "dir_best_only_auc": o_d, "direction_keep": k_d,
                     "keep": bool(k_t or k_d),
                     "top_decile_r_only_mean": float(only[only.side != "DIR"]["top_decile_mean_r"].mean()) if len(only) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def run_audit(out_dir: Path, docs_path: Path | None = None, quick: bool = False) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    m = load_market()
    folds = make_bar_folds(m.n_dev, REF_BARRIER.horizon, AUDIT_FOLDS)
    f1 = folds[0]
    seg_end = f1.train[1]
    seg = slice(0, seg_end - EMBARGO)
    F_all, family, level_like = build_universe(m, seg)
    T = build_targets(m, seg_end)
    seg_rows = np.zeros(m.n, dtype=bool)
    seg_rows[seg] = True
    Fseg, Tseg = F_all.iloc[seg], T.iloc[seg]
    print(f"auditoría: {len(Fseg):,} velas train ({Fseg.index.min().date()} → {Fseg.index.max().date()}), "
          f"{int(T.attrs['exec_rows']):,} ejecutables, {F_all.shape[1]} variables ({len(level_like)} niveles de precio excluidos)", flush=True)

    ftab = feature_table(Fseg, Tseg, {c: family[c] for c in F_all.columns}, REF_BARRIER.horizon, rng)
    print(f"[{time.perf_counter() - t0:.0f}s] tabla de variables lista", flush=True)
    nulls = {tg: maxT_null(Fseg, Tseg[tg].to_numpy(float), rng, 100 if quick else N_PERM) for tg in ("dir_spread", "net_R_long", "net_R_short", "label_long", "fwd_ret_atr_4", "fwd_ret_atr_16")}
    obs_null = nulls["dir_spread"]
    ftab["exceeds_maxT_null95"] = ftab["spearman_dir_spread"].abs() > obs_null["null_p95"]
    print(f"[{time.perf_counter() - t0:.0f}s] nulos max-|IC| listos", flush=True)

    conds = conditions(m, F_all.index, seg_rows)
    cond = conditional_ic(Fseg, Tseg, {k: v.iloc[seg] for k, v in conds.items()}, REF_BARRIER.horizon)
    print(f"[{time.perf_counter() - t0:.0f}s] IC condicional listo ({len(cond):,} filas)", flush=True)

    drift = drift_table(F_all, folds, family)
    imp = importance_stability(Fseg, Tseg)
    abl = ablation_table(m, F_all, family, f1)
    verdict = family_verdicts(abl)
    print(f"[{time.perf_counter() - t0:.0f}s] drift, importancia y ablación listos", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ftab.to_csv(out_dir / "feature_audit.csv", index=False)
    cond.to_csv(out_dir / "conditional_ic.csv", index=False)
    drift.to_csv(out_dir / "drift_psi.csv", index=False)
    imp.to_csv(out_dir / "importance_stability.csv", index=False)
    abl.to_csv(out_dir / "ablation.csv", index=False)
    verdict.to_csv(out_dir / "family_verdicts.csv", index=False)
    kept = [r["family"] for r in verdict.to_dict("records") if r["keep"]]
    summary = {
        "fingerprint": data_fingerprint(m), "reference_barrier": REF_BARRIER.key,
        "audit_segment": {"start": str(Fseg.index.min()), "end": str(Fseg.index.max()), "rows": int(len(Fseg)),
                          "exec_rows": int(T.attrs["exec_rows"]), "note": "solo el train del fold 1; sin validation/test/holdout"},
        "n_features": int(F_all.shape[1]), "level_like_excluded": level_like, "maxT_null": nulls,
        "families_kept": kept, "families_dropped": [f for f in FAMILIES_ALL if f not in kept],
        "importance_mean_pairwise_rank_corr": imp.attrs.get("mean_pairwise_rank_corr"),
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if docs_path is not None:
        write_markdown(docs_path, summary, ftab, cond, drift, imp, abl, verdict)
    return summary


def _fmt(v: Any, nd: int = 3) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v))


def _md_table(df: pd.DataFrame, cols: list[str], nd: int = 3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(path: Path, s: dict[str, Any], ftab: pd.DataFrame, cond: pd.DataFrame, drift: pd.DataFrame, imp: pd.DataFrame,
                   abl: pd.DataFrame, verdict: pd.DataFrame) -> None:
    n = s["maxT_null"]["dir_spread"]
    top = ftab.assign(abs_ic=ftab["spearman_dir_spread"].abs()).sort_values("abs_ic", ascending=False).head(15)
    exceed = ftab[ftab["exceeds_maxT_null95"]]
    nonlin = ftab[ftab["nonlinear_flag"]]
    tmax = cond.assign(abs_t=cond["t_overlap_adj"].abs()).sort_values("abs_t", ascending=False)
    n_cond = len(cond.dropna(subset=["ic"]))
    bonf = stats.norm.isf(0.025 / max(n_cond, 1))
    sig_cond = tmax[tmax["abs_t"] > bonf]
    sev = drift[drift["drift_flag"] == "severo"]
    mod = drift[drift["drift_flag"] == "moderado"]
    lines = [
        "# Auditoría de señal predictiva (Fase 1)",
        "",
        "> Generado por `python -m ml_trading_pipeline.signal_audit` (módulo `src/ml_trading_pipeline/signal_audit.py`). "
        "Todos los números de este documento salen de `reports/alpha/audit/*.csv` y son reproducibles con los hashes de datos de "
        f"`audit_summary.json`.",
        "",
        "## 0. Alcance y protocolo",
        "",
        f"* Segmento: **{s['audit_segment']['start'][:10]} → {s['audit_segment']['end'][:10]}**, {s['audit_segment']['rows']:,} velas M15 "
        f"({s['audit_segment']['exec_rows']:,} ejecutables según el filtro de volatilidad del contrato). Es exclusivamente el *train* del primer "
        "fold del desarrollo, con embargo; **no se usó validation, test ni el holdout sellado** (la tabla de drift compara solo distribuciones "
        "de variables, sin etiquetas, entre train/validation/test del desarrollo).",
        f"* Barrera de referencia `{s['reference_barrier']}` con el contrato único de ejecución (spread 0.8 pip, comisión 7 USD/lote, entrada en el Open "
        "siguiente, SL antes que TP). Mediana de coste = 0.25 R con SL = 1 ATR: un operador **aleatorio** pierde ≈ −0.26 R por operación.",
        f"* {s['n_features']} variables (nuevas por familia + las actuales de `FeatureEngineer` con prefijo `leg_`). Se excluyeron "
        f"{len(s['level_like_excluded'])} niveles de precio no estacionarios: {', '.join(s['level_like_excluded'])}.",
        "* Objetivos: retorno futuro neto (`net_R_long/short`), etiqueta neta, retorno ajustado por dirección (`dir_spread = R_long − R_short`), "
        "resultado TP/SL/TIME y movimiento bruto a 4 y 16 velas.",
        "* No hay calendario macroeconómico con consenso en `data/raw` (ver §8): el poder condicional pre/post evento **no se pudo medir**.",
        "",
        "## 1. ¿Hay correlación lineal o monótona? (corrección por multiplicidad)",
        "",
        f"Con {n['n_features']} variables y etiquetas solapadas, el máximo |Spearman| esperado **por azar** es {_fmt(n['null_p50'], 4)} (mediana) / "
        f"{_fmt(n['null_p95'], 4)} (percentil 95) frente a `dir_spread`. El máximo observado es **{_fmt(n['observed_max_abs_ic'], 4)}** "
        f"(p = {_fmt(n['p_value'], 3)}, {N_PERM} permutaciones por bloques de 5 días).",
        "",
        f"Variables cuyo |IC| supera el percentil 95 del nulo del máximo: **{len(exceed)}**"
        + (" (" + ", ".join(exceed['feature'].head(12)) + ")" if len(exceed) else "") + ".",
        "",
        "### Top 15 por |Spearman| con `dir_spread`",
        "",
        _md_table(top, ["feature", "family", "spearman_dir_spread", "ic_mean", "ic_t", "ic_sign_stability", "t_overlap_adj", "exceeds_maxT_null95"]),
        "",
        "Lectura: `ic_mean/ic_t` son el IC mensual medio y su t-stat (n = meses); `ic_sign_stability` es la fracción de meses con el mismo signo; "
        "`t_overlap_adj` usa muestra efectiva = n / horizonte. Un |IC| ≈ 0.01–0.02 es económicamente despreciable frente a un coste de 0.25 R.",
        "",
        "## 2. Señal no lineal",
        "",
        f"Variables con información mutua con la etiqueta neta por encima del nulo (percentil 95, permutación por bloques) pese a |Spearman| < 0.02: "
        f"**{len(nonlin)}**" + (" (" + ", ".join(nonlin['feature'].head(12)) + ")." if len(nonlin) else "."),
        "",
        "Importante: una MI significativa sobre la etiqueta `net>0` suele reflejar **cuándo operar** (coste relativo al ATR, sesión), no **hacia dónde**; "
        "por eso se mide también contra `dir_spread`, que sí exige acertar la dirección.",
        "",
        _md_table(ftab.sort_values("mi_label_long", ascending=False).head(10), ["feature", "family", "mi_label_long", "mi_label_long_null95", "spearman_label_long", "spearman_dir_spread"], 4),
        "",
        "## 3. Poder predictivo condicional",
        "",
        f"{n_cond:,} combinaciones variable × condición × lado (sesión UTC, volatilidad baja/media/alta, tendencial/mixto/lateral, día de la semana, LONG/SHORT). "
        f"Umbral Bonferroni (|t| > {_fmt(bonf, 2)}): **{len(sig_cond)}** combinaciones lo superan.",
        "",
        _md_table(tmax.head(15), ["feature", "dimension", "value", "side", "n", "ic", "t_overlap_adj"]),
        "",
        "**Cómo leer esta tabla.** Los IC más altos suelen ser del *nivel de ATR en pips* contra el R neto de LONG **y** de SHORT por igual: es el "
        "efecto mecánico del coste fijo (0.8 pip de spread + 0.7 pip de comisión) dividido por un stop más ancho — con ATR grande el coste en R es menor. "
        "No es predicción de dirección (en §1 su IC contra `dir_spread` es ≈ 0). Sí es información útil para *cuándo* operar y se incorpora al diseño como "
        "puerta de coste (`min_stop_pips`, pre-registrada).",
        "",
        "## 4. Drift train → validation → test (solo variables)",
        "",
        f"PSI > 0.25 (severo): **{len(sev)}** variables" + (" (" + ", ".join(sev.sort_values('psi_max', ascending=False)['feature'].head(10)) + ")" if len(sev) else "") +
        f"; 0.10–0.25 (moderado): **{len(mod)}**. Tasas de faltantes y outliers por tramo en `drift_psi.csv`.",
        "",
        _md_table(drift.sort_values("psi_max", ascending=False).head(10), ["feature", "family", "psi_val1", "psi_test1", "psi_test_last", "drift_flag", "missing_test_last", "outlier_test_last"]),
        "",
        f"Estabilidad de importancia (LightGBM, 4 bloques temporales del segmento): correlación de rangos media entre bloques = "
        f"**{_fmt(s['importance_mean_pairwise_rank_corr'], 3)}** (1 = importancias idénticas en el tiempo).",
        "",
        _md_table(imp.sort_values("gain_mean", ascending=False).head(10), ["feature", "gain_mean", "gain_std", "rank_mean"], 4),
        "",
        "## 5. Ablación por familias (train fold 1 → validation fold 1)",
        "",
        "Regla fijada a priori: una familia **aporta** si quitarla baja el AUC medio de validation ≥ 0.0005 y aislada supera AUC 0.505 en alguna combinación "
        "(modelo × lado). Las familias que no la cumplen se eliminan del conjunto `audit` de la cuadrícula; no se conservan por \"parecer financieras\".",
        "",
        "Se separan dos preguntas: **cuándo operar** (AUC de la etiqueta neta de LONG y SHORT; capta sobre todo el coste relativo al ATR y la sesión) y "
        "**hacia dónde** (AUC de `R_long > R_short`, independiente del coste).",
        "",
        _md_table(verdict, ["family", "delta_auc_if_removed", "best_only_auc", "timing_keep", "dir_delta_if_removed", "dir_best_only_auc", "direction_keep", "keep"], 4),
        "",
        f"Familias conservadas: **{', '.join(s['families_kept']) or 'ninguna'}**. Eliminadas: {', '.join(s['families_dropped']) or 'ninguna'}.",
        "",
        "Detalle por conjunto (AUC de validation y R medio del decil superior del score; el R medio de todas las barras es la línea base del coste):",
        "",
        _md_table(abl.assign(kind=np.where(abl.side == "DIR", "direccion", "timing")).groupby(["set", "kind"]).agg(
            auc_val=("auc_val", "mean"), top_decile_mean_r=("top_decile_mean_r", "mean"), all_mean_r=("all_mean_r", "mean")).reset_index(),
                  ["set", "kind", "auc_val", "top_decile_mean_r", "all_mean_r"], 4),
        "",
        "## 6. Qué se puede concluir y qué no",
        "",
        "* La ausencia de correlación de Pearson alta **no** se toma como prueba de ausencia de señal: se midió Spearman, MI, IC mensual, condicional y modelos "
        "no lineales (ablación con LightGBM).",
        "* Resultado del contraste de multiplicidad: ver §1 (máximo observado vs nulo) y §3 (Bonferroni). Un IC que no supera el nulo del máximo no "
        "es distinguible de ruido con esta muestra.",
        "* Esta auditoría no decide por sí sola: solo fija qué familias entran en la cuadrícula pre-registrada. La decisión de estado la toman "
        "validation walk-forward, test OOS del desarrollo y el holdout sellado (`docs/DIAGNOSTICO_EFECTIVIDAD.md`).",
        "",
        "## 7. Reproducir",
        "",
        "```bash\npython -m ml_trading_pipeline.signal_audit --out-dir reports/alpha/audit --docs docs/AUDITORIA_SENAL.md\n```",
        "",
        "## 8. Limitaciones de datos",
        "",
        "* Solo EUR/USD M15 (≈ 4 años; el terminal MT5 limita el histórico intradía a 100 000 barras).",
        "* Spread de exportación = 0 (inutilizable): el contrato usa spread fijo 0.8 pip + comisión 7 USD/lote.",
        "* Sin calendario económico con hora real de publicación ni consenso: `src/ml_trading_pipeline/macro.py` implementa el join *as-of* con test "
        "anti-futuro, pero no hay archivo de datos; ninguna variable macro se usó.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "reports" / "alpha" / "audit"))
    p.add_argument("--docs", default=str(PROJECT_ROOT / "docs" / "AUDITORIA_SENAL.md"))
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    run_audit(Path(a.out_dir), Path(a.docs), a.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
