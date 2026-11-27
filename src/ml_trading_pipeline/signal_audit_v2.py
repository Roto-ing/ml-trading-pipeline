# Este archivo: segunda revision de senal: direccion, momento y riesgo.
"""Auditoría de señal v2: ¿hay señal de DIRECCIÓN, de CUÁNDO (actividad) o de RIESGO (volatilidad) en EUR/USD M15? (Fase 4a)

Separa tres preguntas que los resultados de la etapa 3 mezclaban (un R neto unilateral hereda la volatilidad: ATR alto ⇒ coste en R bajo):

* **Dirección:** signo del retorno futuro en ATR (``h`` ∈ {4, 8, 16} barras desde el Open siguiente), independiente del coste.
* **Cuándo:** magnitud |retorno futuro| / ATR (¿habrá movimiento?).
* **Riesgo:** rango medio de las próximas ``h`` barras / ATR (volatilidad realizada futura).

Protocolo: el modelo se entrena SOLO con el train del descubrimiento (primera mitad del desarrollo), la calibración se ajusta con la validación y se mide en
(a) validación y (b) la ventana OOS del desarrollo. **El holdout sellado no se lee.** Importancia por permutación en bloques temporales; contribuciones TreeSHAP
(LightGBM ``pred_contrib``) solo como diagnóstico, nunca para seleccionar variables.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .alpha_data import PROJECT_ROOT, Market, load_market, make_bar_folds
from .alpha_features import FAMILIES_ALL, family_of
from .execution_parity_audit import PIP, dev_market
from .signal_audit import maxT_null

HORIZONS = (4, 8, 16)
BLOCK = 96
SEED = 7
COST_PIPS = 1.5
LGB = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
           reg_lambda=5.0, random_state=SEED, n_jobs=4, verbose=-1)


def targets(m: Market, h: int) -> pd.DataFrame:
    o, hi, lo, c = (m.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = m.feats["atr"].to_numpy(float)
    n = m.n
    ret = np.full(n, np.nan)
    ret[: n - h] = (c[h:] - o[1: n - h + 1]) / atr[: n - h]
    rng = (hi - lo) / atr
    risk = np.full(n, np.nan)
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(rng))]
    # rango medio de las barras t+1..t+h (vectorizado con sumas acumuladas)
    idx = np.arange(n - h - 1)
    risk[idx] = (cs[idx + h + 1] - cs[idx + 1]) / h
    t = pd.DataFrame({"ret_atr": ret, "move": np.abs(ret), "risk": risk}, index=m.index)
    t["dir_up"] = np.where(np.isfinite(ret), (ret > 0).astype(float), np.nan)
    t.loc[ret == 0, "dir_up"] = np.nan
    return t


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((k == b).mean() * abs(y[k == b].mean() - p[k == b].mean()) for b in range(bins) if (k == b).any()))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return pd.DataFrame([{"bin": b, "n": int((k == b).sum()), "mean_pred": float(p[k == b].mean()), "frac_pos": float(y[k == b].mean())} for b in range(bins) if (k == b).any()])


def block_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 300, seed: int = SEED) -> tuple[float, float]:
    """IC95 % del AUC con bootstrap por bloques de 96 barras (1 día): respeta la autocorrelación de la señal y de la etiqueta."""
    rng = np.random.default_rng(seed)
    nb = max(len(y) // BLOCK, 1)
    out = []
    for _ in range(n_boot):
        ids = rng.integers(0, nb, nb)
        sel = np.concatenate([np.arange(i * BLOCK, min((i + 1) * BLOCK, len(y))) for i in ids])
        if np.unique(y[sel]).size > 1:
            out.append(roc_auc_score(y[sel], p[sel]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def monthly_auc(y: np.ndarray, p: np.ndarray, idx: pd.DatetimeIndex, min_n: int = 300) -> pd.DataFrame:
    months = idx.strftime("%Y-%m")
    rows = []
    for mth in pd.unique(months):
        s = months == mth
        if s.sum() >= min_n and np.unique(y[s]).size > 1:
            rows.append({"month": mth, "n": int(s.sum()), "auc": float(roc_auc_score(y[s], p[s]))})
    return pd.DataFrame(rows)


def block_permute_family(X: np.ndarray, cols: list[str], family: str, rng: np.random.Generator) -> np.ndarray:
    """Permuta en bloques temporales (96 barras) las columnas de una familia a la vez: rompe la relación con el objetivo sin romper la autocorrelación interna."""
    Xp = X.copy()
    idx = [i for i, c in enumerate(cols) if family_of(c) == family]
    n = len(X)
    starts = np.arange(0, n, BLOCK)
    order = rng.permutation(len(starts))
    perm = np.concatenate([np.arange(starts[i], min(starts[i] + BLOCK, n)) for i in order])
    Xp[:, idx] = X[perm][:, idx]
    return Xp


def run(out_dir: Path, quick: bool = False) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    m = dev_market(load_market())
    rng = np.random.default_rng(SEED)
    f = make_bar_folds(m.n_dev, 3, 4)
    oos_start = f[0].test[0]
    gap = 26
    d_end = oos_start - gap
    tr_end = int(0.70 * d_end) - gap
    seg = {"train": (0, tr_end), "val": (int(0.70 * d_end), d_end), "conf": (oos_start, m.n_dev)}
    cols = [c for c in m.feats.columns if c not in ("atr", "atr_volatility_ratio")]
    X = m.feats[cols].to_numpy(np.float64)
    fam = {c: family_of(c) for c in cols}
    stride = 3 if quick else 2
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"segments": {k: [str(m.index[a]), str(m.index[b - 1])] for k, (a, b) in seg.items()}, "holdout_rows_read": 0, "models": {}}
    rel_rows, month_rows, ls_rows, reg_rows, perm_rows, shap_rows, screen_rows, abl_rows = [], [], [], [], [], [], [], []
    res["cross_asset_alignment"] = cross_alignment(m)

    def sl(name: str, T: pd.DataFrame, key: str):
        a, b = seg[name]
        y = T[key].to_numpy(float)[a:b]
        ok = np.isfinite(y) & np.isfinite(X[a:b]).sum(axis=1).astype(bool)
        return np.arange(a, b)[ok], y[ok]

    for h in HORIZONS[:1] if quick else HORIZONS:
        T = targets(m, h)
        # --- cribado univariante con nulo max-|IC| por bloques (solo descubrimiento) ---------------------------------------------
        a, b = 0, d_end
        F = m.feats[cols].iloc[a:b]
        for tg in ("ret_atr", "move", "risk"):
            nul = maxT_null(F, T[tg].to_numpy(float)[a:b], rng, 80 if quick else 200)
            ic = {c: float(stats.spearmanr(F[c].to_numpy(float)[np.isfinite(F[c].to_numpy(float)) & np.isfinite(T[tg].to_numpy(float)[a:b])],
                                           T[tg].to_numpy(float)[a:b][np.isfinite(F[c].to_numpy(float)) & np.isfinite(T[tg].to_numpy(float)[a:b])])[0]) for c in cols}
            top = max(ic, key=lambda k: abs(ic[k]))
            screen_rows.append({"h": h, "target": tg, "max_abs_ic": abs(ic[top]), "top_feature": top, "null_p95": nul["null_p95"], "null_p99": nul["null_p99"], "p_value": nul["p_value"],
                                "exceeds_null95": bool(abs(ic[top]) > nul["null_p95"]), "n_rows": nul["n_rows"]})
        # --- modelos ----------------------------------------------------------------------------------------------------
        ia, ya = sl("train", T, "dir_up")
        iv, yv = sl("val", T, "dir_up")
        ic_, yc = sl("conf", T, "dir_up")
        clf = lgb.LGBMClassifier(**LGB).fit(X[ia][::stride], ya[::stride])
        pv, pc = clf.predict_proba(X[iv])[:, 1], clf.predict_proba(X[ic_])[:, 1]
        platt = LogisticRegression(C=1e6).fit(np.log(pv / (1 - pv)).reshape(-1, 1), yv)
        pcc = platt.predict_proba(np.log(pc / (1 - pc)).reshape(-1, 1))[:, 1]
        base = float(ya.mean())
        for name, y, p, pcal, ix in (("val", yv, pv, None, iv), ("conf", yc, pc, pcc, ic_)):
            lo, hi = block_auc_ci(y, p)
            ma = monthly_auc(y, p, m.index[ix])
            row = {"h": h, "window": name, "n": len(y), "base_rate": float(y.mean()), "auc": float(roc_auc_score(y, p)), "auc_ci_lo": lo, "auc_ci_hi": hi,
                   "pr_auc": float(average_precision_score(y, p)), "pr_auc_base": float(y.mean()), "ece_raw": ece(y, p),
                   "brier_skill_vs_train_rate": float(1 - np.mean((p - y) ** 2) / np.mean((base - y) ** 2)), "months": len(ma), "months_auc_gt_0_5": float((ma.auc > 0.5).mean()) if len(ma) else np.nan,
                   "month_auc_mean": float(ma.auc.mean()) if len(ma) else np.nan, "ic_spearman": float(stats.spearmanr(p, T["ret_atr"].to_numpy(float)[ix])[0])}
            if pcal is not None:
                row["ece_platt_on_val"] = ece(y, pcal)
                rel_rows.append(reliability(y, pcal).assign(h=h, window=name))
            month_rows.append(ma.assign(h=h, window=name))
            res["models"][f"dir_h{h}_{name}"] = row
            # LONG vs SHORT: decil superior/inferior de P(sube)
            r = T["ret_atr"].to_numpy(float)[ix] * m.feats["atr"].to_numpy(float)[ix] / PIP
            q10, q90 = np.quantile(p, [0.1, 0.9])
            from .multiple_testing import block_bootstrap_ci
            lci = block_bootstrap_ci(r[p >= q90] - COST_PIPS, 0.95, 1000, float(BLOCK), SEED)
            sci = block_bootstrap_ci(-r[p <= q10] - COST_PIPS, 0.95, 1000, float(BLOCK), SEED)
            ls_rows.append({"long_net_ci_lo": lci[0], "long_net_ci_hi": lci[1], "short_net_ci_lo": sci[0], "short_net_ci_hi": sci[1],"h": h, "window": name, "all_bars_mean_pips": float(r.mean()), "long_excess_vs_all_pips": float(r[p >= q90].mean() - r.mean()),
                            "long_top_decile_mean_pips": float(r[p >= q90].mean()), "short_bottom_decile_mean_pips": float(-r[p <= q10].mean()),
                            "long_net_pips_after_1_5": float(r[p >= q90].mean() - COST_PIPS), "short_net_pips_after_1_5": float(-r[p <= q10].mean() - COST_PIPS),
                            "n_top": int((p >= q90).sum()), "n_bottom": int((p <= q10).sum())})
        # regímenes (confirmación): volatilidad y sesión
        atr_c = m.feats["atr"].to_numpy(float)[ic_]
        q1, q2 = np.nanquantile(m.feats["atr"].to_numpy(float)[:d_end], [1 / 3, 2 / 3])
        hours = m.index.hour.to_numpy()[ic_]
        for label, mask in (("vol_baja", atr_c <= q1), ("vol_media", (atr_c > q1) & (atr_c <= q2)), ("vol_alta", atr_c > q2), ("asia", hours < 7), ("londres", (hours >= 7) & (hours < 12)),
                            ("ny", (hours >= 12) & (hours < 16)), ("tarde", hours >= 16)):
            if mask.sum() > 500 and np.unique(yc[mask]).size > 1:
                reg_rows.append({"h": h, "regime": label, "n": int(mask.sum()), "auc": float(roc_auc_score(yc[mask], pc[mask]))})
        # --- importancia por permutación en bloques (dirección, validación) y TreeSHAP diagnóstico (solo h=8) ------------------------
        if h == 8:
            Xv, auc0 = X[iv], roc_auc_score(yv, pv)
            for fm in FAMILIES_ALL:
                drops = [auc0 - roc_auc_score(yv, clf.predict_proba(block_permute_family(Xv, cols, fm, rng))[:, 1]) for _ in range(3 if quick else 6)]
                perm_rows.append({"family": fm, "auc_drop_mean": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))})
            # ablación por familias: ¿de dónde sale el AUC de la ventana OOS? (descarta que una sola familia, p. ej. cross, lo explique)
            for label, keep in (("todas", set(FAMILIES_ALL)), ("sin_cross", set(FAMILIES_ALL) - {"cross"}), ("solo_cross", {"cross"}), ("solo_trend", {"trend"}),
                                ("solo_ret", {"ret"}), ("solo_session", {"session"}), ("solo_vol", {"vol"}), ("solo_levels", {"levels"})):
                ci = [i for i, c in enumerate(cols) if fam[c] in keep]
                mdl = lgb.LGBMClassifier(**LGB).fit(X[ia][::stride][:, ci], ya[::stride])
                pa = mdl.predict_proba(X[ic_][:, ci])[:, 1]
                lo_a, hi_a = block_auc_ci(yc, pa, 150)
                abl_rows.append({"set": label, "n_features": len(ci), "auc_val": float(roc_auc_score(yv, mdl.predict_proba(X[iv][:, ci])[:, 1])), "auc_conf": float(roc_auc_score(yc, pa)),
                                 "auc_conf_ci_lo": lo_a, "auc_conf_ci_hi": hi_a})
            contrib = clf.booster_.predict(Xv[:: 3], pred_contrib=True)[:, :-1]
            msh = np.abs(contrib).mean(axis=0)
            for j in np.argsort(-msh)[:15]:
                shap_rows.append({"feature": cols[j], "family": fam[cols[j]], "mean_abs_shap": float(msh[j])})
        # --- cuándo / riesgo ------------------------------------------------------------------------------------------------
        for tg, kind in (("move", "clf"), ("risk", "reg")):
            ia2, ya2 = sl("train", T, tg)
            iv2, yv2 = sl("val", T, tg)
            ic2, yc2 = sl("conf", T, tg)
            if kind == "clf":
                med = float(np.median(ya2))
                mdl = lgb.LGBMClassifier(**LGB).fit(X[ia2][::stride], (ya2[::stride] > med).astype(int))
                for name, ix, y in (("val", iv2, yv2), ("conf", ic2, yc2)):
                    p = mdl.predict_proba(X[ix])[:, 1]
                    lo, hi = block_auc_ci((y > med).astype(int), p)
                    res["models"][f"move_h{h}_{name}"] = {"h": h, "window": name, "n": len(y), "auc_big_move": float(roc_auc_score((y > med).astype(int), p)), "auc_ci_lo": lo, "auc_ci_hi": hi}
            else:
                mdl = lgb.LGBMRegressor(**LGB).fit(X[ia2][::stride], np.log(ya2[::stride] + 1e-6))
                for name, ix, y in (("val", iv2, yv2), ("conf", ic2, yc2)):
                    p = mdl.predict(X[ix])
                    res["models"][f"risk_h{h}_{name}"] = {"h": h, "window": name, "n": len(y), "spearman": float(stats.spearmanr(p, y)[0]),
                                                           "r2_log": float(1 - np.mean((np.log(y + 1e-6) - p) ** 2) / np.var(np.log(y + 1e-6)))}
        print(f"[{time.perf_counter() - t0:.0f}s] horizonte {h} listo", flush=True)

    screen = pd.DataFrame(screen_rows)
    pd.concat(rel_rows).to_csv(out_dir / "reliability_conf.csv", index=False)
    pd.concat(month_rows).to_csv(out_dir / "monthly_auc.csv", index=False)
    pd.DataFrame(ls_rows).to_csv(out_dir / "long_short_deciles.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(out_dir / "regime_auc.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(out_dir / "permutation_importance_dir_h8.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(out_dir / "treeshap_dir_h8.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(out_dir / "ablation_by_family_dir_h8.csv", index=False)
    screen.to_csv(out_dir / "univariate_screen.csv", index=False)
    res["verdict"] = verdict(res, screen, pd.DataFrame(ls_rows))
    res["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    res["run_id"] = out_dir.name
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "SIGNAL_V2_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    write_markdown(res, screen, pd.DataFrame(ls_rows), pd.DataFrame(reg_rows), pd.DataFrame(perm_rows), pd.DataFrame(shap_rows), pd.concat(month_rows),
                   PROJECT_ROOT / "docs" / "AUDITORIA_SENAL_V2.md", pd.DataFrame(abl_rows))
    return res


def cross_alignment(m: Market) -> dict[str, dict[str, float]]:
    """Correlación retorno EUR[t] vs retorno del otro activo[t+k]: el pico debe estar en k = 0; si no, los relojes no coinciden (fuga o retraso)."""
    from .alpha_data import RAW_DIR
    from .data_sources import load_utc

    re = np.log(m.data["Close"]).diff()
    out: dict[str, dict[str, float]] = {}
    for alias, fname in (("dxy", "dxy_m15_mt5.csv"), ("gbpusd", "gbpusd_m15_mt5.csv"), ("usdjpy", "usdjpy_m15_mt5.csv")):
        ro = np.log(load_utc(RAW_DIR / fname)["Close"].reindex(m.data.index)).diff()
        out[alias] = {str(k): float(re.corr(ro.shift(-k))) for k in (-2, -1, 0, 1, 2)}
    return out


def verdict(res: dict[str, Any], screen: pd.DataFrame, ls: pd.DataFrame) -> dict[str, Any]:
    """Reglas fijadas a priori (no se ajustan tras ver resultados)."""
    out: dict[str, Any] = {}
    dirs = {k: v for k, v in res["models"].items() if k.startswith("dir_") and k.endswith("_conf")}
    vals = {k.replace("_conf", "_val"): res["models"][k.replace("_conf", "_val")] for k in dirs}
    ok = []
    for k, v in dirs.items():
        h = v["h"]
        lsr = ls[(ls.h == h) & (ls.window == "conf")].iloc[0]
        good = bool(v["auc_ci_lo"] > 0.5 and vals[k.replace("_conf", "_val")]["auc_ci_lo"] > 0.5 and v["months_auc_gt_0_5"] >= 0.6
                    and max(lsr["long_net_pips_after_1_5"], lsr["short_net_pips_after_1_5"]) > 0)
        ok.append(good)
        out[f"direction_h{h}"] = {"auc_conf": v["auc"], "auc_conf_ci": [v["auc_ci_lo"], v["auc_ci_hi"]], "auc_val_ci_lo": vals[k.replace("_conf", "_val")]["auc_ci_lo"],
                                  "months_auc_gt_0_5": v["months_auc_gt_0_5"], "best_decile_net_pips": float(max(lsr["long_net_pips_after_1_5"], lsr["short_net_pips_after_1_5"])), "has_signal": good}
    out["direction"] = bool(any(ok))
    mv = [v for k, v in res["models"].items() if k.startswith("move_") and k.endswith("_conf")]
    out["timing"] = bool(any(v["auc_ci_lo"] > 0.55 for v in mv))
    out["timing_best_auc"] = max((v["auc_big_move"] for v in mv), default=float("nan"))
    rk = [v for k, v in res["models"].items() if k.startswith("risk_") and k.endswith("_conf")]
    out["risk"] = bool(any(v["spearman"] > 0.3 for v in rk))
    out["risk_best_spearman"] = max((v["spearman"] for v in rk), default=float("nan"))
    out["screen_direction_exceeds_null"] = bool(screen[(screen.target == "ret_atr")]["exceeds_null95"].any())
    out["summary"] = ("señal de DIRECCIÓN: " + ("sí" if out["direction"] else "no") + " · señal de TIMING/actividad: " + ("sí" if out["timing"] else "no") +
                      " · señal de RIESGO/volatilidad: " + ("sí" if out["risk"] else "no"))
    return out


def _md(df: pd.DataFrame, nd: int = 4) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v)
    cols = list(df.columns)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(res, screen, ls, reg, perm, shap, months, path: Path, abl: pd.DataFrame | None = None) -> None:
    v = res["verdict"]
    mod = pd.DataFrame([x for k, x in res["models"].items() if k.startswith("dir_")])
    mv = pd.DataFrame([x for k, x in res["models"].items() if k.startswith("move_")])
    rk = pd.DataFrame([x for k, x in res["models"].items() if k.startswith("risk_")])
    L = ["# Auditoría de señal v2 — dirección, timing y riesgo (EUR/USD M15)", "",
         f"> Generado por `python -m ml_trading_pipeline.signal_audit_v2` (corrida `{res['run_id']}`). Train {res['segments']['train'][0]} → {res['segments']['train'][1]}; "
         f"validación {res['segments']['val'][0]} → {res['segments']['val'][1]}; ventana OOS del desarrollo {res['segments']['conf'][0]} → {res['segments']['conf'][1]}. Holdout sellado: 0 filas leídas.", "",
         "## 1. Veredicto (reglas fijadas a priori)", "", f"**{v['summary']}**", "",
         "* Dirección = AUC del signo del retorno futuro con IC95 % por bloques > 0.5 **en validación y en la ventana OOS**, ≥ 60 % de los meses con AUC > 0.5 y el mejor decil rentable tras 1.5 pip de coste.",
         "* Timing = AUC (IC95 % inferior) > 0.55 para «movimiento mayor que la mediana». Riesgo = Spearman > 0.3 con el rango realizado futuro.",
         f"* Cribado univariante (140 variables, nulo max-|IC| por permutación de bloques): ¿alguna variable supera el nulo 95 % para la dirección? **{'sí' if v['screen_direction_exceeds_null'] else 'no'}**.", "",
         "## 2. Cribado univariante con nulo", "", _md(screen), "",
         "## 3. Dirección: AUC, PR-AUC, calibración y estabilidad mensual", "",
         _md(mod[["h", "window", "n", "base_rate", "auc", "auc_ci_lo", "auc_ci_hi", "pr_auc", "pr_auc_base", "ece_raw", "brier_skill_vs_train_rate", "months", "months_auc_gt_0_5", "month_auc_mean", "ic_spearman"]]), "",
         "Un AUC cuyo IC95 % incluye 0.5, una PR-AUC igual a la tasa base y un Brier skill ≤ 0 indican ausencia de señal direccional explotable.", "",
         "## 4. LONG frente a SHORT (deciles extremos de P(sube))", "", _md(ls), "",
         "Pips netos tras 1.5 pip de coste de ida y vuelta, sin barreras: es el techo de una señal puramente direccional a horizonte fijo.", "",
         "## 5. Estabilidad por régimen (AUC en la ventana OOS)", "", _md(reg), "",
         "## 6. Cuándo y riesgo (separados de la dirección)", "", _md(mv), "", _md(rk), "",
         "## 7. Importancia por permutación en bloques (dirección h=8, validación)", "", _md(perm), "",
         "## 8. TreeSHAP (solo diagnóstico, nunca para seleccionar)", "", _md(shap), "",
         "## 8b. Ablación por familias (dirección h=8) y alineación temporal de los activos cruzados", "", _md(abl) if abl is not None and len(abl) else "", "",
         "Correlación del retorno de EUR/USD[t] con el retorno del otro activo[t+k] (el pico debe estar en k = 0; un pico en k ≠ 0 delataría relojes desalineados y fuga de futuro):", "",
         _md(pd.DataFrame(res["cross_asset_alignment"]).T.reset_index().rename(columns={"index": "activo"})), "",
         "## 9. Interpretación", "",
         "**Hallazgo a vigilar (no es una estrategia):** en la ventana OOS el AUC direccional es ≈ 0.52–0.53 con IC95 % por encima de 0.5 y 17–20 de 20 meses por encima de 0.5, "
         "pero (i) en validación el IC incluye 0.5, (ii) el Brier skill es negativo (probabilidades mal calibradas), (iii) la ablación muestra que la hora/día de la semana por sí solos ya dan AUC ≈ 0.52 "
         "(estacionalidad intradía, la misma que `rule-hour_bias` ya probó sin superar costes), (iv) tras 1.5 pip de coste solo el decil LONG a h = 16 es positivo (exceso sobre la deriva ≈ 1.9 pip brutos; "
         "los IC95 % por bloques están en las columnas `long_net_ci_*` y deben leerse junto con que las señales de decil están muy autocorrelacionadas: pocas operaciones independientes). "
         "No cumple la regla fijada a priori. Como la ventana OOS ya se ha visto, **cualquier seguimiento debe validarse con datos no vistos** (barras posteriores a 2026-11-06 en paper, o el holdout sellado abierto una sola vez con una regla congelada, decisión del usuario).", "",
         "La volatilidad futura es predecible (agrupamiento de volatilidad), lo que explica los IC «fuertes» frente al R neto unilateral de la etapa 3: ATR alto ⇒ stop en pips mayor ⇒ coste en R menor. "
         "Eso es una señal de **riesgo/cuándo**, no de dirección, y por sí sola no genera expectativa positiva porque el contrato es simétrico en la dirección y el coste siempre resta.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "signal_v2" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    r = run(out, a.quick)
    print(json.dumps({"run_id": r["run_id"], "verdict": r["verdict"]["summary"], "runtime_seconds": r["runtime_seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
