# Este archivo: cuenta y corrige todas las variantes probadas en la busqueda.
"""Contabilidad completa de multiplicidad sobre TODAS las variantes exploradas (Fase 3).

Une las corridas registradas (etapa 3: 930 experimentos con familias fijas; selección anidada por fold; hipótesis económicas de la Fase 4) y calcula:

* **Decisiones exploradas:** experimentos, folds, candidatas (puerta × sesión × umbral) en validation, las que tienen operaciones, las elegibles
  (≥ ``min_val_trades``), las aceptadas, los experimentos con operaciones OOS y con ≥ 100.
* **White Reality Check / Hansen SPA** sobre el resultado diario OOS de TODAS las variantes comparables (misma ventana OOS, mismo contrato de costes).
* **Número efectivo de pruebas** a partir de la correlación entre series OOS (ratio de participación de los autovalores y nº de clústeres) y
  **DSR** con el nº bruto y el efectivo.
* **Sensibilidad del IC bootstrap al tamaño de bloque** para las variantes con más operaciones.

No selecciona nada: solo mide cuánta evidencia queda después de descontar la búsqueda.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .advanced_metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from .alpha_data import PROJECT_ROOT, load_market, make_bar_folds
from .multiple_testing import block_bootstrap_ci, reality_check

BLOCKS = (1, 5, 10, 20, 40, 80)
MIN_VAL_TRADES = 30        # ActivationConfig.min_val_trades (puerta de elegibilidad de una candidata en validation)


def load_run(path: Path) -> dict[str, Any]:
    reg = pd.read_csv(path / "registry.csv")
    trades = pd.read_csv(path / "oos_trades.csv", parse_dates=["signal_time"]) if (path / "oos_trades.csv").exists() else pd.DataFrame(
        columns=["experiment_id", "fold", "signal_time", "direction", "r_net", "r_x1_5", "r_x2", "bars_held"])
    cand = pd.read_csv(path / "validation_candidates.csv", usecols=["experiment_id", "fold", "n", "mean", "lcb", "accepted"])
    return {"path": path, "registry": reg, "trades": trades, "cand": cand, "summary": json.loads((path / "summary.json").read_text(encoding="utf-8"))}


def decisions_table(runs: dict[str, dict[str, Any]], min_val: int = MIN_VAL_TRADES) -> pd.DataFrame:
    rows = []
    for name, r in runs.items():
        reg, cand = r["registry"], r["cand"]
        rows.append({"run": name, "experiments": len(reg), "validation_candidates": len(cand), "candidates_with_trades": int((cand["n"] > 0).sum()),
                     "candidates_eligible_n_ge_min": int((cand["n"] >= min_val).sum()), "candidates_accepted": int(cand["accepted"].sum()),
                     "experiments_with_accepted_fold": int((reg["val_folds_accepted"] > 0).sum()), "experiments_with_oos_trades": int((reg["oos_trades"] > 0).sum()),
                     "experiments_ge_100_oos_trades": int((reg["oos_trades"] >= 100).sum()), "validated_dev": int((reg["decision"] == "VALIDATED_DEV").sum()),
                     "best_oos_expectancy_r_ge100": float(reg.loc[reg["oos_trades"] >= 100, "oos_expectancy_r"].max()) if (reg["oos_trades"] >= 100).any() else np.nan})
    df = pd.DataFrame(rows)
    tot = {"run": "TOTAL"} | {c: df[c].sum() for c in df.columns if c not in ("run", "best_oos_expectancy_r_ge100")}
    tot["best_oos_expectancy_r_ge100"] = df["best_oos_expectancy_r_ge100"].max()
    return pd.concat([df, pd.DataFrame([tot])], ignore_index=True)


def oos_days(m) -> pd.DatetimeIndex:
    start = make_bar_folds(m.n_dev, 3, 4)[0].test[0]          # la ventana de test es independiente del horizonte
    return pd.DatetimeIndex(m.index[start:m.n_dev].normalize().unique())


def daily_matrix(runs: dict[str, dict[str, Any]], days: pd.DatetimeIndex, col: str = "r_net", extra: pd.DataFrame | None = None,
                 extra_n: dict[str, int] | None = None) -> tuple[np.ndarray, list[str]]:
    """Matriz (días × variantes) de R diario OOS; ``daily_matrix.n_trades`` (último cálculo) guarda el nº de operaciones de cada columna."""
    cols, ids, ntr = [], [], []
    for name, r in runs.items():
        t = r["trades"]
        reg = r["registry"]
        g = t.groupby(["experiment_id", t["signal_time"].dt.tz_convert("UTC").dt.normalize()])[col].sum() if len(t) else pd.Series(dtype=float)
        have = set(t["experiment_id"].unique()) if len(t) else set()
        n_by = dict(zip(reg["experiment_id"], reg["oos_trades"]))
        for eid in reg["experiment_id"]:
            if eid in have:
                s = g.loc[eid].reindex(days).fillna(0.0).to_numpy(float)
            else:
                s = np.zeros(len(days))
            cols.append(s)
            ids.append(f"{name}:{eid}")
            ntr.append(int(n_by[eid]))
    if extra is not None and len(extra):
        e = extra.copy()
        e.index = pd.DatetimeIndex(e.index).tz_convert("UTC") if pd.DatetimeIndex(e.index).tz is not None else pd.DatetimeIndex(e.index).tz_localize("UTC")
        e = e.reindex(days).fillna(0.0)
        for c in e.columns:
            cols.append(e[c].to_numpy(float))
            ids.append(f"hypotheses:{c}")
            ntr.append(int((extra_n or {}).get(c, 0)))
    daily_matrix.n_trades = np.array(ntr)          # type: ignore[attr-defined]
    return np.column_stack(cols), ids


def effective_trials(D: np.ndarray, corr_threshold: float = 0.5) -> dict[str, float]:
    """Nº efectivo de pruebas independientes entre las variantes que operaron: ratio de participación y clústeres de correlación."""
    live = np.nanstd(D, axis=0) > 0
    X = D[:, live]
    if X.shape[1] < 2:
        return {"n_total": int(D.shape[1]), "n_with_trades": int(live.sum()), "n_eff_participation": float(live.sum()), "n_eff_clusters": float(live.sum())}
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    dist = squareform(np.clip(1.0 - np.abs(C), 0, None), checks=False)
    clusters = int(fcluster(linkage(dist, "average"), t=1.0 - corr_threshold, criterion="distance").max())
    return {"n_total": int(D.shape[1]), "n_with_trades": int(live.sum()), "n_eff_participation": pr, "n_eff_clusters": float(clusters),
            "mean_abs_corr": float((np.abs(C).sum() - C.shape[0]) / (C.shape[0] * (C.shape[0] - 1)))}


def dsr_table(D: np.ndarray, ids: list[str], n_raw: int, n_eff: float, top: int = 10, n_trades: np.ndarray | None = None, min_trades: int = 100) -> pd.DataFrame:
    """Mejores variantes por Sharpe diario OOS entre las que tienen ≥ ``min_trades`` operaciones (con 2-5 operaciones el PSR/DSR no significa nada)."""
    live = np.flatnonzero(np.nanstd(D, axis=0) > 0)
    sr = np.array([D[:, j].mean() / D[:, j].std(ddof=1) for j in live])
    sr_std = float(np.nanstd(sr))                  # dispersión del Sharpe entre TODAS las pruebas con operaciones
    eligible = np.array([n_trades is None or n_trades[j] >= min_trades for j in live])
    live, sr = live[eligible], sr[eligible]
    order = live[np.argsort(-sr)][:top]
    rows = []
    for j in order:
        r = D[:, j]
        rows.append({"variant": ids[j], "n_trades": int(n_trades[j]) if n_trades is not None else -1, "oos_days": len(r), "daily_sharpe": float(r.mean() / r.std(ddof=1)), "mean_r_per_day": float(r.mean()),
                     "psr_vs_0": probabilistic_sharpe_ratio(r, 0.0), f"dsr_n={n_raw}": deflated_sharpe_ratio(r, int(n_raw), sr_std),
                     f"dsr_n_eff={n_eff:.0f}": deflated_sharpe_ratio(r, max(int(round(n_eff)), 2), sr_std)})
    return pd.DataFrame(rows).assign(trials_sr_std=sr_std)


def variants_table(D: np.ndarray, ids: list[str], n_trades: np.ndarray, n_eff: float) -> pd.DataFrame:
    """Una fila por variante: nº de operaciones, Sharpe diario, PSR y DSR con el nº efectivo de pruebas (usado por la validación PAPER)."""
    live = np.flatnonzero(np.nanstd(D, axis=0) > 0)
    sr_all = np.array([D[:, j].mean() / D[:, j].std(ddof=1) for j in live])
    sr_std = float(np.nanstd(sr_all))
    rows = []
    for j in range(D.shape[1]):
        r = D[:, j]
        if np.nanstd(r) == 0:
            rows.append({"variant": ids[j], "n_trades": int(n_trades[j]), "daily_sharpe": np.nan, "psr_vs_0": np.nan, "dsr_n_eff": np.nan})
            continue
        rows.append({"variant": ids[j], "n_trades": int(n_trades[j]), "daily_sharpe": float(r.mean() / r.std(ddof=1)), "psr_vs_0": probabilistic_sharpe_ratio(r, 0.0),
                     "dsr_n_eff": deflated_sharpe_ratio(r, max(int(round(n_eff)), 2), sr_std)})
    return pd.DataFrame(rows)


def block_sensitivity(runs: dict[str, dict[str, Any]], top: int = 5) -> pd.DataFrame:
    rows = []
    cands = []
    for name, r in runs.items():
        reg = r["registry"]
        for e in reg[reg["oos_trades"] >= 100].sort_values("oos_expectancy_r", ascending=False).head(top).to_dict("records"):
            cands.append((name, e["experiment_id"], r["trades"]))
    cands = sorted(cands, key=lambda c: -float(c[2].loc[c[2].experiment_id == c[1], "r_net"].mean()))[:top]
    for name, eid, t in cands:
        x = t[t.experiment_id == eid].sort_values("signal_time")["r_net"].to_numpy(float)
        for b in BLOCKS:
            lo, hi = block_bootstrap_ci(x, 0.95, 2000, float(b), seed=7)
            rows.append({"variant": f"{name}:{eid}", "n_trades": len(x), "mean_r": float(x.mean()), "mean_block_trades": b, "ci95_lo": lo, "ci95_hi": hi, "lcb_positive": bool(lo > 0)})
    return pd.DataFrame(rows)


def run(out_dir: Path, run_paths: dict[str, Path], extra_daily: Path | None = None, n_boot: int = 2000) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = load_market()
    days = oos_days(m)
    runs = {k: load_run(p) for k, p in run_paths.items()}
    extra = pd.read_csv(extra_daily, index_col=0, parse_dates=True) if extra_daily and extra_daily.exists() else None
    extra_n = None
    if extra is not None and (extra_daily.parent / "results.csv").exists():
        hr = pd.read_csv(extra_daily.parent / "results.csv")
        extra_n = dict(zip(hr["experiment_id"], hr["conf_n"].fillna(0).astype(int)))
    dec = decisions_table(runs)
    D, ids = daily_matrix(runs, days, "r_net", extra, extra_n)
    n_trades = daily_matrix.n_trades                # type: ignore[attr-defined]
    rc = reality_check(D, n_boot=n_boot, mean_block=10.0, seed=7)
    rc_b = {b: reality_check(D, n_boot=min(n_boot, 1000), mean_block=float(b), seed=7) for b in (5, 20, 40)}
    D15, _ = daily_matrix(runs, days, "r_x1_5", None)          # solo experimentos (las hipótesis traen su propio ×1.5)
    rc15 = reality_check(D15, n_boot=min(n_boot, 1000), mean_block=10.0, seed=7)
    eff = effective_trials(D)
    n_raw = int(D.shape[1])
    sens = block_sensitivity(runs)
    dsr = dsr_table(D, ids, n_raw, eff["n_eff_participation"], n_trades=n_trades)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants_table(D, ids, n_trades, eff["n_eff_participation"]).to_csv(out_dir / "variants_oos.csv", index=False)
    dec.to_csv(out_dir / "decisions_explored.csv", index=False)
    dsr.to_csv(out_dir / "dsr_top.csv", index=False)
    sens.to_csv(out_dir / "block_size_sensitivity.csv", index=False)
    res = {"run_id": out_dir.name, "runs": {k: str(p) for k, p in run_paths.items()}, "oos_days": int(len(days)), "variants_total": n_raw, "reality_check": rc,
           "reality_check_by_block": {str(b): v for b, v in rc_b.items()}, "reality_check_cost_x1_5": rc15, "effective_trials": eff,
           "extra_variants": 0 if extra is None else int(extra.shape[1]), "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "MULTIPLICITY_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    write_markdown(res, dec, dsr, sens, PROJECT_ROOT / "docs" / "AUDITORIA_MULTIPLICIDAD.md")
    return res


def _md(df: pd.DataFrame, nd: int = 4) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v).replace("|", "¦")            # los ids de experimento contienen «|» y romperían la tabla
    cols = list(df.columns)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(res, dec, dsr, sens, path: Path) -> None:
    rc, eff = res["reality_check"], res["effective_trials"]
    L = ["# Multiplicidad completa de la búsqueda", "",
         f"> Generado por `python -m ml_trading_pipeline.multiplicity_report` (corrida `{res['run_id']}`). Une: {', '.join(res['runs'])}"
         + (f" + {res['extra_variants']} variantes de hipótesis económicas" if res["extra_variants"] else "") + ".", "",
         "## 1. Decisiones exploradas", "", _md(dec), "",
         "*Experimento* = target × modelo × barrera × familia de variables; *candidata* = puerta de stop × sesión × umbral de edge evaluada en validation de cada fold. "
         "Solo las candidatas aceptadas en validation generan operaciones OOS.", "",
         "## 2. Reality Check y SPA sobre todas las variantes comparables", "",
         f"* Variantes: {res['variants_total']} (con operaciones OOS: {eff['n_with_trades']}); ventana OOS común: {res['oos_days']} días.",
         f"* **White RC p = {rc['rc_p']:.3f}**, **Hansen SPA p = {rc['spa_p']:.3f}** (bloque medio 10 días, {rc.get('n_boot')} réplicas); mejor media diaria {rc.get('best_mean', float('nan')):.4f} R/día, t = {rc.get('best_t', float('nan')):.2f}.",
         "* Sensibilidad al bloque: " + "; ".join(f"{b} d → RC {v['rc_p']:.3f} / SPA {v['spa_p']:.3f}" for b, v in res["reality_check_by_block"].items()) + ".",
         f"* Con costes ×1.5 (solo experimentos): RC p = {res['reality_check_cost_x1_5']['rc_p']:.3f}, SPA p = {res['reality_check_cost_x1_5']['spa_p']:.3f}.", "",
         "## 3. Número efectivo de pruebas", "",
         f"Brutas {eff['n_total']} · con operaciones {eff['n_with_trades']} · **efectivas por ratio de participación {eff['n_eff_participation']:.1f}** · clústeres (|ρ| > 0.5) {eff['n_eff_clusters']:.0f} "
         f"· |ρ| medio {eff.get('mean_abs_corr', float('nan')):.3f}. Las variantes comparten operaciones (mismas barras, familias solapadas), por lo que el nº efectivo es mucho menor que el bruto; "
         "se reportan **ambos** DSR para que ninguna conclusión dependa de cuál se elija.", "",
         "## 4. DSR de las mejores variantes (Sharpe diario OOS)", "", _md(dsr), "",
         "## 5. Sensibilidad del IC bootstrap al tamaño de bloque (por operación)", "", _md(sens), "",
         "Un resultado que solo es significativo con bloques pequeños no es evidencia: depende de ignorar la autocorrelación.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage3", default=None, help="carpeta de la corrida de etapa 3 (por defecto, la fijada en reports/ALPHA_STAGE3.json)")
    ap.add_argument("--nested", default=None, help="carpeta de la corrida anidada (por defecto, reports/ALPHA_NESTED_LATEST.json)")
    ap.add_argument("--extra-daily", default=None, help="CSV de resultado diario OOS de las hipótesis (fecha × variante)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    rep = PROJECT_ROOT / "reports"
    def pointer(name: str) -> Path | None:
        p = rep / name
        return Path(json.loads(p.read_text(encoding="utf-8"))["path"]) if p.exists() else None
    paths: dict[str, Path] = {}
    s3 = Path(a.stage3) if a.stage3 else (rep / "alpha" / "20261108T040409Z")
    paths["etapa3_familias_fijas"] = s3
    nested = Path(a.nested) if a.nested else pointer("ALPHA_NESTED_LATEST.json")
    if nested is not None:
        paths["seleccion_anidada"] = nested if nested.is_absolute() else PROJECT_ROOT / nested
    extra = Path(a.extra_daily) if a.extra_daily else None
    if extra is None and (rep / "HYPOTHESES_LATEST.json").exists():
        extra = Path(json.loads((rep / "HYPOTHESES_LATEST.json").read_text(encoding="utf-8"))["path"]) / "oos_daily_r.csv"
    out = Path(a.out_dir) if a.out_dir else rep / "multiplicity" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    res = run(out, paths, extra)
    print(json.dumps({k: res[k] for k in ("run_id", "variants_total", "reality_check", "effective_trials")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
