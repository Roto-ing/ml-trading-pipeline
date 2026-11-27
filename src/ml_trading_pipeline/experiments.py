# Este archivo: corre los 24 experimentos pre-registrados con un holdout sellado.
"""Registro reproducible de experimentos con holdout final sellado.

Protocolo (fijado antes de ver resultados; ver ``HYPOTHESES``):

1. El histórico se divide por tiempo en **desarrollo** (primer 80 % de las velas) y **holdout final** (último 20 %).
   Entre ambos se aplica un embargo de ``max_holding_bars`` velas. El holdout no se toca durante el tuning.
2. Cada experimento = (horizonte, TP/SL, ¿features cross-asset?). Se ejecuta un walk-forward expansivo **solo dentro
   del desarrollo**; en cada fold, modelo, calibrador, umbral y sesión se eligen únicamente con ``validation``.
3. La selección entre experimentos usa **solo evidencia de validation** (folds con umbral aceptado y mejor límite
   inferior bootstrap observado). Las métricas de los tramos *test* del desarrollo se registran como
   informativas y no intervienen en la elección.
4. El experimento elegido se evalúa **una sola vez** en el holdout con umbral y sesión congelados. ``VALIDATED``
   exige (a) los criterios OOS agregados del desarrollo y (b) confirmación en el holdout (expectativa neta > 0,
   límite inferior > 0, PF > 1, expectativa > 0 con costes ×1.5).
5. Todo (hash de configuración, hashes de datos, periodos, métricas, decisión) queda en el registro.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PipelineConfig, SessionConfig
from .data import OHLCVDataLoader
from .data_sources import MANIFEST_PATH, RAW_DIR, file_sha256, load_utc
from .exogenous import add_cross_asset
from .features import FeatureEngineer
from .parallel.executor import parallel_map
from .simulation import simulate
from .strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED
from .strategy_validation import bootstrap_ci, evaluate_activation, expectancy_lower_bound, trade_stats
from .walkforward import (
    WalkForwardConfig, ResearchDataset, _positive_proba, build_auto, dump_shared, init_shared, make_folds,
    prepare_dataset, run_fold,
)
from .metrics import infer_periods_per_year

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEV_FRACTION = 0.80
VARIANTS = ("base_rate", "logreg", "baseline")
HORIZONS = (3, 5, 8, 12)
REWARD_RISK = ((1.0, 1.0), (1.5, 1.0), (2.0, 1.0))
CROSS_PAIRS = {"gbpusd": "gbpusd_m15_mt5.csv", "usdjpy": "usdjpy_m15_mt5.csv", "dxy": "dxy_m15_mt5.csv"}
PRIMARY_FILE = "eurusd_m15_mt5.csv"

HYPOTHESES = {
    "H1_horizon": "Con horizontes de 3-12 velas M15 hay más tiempo para que el TP se alcance antes del cierre por tiempo; "
                  "se espera mejor payoff bruto, pero también más exposición a ruido. Se mide neto de costes.",
    "H2_reward_risk": "Un TP:SL de 1:1 sube la tasa de acierto, 2:1 la baja; el coste fijo (≈0.12 R) pesa menos con stops anchos. "
                      "Solo se admiten relaciones económicamente plausibles (1:1, 1.5:1, 2:1).",
    "H3_cross_asset": "El contexto USD (DXY, GBP/USD, USD/JPY, ya cerrados) aporta información causal que mejora la discriminación "
                      "del meta-modelo frente a usar solo EUR/USD. Se acepta únicamente si mejora validation y supera baselines.",
    "H0_null": "No existe edge neto con esta formulación; el sistema debe abstenerse (resultado válido).",
}


@dataclass(frozen=True)
class ExperimentSpec:
    horizon: int
    tp: float
    sl: float
    cross: bool
    timeframe: str = "M15"

    @property
    def exp_id(self) -> str:
        return f"{self.timeframe}_h{self.horizon}_tp{self.tp:g}_sl{self.sl:g}_{'cross' if self.cross else 'base'}"


def build_grid(horizons=HORIZONS, reward_risk=REWARD_RISK, cross=(False, True)) -> list[ExperimentSpec]:
    return [ExperimentSpec(h, tp, sl, c) for h, (tp, sl), c in itertools.product(horizons, reward_risk, cross)]


def config_for(spec: ExperimentSpec, base: PipelineConfig | None = None) -> PipelineConfig:
    cfg = base or PipelineConfig()
    cfg.trade = dataclasses.replace(cfg.trade, max_holding_bars=spec.horizon, tp_atr_mult=spec.tp, sl_atr_mult=spec.sl)
    return cfg


def _canonical(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _canonical(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def config_hash(spec: ExperimentSpec, cfg: PipelineConfig, data_hashes: dict[str, str], folds: int,
                variants: tuple[str, ...] = VARIANTS) -> str:
    payload = {"spec": dataclasses.asdict(spec), "trade": cfg.trade, "risk": cfg.risk, "features": cfg.features,
               "activation": cfg.activation, "session": cfg.session, "split": cfg.split, "data": data_hashes,
               "folds": folds, "variants": list(variants), "dev_fraction": DEV_FRACTION,
               "timestamp_loader": "load_utc-v2"}  # v2: sin offset EET sobre archivos que ya están en UTC
    blob = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def split_dev_holdout(ds: ResearchDataset, index: pd.DatetimeIndex, horizon: int,
                      dev_fraction: float = DEV_FRACTION) -> tuple[ResearchDataset, pd.Index, pd.Timestamp]:
    """Divide los EVENTOS por tiempo: desarrollo (con embargo) y holdout sellado.

    El corte es una fecha única definida por las velas (no por los eventos), idéntica para todos los experimentos.
    """
    cut = index[int(len(index) * dev_fraction)]
    pos = index.get_loc(cut)
    embargo_end = index[max(pos - horizon, 0)]
    dev_mask = ds.X.index <= embargo_end
    hold_mask = ds.X.index > cut
    dev = dataclasses.replace(
        ds, X=ds.X[dev_mask], y=ds.y[dev_mask], weights=ds.weights.reindex(ds.X.index[dev_mask]),
        events=ds.events.reindex(ds.X.index[dev_mask]),
        meta={**ds.meta, "events": int(dev_mask.sum()), "positive_rate": float(ds.y[dev_mask].mean()),
              "partition": "development"})
    return dev, ds.X.index[hold_mask], cut


def _pooled(rows: list[pd.DataFrame]) -> pd.DataFrame:
    rows = [r for r in rows if r is not None and not r.empty]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["pnl", "return_pct", "r_multiple"])


def _closest_candidate(results: list[dict[str, Any]], min_trades: int) -> dict[str, Any] | None:
    """Mejor candidato de validation por LCB entre los que tienen trades suficientes (aceptado o no)."""
    best, best_lcb = None, -np.inf
    for r in results:
        cand = r["selection_candidates"]
        if cand is None or cand.empty:
            continue
        elig = cand[(cand["n_trades"] >= min_trades) & np.isfinite(cand["expectancy_lcb_r"])]
        if elig.empty:
            continue
        row = elig.sort_values("expectancy_lcb_r", ascending=False).iloc[0]
        if row["expectancy_lcb_r"] > best_lcb:
            best_lcb, best = float(row["expectancy_lcb_r"]), {"variant": r["variant"], "fold": r["fold"], **row.to_dict()}
    return best


def evaluate_holdout(ds_full: ResearchDataset, cfg: PipelineConfig, deployed: dict[str, Any],
                     hold_index: pd.Index, shadow: dict[str, Any] | None) -> dict[str, Any]:
    """Aplica UNA vez el modelo/umbral/sesión congelados del último fold al holdout sellado."""
    from sklearn.metrics import average_precision_score

    act = cfg.activation
    X_h, y_h = ds_full.X.loc[hold_index], ds_full.y.loc[hold_index]
    cols = list(deployed["schema_sample"].columns)
    model, estimator = deployed.get("model"), deployed["estimator"]
    p = model.predict_probability(X_h[cols]) if model is not None else _positive_proba(estimator, X_h[cols])
    proba = pd.Series(p, index=X_h.index, name="probability")
    train_rate = float(deployed["positive_rate"]["train"])

    def run(threshold: float, session: SessionConfig | None, mult: float = 1.0) -> pd.DataFrame:
        return simulate(ds_full.data, ds_full.features, proba, ds_full.sides, cfg, threshold, session=session,
                        cost_multiplier=mult)[0]

    threshold = float(deployed["threshold"])
    session = SessionConfig(**deployed["session"]) if deployed.get("session") else cfg.session
    trades = run(threshold, session)
    stress = run(threshold, session, act.required_cost_multiplier)
    primary = simulate(ds_full.data, ds_full.features, pd.Series(1.0, index=X_h.index), ds_full.sides, cfg, 1.0,
                       session=cfg.session)[0]

    def summarize(t: pd.DataFrame) -> dict[str, Any]:
        s = trade_stats(t, cfg.risk.initial_capital)
        lcb = expectancy_lower_bound(t["r_multiple"], act.ci_level, act.n_bootstrap, act.bootstrap_seed) if len(t) >= 2 else None
        return {**s, "expectancy_lcb_r": None if lcb is None or not np.isfinite(lcb) else float(lcb),
                "ci": bootstrap_ci(t, act.ci_level, act.n_bootstrap, act.bootstrap_seed, cfg.risk.initial_capital) if len(t) else {}}

    out = {
        "period": {"start": str(X_h.index.min()), "end": str(X_h.index.max())}, "events": int(len(X_h)),
        "prevalence": float(y_h.mean()),
        "pr_auc": float(average_precision_score(y_h, p)) if y_h.nunique() > 1 else None,
        "brier": float(np.mean((p - y_h.to_numpy()) ** 2)),
        "brier_reference_train_rate": float(np.mean((train_rate - y_h.to_numpy()) ** 2)),
        "deployed": {"variant": deployed["chosen_variant"], "threshold": None if not np.isfinite(threshold) else threshold,
                     "session": deployed.get("session"), "fold": deployed["fold"]},
        "strategy": summarize(trades), "strategy_cost_x": {"multiplier": act.required_cost_multiplier,
                                                           **{k: v for k, v in summarize(stress).items() if k != "ci"}},
        "primary_no_ml": summarize(primary), "no_trade": {"n_trades": 0, "net_pnl": 0.0, "expectancy_r": 0.0},
    }
    out["brier_skill"] = 1.0 - out["brier"] / out["brier_reference_train_rate"] if out["brier_reference_train_rate"] > 0 else None
    if shadow is not None:  # diagnóstico: el mejor candidato RECHAZADO en validation, medido en el holdout
        sh_trades = run(float(shadow["threshold"]), SessionConfig(True, int(shadow["session_start"]), int(shadow["session_end"])))
        out["shadow_rejected_candidate"] = {
            "diagnostic_only": True, "validation": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in shadow.items()
                                                    if k in ("variant", "fold", "threshold", "session_start", "session_end", "n_trades",
                                                             "expectancy_r", "expectancy_lcb_r", "profit_factor", "discard_reasons")},
            "holdout": summarize(sh_trades)}
    return out


def holdout_gate(h: dict[str, Any], cfg: PipelineConfig, min_trades: int) -> tuple[bool, list[str]]:
    s, st = h["strategy"], h["strategy_cost_x"]
    failures = []
    if s["n_trades"] < min_trades:
        failures.append(f"holdout_trades={int(s['n_trades'])}<{min_trades}")
    if not s["expectancy_r"] > 0:
        failures.append("holdout_expectancy_net<=0")
    if not (s.get("expectancy_lcb_r") or -1) > 0:
        failures.append("holdout_expectancy_lcb<=0")
    if not s["profit_factor"] > 1.0:
        failures.append("holdout_profit_factor<=1")
    if not st["expectancy_r"] > 0:
        failures.append(f"holdout_expectancy_cost_x{cfg.activation.required_cost_multiplier:g}<=0")
    return not failures, failures


def final_decision(chosen_activation: dict[str, Any], holdout: dict[str, Any], cfg: PipelineConfig, min_holdout_trades: int) -> dict[str, Any]:
    dev_state = chosen_activation["state"]
    passed, failures = holdout_gate(holdout, cfg, min_holdout_trades)
    if dev_state == VALIDATED and passed:
        state, reason = VALIDATED, "criterios OOS del desarrollo + confirmación en holdout sellado"
    elif dev_state == VALIDATED:
        state, reason = RESEARCH_ONLY, "el desarrollo cumple pero el holdout no confirma: " + "; ".join(failures)
    else:
        state, reason = dev_state, chosen_activation["reason"] + (
            "" if not failures else " | holdout (solo informativo): " + "; ".join(failures))
    return {"state": state, "reason": reason, "dev_state": dev_state, "holdout_passed": passed, "holdout_failures": failures}


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------

def _fold_rows(spec: ExperimentSpec, results: list[dict[str, Any]], min_val_trades: int) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        cand = r["selection_candidates"]
        elig = cand[(cand["n_trades"] >= min_val_trades) & np.isfinite(cand["expectancy_lcb_r"])] if cand is not None and not cand.empty else pd.DataFrame()
        rows.append({
            "exp_id": spec.exp_id, "fold": r["fold"], "variant": r["variant"], "val_start": r["period"]["val_start"],
            "val_end": r["period"]["val_end"], "test_start": r["period"]["test_start"], "test_end": r["period"]["test_end"],
            "frozen_at": r["frozen_at"], "threshold_accepted": r["threshold_accepted"],
            "threshold": r["threshold"], "val_trades": r["val_trades"], "n_candidates": r["n_candidates"],
            "val_best_lcb_r": float(elig["expectancy_lcb_r"].max()) if len(elig) else np.nan,
            "val_best_point_r": float(elig["expectancy_r"].max()) if len(elig) else np.nan,
            # --- informativo (tramo test dentro del desarrollo; NO se usa para elegir) ---
            "info_test_trades": r["net"]["n_trades"], "info_test_expectancy_r": r["net"]["expectancy_r"],
            "info_test_pr_auc": r["pr_auc"], "info_test_prevalence": r["prevalence_test"],
            "info_test_brier_skill": 1.0 - r["advanced"].get("brier_score", np.nan) / r["brier_reference"] if r["brier_reference"] > 0 else np.nan,
            "info_primary_expectancy_r": r["primary_net"]["expectancy_r"], "info_primary_trades": r["primary_net"]["n_trades"],
        })
    return rows


def run_experiment(spec: ExperimentSpec, ctx: dict[str, Any], folds: int, workers: int, run_id: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = config_for(spec)
    features = ctx["features_cross"] if spec.cross else ctx["features_base"]
    ds_full = prepare_dataset(ctx["data"], cfg, features=features)
    dev, hold_index, cut = split_dev_holdout(ds_full, ctx["data"].index, spec.horizon)
    wf = WalkForwardConfig(n_folds=folds, variants=VARIANTS)
    fold_defs = make_folds(len(dev.X), wf, spec.horizon)
    tasks = [(f, v) for v in ("baseline", "logreg", "base_rate") for f in fold_defs]
    shared = dump_shared(dev, cfg, Path(tempfile.gettempdir()) / f"mltp_exp_{run_id}_{spec.exp_id}.joblib")
    try:
        results = [r.value for r in parallel_map(run_fold, tasks, n_workers=min(workers, len(tasks)),
                                                 initializer=init_shared, initargs=(shared,))]
    finally:
        Path(shared).unlink(missing_ok=True)
    auto = build_auto(results, cfg)
    act = cfg.activation
    fold_rows = _fold_rows(spec, results + auto, act.min_val_trades)

    # --- evidencia de VALIDATION (única base de selección) ----------------------------------------------------
    per_fold = {}
    for fold_id in sorted({r["fold"] for r in results}):
        rs = [r for r in results if r["fold"] == fold_id]
        closest = [x["val_best_lcb_r"] for x in fold_rows if x["fold"] == fold_id and x["variant"] != "auto" and np.isfinite(x["val_best_lcb_r"])]
        per_fold[fold_id] = {"accepted": any(r["threshold_accepted"] for r in rs),
                             "closest_lcb_r": max(closest) if closest else np.nan}
    folds_accepted = sum(v["accepted"] for v in per_fold.values())
    val_rank = float(np.nanmean([v["closest_lcb_r"] for v in per_fold.values()])) if any(np.isfinite(v["closest_lcb_r"]) for v in per_fold.values()) else float("-inf")

    # --- criterios agregados OOS del desarrollo (necesarios para VALIDATED; no para elegir) -------------------------------
    fold_trades = {r["fold"]: r["trades"] for r in auto}
    cost_pooled = {float(m): _pooled([r["cost_trades"][float(m)] for r in auto]) for m in act.cost_multipliers}
    from .walkforward import aggregate
    ppy = infer_periods_per_year(ctx["data"].index)
    agg = aggregate(results + auto, cfg, ppy)
    last = max(auto, key=lambda r: r["fold"])
    n_trials = sum(r["n_candidates"] for r in results)
    trials_std = float(np.nanmean([r["candidate_trade_sharpe_std"] for r in results]))
    activation = evaluate_activation(fold_trades, cost_pooled, agg["auto"]["equity"], last["threshold"], act,
                                     cfg.risk.initial_capital, n_trials=n_trials, trials_sr_std=trials_std, n_folds=len(fold_defs))
    pooled_auto = _pooled([r["trades"] for r in auto])
    pooled_primary = _pooled([r["primary_trades"] for r in results if r["variant"] == "baseline"])
    s_auto, s_primary = trade_stats(pooled_auto, cfg.risk.initial_capital), trade_stats(pooled_primary, cfg.risk.initial_capital)
    by_variant = lambda v, key: float(np.nanmean([r[key] for r in results if r["variant"] == v]))  # noqa: E731
    data_hashes = ctx["data_hashes"] if spec.cross else {PRIMARY_FILE: ctx["data_hashes"][PRIMARY_FILE]}
    row = {
        "run_id": run_id, "exp_id": spec.exp_id, **dataclasses.asdict(spec),
        "config_hash": config_hash(spec, cfg, data_hashes, folds), "data_sha256": json.dumps(data_hashes, sort_keys=True),
        "features": int(dev.X.shape[1]), "events_total": int(len(ds_full.X)), "events_dev": int(len(dev.X)),
        "events_holdout": int(len(hold_index)), "positive_rate_dev": dev.meta["positive_rate"],
        "dev_start": str(dev.X.index.min()), "dev_end": str(dev.X.index.max()), "holdout_start": str(hold_index.min()),
        "holdout_end": str(hold_index.max()), "dev_cut": str(cut), "folds": len(fold_defs),
        "n_candidates_tested": int(n_trials),
        # selección (solo validation)
        "val_folds_accepted": int(folds_accepted), "val_rank_lcb_r": val_rank,
        # informativo (tramos test dentro del desarrollo)
        "info_auto_trades": s_auto["n_trades"], "info_auto_expectancy_r": s_auto["expectancy_r"],
        "info_auto_profit_factor": s_auto["profit_factor"], "info_primary_trades": s_primary["n_trades"],
        "info_primary_expectancy_r": s_primary["expectancy_r"],
        "info_pr_auc_logreg": by_variant("logreg", "pr_auc"), "info_pr_auc_rf": by_variant("baseline", "pr_auc"),
        "info_prevalence": by_variant("base_rate", "prevalence_test"),
        "dev_state": activation["state"], "dev_reason": activation["reason"],
        "seconds": round(time.perf_counter() - t0, 1), "selected_for_holdout": False,
        "decision": "", "selection_basis": "validation_only",
    }
    cand = pd.concat([r["selection_candidates"].assign(exp_id=spec.exp_id, fold=r["fold"], variant=r["variant"])
                      for r in results if r["selection_candidates"] is not None and not r["selection_candidates"].empty],
                     ignore_index=True)
    # Solo se conserva lo liviano: el modelo del experimento elegido se re-entrena de forma determinista al final.
    return {"row": row, "fold_rows": fold_rows, "activation": activation, "cand": cand,
            "closest": _closest_candidate(results, act.min_val_trades),
            "last": {"fold": last["fold"], "chosen_variant": last["chosen_variant"], "threshold": last["threshold"],
                     "session": last["session"]}}


def rebuild_deployed(spec: ExperimentSpec, ctx: dict[str, Any], folds: int, last: dict[str, Any], run_id: str):
    """Re-entrena (determinista) el modelo desplegable del experimento elegido y devuelve (ds_full, hold_index, deployed, cfg)."""
    cfg = config_for(spec)
    features = ctx["features_cross"] if spec.cross else ctx["features_base"]
    ds_full = prepare_dataset(ctx["data"], cfg, features=features)
    dev, hold_index, _ = split_dev_holdout(ds_full, ctx["data"].index, spec.horizon)
    fold_defs = make_folds(len(dev.X), WalkForwardConfig(n_folds=folds, variants=VARIANTS), spec.horizon)
    shared = dump_shared(dev, cfg, Path(tempfile.gettempdir()) / f"mltp_dep_{run_id}.joblib")
    try:
        init_shared(shared)
        res = run_fold((fold_defs[-1], last["chosen_variant"]))
    finally:
        Path(shared).unlink(missing_ok=True)
    same = (np.isfinite(res["threshold"]) == np.isfinite(last["threshold"])) and (
        not np.isfinite(last["threshold"]) or abs(res["threshold"] - last["threshold"]) < 1e-9)
    res["chosen_variant"] = last["chosen_variant"]
    res["reproduced_exactly"] = bool(same)
    return ds_full, hold_index, res, cfg


def load_context(with_cross: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = load_utc(RAW_DIR / PRIMARY_FILE)
    base = PipelineConfig()
    features_base = FeatureEngineer(base.features).prepare(data)
    hashes = {PRIMARY_FILE: file_sha256(RAW_DIR / PRIMARY_FILE)}
    features_cross = features_base
    if with_cross:
        others = {}
        for alias, fname in CROSS_PAIRS.items():
            others[alias] = load_utc(RAW_DIR / fname)
            hashes[fname] = file_sha256(RAW_DIR / fname)
        features_cross = add_cross_asset(features_base, data, others)
    manifest_ok = True
    if MANIFEST_PATH.exists():
        recorded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
        manifest_ok = all(recorded.get(n, {}).get("sha256") == h for n, h in hashes.items())
    return {"data": data, "features_base": features_base, "features_cross": features_cross, "data_hashes": hashes,
            "manifest_ok": manifest_ok, "prep_seconds": round(time.perf_counter() - t0, 1)}


def _jsonable(o: Any) -> Any:
    o = _canonical(o)
    return json.loads(json.dumps(o, default=str))


def run(args: argparse.Namespace) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    reports = Path(args.reports_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging, final_dir = reports / "experiments" / f"{run_id}.staging", reports / "experiments" / run_id
    staging.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        ctx = load_context(with_cross=not args.no_cross)
        if not ctx["manifest_ok"]:
            raise RuntimeError("Los datos no coinciden con data/raw/MANIFEST.json (hash distinto): corrida no reproducible")
        grid = build_grid(horizons=(5, 8) if args.quick else HORIZONS, reward_risk=((1.5, 1.0),) if args.quick else REWARD_RISK,
                          cross=(False,) if args.no_cross else (False, True))
        folds = 3 if args.quick else args.folds
        workers = args.workers or (os.cpu_count() or 2)
        print(f"datos listos en {ctx['prep_seconds']}s · {len(grid)} experimentos · {folds} folds · {workers} procesos", flush=True)
        outcomes = []
        for i, spec in enumerate(grid, 1):
            out = run_experiment(spec, ctx, folds, workers, run_id)
            r = out["row"]
            print(f"[{i}/{len(grid)}] {spec.exp_id}: val_folds_aceptados={r['val_folds_accepted']}/{r['folds']} "
                  f"val_rank_lcb={r['val_rank_lcb_r']:.3f} dev_state={r['dev_state']} ({r['seconds']}s)", flush=True)
            outcomes.append(out)

        # --- selección: SOLO evidencia de validation -----------------------------------------------------------
        order = sorted(range(len(outcomes)), key=lambda k: (outcomes[k]["row"]["val_folds_accepted"], outcomes[k]["row"]["val_rank_lcb_r"]),
                       reverse=True)
        chosen = outcomes[order[0]]
        for k, o in enumerate(outcomes):
            r = o["row"]
            r["selected_for_holdout"] = k == order[0]
            r["validation_rank"] = order.index(k) + 1
            r["decision"] = (
                "SELECCIONADO por evidencia de validation" if k == order[0] else
                ("rechazado: validation sin umbral aceptado en ningun fold" if r["val_folds_accepted"] == 0 else
                 "no seleccionado: evidencia de validation inferior"))
        chosen_spec = grid[order[0]]
        ds_full, hold_index, deployed, cfg = rebuild_deployed(chosen_spec, ctx, folds, chosen["last"], run_id)
        holdout = evaluate_holdout(ds_full, cfg, deployed, hold_index, chosen["closest"])
        holdout["deployed"]["reproduced_exactly"] = deployed["reproduced_exactly"]
        min_hold = max(30, cfg.activation.min_val_trades)
        decision = final_decision(chosen["activation"], holdout, cfg, min_hold)
        print(f"\nExperimento elegido (solo validation): {chosen['row']['exp_id']}\n"
              f"ESTADO FINAL: {decision['state']}\n{decision['reason']}", flush=True)

        registry = pd.DataFrame([o["row"] for o in outcomes]).sort_values("validation_rank")
        registry.to_csv(staging / "registry.csv", index=False)
        pd.DataFrame([x for o in outcomes for x in o["fold_rows"]]).to_csv(staging / "experiment_folds.csv", index=False)
        cand = pd.concat([o["cand"] for o in outcomes if not o["cand"].empty], ignore_index=True)
        cand.to_csv(staging / "threshold_candidates_all.csv", index=False)
        (staging / "holdout.json").write_text(json.dumps(_jsonable(holdout), indent=2, ensure_ascii=False), encoding="utf-8")
        summary = {
            "run_id": run_id, "protocol": __doc__, "hypotheses": HYPOTHESES, "dev_fraction": DEV_FRACTION,
            "n_experiments": len(outcomes), "n_candidates_tested_total": int(registry["n_candidates_tested"].sum()),
            "data": {"hashes": ctx["data_hashes"], "manifest_verified": ctx["manifest_ok"]},
            "chosen": chosen["row"]["exp_id"], "chosen_config_hash": chosen["row"]["config_hash"],
            "dev_activation": chosen["activation"], "holdout": holdout, "decision": decision,
            "runtime_seconds": round(time.perf_counter() - t0, 1),
        }
        (staging / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")
        (staging / "strategy_decision.json").write_text(json.dumps(_jsonable({"run_id": run_id, **decision, "experiment": chosen["row"]["exp_id"]}),
                                                                   indent=2, ensure_ascii=False), encoding="utf-8")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(staging, final_dir)
        latest = {"run_id": run_id, "path": f"reports/experiments/{run_id}", "state": decision["state"], "chosen": chosen["row"]["exp_id"]}
        (reports / "EXPERIMENTS_LATEST.json").write_text(json.dumps(latest, indent=2), encoding="utf-8")
        with open(reports / "experiments" / "registry.jsonl", "a", encoding="utf-8") as fh:  # registro histórico append-only
            for rec in registry.to_dict("records"):
                fh.write(json.dumps(_jsonable(rec), ensure_ascii=False) + "\n")
        print(f"\nReporte: {final_dir}", flush=True)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Experimentos versionados con selección solo en validation y holdout final sellado")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--no-cross", action="store_true", help="sin features cross-asset (H3 no evaluada)")
    p.add_argument("--quick", action="store_true", help="subconjunto de la cuadrícula para pruebas")
    return p


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
