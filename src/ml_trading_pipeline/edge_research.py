# Este archivo: valida si la estrategia gana dinero despues de costes (walk-forward).
"""Investigación de edge: walk-forward financiero, neto de costes, con política de activación.

    python -m ml_trading_pipeline.edge_research --csv data/raw/eurusd.csv --folds 6

Qué hace (todo sin fuga de información):

1. Construye etiquetas **netas de costes** con el contrato de ``execution.py``.
2. Para cada fold expansivo con embargo (TRAIN | gap | VAL | gap | TEST) entrena los candidatos
   ``base_rate``, ``logreg``, ``baseline`` (random forest) y ``optimized`` (ensamble) y elige
   umbral y sesión **solo con VAL** (``thresholding.select_net_threshold``). TEST se mide una vez.
3. ``auto`` elige el modelo de cada fold con el score de VALIDATION (un modelo más complejo debe
   ganar por margen) y se evalúa la política VALIDATED / RESEARCH_ONLY / ABSTAIN sobre el agregado
   OOS neto de costes (``strategy_validation.evaluate_activation``).
4. Congela el artefacto del último fold con su estado, razón, umbral y sesión.

Resultados en ``reports/edge/<run_id>/`` (escritura atómica) y ``reports/EDGE_LATEST.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .data import OHLCVDataLoader
from .metrics import infer_periods_per_year
from .parallel.executor import parallel_map
from .strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED
from .strategy_validation import bootstrap_ci, evaluate_activation, segment_table, trade_stats
from .walkforward import (
    COMPLEXITY_ORDER, WalkForwardConfig, aggregate, build_auto, dump_shared, init_shared, make_folds,
    prepare_dataset, run_fold,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_RUN = "20261106T142221Z"  # corrida diagnosticada: protocolo anterior (etiquetas brutas + fallback p75)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if np.isnan(v):
            return None
        return "+inf" if v == np.inf else "-inf" if v == -np.inf else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def label_audit(ds, cfg: PipelineConfig) -> dict[str, Any]:
    """Cuantifica la discrepancia etiqueta-bruta ↔ rentabilidad neta (causa raíz 6 del diagnóstico)."""
    from .execution import ExecutionCosts
    from .labeling import LabelArrays, default_costs, triple_barrier_kernel

    costs = ExecutionCosts.from_config(cfg.trade, cfg.risk)
    free = costs.scaled(0.0)
    arr = LabelArrays.from_frame(ds.features, ds.sides)
    net_label, _, _, net_pips, net_r = triple_barrier_kernel(arr, cfg.trade, costs)
    gross_label, _, exit_idx, gross_pips, _ = triple_barrier_kernel(arr, cfg.trade, free)
    ev = ~np.isnan(net_label)
    atr_pips = ds.features["atr"].to_numpy(float)[ev] / cfg.risk.pip_size
    stop_pips = atr_pips * cfg.trade.sl_atr_mult
    cost_r = costs.round_trip_cost_pips / stop_pips
    rr = cfg.trade.tp_atr_mult / cfg.trade.sl_atr_mult
    c = float(np.median(cost_r))
    # Etiqueta ANTIGUA: TP tocado antes que SL (bruta, sin costes); el timeout valía 0 aunque ganase.
    old_label = np.isclose(gross_pips[ev], cfg.trade.tp_atr_mult * atr_pips, rtol=0, atol=1e-6)
    net_pos = net_label[ev] == 1.0
    return {
        "events": int(ev.sum()),
        "positive_rate_old_gross_tp_first": float(old_label.mean()),
        "positive_rate_net": float(net_pos.mean()),
        "old_positive_but_net_loss": float((old_label & ~net_pos).mean()),
        "old_negative_but_net_win": float((~old_label & net_pos).mean()),
        "label_disagreement": float((old_label != net_pos).mean()),
        "mean_gross_pips_per_event": float(np.nanmean(gross_pips[ev])),
        "mean_net_pips_per_event": float(np.nanmean(net_pips[ev])),
        "round_trip_cost_pips": float(costs.round_trip_cost_pips),
        "median_stop_pips": float(np.median(stop_pips)),
        "median_cost_in_R": c,
        "breakeven_win_rate_gross": float(1.0 / (1.0 + rr)),
        "breakeven_win_rate_net_for_tp_sl_only": float((1.0 + c) / (1.0 + rr)),
    }


def _pool(results: list[dict[str, Any]], key: str) -> pd.DataFrame:
    frames = [r[key] for r in results if isinstance(r.get(key), pd.DataFrame) and not r[key].empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fold_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Una fila por (variante, fold) con los cuatro planos de evaluación separados."""
    rows = []
    for r in sorted(results, key=lambda x: (x["variant"], x["fold"])):
        net, clf, adv, fn, per = r["net"], r["classification"], r["advanced"], r["funnel"], r["period"]
        rows.append({
            "variant": r["variant"], "chosen_variant": r.get("chosen_variant", r["variant"]), "fold": r["fold"],
            "train_start": per["train_start"], "train_end": per["train_end"],
            "val_start": per["val_start"], "val_end": per["val_end"],
            "test_start": per["test_start"], "test_end": per["test_end"],
            "events_train": r["n"]["train"], "events_val": r["n"]["val"], "events_test": r["n"]["test"],
            "positive_rate_train": r["positive_rate"]["train"], "positive_rate_val": r["positive_rate"]["val"],
            "positive_rate_test": r["positive_rate"]["test"],
            "threshold": r["threshold"], "threshold_accepted": r["threshold_accepted"],
            "threshold_reason": r["threshold_reason"], "session": json.dumps(r["session"]),
            "frozen_at": r["frozen_at"], "val_score_lcb_r": r["val_score"], "val_trades": r["val_trades"],
            # 1) calidad probabilística
            "brier": adv.get("brier_score"), "brier_reference_base_rate": r["brier_reference"],
            "brier_skill": adv.get("brier_skill_score"), "ece": adv.get("ece"), "log_loss": clf.get("log_loss"),
            "pr_auc": r["pr_auc"], "prevalence_test": r["prevalence_test"],
            # 2) clasificación en el umbral elegido
            "precision": clf["precision"], "recall": clf["recall"], "mcc": clf["mcc"],
            "balanced_accuracy": clf["balanced_accuracy"],
            # 3) selección de trades (embudo)
            "trades": int(net["n_trades"]),
            "primary_signals": fn["primary_signals"],
            "pct_bars_no_primary_side": fn["pct_bars_no_primary_side"],
            "pct_outside_session": fn["pct_outside_session_of_signals"],
            "pct_low_volatility": fn["pct_low_volatility_of_signals"],
            "pct_below_threshold": fn["pct_below_threshold_of_signals"],
            "pct_position_busy_or_risk": fn["pct_position_busy_of_signals"] + fn["pct_risk_blocked_of_signals"],
            "pct_spread_filter": "n/a (spread fijo del contrato en backtest)",
            "pct_executed": fn["pct_executed_of_signals"],
            # 4) rendimiento financiero neto
            "win_rate": net["win_rate"], "avg_win": net["avg_win"], "avg_loss": net["avg_loss"],
            "payoff_ratio": net["payoff_ratio"], "breakeven_win_rate": net["breakeven_win_rate"],
            "expectancy_net_cash": net["expectancy_cash"], "expectancy_net_r": net["expectancy_r"],
            "profit_factor": net["profit_factor"], "return": net["return"],
            "max_drawdown": r["financial"]["maximum_drawdown"], "sharpe": r["financial"]["sharpe_ratio"],
            "gross_pnl": net["gross_pnl"], "total_costs": net["total_cost"], "net_pnl": net["net_pnl"],
            "primary_no_ml_trades": int(r["primary_net"]["n_trades"]),
            "primary_no_ml_expectancy_r": r["primary_net"]["expectancy_r"],
            "primary_no_ml_return": r["primary_net"]["return"],
            "buy_and_hold_return": r["buy_and_hold_return"],
        })
    return pd.DataFrame(rows)


def previous_run_metrics(reports_dir: Path) -> dict[str, Any] | None:
    path = reports_dir / "runs" / BASELINE_RUN / "summary.json"
    if not path.exists():
        return None
    wf = json.loads(path.read_text(encoding="utf-8")).get("walkforward", {})
    out = {}
    for name in ("baseline", "optimized"):
        if name in wf:
            out[name] = {"financial": wf[name].get("financial"), "classification": wf[name].get("classification"),
                         "n_folds": wf.get("n_folds")}
    return out or None


def comparison_table(prev: dict[str, Any] | None, agg: dict[str, Any], activation: dict[str, Any],
                     initial: float) -> list[dict[str, Any]]:
    """Antes (protocolo anterior) vs después (protocolo financiero actual), métricas OOS agregadas."""
    rows: list[dict[str, Any]] = []
    if prev:
        for name, label in (("baseline", "ANTES · baseline (RF, fallback p75, etiquetas brutas)"),
                            ("optimized", "ANTES · optimized (ensamble; se abstenía)")):
            if name in prev:
                f = prev[name]["financial"] or {}
                c = prev[name]["classification"] or {}
                rows.append({"version": label, "folds": prev[name].get("n_folds"), "trades": f.get("number_of_trades"),
                             "return": f.get("cumulative_return"), "profit_factor": f.get("profit_factor"),
                             "sharpe": f.get("sharpe_ratio"), "max_drawdown": f.get("maximum_drawdown"),
                             "win_rate": f.get("win_rate"), "expectancy_net_cash": f.get("expected_value"),
                             "accuracy": c.get("accuracy"), "mcc": c.get("mcc")})
    for name in (*COMPLEXITY_ORDER, "auto"):
        if name not in agg:
            continue
        v = agg[name]
        f = v["financial"]
        trades = v["trades"]
        stats = trade_stats(trades, initial)
        rows.append({"version": f"DESPUÉS · {name}", "folds": len(v["folds"]), "trades": f.get("number_of_trades"),
                     "return": f.get("cumulative_return"), "profit_factor": f.get("profit_factor"),
                     "sharpe": f.get("sharpe_ratio"), "max_drawdown": f.get("maximum_drawdown"),
                     "win_rate": f.get("win_rate"), "expectancy_net_cash": stats["expectancy_cash"],
                     "expectancy_net_r": stats["expectancy_r"],
                     "accuracy": v["classification"].get("accuracy"), "mcc": v["classification"].get("mcc")})
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    reports = Path(args.reports_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging = reports / "edge" / f"{run_id}.staging"
    final_dir = reports / "edge" / run_id
    staging.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    if args.quick:
        cfg.activation.n_bootstrap = 300
    t0 = time.perf_counter()
    try:
        data = OHLCVDataLoader.load_mt5_csv(args.csv, source_timezone=getattr(args, "source_timezone", "EET"))
        ds = prepare_dataset(data, cfg)
        print({**ds.meta, "positive_rate_net": round(ds.meta["positive_rate"], 4)}, flush=True)
        audit = label_audit(ds, cfg)
        print("label audit:", json.dumps(_jsonable(audit)), flush=True)

        wf_cfg = WalkForwardConfig(n_folds=args.folds)
        folds = make_folds(len(ds.X), wf_cfg, cfg.trade.max_holding_bars)
        # LPT: el ensamble (el más lento) primero para equilibrar la carga.
        tasks = [(f, v) for v in ("optimized", "baseline", "logreg", "base_rate") for f in folds]
        shared = dump_shared(ds, cfg, Path(tempfile.gettempdir()) / f"mltp_edge_{run_id}.joblib")
        workers = args.workers or min(os.cpu_count() or 2, len(tasks))
        print(f"walk-forward: {len(folds)} folds x {len(COMPLEXITY_ORDER)} modelos = {len(tasks)} tareas en {workers} procesos", flush=True)
        results_raw = parallel_map(run_fold, tasks, n_workers=workers, initializer=init_shared, initargs=(shared,))
        results = [r.value for r in results_raw]
        auto = build_auto(results, cfg)
        all_results = results + auto
        ppy = infer_periods_per_year(data.index)
        agg = aggregate(all_results, cfg, ppy)

        # --- política de activación sobre la estrategia ``auto`` -------------------------------------
        fold_trades = {r["fold"]: r["trades"] for r in auto}
        cost_pooled: dict[float, pd.DataFrame] = {}
        for m in cfg.activation.cost_multipliers:
            parts = [r["cost_trades"][float(m)] for r in auto if not r["cost_trades"][float(m)].empty]
            cost_pooled[float(m)] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        last = max(auto, key=lambda r: r["fold"])
        n_trials = sum(r["n_candidates"] for r in results)
        trials_std = float(np.nanmean([r["candidate_trade_sharpe_std"] for r in results]))
        activation = evaluate_activation(
            fold_trades, cost_pooled, agg["auto"]["equity"], last["threshold"], cfg.activation,
            cfg.risk.initial_capital, n_trials=n_trials, trials_sr_std=trials_std, n_folds=len(folds))
        activation.update({"deployed_variant": last["chosen_variant"], "deployed_fold": last["fold"],
                           "frozen_at": last["frozen_at"], "session": last["session"],
                           "threshold_reason": last["threshold_reason"]})
        print(f"\nESTADO DE LA ESTRATEGIA: {activation['state']}\n{activation['reason']}", flush=True)

        # --- tablas ------------------------------------------------------------------------------------
        table = fold_table(all_results)
        table.to_csv(staging / "fold_table.csv", index=False)
        cand = pd.concat([r["selection_candidates"].assign(fold=r["fold"], variant=r["variant"]) for r in results
                          if not r["selection_candidates"].empty], ignore_index=True)
        cand.to_csv(staging / "threshold_candidates.csv", index=False)
        oos = _pool(auto, "trades")
        oos.to_csv(staging / "oos_trades_auto.csv", index=False)
        primary = _pool([r for r in results if r["variant"] == "baseline"], "primary_trades")
        primary.to_csv(staging / "oos_trades_primary_no_ml.csv", index=False)
        for name, v in agg.items():
            v["equity"].rename("equity").to_csv(staging / f"oos_equity_{name}.csv")
            v["trades"].to_csv(staging / f"oos_trades_{name}.csv", index=False)
        pd.concat([v["predictions"].assign(model=n) for n, v in agg.items()]).to_csv(staging / "oos_predictions.csv", index=False)
        seg = pd.concat([segment_table(oos, ds.features, "auto"), segment_table(primary, ds.features, "primary_no_ml")],
                        ignore_index=True)
        seg.to_csv(staging / "segments_exploratory.csv", index=False)
        abl = pd.DataFrame([row for r in results if r["variant"] == "logreg" for row in r["ablation"]])
        abl.to_csv(staging / "ablation_by_family.csv", index=False)
        stab = pd.DataFrame([{"fold": r["fold"], "variant": r["variant"], "feature": f} for r in results
                             for f in r["model_features"]])
        stab.to_csv(staging / "feature_selection_by_fold.csv", index=False)
        cost_rows = [{"multiplier": m, **trade_stats(t, cfg.risk.initial_capital), **{
            f"ci_{k}_{side}": val for k, (lo, hi) in bootstrap_ci(t, cfg.activation.ci_level, cfg.activation.n_bootstrap,
                                                                  cfg.activation.bootstrap_seed).items()
            for side, val in (("lo", lo), ("hi", hi))}} for m, t in cost_pooled.items() if not t.empty]
        pd.DataFrame(cost_rows).to_csv(staging / "cost_sensitivity.csv", index=False)
        funnel = pd.DataFrame([{"variant": r["variant"], "fold": r["fold"], **r["funnel"]} for r in all_results])
        funnel.to_csv(staging / "filter_funnel.csv", index=False)

        prev = previous_run_metrics(reports)
        comparison = comparison_table(prev, agg, activation, cfg.risk.initial_capital)
        pd.DataFrame(comparison).to_csv(staging / "comparison_before_after.csv", index=False)

        model_rows = []
        for name in (*COMPLEXITY_ORDER, "auto"):
            v = agg[name]
            s = trade_stats(v["trades"], cfg.risk.initial_capital)
            model_rows.append({"model": name, "folds_positive": v["folds_positive"], **{k: s[k] for k in (
                "n_trades", "win_rate", "expectancy_cash", "expectancy_r", "profit_factor", "net_pnl", "total_cost")},
                "brier": v["advanced"].get("brier_score"), "brier_reference": v["brier_reference"],
                "pr_auc_pooled": float("nan"), "psr": v["advanced"].get("psr_vs_0"), "dsr": v["advanced"].get("dsr")})
        pd.DataFrame(model_rows).to_csv(staging / "model_comparison.csv", index=False)

        summary = {
            "run_id": run_id, "csv": str(args.csv), "n_folds": len(folds), "quick": bool(args.quick),
            "dataset": ds.meta, "label_audit": audit,
            "config": {"trade": cfg.trade.__dict__, "risk": cfg.risk.__dict__, "session_default": cfg.session.__dict__,
                       "activation": {k: v for k, v in cfg.activation.__dict__.items()}},
            "activation": activation,
            "auto_choices": [{"fold": r["fold"], "chosen": r["chosen_variant"], "reason": r["auto_reason"],
                              "val_scores": r["val_scores"], "threshold": r["threshold"], "session": r["session"]} for r in auto],
            "comparison": comparison, "previous_run": BASELINE_RUN,
            "runtime_seconds": round(time.perf_counter() - t0, 1),
        }

        # --- artefacto congelado del último fold ----------------------------------------------------------
        artifact_info = None
        if not args.no_artifact:
            from .artifacts import ModelArtifact

            art_dir = Path(args.artifact_dir)
            artifact = ModelArtifact.save(
                art_dir, last["estimator"], last["schema_sample"], last["feature_config"], last["threshold"],
                version=f"edge_{last['chosen_variant']}_v3", timeframe="H1",
                activation={
                    "state": activation["state"], "reason": activation["reason"], "frozen_at": last["frozen_at"],
                    "session": last["session"], "deployed_variant": last["chosen_variant"], "deployed_fold": last["fold"],
                    "run_id": run_id, "report": f"reports/edge/{run_id}/strategy_validation.json",
                    "pooled_oos": {k: activation["pooled"][k] for k in ("n_trades", "expectancy_r", "profit_factor", "win_rate")},
                })
            artifact_info = {"directory": str(art_dir), "state": artifact.state, "may_trade": artifact.may_trade,
                             "threshold": artifact.threshold}
            summary["artifact"] = artifact_info
        _write_json(staging / "strategy_validation.json", {**summary, "agg": None} | {"activation": activation})
        _write_json(staging / "summary.json", summary)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(staging, final_dir)
        _write_json(reports / "EDGE_LATEST.json", {"run_id": run_id, "path": f"reports/edge/{run_id}",
                                                   "state": activation["state"]})
        print(f"\nReporte: {final_dir}", flush=True)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Investigación de edge neto de costes (walk-forward + activación)")
    p.add_argument("--csv", default=str(PROJECT_ROOT / "data" / "raw" / "eurusd.csv"))
    p.add_argument("--source-timezone", default="EET",
                   help="zona del CSV: EET (export manual con hora de servidor) o UTC (archivos de data/raw, ver MANIFEST.json)")
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--workers", type=int, default=0, help="0 = automático")
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--artifact-dir", default=str(PROJECT_ROOT / "artifacts" / "model_edge"))
    p.add_argument("--no-artifact", action="store_true")
    p.add_argument("--quick", action="store_true", help="menos remuestreos bootstrap (para pruebas)")
    return p


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
