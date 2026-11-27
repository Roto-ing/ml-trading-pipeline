# Este archivo: corre todo el proyecto de principio a fin (EDA, walk-forward, benchmarks, Spark, BI).
"""Orquestador end-to-end del sistema de analítica (Proyecto Integrador).

Etapas (cada una cronometrada)::

    1  Ingesta + control de calidad (CSV MT5 → UTC)
    2  Dataset de investigación (features causales, lado primario, triple barrera)
    3  EDA Matplotlib/Seaborn (≥ 6 figuras, R6)
    4  Walk-forward paralelo baseline vs optimizado (R3 + validación OOS)
    5  Monte Carlo OOS paralelo del modelo congelado
    6  Escenarios masivos (≥ 1M filas) + benchmarks multiprocessing (R5)
    7  Job Apache Spark + benchmark local[n] (R4, R5)
    8  Modelo final + artefactos v2 para inferencia live/paper
    9  Exportación BI (star schema) + figuras de resultados + summary.json

Atomicidad: todo se escribe en ``reports/runs/<id>.staging``; solo si todas las
etapas terminan se renombra a ``reports/runs/<id>`` y se actualiza
``reports/LATEST.json`` con ``os.replace`` (operación atómica). Un fallo deja
la corrida anterior intacta como "última válida".

Uso::

    python -m ml_trading_pipeline.research --csv data/raw/eurusd.csv
    python -m ml_trading_pipeline.research --csv data/raw/eurusd.csv --quick
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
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

from . import eda
from .bi_export import build_tables, write_tables
from .config import PipelineConfig
from .data import OHLCVDataLoader
from .labeling import LabelArrays, _chunk_task, chunk_bounds, default_costs, triple_barrier_kernel
from .metrics import infer_periods_per_year
from .montecarlo import build_mc_tasks, mc_path_task
from .network import network_frame, write_all as write_network_docs
from .parallel.benchmark import benchmark_workload, hardware_info, scaling_table
from .parallel.executor import parallel_map
from .scenarios import generate_scenarios, write_scenarios_csv
from .walkforward import (
    WalkForwardConfig, aggregate, dump_shared, init_shared, make_folds, prepare_dataset, run_fold,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("research")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

class StageTimer:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextlib.contextmanager
    def __call__(self, name: str):
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        yield
        self.stages[name] = round(time.perf_counter() - t0, 2)
        print(f"--- {name}: {self.stages[name]:.1f}s", flush=True)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def data_quality(data: pd.DataFrame) -> dict[str, Any]:
    deltas = pd.Series(data.index).diff().dropna()
    mode = deltas.mode().iloc[0]
    return {
        "rows": int(len(data)), "start": data.index.min(), "end": data.index.max(),
        "timeframe_modal": str(mode), "periods_per_year": infer_periods_per_year(data.index),
        "duplicates": int(data.index.duplicated().sum()), "nulls": int(data.isna().sum().sum()),
        "ohlc_violations": int(((data["High"] < data[["Open", "Close"]].max(axis=1)) |
                                (data["Low"] > data[["Open", "Close"]].min(axis=1))).sum()),
        "gaps_gt_modal": int((deltas > mode).sum()),
        "weekend_gaps": int((deltas >= pd.Timedelta("1D")).sum()),
        "size_mb": None,
    }


def _worker_counts(max_workers: int, quick: bool, n_tasks: int) -> list[int]:
    cpu = os.cpu_count() or 2
    cap = max(1, min(max_workers, cpu, n_tasks))
    base = [1, 2, 4, 8, 12, 16]
    counts = sorted({n for n in base if n <= cap} | {cap})
    return [1, cap] if quick and cap > 1 else counts


# ---------------------------------------------------------------------------
# Etapas
# ---------------------------------------------------------------------------

def train_final_model(ds, cfg: PipelineConfig, variant: str, artifact_dir: Path | None) -> dict[str, Any]:
    """Modelo de producción: Train = todo salvo el último 20 % (VAL de calibración/umbral)."""
    from .artifacts import ModelArtifact
    from .features import FeatureEngineer
    from .model import TradingClassifier
    from .pipeline import _select_financial_threshold
    from .walkforward import _variant_config

    vcfg = _variant_config(cfg, variant)
    vcfg.model.n_jobs = -1
    n = len(ds.X)
    gap = cfg.trade.max_holding_bars
    va_s = int(n * 0.8)
    X_tr, y_tr = ds.X.iloc[: va_s - gap], ds.y.iloc[: va_s - gap]
    X_va, y_va = ds.X.iloc[va_s:], ds.y.iloc[va_s:]
    with contextlib.redirect_stdout(io.StringIO()):
        fe = FeatureEngineer(vcfg.features)
        fe.fit_feature_selection(X_tr, target=y_tr)
        X_tr, X_va = fe.select(X_tr), fe.select(X_va)
        X_tr, X_va, _, selected = fe.audit_feature_matrices(X_tr, X_va, X_va.copy(), threshold=0.01)
        model = TradingClassifier(vcfg.model)
        model.fit(X_tr, y_tr, sample_weight=ds.weights.reindex(X_tr.index).fillna(1.0), X_val=X_va, y_val=y_va)
        p_va = model.predict_probability(X_va)
        threshold, _ = _select_financial_threshold(p_va, X_va.index, y_va, ds.data, ds.features, vcfg, ds.sides)
    info = {"variant": variant, "threshold": float(threshold), "trading_enabled": bool(np.isfinite(threshold)),
            "features": list(model.feature_columns_ or []), "calibration": model.calibration_report_,
            "train_events": len(X_tr), "val_events": len(X_va), "val_end": str(X_va.index.max())}
    if artifact_dir is not None:
        # Sin evidencia walk-forward de activación (ver edge_research) como máximo RESEARCH_ONLY.
        ModelArtifact.save(artifact_dir, model.model, X_tr, vcfg.features, threshold,
                           version=f"{variant}_v2", timeframe="H1",
                           activation={"state": "RESEARCH_ONLY" if np.isfinite(threshold) else "ABSTAIN",
                                       "reason": "modelo de produccion de research.py sin puerta de activacion OOS",
                                       "frozen_at": str(X_va.index.max()), "source": "research.train_final_model"})
        meta_path = Path(artifact_dir) / "training_report.json"
        _write_json(meta_path, info)
        info["artifact_dir"] = str(artifact_dir)
    return info


def run(args: argparse.Namespace) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reports = Path(args.reports_dir)
    staging = reports / "runs" / f"{run_id}.staging"
    final_dir = reports / "runs" / run_id
    staging.mkdir(parents=True, exist_ok=True)
    fig_dir = staging / "figures"
    timer = StageTimer()
    summary: dict[str, Any] = {"run_id": run_id, "quick": args.quick, "hardware": hardware_info(), "stages": timer.stages}
    cfg = PipelineConfig()
    bench_rows: list[dict[str, Any]] = []
    equivalence: dict[str, bool] = {}
    max_workers = args.workers or (os.cpu_count() or 2)

    try:
        # 1 ---------------------------------------------------------------
        with timer("1. Ingesta y calidad de datos"):
            data = OHLCVDataLoader.load_mt5_csv(args.csv)
            dq = data_quality(data)
            dq["size_mb"] = round(Path(args.csv).stat().st_size / 2**20, 2)
            summary["data_quality"] = dq
            print(json.dumps(_jsonable(dq), indent=1))
            if dq["periods_per_year"] != 96 * 252:
                print(f"AVISO: el CSV es {dq['timeframe_modal']} (no M15). Sharpe anualizado con "
                      f"{dq['periods_per_year']} periodos/año.")

        # 2 ---------------------------------------------------------------
        with timer("2. Dataset de investigación"):
            ds = prepare_dataset(data, cfg)
            summary["dataset"] = ds.meta
            print(ds.meta)

        # 3 ---------------------------------------------------------------
        with timer("3. EDA (Matplotlib/Seaborn)"):
            from .features import FeatureEngineer

            with contextlib.redirect_stdout(io.StringIO()):
                fe = FeatureEngineer(cfg.features)
                n_tr = int(len(ds.X) * 0.6)
                eda_features = fe.fit_feature_selection(ds.X.iloc[:n_tr], target=ds.y.iloc[:n_tr])
            summary["eda_figures"] = eda.run_eda(data, ds.X, ds.y, eda_features, fig_dir)

        # 4 ---------------------------------------------------------------
        with timer("4. Walk-forward paralelo"):
            wf_cfg = WalkForwardConfig(n_folds=args.folds)
            folds = make_folds(len(ds.X), wf_cfg, cfg.trade.max_holding_bars)
            # LPT: tareas largas (optimizado) primero → mejor balance de carga.
            tasks = [(f, v) for v in ("optimized", "baseline") for f in folds]
            shared = dump_shared(ds, cfg, Path(tempfile.gettempdir()) / f"mltp_shared_{run_id}.joblib")
            counts = _worker_counts(max_workers, args.quick or args.skip_benchmarks, len(tasks))
            if args.skip_benchmarks:
                counts = [counts[-1]]
            rows, reference, results = benchmark_workload("walkforward_folds", run_fold, tasks, counts,
                                                          initializer=init_shared, initargs=(shared,))
            bench_rows += rows
            # Determinismo: la salida serial y la paralela deben coincidir exactamente.
            equivalence["walkforward"] = all(
                abs(a["financial"]["net_pnl"] - b["financial"]["net_pnl"]) < 1e-9 and
                np.allclose(a["predictions"]["p"], b["predictions"]["p"])
                for a, b in zip(reference, results))
            del reference
            ppy = ds.meta["periods_per_year"]
            wf_res = aggregate(results, cfg, ppy)
            out = staging / "walkforward"
            out.mkdir(parents=True, exist_ok=True)
            folds_all = pd.concat([v["folds"] for v in wf_res.values()], ignore_index=True)
            folds_all.to_csv(out / "folds.csv", index=False)
            pd.concat([v["predictions"] for v in wf_res.values()]).to_csv(out / "predictions.csv", index=False)
            for name, v in wf_res.items():
                v["equity"].rename("equity").to_csv(out / f"equity_{name}.csv")
                v["trades"].to_csv(out / f"trades_{name}.csv", index=False)
            summary["walkforward"] = {
                name: {k: v[k] for k in ("financial", "advanced", "classification", "brier_reference",
                                          "sharpe_fold_mean", "sharpe_fold_median", "folds_positive")}
                for name, v in wf_res.items()}
            summary["walkforward"]["n_folds"] = len(folds)
            imps: dict[str, list[float]] = {}
            for r in results:
                if r["variant"] == "optimized":
                    for k, val in r["importances"].items():
                        imps.setdefault(k, []).append(val)
            summary["feature_importance"] = {k: float(np.mean(v)) for k, v in imps.items()}
            summary["calibration_by_fold"] = [{"fold": r["fold"], "variant": r["variant"], **(r["calibration"] or {})}
                                              for r in results]
            summary["ensemble_weights_by_fold"] = [{"fold": r["fold"], **(r["ensemble_weights"] or {})}
                                                   for r in results if r["variant"] == "optimized"]
            bh = []
            for r in results:
                if r["variant"] == "baseline":
                    bh.append(r["buy_and_hold"])
            bh_frame = pd.concat(bh) if bh else pd.DataFrame(columns=["timestamp", "equity"])
            from .walkforward import chain_equity

            bh_curve = chain_equity([b.rename(columns={"equity": "equity"}) for b in bh], cfg.risk.initial_capital)
            primary_parts = []
            for r in results:
                if r["variant"] == "baseline":
                    primary_parts.append(r["primary_only"]["cumulative_return"])
            summary["walkforward"]["buy_and_hold_return"] = float(bh_curve.iloc[-1] / bh_curve.iloc[0] - 1) if len(bh_curve) else None
            summary["walkforward"]["primary_only_return_compounded"] = float(np.prod([1 + x for x in primary_parts]) - 1)
            for name, v in wf_res.items():
                fin, adv = v["financial"], v["advanced"]
                print(f"[{name}] ret={fin['cumulative_return']:.2%} sharpe={fin['sharpe_ratio']:.2f} "
                      f"mdd={fin['maximum_drawdown']:.2%} pf={fin['profit_factor']:.2f} trades={fin['number_of_trades']} "
                      f"brier={adv['brier_score']:.4f} (raw {adv['brier_raw']:.4f}, ref {v['brier_reference']:.4f})")

        # 5 ---------------------------------------------------------------
        with timer("5. Monte Carlo OOS paralelo"):
            last = {r["variant"]: r for r in results if r["fold"] == max(f.fold for f in folds)}
            mc_tasks = []
            for variant, r in last.items():
                ts = build_mc_tasks(data, pd.Timestamp(r["period"]["test_start"]), pd.Timestamp(r["period"]["test_end"]),
                                    r["model"], r["threshold"], cfg, args.mc_paths)
                for t in ts:
                    t["variant"] = variant
                mc_tasks += ts
            counts = _worker_counts(max_workers, args.quick or args.skip_benchmarks, len(mc_tasks))
            if args.skip_benchmarks:
                counts = [counts[-1]]
            rows, mc_values, mc_last = benchmark_workload("montecarlo_paths", mc_path_task, mc_tasks, counts)
            bench_rows += rows
            equivalence["montecarlo"] = pd.DataFrame(mc_values).fillna(-1).equals(pd.DataFrame(mc_last).fillna(-1))
            mc = pd.DataFrame(mc_values)
            mc.insert(0, "variant", [t["variant"] for t in mc_tasks])
            (staging / "montecarlo").mkdir(exist_ok=True)
            mc.to_csv(staging / "montecarlo" / "paths.csv", index=False)
            summary["montecarlo"] = {v: g.drop(columns="variant").describe(percentiles=[0.05, 0.5, 0.95]).to_dict()
                                     for v, g in mc.groupby("variant")}
            summary["montecarlo_prob_positive"] = {v: float((g["return"] > 0).mean()) for v, g in mc.groupby("variant")}

        # 6 ---------------------------------------------------------------
        with timer("6. Escenarios masivos + benchmarks multiprocessing"):
            sc = generate_scenarios(data, n_paths=args.scenario_paths)
            sc_path = PROJECT_ROOT / "data" / "processed" / "scenarios" / f"eurusd_h1_bootstrap_{args.scenario_paths}paths.csv"
            summary["scenarios"] = write_scenarios_csv(sc, sc_path)
            summary["scenarios"]["path"] = str(sc_path.relative_to(PROJECT_ROOT))
            print(summary["scenarios"])
            paths = {pid: g.set_index(pd.to_datetime(g["timestamp"], utc=True))[["open", "high", "low", "close", "volume"]]
                     .rename(columns=str.capitalize) for pid, g in sc.groupby("path_id")}
            if not args.skip_benchmarks:
                fe_tasks = [(cfg.features, p) for p in paths.values()]
                counts = _worker_counts(max_workers, args.quick, len(fe_tasks))
                rows, fe_ref, fe_last = benchmark_workload("feature_engineering_paths", _feature_task, fe_tasks, counts)
                bench_rows += rows
                equivalence["feature_engineering"] = fe_ref == fe_last
                lab_tasks = []
                for p in paths.values():
                    tr = pd.concat([p.High - p.Low, (p.High - p.Close.shift()).abs(), (p.Low - p.Close.shift()).abs()],
                                   axis=1).max(axis=1)
                    frame = p.assign(atr=tr.rolling(cfg.features.atr_period).mean())
                    side = pd.Series(np.where(frame.Close >= frame.Close.shift(5), 1, -1), index=frame.index)
                    arr = LabelArrays.from_frame(frame, side)
                    n = len(frame)
                    halo = cfg.trade.max_holding_bars + 1
                    for a, b in chunk_bounds(n, 4):
                        lab_tasks.append((arr.slice(a, min(n, b + halo)), a, b, a, cfg.trade, default_costs(cfg.trade, cfg.risk)))
                counts = _worker_counts(max_workers, args.quick, len(lab_tasks))
                rows, lab_ref, _ = benchmark_workload("triple_barrier_domain_decomp", _chunk_task, lab_tasks, counts)
                bench_rows += rows
                # Equivalencia exacta con el kernel serial sin descomposición (camino 1).
                p1 = list(paths.values())[1]
                tr = pd.concat([p1.High - p1.Low, (p1.High - p1.Close.shift()).abs(), (p1.Low - p1.Close.shift()).abs()],
                               axis=1).max(axis=1)
                f1 = p1.assign(atr=tr.rolling(cfg.features.atr_period).mean())
                s1 = pd.Series(np.where(f1.Close >= f1.Close.shift(5), 1, -1), index=f1.index)
                full, *_ = triple_barrier_kernel(LabelArrays.from_frame(f1, s1), cfg.trade, default_costs(cfg.trade, cfg.risk))
                pieces = np.concatenate([r[1] for r in lab_ref[4:8]])
                equivalence["triple_barrier_halo"] = bool(np.array_equal(np.nan_to_num(full, nan=-9),
                                                                         np.nan_to_num(pieces, nan=-9)))

        # 7 ---------------------------------------------------------------
        with timer("7. Apache Spark"):
            from .distributed.spark_job import benchmark_spark, get_spark, run_job, spark_available

            if args.skip_spark or not spark_available():
                summary["spark"] = {"status": "skipped"}
            else:
                spark = get_spark(f"local[{min(max_workers, os.cpu_count() or 2)}]")
                try:
                    res = run_job(spark, str(sc_path))
                finally:
                    spark.stop()
                sp_dir = staging / "spark"
                sp_dir.mkdir(exist_ok=True)
                for key in ("quality", "label_stats", "session_profile", "daily_real", "sample"):
                    res[key].to_csv(sp_dir / f"{key}.csv", index=False)
                ls = res["label_stats"]
                summary["spark"] = {"status": "ok", "rows": res["rows"], "labeled_events": res["labeled_events"],
                                    "timings": res["timings"],
                                    "tp_rate_real": float(ls.loc[ls.path_id == 0, "tp_rate"].iloc[0]),
                                    "tp_rate_bootstrap_mean": float(ls.loc[ls.path_id > 0, "tp_rate"].mean()),
                                    "tp_rate_bootstrap_std": float(ls.loc[ls.path_id > 0, "tp_rate"].std()),
                                    "ohlc_violations": int(res["quality"]["ohlc_violations"].sum())}
                if not args.skip_benchmarks:
                    cores = tuple(n for n in (1, 2, 4, 8) if n <= (os.cpu_count() or 2))
                    if args.quick:
                        cores = (1, cores[-1])
                    sb = benchmark_spark(str(sc_path), cores)
                    bench_rows += sb.to_dict("records")

        # 8 ---------------------------------------------------------------
        with timer("8. Modelo final y artefactos"):
            art = PROJECT_ROOT / "artifacts" / "model_v2" if args.save_model else None
            summary["final_model"] = train_final_model(ds, cfg, "optimized", art)

        # 9 ---------------------------------------------------------------
        with timer("9. BI, figuras y resumen"):
            perf = scaling_table(bench_rows) if bench_rows else None
            if perf is not None:
                (staging / "performance").mkdir(exist_ok=True)
                pd.DataFrame(bench_rows).to_csv(staging / "performance" / "benchmark_raw.csv", index=False)
                perf.to_csv(staging / "performance" / "scaling.csv", index=False)
                summary["performance"] = perf.to_dict("records")
            summary["parallel_equivalence"] = equivalence
            tables = build_tables(data, wf_res, mc, perf, network_frame())
            write_tables(tables, staging / "bi", PROJECT_ROOT / "data" / "processed" / "bi")
            write_network_docs(PROJECT_ROOT / "docs" / "network" / "generated")
            curves = {f"{k} (OOS)": v["equity"] for k, v in wf_res.items()}
            curves["Buy & Hold"] = bh_curve
            context = {
                eda.fig_oos_equity: (curves, folds_all),
                eda.fig_reliability: (pd.concat([v["predictions"] for v in wf_res.values()]),),
                eda.fig_montecarlo: (mc,),
                eda.fig_monthly_heatmap: (wf_res["optimized"]["equity"],),
                eda.fig_importance: (summary["feature_importance"],),
                eda.fig_folds: (folds_all,),
            }
            if perf is not None:
                context[eda.fig_speedup] = (perf,)
            summary["result_figures"] = eda.save_all_results(context, fig_dir)
            # Rutas relativas al directorio final (no al staging).
            for key in ("eda_figures", "result_figures"):
                summary[key] = [str(Path(p).relative_to(staging)) for p in summary[key]]
            summary["leakage_controls"] = [
                "Features causales (ventanas hacia atrás, MTF con shift(1))",
                "Selección de features / tuning / pesos del ensamble solo con TRAIN de cada fold",
                "Calibración y umbral solo con VAL; TEST usado una única vez",
                f"Embargo de {cfg.trade.max_holding_bars} eventos entre TRAIN/VAL/TEST",
                "Monte Carlo remuestrea solo barras TEST del último fold (modelo no las vio)",
                "Backtest contiguo con entrada en el Open siguiente y costos (spread+comisión)",
            ]
            _write_json(staging / "summary.json", summary)

        os.replace(staging, final_dir)
        try:
            pointer = final_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            pointer = str(final_dir.resolve())
        _write_json(reports / "LATEST.json", {"run_id": run_id, "path": pointer})
        print(f"\nCorrida completa → {final_dir}")
        return summary
    except BaseException:
        if staging.exists():
            (staging / "FAILED").write_text("La corrida no terminó; LATEST.json no fue modificado.\n", encoding="utf-8")
        raise


def _feature_task(payload: tuple) -> int:
    from .features import FeatureEngineer

    feature_cfg, ohlcv = payload
    with contextlib.redirect_stdout(io.StringIO()):
        out = FeatureEngineer(feature_cfg).prepare(ohlcv)
    return int(out.notna().all(axis=1).sum())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sistema de analítica EUR/USD – corrida end-to-end")
    p.add_argument("--csv", default=str(PROJECT_ROOT / "data" / "raw" / "eurusd.csv"))
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--mc-paths", type=int, default=24)
    p.add_argument("--scenario-paths", type=int, default=30)
    p.add_argument("--quick", action="store_true", help="Benchmarks solo con n=1 y n=max")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--skip-spark", action="store_true")
    p.add_argument("--save-model", action="store_true", help="Guarda artifacts/model_v2")
    return p


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
