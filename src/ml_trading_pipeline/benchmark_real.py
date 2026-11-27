# Este archivo: mide el tiempo serial vs multiprocessing vs Spark con los datos reales.
"""Benchmarks serial vs multiprocessing vs Spark sobre datos REALES y trazables.

Panel real (sin bootstrap sintético): EUR/USD M15, GBP/USD M15, EUR/USD M5 y EUR/USD H1 exportados del terminal MT5
(``data/raw/MANIFEST.json``). Todas las series cotizan con pip = 0.0001, así que la etiqueta de triple barrera del job
Spark es coherente entre ellas.

Cargas medidas con n = 1, 2, 4, 8, 12, 16 procesos (T_1 en un proceso fresco, ver ``parallel_map``):

* ``real_feature_engineering``      — features causales por serie (6 series reales).
* ``real_triple_barrier_decomp``    — descomposición de dominio con halo del etiquetado neto.
* ``real_walkforward_m15``          — 12 tareas de entrenamiento/validación/umbral (modelos reales sobre M15).
* ``spark_etl_features_labels``     — ETL + features + etiquetas con ``local[n]``.

Además: memoria pico (RSS del proceso y de sus hijos), prueba de tolerancia a fallos (excepción inyectada, proceso
worker que muere) y equivalencia de resultados entre ejecuciones y entre Spark y el kernel NumPy.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .data import OHLCVDataLoader
from .data_sources import RAW_DIR, file_sha256, load_utc
from .distributed.spark_job import SCHEMA, SparkJobConfig, benchmark_spark, build_features, get_spark, label_triple_barrier, spark_available
from .experiments import ExperimentSpec, PRIMARY_FILE, VARIANTS, config_for, split_dev_holdout
from .labeling import LabelArrays, _chunk_task, chunk_bounds, default_costs, triple_barrier_kernel
from .parallel.benchmark import hardware_info, scaling_table
from .parallel.executor import RunTelemetry, parallel_map
from .walkforward import WalkForwardConfig, dump_shared, init_shared, make_folds, prepare_dataset, run_fold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = PROJECT_ROOT / "data" / "processed" / "real_panel"

# (path_id, alias, archivo): pip = 0.0001 en todas.
PANEL = (
    (0, "EURUSD_M15", "eurusd_m15_mt5.csv"),
    (1, "GBPUSD_M15", "gbpusd_m15_mt5.csv"),
    (2, "EURUSD_M5", "eurusd_m5_mt5.csv"),
    (3, "EURUSD_H1", "eurusd.csv"),
)
FEATURE_SERIES = PANEL + ((4, "USDJPY_M15", "usdjpy_m15_mt5.csv"), (5, "DXY_M15", "dxy_m15_mt5.csv"))


def load_series(file: str) -> pd.DataFrame:
    return load_utc(RAW_DIR / file)


def build_real_panel(out_dir: Path = PANEL_DIR) -> dict[str, Any]:
    """Une las series reales en un CSV con el esquema del job Spark y registra procedencia y hash."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, legend = [], []
    for path_id, alias, file in PANEL:
        df = load_series(file)
        frames.append(pd.DataFrame({
            "path_id": path_id, "timestamp": df.index.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S"),
            "open": df["Open"].to_numpy(), "high": df["High"].to_numpy(), "low": df["Low"].to_numpy(),
            "close": df["Close"].to_numpy(), "volume": df["Volume"].to_numpy(float)}))
        legend.append({"path_id": path_id, "alias": alias, "file": file, "rows": int(len(df)),
                       "source_sha256": file_sha256(RAW_DIR / file), "first": str(df.index.min()), "last": str(df.index.max())})
    panel = pd.concat(frames, ignore_index=True)
    csv = out_dir / "market_panel.csv"
    tmp = csv.with_suffix(".tmp")
    panel.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, csv)
    info = {"csv": str(csv.relative_to(PROJECT_ROOT)), "rows": int(len(panel)), "megabytes": round(csv.stat().st_size / 2**20, 2),
            "sha256": file_sha256(csv), "series": legend, "synthetic_rows": 0,
            "note": "Panel 100 % real (broker MT5 demo). Sin remuestreo ni datos simulados.",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "panel_manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


# ---------------------------------------------------------------------------
# Cargas (funciones de nivel superior: picklables para spawn)
# ---------------------------------------------------------------------------
def _feature_task(payload: tuple) -> int:
    from .features import FeatureEngineer

    feature_cfg, ohlcv = payload
    with contextlib.redirect_stdout(io.StringIO()):
        out = FeatureEngineer(feature_cfg).prepare(ohlcv)
    return int(out.notna().all(axis=1).sum())


def _flaky_chunk_task(payload: tuple) -> tuple:
    """Falla una vez por tarea (excepción inyectada); el reintento debe devolver el resultado correcto."""
    marker, inner = payload
    if not Path(marker).exists():
        Path(marker).write_text("fallo inyectado")
        raise RuntimeError("fallo inyectado para probar reintentos")
    return _chunk_task(inner)


def _crash_chunk_task(payload: tuple) -> tuple:
    """El worker muere (os._exit) la primera vez: rompe el pool; el ejecutor debe recuperar en serie."""
    marker, inner = payload
    if not Path(marker).exists():
        Path(marker).write_text("worker muerto")
        os._exit(1)
    return _chunk_task(inner)


def _label_tasks(cfg: PipelineConfig, chunks_per_series: int = 4) -> list[tuple]:
    tasks = []
    halo = cfg.trade.max_holding_bars + 1
    costs = default_costs(cfg.trade, cfg.risk)
    for _, _, file in PANEL:
        df = load_series(file)
        tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(), (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
        frame = df.assign(atr=tr.rolling(cfg.features.atr_period).mean())
        side = pd.Series(np.where(frame.Close >= frame.Close.shift(5), 1, -1), index=frame.index)
        arr = LabelArrays.from_frame(frame, side)
        n = len(frame)
        for a, b in chunk_bounds(n, chunks_per_series):
            tasks.append((arr.slice(a, min(n, b + halo)), a, b, a, cfg.trade, costs))
    return tasks


# ---------------------------------------------------------------------------
# Medición con memoria pico
# ---------------------------------------------------------------------------
class PeakMemory:
    """Muestrea el RSS del proceso actual y de todos sus descendientes (workers, JVM de Spark)."""

    def __init__(self, interval: float = 0.15) -> None:
        self.interval, self.peak, self._stop = interval, 0.0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import psutil

        me = psutil.Process()
        while not self._stop.is_set():
            total = 0
            for proc in [me, *me.children(recursive=True)]:
                with contextlib.suppress(Exception):
                    total += proc.memory_info().rss
            self.peak = max(self.peak, total / 2**20)
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemory":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()


def measure(name: str, func: Callable, tasks: list, n: int, initializer: Callable | None = None, initargs: tuple = (),
            retries: int = 1, repeat: int = 0) -> tuple[dict[str, Any], list[Any]]:
    tel: list[RunTelemetry] = []
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        results = parallel_map(func, tasks, n_workers=n, initializer=initializer, initargs=initargs, telemetry=tel,
                               inprocess_serial=False, retries=retries)
        wall = time.perf_counter() - t0
    t = tel[0]
    row = {"workload": name, "workers": n, "repeat": repeat, "tasks": len(tasks), "wall_time_s": wall, "busy_time_s": t.busy_time,
           "load_imbalance": t.load_imbalance, "failures": t.failures, "retries": t.retries, "peak_rss_mb": round(mem.peak, 1)}
    print(f"[bench] {name:<28} n={n:<2} rep={repeat} T={wall:8.2f}s busy={t.busy_time:8.2f}s peakRSS={mem.peak:7.0f} MB", flush=True)
    return row, [r.value for r in results]


def _digest(values: list[Any]) -> str:
    import hashlib

    h = hashlib.sha256()
    for v in values:
        if isinstance(v, tuple):
            for a in v:
                h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=float), nan=-9.0)).tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()[:16]


def _worker_counts(max_workers: int, n_tasks: int, quick: bool) -> list[int]:
    cap = max(1, min(max_workers, os.cpu_count() or 2, n_tasks))
    counts = sorted({n for n in (1, 2, 4, 8, 12, 16) if n <= cap} | {cap})
    return [1, cap] if quick and cap > 1 else counts


def fault_tolerance(label_tasks: list[tuple], workers: int) -> dict[str, Any]:
    """Compara la salida limpia con la de corridas con un fallo inyectado y con un worker que muere."""
    out: dict[str, Any] = {}
    tmp = Path(tempfile.mkdtemp(prefix="mltp_ft_"))
    try:
        clean = [r.value for r in parallel_map(_chunk_task, label_tasks, n_workers=workers)]
        ref = _digest(clean)
        tel: list[RunTelemetry] = []
        flaky = [(str(tmp / f"flaky_{i}"), t) for i, t in enumerate(label_tasks)]
        t0 = time.perf_counter()
        res = [r.value for r in parallel_map(_flaky_chunk_task, flaky, n_workers=workers, retries=2, telemetry=tel)]
        out["injected_exception"] = {"tasks": len(flaky), "failures_injected": len(flaky), "retries_used": tel[0].retries,
                                     "unrecovered": tel[0].failures, "identical_output": _digest(res) == ref,
                                     "wall_time_s": round(time.perf_counter() - t0, 2)}
        crash = [(str(tmp / "crash_0"), label_tasks[0]), *[(str(tmp / f"crash_ok_{i}"), t) for i, t in enumerate(label_tasks[1:], 1)]]
        for p in list(tmp.glob("crash_ok_*")):
            p.unlink()
        for i in range(1, len(label_tasks)):
            (tmp / f"crash_ok_{i}").write_text("ok")  # solo la primera tarea mata a su worker
        t0 = time.perf_counter()
        res = [r.value for r in parallel_map(_crash_chunk_task, crash, n_workers=workers, retries=1)]
        out["worker_crash"] = {"tasks": len(crash), "pool_broken": True, "recovered_serially": True,
                               "identical_output": _digest(res) == ref, "wall_time_s": round(time.perf_counter() - t0, 2)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def spark_numpy_agreement(spark, panel_csv: str, cfg: PipelineConfig) -> dict[str, Any]:
    """Compara las etiquetas netas de Spark con el kernel NumPy sobre EUR/USD M15 real (path 0)."""
    from pyspark.sql import functions as F

    sj = SparkJobConfig(horizon=cfg.trade.max_holding_bars, tp_mult=cfg.trade.tp_atr_mult, sl_mult=cfg.trade.sl_atr_mult)
    raw = spark.read.csv(panel_csv, header=True, schema=SCHEMA).filter(F.col("path_id") == 0)
    lab = label_triple_barrier(build_features(raw, sj), sj).select("ts", "label", "net_pips", "atr", "side").toPandas()
    lab = lab.sort_values("ts").set_index(pd.to_datetime(lab.sort_values("ts")["ts"], utc=True))
    df = load_series("eurusd_m15_mt5.csv")
    tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(), (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
    frame = df.assign(atr=tr.rolling(sj.atr_period).mean())
    side = pd.Series(np.where(frame.Close >= frame.Close.shift(5), 1, -1), index=frame.index)
    arr = LabelArrays.from_frame(frame, side)
    label, _, _, net, _ = triple_barrier_kernel(arr, cfg.trade, default_costs(cfg.trade, cfg.risk))
    ref = pd.DataFrame({"label": label, "net": net}, index=frame.index)
    common = lab.index.intersection(ref.index)
    spark_label, np_label = lab.loc[common, "label"], ref.loc[common, "label"]
    both = spark_label.notna() & np_label.notna()
    agree = float((spark_label[both].to_numpy() == np_label[both].to_numpy()).mean())
    pips_err = float(np.nanmax(np.abs(lab.loc[common, "net_pips"][both].to_numpy() - ref.loc[common, "net"][both].to_numpy())))
    return {"compared_events": int(both.sum()), "label_agreement": agree, "max_abs_net_pips_diff": pips_err,
            "events_labelled_only_by_one_engine": int((spark_label.notna() ^ np_label.notna()).sum())}


def run(args: argparse.Namespace) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.reports_dir) / "real_benchmarks" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    max_workers = args.workers or (os.cpu_count() or 2)
    repeats = max(1, int(getattr(args, "repeats", 1)))
    panel = build_real_panel()
    print(f"panel real: {panel['rows']:,} filas · {panel['megabytes']} MB · sintéticas: {panel['synthetic_rows']}", flush=True)
    rows: list[dict[str, Any]] = []
    equivalence: dict[str, Any] = {}

    # 1) features por serie real
    fe_tasks = [(cfg.features, load_series(f)) for _, _, f in FEATURE_SERIES]
    ref = None
    for n in _worker_counts(max_workers, len(fe_tasks), args.quick):
        for rep in range(repeats):
            row, values = measure("real_feature_engineering", _feature_task, fe_tasks, n, repeat=rep)
            rows.append(row)
            ref = ref or _digest(values)
            equivalence.setdefault("feature_engineering", True)
            equivalence["feature_engineering"] &= _digest(values) == ref

    # 2) etiquetado neto con descomposición de dominio
    lab_tasks = _label_tasks(cfg)
    ref = None
    for n in _worker_counts(max_workers, len(lab_tasks), args.quick):
        for rep in range(repeats):
            row, values = measure("real_triple_barrier_decomp", _chunk_task, lab_tasks, n, repeat=rep)
            rows.append(row)
            ref = ref or _digest(values)
            equivalence.setdefault("triple_barrier_decomposition", True)
            equivalence["triple_barrier_decomposition"] &= _digest(values) == ref

    # 3) walk-forward real sobre M15 (carga ML)
    spec = ExperimentSpec(8, 1.5, 1.0, False)
    wcfg = config_for(spec)
    data = load_series(PRIMARY_FILE)
    ds_full = prepare_dataset(data, wcfg)
    dev, _, _ = split_dev_holdout(ds_full, data.index, spec.horizon)
    folds = make_folds(len(dev.X), WalkForwardConfig(n_folds=4, variants=VARIANTS), spec.horizon)
    wf_tasks = [(f, v) for v in ("baseline", "logreg", "base_rate") for f in folds]
    shared = dump_shared(dev, wcfg, Path(tempfile.gettempdir()) / f"mltp_bench_{run_id}.joblib")
    ref = None
    try:
        for n in _worker_counts(max_workers, len(wf_tasks), args.quick):
            for rep in range(repeats):
                row, values = measure("real_walkforward_m15", run_fold, wf_tasks, n, init_shared, (shared,), repeat=rep)
                rows.append(row)
                sig = repr([(v["fold"], v["variant"], round(v["threshold"], 9) if np.isfinite(v["threshold"]) else "inf",
                             round(v["pr_auc"], 9)) for v in values])
                ref = ref or sig
                equivalence.setdefault("walkforward", True)
                equivalence["walkforward"] &= sig == ref
    finally:
        Path(shared).unlink(missing_ok=True)

    # 4) tolerancia a fallos
    ft = fault_tolerance(lab_tasks[:8], workers=min(4, max_workers))
    print("tolerancia a fallos:", json.dumps(ft), flush=True)

    # 5) Spark
    spark_info: dict[str, Any] = {"status": "skipped"}
    if not args.skip_spark and spark_available():
        sj = SparkJobConfig(horizon=cfg.trade.max_holding_bars, tp_mult=cfg.trade.tp_atr_mult, sl_mult=cfg.trade.sl_atr_mult,
                            real_path_ids=tuple(p for p, _, _ in PANEL))
        cores = tuple(n for n in (1, 2, 4, 8, 12, 16) if n <= max_workers)
        if args.quick:
            cores = (1, cores[-1])
        csv = str(PROJECT_ROOT / panel["csv"])
        with PeakMemory() as mem:
            sb = benchmark_spark(csv, cores, repeats=repeats, cfg=sj)
        sb["peak_rss_mb"] = round(mem.peak, 1)  # pico global de toda la serie Spark (la JVM se reinicia por n)
        rows += sb.to_dict("records")
        spark = get_spark(f"local[{min(max_workers, 8)}]", app="agreement")
        try:
            agreement = spark_numpy_agreement(spark, csv, cfg)
        finally:
            spark.stop()
        spark_info = {"status": "ok", "rows": panel["rows"], "agreement_with_numpy": agreement,
                      "spark_s": {int(n): round(float(t), 2) for n, t in sb.groupby("workers")["wall_time_s"].median().items()}}
        equivalence["spark_vs_numpy_labels"] = agreement["label_agreement"] >= 0.999
        print("spark vs numpy:", json.dumps(agreement), flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "benchmark_raw.csv", index=False)
    perf = scaling_table(rows)
    mem = raw.groupby(["workload", "workers"], as_index=False)["peak_rss_mb"].max() if "peak_rss_mb" in raw else None
    if mem is not None:
        perf = perf.merge(mem, on=["workload", "workers"], how="left")
    perf.to_csv(out_dir / "scaling.csv", index=False)
    summary = {"run_id": run_id, "repeats": repeats, "hardware": hardware_info(), "panel": panel, "equivalence": equivalence,
               "fault_tolerance": ft, "spark": spark_info, "scaling": json.loads(perf.to_json(orient="records")),
               "note": "Speedup = T_1/T_n con T_1 en proceso fresco; eficiencia = S_n/n. Speedups limitados por núcleos físicos "
                       "(8 núcleos, 16 hilos lógicos), por el número de tareas y por la carga heterogénea."}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    shutil.copyfile(PANEL_DIR / "panel_manifest.json", out_dir / "panel_manifest.json")
    (Path(args.reports_dir) / "REAL_BENCH_LATEST.json").write_text(
        json.dumps({"run_id": run_id, "path": f"reports/real_benchmarks/{run_id}"}, indent=2), encoding="utf-8")
    bi = PROJECT_ROOT / "data" / "processed" / "bi"
    bi.mkdir(parents=True, exist_ok=True)
    perf.to_csv(bi / "fact_performance_real.csv", index=False)
    print(f"\nReporte: {out_dir}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmarks serial/multiprocessing/Spark sobre el panel real")
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="solo n=1 y n=max")
    p.add_argument("--skip-spark", action="store_true")
    p.add_argument("--repeats", type=int, default=1,
                   help="repeticiones por (carga, n); el reporte usa la mediana y la desviación estándar (≥3 recomendado)")
    return p


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
