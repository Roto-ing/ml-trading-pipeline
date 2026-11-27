# Este archivo: pruebas de paralelo, fallos y Spark con datos reales.
"""Multiprocessing: equivalencia serial/paralelo, tolerancia a fallos y acuerdo Spark↔NumPy sobre datos reales."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_trading_pipeline.benchmark_real import PANEL_DIR, PRIMARY_FILE, RAW_DIR, _digest, fault_tolerance, spark_numpy_agreement
from ml_trading_pipeline.config import DataConfig, PipelineConfig
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.distributed.spark_job import spark_available
from ml_trading_pipeline.labeling import LabelArrays, _chunk_task, chunk_bounds, default_costs, triple_barrier_kernel
from ml_trading_pipeline.parallel.executor import parallel_map

REAL_FILE = RAW_DIR / PRIMARY_FILE


def _tasks(chunks: int = 4):
    cfg = PipelineConfig()
    df = OHLCVDataLoader(DataConfig(synthetic_rows=4000, synthetic_seed=5)).simulate()
    tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(), (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
    frame = df.assign(atr=tr.rolling(cfg.features.atr_period).mean())
    side = pd.Series(1, index=frame.index)
    arr = LabelArrays.from_frame(frame, side)
    n, halo = len(frame), cfg.trade.max_holding_bars + 1
    costs = default_costs(cfg.trade, cfg.risk)
    tasks = [(arr.slice(a, min(n, b + halo)), a, b, a, cfg.trade, costs) for a, b in chunk_bounds(n, chunks)]
    return cfg, arr, costs, tasks


def test_domain_decomposition_with_halo_equals_the_full_series_kernel():
    cfg, arr, costs, tasks = _tasks()
    full, *_ = triple_barrier_kernel(arr, cfg.trade, costs)
    parts = [r.value for r in parallel_map(_chunk_task, tasks, n_workers=2)]
    serial = [r.value for r in parallel_map(_chunk_task, tasks, n_workers=1)]
    assert _digest(parts) == _digest(serial)  # el nº de workers no cambia el resultado
    import numpy as np

    stitched = np.full(len(full), np.nan)
    for (_, start, stop, *_), (res_start, label, *_) in zip(tasks, parts):
        assert res_start == start
        stitched[start:start + label.size] = label
    both = ~np.isnan(stitched) & ~np.isnan(full)
    assert (stitched[both] == full[both]).all()


def test_injected_failures_are_recovered_with_identical_output():
    _, _, _, tasks = _tasks()
    ft = fault_tolerance(tasks[:4], workers=2)
    assert ft["injected_exception"]["unrecovered"] == 0 and ft["injected_exception"]["retries_used"] >= 1
    assert ft["injected_exception"]["identical_output"]
    assert ft["worker_crash"]["identical_output"]  # el pool roto se recupera sin perder ni alterar resultados


@pytest.mark.skipif(not spark_available() or not REAL_FILE.exists(), reason="requiere Java/PySpark y los datos reales exportados")
def test_spark_labels_match_numpy_kernel_on_real_eurusd_m15():
    from ml_trading_pipeline.distributed.spark_job import get_spark

    panel = PANEL_DIR / "market_panel.csv"
    if not panel.exists():
        pytest.skip("ejecuta benchmark_real para construir el panel real")
    spark = get_spark("local[2]", app="pytest-agreement")
    try:
        agreement = spark_numpy_agreement(spark, str(panel), PipelineConfig())
    finally:
        spark.stop()
    assert agreement["label_agreement"] >= 0.999
    assert agreement["max_abs_net_pips_diff"] < 1e-6
    assert agreement["compared_events"] > 50_000
