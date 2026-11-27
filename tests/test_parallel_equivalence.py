# Este archivo: pruebas de que paralelo da el mismo resultado que serial.
"""El paralelismo no debe cambiar resultados: equivalencia exacta serial ↔ paralelo."""

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.config import DataConfig, FeatureConfig, TradeSpecification
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.labeling import label_events_parallel, label_events_serial
from ml_trading_pipeline.parallel.benchmark import amdahl_speedup, fit_amdahl, karp_flatt, scaling_table
from ml_trading_pipeline.parallel.executor import parallel_map
from ml_trading_pipeline.targets import TargetBuilder, generate_primary_sides


@pytest.fixture(scope="module")
def features():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=3000, synthetic_seed=11)).simulate()
    return FeatureEngineer(FeatureConfig()).prepare(data)


def _square(x):
    return x * x


def _flaky(x):
    if x == 3:
        raise ValueError("fallo determinista")
    return x


def test_kernel_matches_target_builder(features):
    trade = TradeSpecification()
    builder = TargetBuilder(trade_specification=trade)
    target, events, _ = builder.build_meta_labels(features)
    sides = generate_primary_sides(features, None)
    fast = label_events_serial(features, sides, trade)
    pd.testing.assert_series_equal(fast["target"], target, check_names=False)
    common = events.index
    np.testing.assert_allclose(fast.loc[common, "ret"].to_numpy(), events["ret"].to_numpy())


@pytest.mark.parametrize("workers,chunks", [(1, 7), (2, 5), (3, 13)])
def test_domain_decomposition_with_halo_is_exact(features, workers, chunks):
    trade = TradeSpecification()
    sides = generate_primary_sides(features, None)
    serial = label_events_serial(features, sides, trade)
    parallel = label_events_parallel(features, sides, trade, n_workers=workers, n_chunks=chunks)
    pd.testing.assert_frame_equal(serial, parallel)


def test_parallel_map_preserves_order_and_values():
    res = parallel_map(_square, list(range(10)), n_workers=2)
    assert [r.value for r in res] == [i * i for i in range(10)]
    assert all(r.ok for r in res)


def test_parallel_map_reports_failures_without_crashing():
    res = parallel_map(_flaky, list(range(5)), n_workers=2, retries=1, raise_on_error=False)
    failed = [r for r in res if not r.ok]
    assert len(failed) == 1 and failed[0].index == 3 and failed[0].attempts == 2
    with pytest.raises(RuntimeError):
        parallel_map(_flaky, list(range(5)), n_workers=1, retries=0)


def test_speedup_efficiency_math():
    assert karp_flatt(4.0, 4) == pytest.approx(0.0)
    f = fit_amdahl([1, 2, 4, 8], amdahl_speedup(np.array([1, 2, 4, 8]), 0.1))
    assert f == pytest.approx(0.1, abs=1e-3)
    rows = [{"workload": "w", "workers": n, "repeat": 0, "tasks": 8, "wall_time_s": 8.0 / n,
             "load_imbalance": 1.0, "failures": 0} for n in (1, 2, 4)]
    table = scaling_table(rows)
    assert table["speedup"].tolist() == pytest.approx([1, 2, 4])
    assert table["efficiency"].tolist() == pytest.approx([1, 1, 1])
