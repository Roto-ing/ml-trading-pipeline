# Este archivo: pruebas de que Spark da lo mismo que NumPy.
"""El etiquetado triple barrera de Spark (lead/ventanas JVM) coincide con el kernel NumPy."""

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.config import DataConfig, RiskConfig, TradeSpecification
from ml_trading_pipeline.execution import ExecutionCosts
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.distributed.spark_job import spark_available
from ml_trading_pipeline.labeling import LabelArrays, triple_barrier_kernel
from ml_trading_pipeline.scenarios import generate_scenarios, write_scenarios_csv

pytestmark = pytest.mark.skipif(not spark_available(), reason="PySpark/Java no disponibles")


def test_spark_labels_and_atr_match_numpy(tmp_path):
    from ml_trading_pipeline.distributed.spark_job import get_spark, run_job

    data = OHLCVDataLoader(DataConfig(synthetic_rows=1500, synthetic_seed=3)).simulate()
    csv = tmp_path / "sc.csv"
    write_scenarios_csv(generate_scenarios(data, n_paths=1, seed=1), csv)
    spark = get_spark("local[2]")
    try:
        res = run_job(spark, str(csv))
    finally:
        spark.stop()
    assert res["rows"] == 1500 + 1499
    sample = res["sample"].set_index(pd.to_datetime(res["sample"]["ts"], utc=True))

    # Spark lee el CSV (precios redondeados a 6 decimales): la referencia usa el mismo insumo.
    data = data.round(6)
    prev = data["Close"].shift(1)
    tr = pd.concat([data.High - data.Low, (data.High - prev).abs(), (data.Low - prev).abs()], axis=1).max(axis=1)
    ref = data.assign(atr=tr.rolling(56).mean())
    side = pd.Series(np.where(ref.Close >= ref.Close.shift(5), 1, -1), index=ref.index)
    trade = TradeSpecification(tp_atr_mult=1.5, sl_atr_mult=1.0, max_holding_bars=5)
    label, *_ = triple_barrier_kernel(LabelArrays.from_frame(ref, side), trade, ExecutionCosts.from_config(trade, RiskConfig()))
    expected = pd.Series(label, index=ref.index).reindex(sample.index)
    both = sample["label"].notna() & expected.notna()
    assert both.sum() > 1000
    assert (sample.loc[both, "label"].astype(float) == expected[both]).all()
    np.testing.assert_allclose(sample["atr"].dropna(), ref["atr"].reindex(sample.index).dropna(), rtol=1e-9)
