# Este archivo: simulacion Monte Carlo fuera de muestra, en paralelo.
"""Monte Carlo fuera de muestra del modelo congelado (carga CPU-bound paralela).

Cada tarea = un camino: warm-up real (solo para calentar indicadores) +
bloque TEST remuestreado → features → lado primario → triple barrera (kernel
NumPy) → probabilidades del modelo congelado → backtest contiguo → métricas.

El modelo y su umbral provienen del último fold walk-forward, que **no vio**
las barras del bloque TEST: la distribución resultante es estrictamente OOS.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any

import numpy as np
import pandas as pd

from .advanced_metrics import brier_score
from .config import PipelineConfig
from .features import FeatureEngineer
from .labeling import LabelArrays, default_costs, triple_barrier_kernel
from .metrics import FinancialMetrics, infer_periods_per_year
from .scenarios import bootstrap_path
from .simulation import simulate
from .targets import executable_sides, generate_primary_sides


def build_mc_tasks(
    data: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    model: Any,
    threshold: float,
    cfg: PipelineConfig,
    n_paths: int,
    warmup_bars: int = 2500,
    seed: int = 7,
) -> list[dict[str, Any]]:
    test = data.loc[test_start:test_end]
    start_pos = data.index.get_loc(test.index[0])
    warm = data.iloc[max(0, start_pos - warmup_bars):start_pos]
    tasks = []
    for k, child in enumerate(np.random.SeedSequence(seed).spawn(n_paths), start=1):
        tasks.append({
            "path_id": k, "warm": warm, "source": test, "model": model, "threshold": float(threshold),
            "cfg": cfg, "seed": child,
        })
    return tasks


def mc_path_task(task: dict[str, Any]) -> dict[str, Any]:
    from threadpoolctl import threadpool_limits

    cfg: PipelineConfig = task["cfg"]
    warm, source = task["warm"], task["source"]
    rng = np.random.default_rng(task["seed"])
    boot = bootstrap_path(source, source.index, float(warm["Close"].iloc[-1]), 48, rng)
    data = pd.concat([warm, boot])
    with threadpool_limits(limits=1), contextlib.redirect_stdout(io.StringIO()):
        features = FeatureEngineer(cfg.features).prepare(data)
        # Mismas señales ejecutables y mismo contrato neto que el backtest y el servicio live.
        sides = executable_sides(generate_primary_sides(features, features), features, cfg.trade)
        arr = LabelArrays.from_frame(features, sides)
        label, *_ = triple_barrier_kernel(arr, cfg.trade, default_costs(cfg.trade, cfg.risk))
        model = task["model"]
        cols = model.feature_columns_
        in_eval = features.index >= boot.index[0]
        mask = in_eval & sides.ne(0).to_numpy() & np.isfinite(label) & features[cols].notna().all(axis=1).to_numpy()
        events = features.index[mask]
        if len(events) == 0:
            return {"path_id": task["path_id"], "events": 0}
        p = model.predict_probability(features.loc[events])
        y = label[mask]
        proba = pd.Series(p, index=events)
        trades, equity = simulate(data, features, proba, sides, cfg, task["threshold"])
    fin = FinancialMetrics.report(trades, equity["equity"])
    fin["sharpe_ratio"] = FinancialMetrics.sharpe_ratio(equity["equity"], infer_periods_per_year(data.index))
    primary, peq = simulate(data, features, pd.Series(1.0, index=events), sides, cfg, 1.0)
    return {
        "path_id": task["path_id"], "events": int(len(events)), "positive_rate": float(np.mean(y)),
        "brier": brier_score(y, p), "brier_reference": float(np.mean((np.mean(y) - y) ** 2)),
        "return": fin["cumulative_return"], "sharpe": fin["sharpe_ratio"], "max_drawdown": fin["maximum_drawdown"],
        "profit_factor": fin["profit_factor"], "trades": fin["number_of_trades"], "win_rate": fin["win_rate"],
        "primary_return": FinancialMetrics.cumulative_return(peq["equity"]),
        "buy_and_hold_return": float(boot["Close"].iloc[-1] / boot["Close"].iloc[0] - 1.0),
    }
