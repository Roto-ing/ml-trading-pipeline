# Este archivo: prueba larga: los experimentos dan lo mismo si se repiten.
"""Reproducibilidad extremo a extremo del registro de experimentos (opt-in: toma varios minutos).

Activar con ``ML_TRADING_SLOW_TESTS=1`` y los datos reales exportados en ``data/raw``.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest

from ml_trading_pipeline import experiments
from ml_trading_pipeline.data_sources import RAW_DIR

slow = pytest.mark.skipif(
    os.environ.get("ML_TRADING_SLOW_TESTS") != "1" or not (RAW_DIR / experiments.PRIMARY_FILE).exists(),
    reason="opt-in: ML_TRADING_SLOW_TESTS=1 y datos reales en data/raw")


def _run(reports):
    assert experiments.main(["--quick", "--workers", "2", "--reports-dir", str(reports)]) == 0
    latest = json.loads((reports / "EXPERIMENTS_LATEST.json").read_text(encoding="utf-8"))
    run_dir = reports / "experiments" / latest["run_id"]
    return (json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), pd.read_csv(run_dir / "registry.csv"),
            reports / "experiments" / "registry.jsonl")


@slow
def test_same_data_and_config_reproduce_the_same_decision_and_registry(tmp_path):
    s1, r1, log1 = _run(tmp_path / "a")
    s2, r2, _ = _run(tmp_path / "b")
    assert s1["chosen"] == s2["chosen"] and s1["chosen_config_hash"] == s2["chosen_config_hash"]
    assert s1["decision"]["state"] == s2["decision"]["state"]
    keys = ["exp_id", "config_hash", "val_folds_accepted", "val_rank_lcb_r", "dev_state", "decision"]
    pd.testing.assert_frame_equal(r1[keys], r2[keys])
    assert s1["holdout"]["deployed"]["reproduced_exactly"] and s2["holdout"]["deployed"]["reproduced_exactly"]
    assert s1["holdout"]["strategy"] == s2["holdout"]["strategy"]
    # El registro histórico es append-only: una línea por experimento de la corrida, sin mezclar corridas.
    lines = [json.loads(x) for x in log1.read_text(encoding="utf-8").strip().splitlines()]
    assert len(lines) == len(r1) and {x["run_id"] for x in lines} == {s1["run_id"]}
    assert [x["exp_id"] for x in lines] == list(r1["exp_id"]) or sorted(x["exp_id"] for x in lines) == sorted(r1["exp_id"])


def test_abstain_or_research_only_never_opens_positions():
    from ml_trading_pipeline.strategy_state import ABSTAIN, RESEARCH_ONLY, VALIDATED, may_open_positions

    assert may_open_positions(VALIDATED, 0.55) and not may_open_positions(VALIDATED, float("inf"))
    assert not may_open_positions(ABSTAIN, 0.55) and not may_open_positions(RESEARCH_ONLY, 0.55)
