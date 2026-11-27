# Este archivo: pruebas de que la seleccion anidada no mira el futuro.
"""Selección anidada sin fuga: perturbar lo posterior al train de un fold no cambia lo que ese fold decide con su train."""

from __future__ import annotations

import pytest

from ml_trading_pipeline import execution_parity_v2 as v2


@pytest.fixture(scope="module")
def dev_market():
    try:
        from ml_trading_pipeline.alpha_data import load_market
        from ml_trading_pipeline.execution_parity_audit import dev_market as dev

        return dev(load_market())
    except Exception as exc:                                           # sin datos reales descargados
        pytest.skip(f"sin datos reales: {type(exc).__name__}")


def test_family_selection_scaler_rule_scale_and_candidate_do_not_leak_future_data(dev_market):
    out = v2.nested_no_leakage_check(dev_market, n_rows=v2.MIN_NESTED_ROWS, n_folds=2)
    assert out["family_selection_fold1_identical"], "la selección de familias del fold 1 cambió al perturbar datos posteriores a su train"
    assert out["family_selection_later_fold_changes_when_future_perturbed"] is True, "control positivo: los folds posteriores SÍ deben ver el cambio"
    failed = [k for k, ok in out["checks"].items() if not ok]
    assert not failed, failed
    assert out["passed"]


def test_stability_table_from_the_saved_selection(tmp_path):
    import json

    def verdict(fam: str, keep: bool, timing: bool = True, direction: bool = False, delta: float = 0.001) -> dict:
        return {"family": fam, "keep": keep, "timing_keep": timing, "direction_keep": direction, "delta_auc_if_removed": delta}

    sel = {"1": {"kept": ["trend"], "verdicts": [verdict("trend", True), verdict("ret", False, False)]},
           "2": {"kept": ["trend", "ret"], "verdicts": [verdict("trend", True), verdict("ret", True, True, True, 0.003)]},
           "3": {"kept": [], "verdicts": [verdict("trend", False, False), verdict("ret", False, False)]}}
    path = tmp_path / "nested_selection.json"
    path.write_text(json.dumps(sel), encoding="utf-8")
    by_family, by_fold, summary = v2.nested_stability(path)
    fam = by_family.set_index("family")
    assert fam.loc["trend", "kept_in_folds"] == 2 and fam.loc["ret", "kept_in_folds"] == 1 and fam.loc["ret", "direction_keep_folds"] == 1
    assert list(by_fold["jaccard"].round(3)) == [0.5, 0.0] and summary["mean_consecutive_jaccard"] == pytest.approx(0.25)
    assert summary["never_kept"] == [] and summary["always_kept"] == [] and summary["direction_keep_any"] is True
