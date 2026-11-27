# Este archivo: pruebas de las puertas y la multiplicidad de H1/H4.
"""Multiplicidad acumulada y puertas G1–G11 de la familia nueva: cada puerta se activa por separado, los controles detectan un canal defectuoso, el Reality Check conserva potencia
con la matriz acumulada, el reparto por folds de series diarias y el ensamblado de extremo a extremo sobre las corridas reales (sin tocar puntero, documento ni holdout)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import htf_multiplicity as M
from ml_trading_pipeline.multiple_testing import reality_check
from ml_trading_pipeline.paper_validation import GATES

GOOD = {"variant": "htf:good", "source": "htf", "n": 150, "mean_r": 0.12, "ci_lo": 0.02, "pf": 1.4, "pos_folds": 4, "best_fold_share": 0.35, "mean_r_x1_5": 0.10, "max_dd": -0.05}
GOOD_VARIANTS = pd.DataFrame([{"variant": "htf:good", "psr_vs_0": 0.97, "dsr_n_eff": 0.95}])
RC_OK = {"rc_p": 0.04, "spa_p": 0.03}


def gates_for(row: dict, rc: dict | None = None, parity: bool = True, variants: pd.DataFrame | None = None) -> pd.Series:
    out = M.gate_table(pd.DataFrame([row]), GOOD_VARIANTS if variants is None else variants, RC_OK if rc is None else rc, parity)
    return out.iloc[0]


# ---------------------------------------------------------------------------
# Puertas
# ---------------------------------------------------------------------------

def test_a_row_that_meets_every_gate_passes_all_eleven():
    g = gates_for(GOOD)
    assert bool(g["all_gates"]) and int(g["gates_passed_of_11"]) == 11
    assert all(bool(g[x]) for x in GATES + ["G10_rc_spa", "G11_parity"])


@pytest.mark.parametrize("patch,gate", [({"n": 99}, GATES[0]), ({"mean_r": -0.01, "ci_lo": -0.2}, GATES[1]), ({"ci_lo": -0.001}, GATES[2]), ({"pf": 1.09}, GATES[3]),
                                         ({"pos_folds": 2}, GATES[4]), ({"best_fold_share": 0.51}, GATES[5]), ({"mean_r_x1_5": -0.001}, GATES[6]), ({"max_dd": -0.16}, GATES[7])])
def test_each_threshold_gate_blocks_independently(patch, gate):
    g = gates_for({**GOOD, **patch})
    assert not bool(g[gate]) and not bool(g["all_gates"])
    implied = {GATES[1]: {GATES[2]}}                                          # en esta fila, una media negativa arrastra su LCB: ambas puertas fallan juntas
    others = [x for x in GATES + ["G10_rc_spa", "G11_parity"] if x != gate and x not in implied.get(gate, set())]
    assert all(bool(g[x]) for x in others), [x for x in others if not bool(g[x])]


def test_psr_dsr_rc_and_parity_gates_block_independently():
    low_psr = pd.DataFrame([{"variant": "htf:good", "psr_vs_0": 0.949, "dsr_n_eff": 0.95}])
    low_dsr = pd.DataFrame([{"variant": "htf:good", "psr_vs_0": 0.97, "dsr_n_eff": 0.899}])
    assert not bool(gates_for(GOOD, variants=low_psr)[GATES[8]]) and not bool(gates_for(GOOD, variants=low_dsr)[GATES[8]])
    g10 = gates_for(GOOD, rc={"rc_p": 0.04, "spa_p": 0.11})
    assert not bool(g10["G10_rc_spa"]) and not bool(g10["all_gates"]) and bool(g10[GATES[8]])
    assert not bool(gates_for(GOOD, rc={"rc_p": float("nan"), "spa_p": float("nan")})["G10_rc_spa"])
    g11 = gates_for(GOOD, parity=False)
    assert not bool(g11["G11_parity"]) and not bool(g11["all_gates"]) and int(g11["gates_passed_of_11"]) == 10


def test_missing_statistics_never_pass_a_gate():
    g = gates_for({**GOOD, "ci_lo": np.nan, "pos_folds": np.nan, "best_fold_share": np.nan, "pf": np.nan})
    assert not bool(g["all_gates"]) and not any(bool(g[x]) for x in (GATES[2], GATES[3], GATES[4], GATES[5]))


def test_controls_flag_a_defective_channel_only_when_a_random_control_passes_g1_to_g8():
    ctrl = pd.DataFrame([{**GOOD, "variant": "ctrl:fake_pass"}, {**GOOD, "variant": "ctrl:small", "n": 20}, {**GOOD, "variant": "ctrl:neg", "mean_r": -0.1, "ci_lo": -0.3}])
    out = M.control_gates(ctrl).set_index("variant")
    assert bool(out.loc["ctrl:fake_pass", "passes_G1_to_G8"]) and not bool(out.loc["ctrl:small", "passes_G1_to_G8"]) and not bool(out.loc["ctrl:neg", "passes_G1_to_G8"])
    assert not bool(out["all_gates"].any())                                  # los controles no están en la familia del RC: G9 queda sin evaluar


# ---------------------------------------------------------------------------
# Reparto de series diarias entre folds, candidatos, tablas
# ---------------------------------------------------------------------------

def test_fold_stats_from_daily_hand_example_and_shared_boundary_day():
    days = pd.date_range("2024-06-10", periods=8, freq="D", tz="UTC")
    s = pd.Series([1.0, 0.0, -2.0, 0.0, 3.0, 0.0, 0.5, 0.0], index=days)
    ranges = [(days[0], days[1]), (days[1], days[3]), (days[4], days[5]), (days[6], days[7])]          # el día 1 es frontera entre los folds 1 y 2
    st = M.fold_stats_from_daily(s, ranges)
    assert st["fold_net_r"] == [1.0, -2.0, 3.0, 0.5] and st["pos_folds"] == 3
    assert st["best_fold_share"] == pytest.approx(3.0 / 2.5)
    flat = M.fold_stats_from_daily(pd.Series(-np.ones(8), index=days), ranges)
    assert flat["pos_folds"] == 0 and np.isnan(flat["best_fold_share"])


def test_candidates_from_results_maps_columns_and_prefixes():
    res = pd.DataFrame({"variant": ["H1|X|h16|F0.9"], "tf": ["H1"], "rule": ["X"], "barrier": ["h16"], "gate": [0.9], "conf_n": [120], "conf_mean_r": [0.05], "conf_ci_lo": [-0.1], "conf_pf": [1.1],
                        "conf_positive_folds": [2], "conf_best_fold_share_of_net_r": [0.9], "conf_mean_r_x1_5": [0.03], "conf_max_dd": [-0.04], "conf_gross_r_mid": [0.1], "conf_cost_r": [0.05],
                        "conf_mean_r_gap_aware": [0.049], "underpowered": [False]})
    c = M.candidates_from_results(res, "htf:", "htf").iloc[0]
    assert c["variant"] == "htf:H1|X|h16|F0.9" and c["n"] == 120 and c["ci_lo"] == -0.1 and c["pos_folds"] == 2 and c["mean_r_x1_5"] == 0.03 and c["gross_r_mid"] == 0.1 and c["cost_r"] == 0.05


def test_tf_summary_counts_and_expected_false_positives():
    rows = []
    for i in range(10):
        rows.append({"tf": "H4", "variant": f"v{i}", "conf_n": 120 if i < 8 else 50, "conf_mean_r": 0.05 if i < 3 else -0.1, "conf_ci_lo": 0.01 if i == 0 else -0.2, "conf_mean_r_x1_5": 0.02 if i < 2 else -0.1,
                     "conf_pf": 1.2 if i == 0 else 0.9, "conf_positive_folds": 3 if i < 2 else 1, "conf_gross_r_mid": 0.03, "conf_cost_r": 0.05})
    t = M.tf_summary(pd.DataFrame(rows)).iloc[0]
    assert t["variantes"] == 10 and t["ge100_operaciones"] == 8 and t["media>0"] == 3 and t["LCB95>0"] == 1 and t["x1.5>0"] == 2 and t["PF>=1.10"] == 1 and t["folds+>=3"] == 2
    assert t["esperadas_LCB>0_por_azar"] == pytest.approx(0.2)


def test_block_sensitivity_detects_a_strong_edge_and_not_noise():
    rng = np.random.default_rng(3)
    strong = pd.DataFrame({"variant": "strong", "signal_time": pd.date_range("2024-01-01", periods=300, freq="D", tz="UTC"), "r_net": rng.normal(0.5, 0.3, 300)})
    noise = pd.DataFrame({"variant": "noise", "signal_time": pd.date_range("2024-01-01", periods=300, freq="D", tz="UTC"), "r_net": rng.normal(0.0, 1.0, 300)})
    tiny = pd.DataFrame({"variant": "tiny", "signal_time": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"), "r_net": [1.0] * 5})
    out = M.block_sensitivity(pd.concat([strong, noise, tiny]), ["strong", "noise", "tiny"])
    assert set(out["variant"]) == {"strong", "noise"}                       # n < 10: no se calcula IC
    assert out[out["variant"] == "strong"]["lcb_positive"].all()
    assert not out[out["variant"] == "noise"]["lcb_positive"].all()


def test_reality_check_keeps_power_when_the_cumulative_matrix_is_large():
    """Control positivo del montaje: una estrategia con edge real inyectada en la familia nueva se detecta aunque la matriz acumulada tenga cientos de columnas de ruido."""
    rng = np.random.default_rng(11)
    T = 506
    old_noise = rng.normal(0.0, 0.3, (T, 400))
    new_noise = rng.normal(0.0, 0.3, (T, 130))
    strong = rng.normal(0.08, 0.3, (T, 1))
    p_with = reality_check(np.column_stack([old_noise, new_noise, strong]), n_boot=500, mean_block=10.0, seed=7)
    p_without = reality_check(np.column_stack([old_noise, new_noise]), n_boot=500, mean_block=10.0, seed=7)
    assert p_with["rc_p"] < 0.05 and p_with["spa_p"] < 0.05
    assert p_without["rc_p"] > 0.10                                          # ruido puro: no se rechaza


# ---------------------------------------------------------------------------
# Extremo a extremo sobre las corridas reales (solo lectura; no toca puntero ni documento)
# ---------------------------------------------------------------------------

def test_end_to_end_on_real_artifacts_is_consistent_and_deterministic(tmp_path):
    try:
        if M._pointer("HTF_LATEST.json") is None or M._pointer("MACRO_EVENTS_LATEST.json") is None:
            pytest.skip("faltan las corridas H1/H4 y macro")
        s1, ctx = M.compute(tmp_path / "a", n_boot=300)
        s2, _ = M.compute(tmp_path / "b", n_boot=300)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        pytest.skip(f"sin artefactos reales completos: {type(exc).__name__}")
    assert s1["holdout_rows_read"] == 0 and s1["n_old_variants"] == 1220 and s1["gated_rows"] == 166 and s1["controls"]["n"] == 16
    assert s1["n_raw_cumulative"] == 1220 + 168
    gates = pd.read_csv(tmp_path / "a" / "gates_by_variant.csv")
    assert int(gates["all_gates"].sum()) == s1["variants_passing_all_gates"] and s1["state"] in {"ABSTAIN", "RESEARCH_ONLY"}
    assert (s1["state"] == "ABSTAIN") == (s1["variants_passing_all_gates"] == 0)
    assert gates["variant"].is_unique
    strip = lambda s: json.dumps({k: v for k, v in s.items() if k not in {"run_id", "runtime_seconds"}}, sort_keys=True, default=str)   # noqa: E731
    assert strip(s1) == strip(s2)
    out = tmp_path / "doc.md"
    from ml_trading_pipeline.htf_report import write_results_markdown

    write_results_markdown(ctx, out)
    text = out.read_text(encoding="utf-8")
    assert f"**{s1['state']}**" in text and "Holdout sellado: 0 filas leídas" in text and "## 9. Macro" in text and "no se inventa consenso" in text
    from ml_trading_pipeline.htf_report import forward_info

    fw = forward_info()
    assert "## 10. Candidatos congelados" in text and "Paper forward:" in text
    if fw is not None:                                                                         # el documento cita el registro congelado real y la brecha de reproducibilidad cerrada
        assert fw["registry"]["registry_sha256"] in text and "Brecha de reproducibilidad" in text and all(c["id"] in text for c in fw["registry"]["candidates"])
