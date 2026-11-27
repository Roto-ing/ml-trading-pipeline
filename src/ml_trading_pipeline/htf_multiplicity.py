# Este archivo: corrige por pruebas multiples los resultados de H1/H4 y macro.
"""Multiplicidad acumulada y puertas PAPER G1–G11 de la familia nueva (H1/H4 + H2 + macro) — preregistro ``docs/PREREGISTRO_H1_H4_MACRO.md`` §10.

No elige nada: aplica las puertas fijadas a priori de :mod:`paper_validation` a TODAS las variantes nuevas, calcula White Reality Check y Hansen SPA (a) de la familia nueva y (b) acumulados con las
1 220 variantes previas (etapa 3, selección anidada, hipótesis económicas M15), el número efectivo de pruebas, PSR/DSR con el nº bruto y el efectivo, la sensibilidad del IC por bloques y evalúa los
controles con las mismas puertas. El holdout permanece sellado (solo se carga el mercado de desarrollo).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alpha_data import PROJECT_ROOT, load_market, make_bar_folds
from .alpha_research import _jsonable
from .execution_parity_audit import dev_market
from .htf_research import MACRO, build_grid, check_lock, h2_variants
from .multiple_testing import block_bootstrap_ci, reality_check
from .multiplicity_report import BLOCKS, _md, daily_matrix, dsr_table, effective_trials, load_run, oos_days, variants_table
from .paper_validation import GATES, apply_gates
from .strategy_state import ABSTAIN, RESEARCH_ONLY

REPORTS = PROJECT_ROOT / "reports"
DOC = PROJECT_ROOT / "docs" / "RESULTADOS_H1_H4_MACRO.md"
STAGE3 = REPORTS / "alpha" / "20261108T040409Z"
TOP_N = 10
SENS_SEED = 7
ALPHA_ONE_SIDED = 0.025                     # IC 95 % bilateral ⇒ P(LCB > 0 | sin edge) ≈ 0.025 por prueba (cota si fueran independientes)


# ---------------------------------------------------------------------------
# Lectura de entradas
# ---------------------------------------------------------------------------

def _pointer(name: str) -> Path | None:
    p = REPORTS / name
    if not p.exists():
        return None
    d = Path(json.loads(p.read_text(encoding="utf-8"))["path"])
    return d if d.is_absolute() else PROJECT_ROOT / d


def read_daily(path: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    idx = pd.DatetimeIndex(d.index)
    d.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).as_unit("ns")
    return d.reindex(days.as_unit("ns")).fillna(0.0)


def fold_day_ranges(m15) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Días (UTC) de cada uno de los 4 folds OOS del M15 (para repartir series diarias entre folds)."""
    return [(m15.index[f.test[0]].normalize(), m15.index[f.test[1] - 1].normalize()) for f in make_bar_folds(m15.n_dev, 3, 4)]


def fold_stats_from_daily(s: pd.Series, ranges: list[tuple[pd.Timestamp, pd.Timestamp]]) -> dict[str, Any]:
    """Folds positivos y cuota del mejor fold a partir del R diario (el día frontera entre dos folds se asigna al primero; ≤ 1 día de 130 por fold)."""
    idx = pd.DatetimeIndex(s.index)
    vals = s.to_numpy(float)
    claimed = np.zeros(len(s), bool)
    sums = []
    for a, z in ranges:
        sel = np.asarray((idx >= a) & (idx <= z)) & ~claimed
        claimed |= sel
        sums.append(float(vals[sel].sum()))
    tot = sum(sums)
    return {"pos_folds": int(sum(x > 0 for x in sums)), "best_fold_share": float(max(sums) / tot) if tot > 0 else float("nan"), "fold_net_r": sums}


def load_old_family(days: pd.DatetimeIndex) -> dict[str, Any]:
    """Las 1 220 variantes previas: etapa 3 (930), selección anidada (240) e hipótesis económicas M15 (50), con el mismo cálculo de ``multiplicity_report``."""
    nested = _pointer("ALPHA_NESTED_LATEST.json")
    hyp = _pointer("HYPOTHESES_LATEST.json")
    runs = {"etapa3_familias_fijas": load_run(STAGE3), "seleccion_anidada": load_run(nested)}
    extra = pd.read_csv(hyp / "oos_daily_r.csv", index_col=0, parse_dates=True)
    hr = pd.read_csv(hyp / "results.csv")
    extra_n = dict(zip(hr["experiment_id"], hr["conf_n"].fillna(0).astype(int)))
    D, ids = daily_matrix(runs, days, "r_net", extra, extra_n)
    n_tr = np.array(daily_matrix.n_trades)            # type: ignore[attr-defined]
    D15, ids15 = daily_matrix(runs, days, "r_x1_5", None)
    n15 = np.array(daily_matrix.n_trades)             # type: ignore[attr-defined]
    return {"D": D, "ids": ids, "n_trades": n_tr, "D15": D15, "ids15": ids15, "n15": n15, "runs": runs, "hyp_results": hr, "paths": {"etapa3": str(STAGE3), "anidada": str(nested), "hipotesis": str(hyp)}}


def candidates_from_results(res: pd.DataFrame, prefix: str, source: str, id_col: str = "variant") -> pd.DataFrame:
    """Esquema que espera ``paper_validation.apply_gates`` (más columnas informativas)."""
    c = pd.DataFrame({"variant": prefix + res[id_col].astype(str), "source": source, "n": res["conf_n"].fillna(0).astype(int), "mean_r": res["conf_mean_r"], "ci_lo": res["conf_ci_lo"],
                      "pf": res["conf_pf"], "pos_folds": res["conf_positive_folds"], "best_fold_share": res["conf_best_fold_share_of_net_r"], "mean_r_x1_5": res["conf_mean_r_x1_5"],
                      "max_dd": res["conf_max_dd"]})
    for extra in ("tf", "rule", "barrier", "gate", "conf_gross_r_mid", "conf_cost_r", "conf_mean_r_gap_aware", "underpowered"):
        if extra in res.columns:
            c[extra.replace("conf_", "")] = res[extra].to_numpy()
    return c


def load_new_family(htf_dir: Path, macro_dir: Path, days: pd.DatetimeIndex, ranges) -> dict[str, Any]:
    res = pd.read_csv(htf_dir / "results.csv")
    ctrl = pd.read_csv(htf_dir / "controls.csv")
    h2s = pd.read_csv(htf_dir / "h2_summary.csv")
    h2t = pd.read_csv(htf_dir / "h2_thresholds.csv")
    h3 = pd.read_csv(htf_dir / "h3_filter_effect.csv")
    trades = pd.read_csv(htf_dir / "conf_trades.csv", parse_dates=["signal_time"])
    x1, x15 = read_daily(htf_dir / "oos_daily_r.csv", days), read_daily(htf_dir / "oos_daily_r_x1_5.csv", days)
    m3 = pd.read_csv(macro_dir / "tests_m3.csv")
    mdaily = read_daily(macro_dir / "oos_daily_r.csv", days)
    macro_summary = json.loads((macro_dir / "summary.json").read_text(encoding="utf-8"))
    macro_profile = pd.read_csv(macro_dir / "profile.csv")
    n_by_res, n_by_h2, n_by_m3 = dict(zip(res["variant"], res["conf_n"])), dict(zip(h2s["variant"], h2s["decision_trades"])), dict(zip(m3["test"], m3["conf_n"]))
    cols, ids, ntr = [], [], []
    for c in x1.columns:
        h2 = c.startswith("H2|")
        ids.append(("h2:" if h2 else "htf:") + c)
        ntr.append(int(n_by_h2[c] if h2 else n_by_res[c]))
        cols.append(x1[c].to_numpy(float))
    for c in mdaily.columns:
        t = c.split("|", 1)[1]
        ids.append("macro:" + t)
        ntr.append(int(n_by_m3[t]))
        cols.append(mdaily[c].to_numpy(float))
    D = np.column_stack(cols)
    D15 = x15.to_numpy(float)
    ids15 = [("h2:" if c.startswith("H2|") else "htf:") + c for c in x15.columns]

    grid = candidates_from_results(res, "htf:", "htf")
    # H2: una fila por variante (la decisión congelada si se aceptó un umbral; si no, sin operaciones)
    h2_rows = []
    for _, b in h2s.iterrows():
        v = b["variant"]
        dec = h2t[(h2t["variant"] == v) & (h2t["is_decision"])]
        row = {"variant": "h2:" + v, "source": "h2", "tf": b["tf"], "rule": f"H2_h{int(b['horizon'])}", "barrier": f"h{int(b['horizon'])}", "n": 0, "mean_r": np.nan, "ci_lo": np.nan, "pf": np.nan,
               "pos_folds": np.nan, "best_fold_share": np.nan, "mean_r_x1_5": np.nan, "max_dd": np.nan, "threshold": b["frozen_threshold"], "val_accepted": bool(b["val_accepted"])}
        if len(dec):
            d = dec.iloc[0]
            row.update(n=int(d["conf_n"]), mean_r=d["conf_mean_r"], ci_lo=d["conf_ci_lo"], pf=d["conf_pf"], mean_r_x1_5=d["conf_mean_r_x1_5"], max_dd=d["conf_max_dd"],
                       random_side_p=d.get("random_side_p_value", np.nan), drift_long_mean_r=d.get("drift_long_mean_r", np.nan), drift_short_mean_r=d.get("drift_short_mean_r", np.nan))
            st = fold_stats_from_daily(x1[v], ranges)
            row.update(pos_folds=st["pos_folds"], best_fold_share=st["best_fold_share"])
        h2_rows.append(row)
    m3_rows = [{"variant": "macro:" + r["test"], "source": "macro", "tf": "M15", "rule": r["test"], "barrier": "h16_tp99_sl2", "n": int(r["conf_n"]), "mean_r": r["conf_mean_r"], "ci_lo": r["conf_ci_lo"], "pf": r["conf_pf"],
                "pos_folds": np.nan, "best_fold_share": np.nan, "mean_r_x1_5": r["conf_mean_r_x1_5"], "max_dd": r["conf_max_dd"]} for r in m3.to_dict("records")]
    cands = pd.concat([grid, pd.DataFrame(h2_rows), pd.DataFrame(m3_rows)], ignore_index=True)
    ctrl_c = candidates_from_results(ctrl, "ctrl:", "control")
    summary = json.loads((htf_dir / "summary.json").read_text(encoding="utf-8"))
    return {"res": res, "ctrl": ctrl, "h2s": h2s, "h2t": h2t, "h3": h3, "trades": trades, "x1": x1, "x15": x15, "m3": m3, "macro_summary": macro_summary, "macro_profile": macro_profile, "D": D, "ids": ids, "n_trades": np.array(ntr),
            "D15": D15, "ids15": ids15, "cands": cands, "ctrl_cands": ctrl_c, "htf_summary": summary}


# ---------------------------------------------------------------------------
# Puertas y tablas
# ---------------------------------------------------------------------------

def gate_table(cands: pd.DataFrame, variants: pd.DataFrame, rc: dict[str, float], parity_ok: bool) -> pd.DataFrame:
    """G1–G9 por variante (``apply_gates``) + G10 (RC y SPA acumulados ≤ 0.10) + G11 (paridad exacta)."""
    out = apply_gates(cands, variants)
    g10 = bool(np.isfinite(rc.get("rc_p", np.nan)) and rc["rc_p"] <= 0.10 and rc["spa_p"] <= 0.10)
    out["G10_rc_spa"], out["G11_parity"] = g10, bool(parity_ok)
    out["gates_passed_of_11"] = out["gates_passed"] + int(g10) + int(parity_ok)
    out["all_gates"] = out["all_gates"] & g10 & bool(parity_ok)
    return out


def control_gates(ctrl_cands: pd.DataFrame) -> pd.DataFrame:
    """Los controles aleatorios se evalúan con G1–G8 (no están en la familia del Reality Check): ninguno debería pasar; si uno pasa, el canal tiene un defecto."""
    out = apply_gates(ctrl_cands, pd.DataFrame(columns=["variant", "psr_vs_0", "dsr_n_eff"]))
    out["passes_G1_to_G8"] = out[GATES[:8]].all(axis=1)
    return out


def tf_summary(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tf, g in res.groupby("tf"):
        big = g[g["conf_n"] >= 100]
        rows.append({"tf": tf, "variantes": len(g), "con_operaciones": int((g["conf_n"] > 0).sum()), "ge100_operaciones": len(big), "media>0": int((big["conf_mean_r"] > 0).sum()),
                     "LCB95>0": int((big["conf_ci_lo"] > 0).sum()), "esperadas_LCB>0_por_azar": round(ALPHA_ONE_SIDED * len(big), 2), "x1.5>0": int((big["conf_mean_r_x1_5"] > 0).sum()),
                     "PF>=1.10": int((big["conf_pf"] >= 1.10).sum()), "folds+>=3": int((big["conf_positive_folds"] >= 3).sum()), "mediana_R_neto": float(big["conf_mean_r"].median()),
                     "mediana_R_bruto_mid": float(big["conf_gross_r_mid"].median()), "mediana_coste_R": float(big["conf_cost_r"].median()), "mejor_R_neto": float(big["conf_mean_r"].max())})
    return pd.DataFrame(rows)


def reference_table(old: dict[str, Any], new_res: pd.DataFrame) -> pd.DataFrame:
    """Expectativa neta por operación (R) de las familias ya probadas en M15 frente a H1/H4, solo con variantes de ≥ 100 operaciones OOS (comparación descriptiva, no pareada)."""
    rows = []

    def add(name: str, n, mean, lo, x15, tf_note: str) -> None:
        n, mean, lo, x15 = (np.asarray(v, float) for v in (n, mean, lo, x15))
        big = n >= 100
        rows.append({"familia": name, "temporalidad": tf_note, "variantes_ge100": int(big.sum()), "mediana_R_neto": float(np.median(mean[big])) if big.any() else np.nan,
                     "media>0": int((mean[big] > 0).sum()), "LCB95>0": int((lo[big] > 0).sum()), "x1.5>0": int((x15[big] > 0).sum()), "mejor_R_neto": float(mean[big].max()) if big.any() else np.nan})

    for name, key in (("etapa 3 (ML, familias fijas)", "etapa3_familias_fijas"), ("selección anidada (ML)", "seleccion_anidada")):
        reg = old["runs"][key]["registry"]
        add(name, reg["oos_trades"], reg["oos_expectancy_r"], reg["oos_ci_lo"], reg["cost_x1_5_expectancy_r"], "M15")
    hr = old["hyp_results"]
    add("hipótesis económicas (reglas)", hr["conf_n"], hr["conf_mean_r"], hr["conf_ci_lo"], hr["conf_mean_r_x1_5"], "M15")
    for tf, g in new_res.groupby("tf"):
        add(f"{tf} pre-registrado (reglas)", g["conf_n"], g["conf_mean_r"], g["conf_ci_lo"], g["conf_mean_r_x1_5"], tf)
    return pd.DataFrame(rows)


def block_sensitivity(trades: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    rows = []
    for v in variants:
        x = trades.loc[trades["variant"] == v].sort_values("signal_time")["r_net"].to_numpy(float)
        if x.size < 10:
            continue
        for b in BLOCKS:
            lo, hi = block_bootstrap_ci(x, 0.95, 2000, float(b), seed=SENS_SEED)
            rows.append({"variant": v, "n_trades": int(x.size), "mean_r": float(x.mean()), "mean_block_trades": b, "ci95_lo": lo, "ci95_hi": hi, "lcb_positive": bool(lo > 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Corrida
# ---------------------------------------------------------------------------

def compute(out_dir: Path, n_boot: int = 2000) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calcula todo y escribe CSV/JSON en ``out_dir`` (sin puntero ni documento). Devuelve ``(resumen, contexto)``."""
    t0 = time.perf_counter()
    lock = check_lock()
    htf_dir, macro_dir = _pointer("HTF_LATEST.json"), _pointer("MACRO_EVENTS_LATEST.json")
    if htf_dir is None or macro_dir is None:
        raise FileNotFoundError("faltan HTF_LATEST.json / MACRO_EVENTS_LATEST.json: ejecute htf_research --run y macro_event_study primero")
    m_full = load_market()
    m15 = dev_market(m_full)
    assert m15.index[-1] < m_full.cut_time, "el mercado de desarrollo no debe incluir el holdout"
    days = oos_days(m_full)
    ranges = fold_day_ranges(m15)
    old = load_old_family(days)
    new = load_new_family(htf_dir, macro_dir, days, ranges)
    D_all = np.column_stack([old["D"], new["D"]])
    ids_all = old["ids"] + new["ids"]
    n_all = np.r_[old["n_trades"], new["n_trades"]]
    assert len(set(ids_all)) == len(ids_all), "ids de variantes duplicados"
    n_old = int(old["D"].shape[1])
    n_new_primary = len(build_grid()) + len(h2_variants()) + int(MACRO["n_tests"])
    n_raw = n_old + n_new_primary
    # --- Reality Check / SPA ------------------------------------------------------------------------------------------------------------------------------
    rc_new = reality_check(new["D"], n_boot=n_boot, mean_block=10.0, seed=SENS_SEED)
    rc_cum = reality_check(D_all, n_boot=n_boot, mean_block=10.0, seed=SENS_SEED)
    rc_cum_blocks = {b: reality_check(D_all, n_boot=min(n_boot, 1000), mean_block=float(b), seed=SENS_SEED) for b in (5, 20, 40)}
    rc_new_blocks = {b: reality_check(new["D"], n_boot=min(n_boot, 1000), mean_block=float(b), seed=SENS_SEED) for b in (5, 20, 40)}
    rc15_new = reality_check(new["D15"], n_boot=min(n_boot, 1000), mean_block=10.0, seed=SENS_SEED)
    rc15_cum = reality_check(np.column_stack([old["D15"], new["D15"]]), n_boot=min(n_boot, 1000), mean_block=10.0, seed=SENS_SEED)
    eff_cum, eff_new = effective_trials(D_all), effective_trials(new["D"])
    # --- Puertas -------------------------------------------------------------------------------------------------------------------------------------------
    variants = variants_table(D_all, ids_all, n_all, eff_cum["n_eff_participation"])
    parity_p = _pointer("PARITY_V2_LATEST.json")
    parity_ok = bool(json.loads((parity_p / "summary.json").read_text(encoding="utf-8")).get("parity_v2_passed", False)) if parity_p else False
    gates = gate_table(new["cands"], variants, rc_cum, parity_ok)
    ctrl = control_gates(new["ctrl_cands"])
    passing = gates[gates["all_gates"]]
    dsr = dsr_table(D_all, ids_all, n_raw, eff_cum["n_eff_participation"], top=TOP_N, n_trades=n_all)
    tfs = tf_summary(new["res"])
    ref = reference_table(old, new["res"])
    big = gates[(gates["source"] == "htf") & (gates["n"] >= 100)].sort_values("mean_r", ascending=False)
    picks = [p["variant"] for p in new["htf_summary"].get("selected_by_discovery", {}).values()]
    sens_variants = list(dict.fromkeys(list(big["variant"].head(8).str.replace("^htf:", "", regex=True)) + picks))
    sens = block_sensitivity(new["trades"], sens_variants)
    pass_counts = pd.DataFrame({"gate": GATES + ["G10_rc_spa", "G11_parity"], "variantes_que_la_superan": [int(gates[g].sum()) for g in GATES] + [int(gates["G10_rc_spa"].sum()), int(gates["G11_parity"].sum())], "de": len(gates)})
    state = RESEARCH_ONLY if len(passing) else ABSTAIN
    out_dir.mkdir(parents=True, exist_ok=True)
    gates.sort_values(["gates_passed_of_11", "mean_r"], ascending=False).to_csv(out_dir / "gates_by_variant.csv", index=False)
    ctrl.to_csv(out_dir / "controls_gates.csv", index=False)
    pass_counts.to_csv(out_dir / "gate_pass_counts.csv", index=False)
    tfs.to_csv(out_dir / "tf_summary.csv", index=False)
    ref.to_csv(out_dir / "reference_by_family.csv", index=False)
    dsr.to_csv(out_dir / "dsr_top.csv", index=False)
    sens.to_csv(out_dir / "block_size_sensitivity.csv", index=False)
    variants.to_csv(out_dir / "variants_oos.csv", index=False)
    summary = {"run_id": out_dir.name, "grid_hash": lock["grid_hash"], "htf_run": str(htf_dir), "macro_run": str(macro_dir), "old_family": old["paths"], "oos_days": int(len(days)),
               "n_old_variants": n_old, "n_new_primary_tests": n_new_primary, "n_raw_cumulative": n_raw, "n_new_series": int(new["D"].shape[1]),
               "reality_check_new": rc_new, "reality_check_cumulative": rc_cum, "reality_check_cumulative_by_block": {str(b): v for b, v in rc_cum_blocks.items()},
               "reality_check_new_by_block": {str(b): v for b, v in rc_new_blocks.items()}, "reality_check_x1_5_new": rc15_new, "reality_check_x1_5_cumulative": rc15_cum,
               "effective_trials_cumulative": eff_cum, "effective_trials_new": eff_new, "parity_v2_passed": parity_ok, "parity_scope": "contrato de ejecución en M15 (11.98 M comparaciones); H1/H4 usan el mismo kernel y se cubren con pruebas unitarias, no con la auditoría de 11.98 M",
               "gated_rows": int(len(gates)), "variants_passing_all_gates": int(len(passing)), "best_gates_passed_of_11": int(gates["gates_passed_of_11"].max()),
               "variants_passing_g1_to_g9": int(gates[GATES].all(axis=1).sum()), "controls": {"n": int(len(ctrl)), "passing_g1_to_g8": int(ctrl["passes_G1_to_G8"].sum())},
               "state": state, "reason": ("ninguna variante nueva supera las 11 puertas; todas las hipótesis autorizadas se ejecutaron y se reportan" if not len(passing) else "variantes que pasan G1–G11: " + ", ".join(passing["variant"].head(5))
                                          + " — falta la evidencia forward (0 operaciones forward hoy)"),
               "holdout": "sealed_not_read", "holdout_rows_read": 0, "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1, ensure_ascii=False), encoding="utf-8")
    ctx = {"summary": summary, "gates": gates, "ctrl": ctrl, "pass_counts": pass_counts, "tfs": tfs, "ref": ref, "dsr": dsr, "sens": sens, "new": new, "old": old, "variants": variants}
    return summary, ctx


def run(out_dir: Path, write_pointer: bool = True, n_boot: int = 2000) -> dict[str, Any]:
    summary, ctx = compute(out_dir, n_boot)
    if write_pointer:
        from .htf_report import write_results_markdown

        (REPORTS / "HTF_VALIDATION_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir), "state": summary["state"]}), encoding="utf-8")
        write_results_markdown(ctx, DOC)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-doc", action="store_true", help="no escribe el puntero ni el documento (comprobación)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else REPORTS / "htf_validation" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    s = run(out, write_pointer=not a.no_doc)
    print(json.dumps(_jsonable({k: s[k] for k in ("run_id", "n_raw_cumulative", "reality_check_new", "reality_check_cumulative", "effective_trials_cumulative", "variants_passing_all_gates",
                                                    "best_gates_passed_of_11", "variants_passing_g1_to_g9", "controls", "state", "reason")}), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
