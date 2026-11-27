# Este archivo: puertas de validacion PAPER aplicadas a todas las variantes.
"""Validación PAPER (Fase 5): puertas fijadas a priori aplicadas a TODAS las variantes exploradas y decisión honesta.

``VALIDATED PAPER`` solo si UNA variante supera, en la ventana OOS del desarrollo (el holdout sigue sellado), TODAS estas puertas:

  G1 ≥ 100 operaciones · G2 expectativa neta > 0 · G3 límite inferior 95 % (bootstrap por bloques) > 0 · G4 PF ≥ 1.10 · G5 positiva en ≥ 3 de 4 folds ·
  G6 ningún fold aporta > 50 % del R neto · G7 expectativa > 0 con costes ×1.5 · G8 drawdown ≤ 15 % · G9 PSR ≥ 0.95 y DSR (nº efectivo de pruebas) ≥ 0.90 ·
  G10 White RC y SPA conjuntos con p ≤ 0.10 · G11 paridad exacta alpha/backtest/paper (``execution_parity_audit``).

Si ninguna variante las supera → ``ABSTAIN`` y tabla priorizada de hipótesis futuras derivada de las auditorías (no de «la mejor variante»).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alpha_data import PROJECT_ROOT, RAW_DIR
from .strategy_state import ABSTAIN, VALIDATED

GATES = ["G1_trades>=100", "G2_expectancy>0", "G3_lcb95>0", "G4_pf>=1.10", "G5_pos_folds>=3of4", "G6_no_fold>50%", "G7_x1.5>0", "G8_dd<=15%", "G9_psr>=.95&dsr>=.90"]


def _pointer(name: str) -> Path | None:
    p = PROJECT_ROOT / "reports" / name
    if not p.exists():
        return None
    d = Path(json.loads(p.read_text(encoding="utf-8"))["path"])
    return d if d.is_absolute() else PROJECT_ROOT / d


def _fold_share(folds: pd.DataFrame) -> pd.Series:
    g = folds.groupby("experiment_id")["oos_net_r"]
    tot, mx = g.sum(), g.max()
    return pd.Series(np.where(tot > 0, mx / tot, np.nan), index=tot.index)


def ml_candidates(run_dir: Path, label: str) -> pd.DataFrame:
    reg = pd.read_csv(run_dir / "registry.csv")
    folds = pd.read_csv(run_dir / "experiment_folds.csv")
    share = _fold_share(folds)
    df = pd.DataFrame({"variant": [f"{label}:{e}" for e in reg["experiment_id"]], "source": label, "n": reg["oos_trades"], "mean_r": reg["oos_expectancy_r"], "ci_lo": reg["oos_ci_lo"],
                       "pf": reg["oos_profit_factor"], "pos_folds": reg["positive_folds"], "best_fold_share": reg["experiment_id"].map(share), "mean_r_x1_5": reg["cost_x1_5_expectancy_r"],
                       "max_dd": reg["oos_max_drawdown"]})
    return df


def hypothesis_candidates(run_dir: Path) -> pd.DataFrame:
    r = pd.read_csv(run_dir / "results.csv")
    return pd.DataFrame({"variant": ["hypotheses:" + e for e in r["experiment_id"]], "source": "hypotheses", "n": r["conf_n"], "mean_r": r["conf_mean_r"], "ci_lo": r["conf_ci_lo"],
                         "pf": r["conf_pf"], "pos_folds": r["conf_positive_folds"], "best_fold_share": r["conf_best_fold_share_of_net_r"], "mean_r_x1_5": r["conf_mean_r_x1_5"],
                         "max_dd": r["conf_max_dd"]})


def apply_gates(c: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    v = variants.set_index("variant")
    c = c.copy()
    c["psr"] = c["variant"].map(v["psr_vs_0"])
    c["dsr_n_eff"] = c["variant"].map(v["dsr_n_eff"])
    g = pd.DataFrame(index=c.index)
    g[GATES[0]] = c["n"] >= 100
    g[GATES[1]] = c["mean_r"] > 0
    g[GATES[2]] = c["ci_lo"] > 0
    g[GATES[3]] = c["pf"] >= 1.10
    g[GATES[4]] = c["pos_folds"] >= 3
    g[GATES[5]] = c["best_fold_share"] <= 0.5
    g[GATES[6]] = c["mean_r_x1_5"] > 0
    g[GATES[7]] = c["max_dd"] >= -0.15
    g[GATES[8]] = (c["psr"] >= 0.95) & (c["dsr_n_eff"] >= 0.90)
    out = pd.concat([c, g.fillna(False).astype(bool)], axis=1)
    out["gates_passed"] = g.fillna(False).sum(axis=1).astype(int)
    out["all_gates"] = out["gates_passed"] == len(GATES)
    return out


def timeframe_cost_profile() -> pd.DataFrame:
    """Coste de ida y vuelta (0.8 + 0.7 pip) en R con SL = 1 ATR por temporalidad: la palanca estructural de «coste / stop»."""
    from .alpha_features import atr_series
    from .data_sources import load_utc

    rows = []
    h1 = load_utc(RAW_DIR / "eurusd.csv", interval="H1")
    m15 = load_utc(RAW_DIR / "eurusd_m15_mt5.csv", interval="M15")
    frames = {"M15 (ATR 56)": (m15, 56), "H1 (ATR 14)": (h1, 14), "H4 (ATR 14)": (h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(), 14)}
    for name, (d, p) in frames.items():
        atr = atr_series(d, p).dropna() / 1e-4
        atr = atr[atr > 0]
        cost_r = 1.5 / atr
        rows.append({"timeframe": name, "bars": int(len(d)), "median_stop_pips_SL1ATR": float(atr.median()), "cost_r_median": float(cost_r.median()), "cost_r_p90": float(cost_r.quantile(.9)),
                     "breakeven_win_rate_1to1": float(0.5 * (1 + cost_r.median()))})
    return pd.DataFrame(rows)


FUTURE = [
    ("1", "Subir la temporalidad (H1/H4): el coste de 1.5 pip pesa ≈0.25 R en M15, ≈0.12 R en H1 y ≈0.06 R en H4 con el mismo contrato",
     "Auditoría de costes §4 + tabla de coste por temporalidad (arriba): es la palanca estructural más grande y medible; los datos H1 ya existen (`eurusd.csv`, mismo corte de holdout)",
     "Pre-registrar reglas H1/H4 (momentum de sesión, ruptura de rango, estacionalidad por hora) y validarlas con costes ×1.5; datos H1 2021–2026 (35 k barras): menos barras ⇒ menos potencia, hay que exigir ≥ 100 operaciones"),
    ("2", "Modelo de dirección a horizonte largo (h = 16–32, salida por tiempo) con evaluación neutra a la deriva",
     "Señal v2: AUC OOS 0.52–0.53 con IC95 % > 0.5 y 17–20/20 meses > 0.5; exceso del decil LONG sobre la deriva ≈ 1.9 pip brutos a h = 16 (IC del neto incluye 0)",
     "Solo se puede confirmar con datos NO vistos: paper forward (barras posteriores a 2026-11-06) o abrir el holdout sellado UNA vez con una regla congelada (decisión del usuario)"),
    ("3", "Usar la predicción de volatilidad/actividad como filtro y dimensionado, no como alfa",
     "Señal v2: AUC «movimiento > mediana» 0.66–0.71 y Spearman con el rango futuro ≈ 0.81 (agrupamiento de volatilidad); reduce el coste en R al operar solo con stops grandes",
     "Combinar con (1) o (2): un filtro de volatilidad no crea expectativa por sí solo (control C1 y baselines lo confirman)"),
    ("4", "Estacionalidad intradía (hora/día de la semana) con salida por tiempo",
     "Ablación: `solo_session` AUC ≈ 0.52 en la ventana OOS; `rule-hour_bias` no supera costes con barreras M15",
     "Probar en H1 donde el coste relativo es menor; vigilar que no sea deriva del periodo"),
    ("5", "Eventos macro con hora de publicación real (NFP, IPC, BCE/Fed) y diferenciales de tipos",
     "No ejecutable sin datos: falta calendario con `release_time` UTC, consenso, primera publicación y `available_at` (ver `macro.py`)",
     "Pedir permiso para descargar una fuente con licencia (nombre de archivo, origen y tamaño) y validar el join as-of"),
    ("6", "Medir el coste real en una cuenta con dinero real (o demo con spread/comisión reales) vía `execution_audit.csv`",
     "La demo Zero da spread 0 salvo en 21–22 UTC; el coste real es el mayor desconocido",
     "Dejar correr la capa de ejecución pendiente en paper y revisar `observed vs assumed cost` en el dashboard tras ≥ 500 operaciones/quotes"),
]


def run(out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    frames = []
    s3 = PROJECT_ROOT / "reports" / "alpha" / "20261108T040409Z"
    nested = _pointer("ALPHA_NESTED_LATEST.json")
    hyp = _pointer("HYPOTHESES_LATEST.json")
    mult = _pointer("MULTIPLICITY_LATEST.json")
    frames.append(ml_candidates(s3, "etapa3_familias_fijas"))
    if nested is not None:
        frames.append(ml_candidates(nested, "seleccion_anidada"))
    if hyp is not None:
        frames.append(hypothesis_candidates(hyp))
    cands = pd.concat(frames, ignore_index=True)
    variants = pd.read_csv(mult / "variants_oos.csv")
    res = apply_gates(cands, variants)
    msum = json.loads((mult / "summary.json").read_text(encoding="utf-8"))
    rc, eff = msum["reality_check"], msum["effective_trials"]
    parity = _pointer("PARITY_LATEST.json")
    parity_ok = bool(json.loads((parity / "summary.json").read_text(encoding="utf-8"))["parity_passed"]) if parity else False
    g10 = bool(rc["rc_p"] <= 0.10 and rc["spa_p"] <= 0.10)
    res["G10_rc_spa"], res["G11_parity"] = g10, parity_ok
    res["all_gates"] = res["all_gates"] & g10 & parity_ok
    passing = res[res["all_gates"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    res.sort_values(["gates_passed", "mean_r"], ascending=False).to_csv(out_dir / "gates_by_variant.csv", index=False)
    pass_counts = pd.DataFrame({"gate": GATES + ["G10_rc_spa", "G11_parity"],
                                "variants_passing": [int(res[g].sum()) for g in GATES] + [int(len(res) * g10), int(len(res) * parity_ok)], "of": len(res)})
    pass_counts.to_csv(out_dir / "gate_pass_counts.csv", index=False)
    tf = timeframe_cost_profile()
    tf.to_csv(out_dir / "timeframe_cost_profile.csv", index=False)
    pd.DataFrame(FUTURE, columns=["prioridad", "hipótesis", "evidencia de las auditorías", "siguiente paso"]).to_csv(out_dir / "future_hypotheses.csv", index=False)
    state = VALIDATED if len(passing) else ABSTAIN
    decision = {"run_id": out_dir.name, "state": state, "variants_evaluated": int(len(res)), "variants_passing_all_gates": int(len(passing)),
                "best_gates_passed": int(res["gates_passed"].max()), "rc_p": rc["rc_p"], "spa_p": rc["spa_p"], "n_effective_trials": eff["n_eff_participation"], "parity_passed": parity_ok,
                "reason": ("ninguna variante supera todas las puertas OOS del desarrollo; el holdout sigue sellado" if not len(passing) else "variantes que pasan: " + ", ".join(passing["variant"].head(5))),
                "holdout": "sealed_not_opened", "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (out_dir / "decision.json").write_text(json.dumps(decision, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "PAPER_VALIDATION_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir), "state": state}), encoding="utf-8")
    write_markdown(decision, res, pass_counts, tf, PROJECT_ROOT / "docs" / "AUDITORIA_VALIDACION_PAPER.md")
    return decision


def _md(df: pd.DataFrame, nd: int = 3) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v).replace("|", "¦")
    cols = list(df.columns)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(decision: dict[str, Any], res: pd.DataFrame, counts: pd.DataFrame, tf: pd.DataFrame, path: Path) -> None:
    cols = ["variant", "n", "mean_r", "ci_lo", "pf", "pos_folds", "mean_r_x1_5", "gates_passed"]
    big = res[res["n"] >= 100]
    top = big.sort_values(["gates_passed", "mean_r"], ascending=False).head(10)[cols]
    tiny = res[(res["n"] < 100) & (res["n"] > 0)].sort_values(["gates_passed", "mean_r"], ascending=False).head(5)[cols]
    L = ["# Validación PAPER — puertas aplicadas a todas las variantes", "",
         f"> Generado por `python -m ml_trading_pipeline.paper_validation` (corrida `{decision['run_id']}`). Holdout sellado: no se abrió.", "",
         f"## Decisión: **{decision['state']}**", "", f"{decision['reason']}. Variantes evaluadas: {decision['variants_evaluated']}; mejor número de puertas superadas por una variante: {decision['best_gates_passed']} de 9 por variante "
         f"(+ RC/SPA conjunto p = {decision['rc_p']:.3f}/{decision['spa_p']:.3f}, nº efectivo de pruebas {decision['n_effective_trials']:.1f}, paridad {'APROBADA' if decision['parity_passed'] else 'FALLA'}).", "",
         "## 1. Cuántas variantes superan cada puerta", "", _md(counts), "",
         "## 2. Las diez variantes con ≥ 100 operaciones que más puertas superan (informativo; ninguna se promueve)", "", _md(top), "",
         "Las variantes con menos de 100 operaciones pueden «superar» hasta 5 puertas por pura casualidad de muestras de 1–4 operaciones (expectativa enorme, IC degenerado, folds = 1). "
         "Se muestran solo como advertencia de por qué G1 existe; **no** son candidatas:", "", _md(tiny), "",
         "## 3. Palanca estructural: coste por temporalidad", "", _md(tf), "",
         "Con el mismo contrato (0.8 pip + 0.7 pip), el coste en R es la mitad o menos al subir de M15 a H1 y mucho menor en H4; esto **no** demuestra que haya edge allí, solo que el obstáculo "
         "medible más grande de M15 (stops de ~6 pips) desaparece.", "",
         "## 4. Hipótesis futuras priorizadas (derivadas de las auditorías, no de la mejor variante)", "",
         _md(pd.DataFrame(FUTURE, columns=["prioridad", "hipótesis", "evidencia de las auditorías", "siguiente paso"])), "",
         "## 5. Qué cambiaría la decisión", "",
         "Una variante pre-registrada, con ≥ 100 operaciones en datos **no vistos**, expectativa neta > 0 con IC95 % por bloques > 0, positiva a ×1.5, y un Reality Check conjunto que incluya todas "
         "las pruebas realizadas hasta entonces. Ni la precisión, ni una sola corrida, ni un fold, ni el mejor de miles, ni un holdout reutilizado cuentan como evidencia.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "paper_validation" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    d = run(out)
    print(json.dumps(d, indent=1, default=str, ensure_ascii=False))
    return 0 if d["state"] != VALIDATED else 0


if __name__ == "__main__":
    raise SystemExit(main())
