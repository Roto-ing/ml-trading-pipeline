# Este archivo: genera las tablas BI de validacion, experimentos y rendimiento.
"""Tablas BI de validación de estrategia, experimentos, calidad de datos y rendimiento (Power BI / Tableau / Streamlit).

Lee los artefactos de las últimas corridas (``EXPERIMENTS_LATEST.json``, ``EDGE_LATEST.json``,
``REAL_BENCH_LATEST.json`` y ``data/raw/MANIFEST.json``) y escribe CSV planos en ``data/processed/bi``:

* ``fact_strategy_state``         estado, motivo, experimento elegido, resultado del holdout.
* ``fact_experiments``            registro de experimentos (hipótesis, hash, evidencia de validation, decisión).
* ``fact_experiment_folds``       un renglón por experimento × fold × modelo.
* ``fact_threshold_candidates``   todos los umbrales evaluados con su motivo de descarte.
* ``fact_holdout_summary``        estrategia / sin ML / no operar / candidato rechazado (sombra) en el holdout.
* ``fact_trades_reference``       operaciones OOS de la señal primaria sin ML (referencia, no operada).
* ``fact_data_quality``           auditoría por archivo del manifiesto.
* ``fact_kpi``                    tarjetas de KPI listas para dashboards.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BI_DIR = PROJECT_ROOT / "data" / "processed" / "bi"
REQUIRED_TABLES = {
    "fact_strategy_state": ["run_id", "state", "reason", "experiment", "dev_state", "holdout_passed"],
    "fact_experiments": ["exp_id", "horizon", "tp", "sl", "cross", "rr", "config_hash", "val_folds_accepted",
                         "val_rank_lcb_r", "dev_state", "decision", "selected_for_holdout"],
    "fact_experiment_folds": ["exp_id", "fold", "variant", "threshold_accepted", "val_best_lcb_r"],
    "fact_threshold_candidates": ["exp_id", "fold", "variant", "threshold", "n_trades", "expectancy_r", "expectancy_lcb_r", "accepted"],
    "fact_holdout_summary": ["population", "n_trades", "win_rate", "expectancy_r", "profit_factor", "net_pnl"],
    "fact_data_quality": ["file", "rows", "first_timestamp", "last_timestamp", "duplicates", "tz_verdict"],
    "fact_kpi": ["kpi", "value", "unit", "status"],
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def _stat_row(population: str, s: dict[str, Any]) -> dict[str, Any]:
    ci = (s.get("ci") or {}).get("expectancy_r", [None, None])
    return {"population": population, "n_trades": s.get("n_trades"), "win_rate": s.get("win_rate"),
            "payoff_ratio": s.get("payoff_ratio"), "breakeven_win_rate": s.get("breakeven_win_rate"),
            "expectancy_r": s.get("expectancy_r"), "expectancy_ci_lo": ci[0], "expectancy_ci_hi": ci[1],
            "expectancy_lcb_r": s.get("expectancy_lcb_r"), "profit_factor": s.get("profit_factor"),
            "net_pnl": s.get("net_pnl"), "gross_pnl": s.get("gross_pnl"), "total_cost": s.get("total_cost"),
            "max_drawdown": s.get("max_drawdown")}


def build_validation_tables(reports: Path | None = None) -> dict[str, pd.DataFrame]:
    reports = reports or PROJECT_ROOT / "reports"
    tables: dict[str, pd.DataFrame] = {}
    exp_latest = _read_json(reports / "EXPERIMENTS_LATEST.json")
    exp_dir = reports / "experiments" / exp_latest["run_id"]
    summary = _read_json(exp_dir / "summary.json")
    decision, holdout = summary["decision"], summary["holdout"]

    tables["fact_strategy_state"] = pd.DataFrame([{
        "run_id": summary["run_id"], "state": decision["state"], "reason": decision["reason"],
        "experiment": summary["chosen"], "config_hash": summary["chosen_config_hash"], "dev_state": decision["dev_state"],
        "holdout_passed": decision["holdout_passed"], "holdout_failures": "|".join(decision["holdout_failures"]),
        "n_experiments": summary["n_experiments"], "n_candidates_tested": summary["n_candidates_tested_total"],
        "dev_fraction": summary["dev_fraction"], "holdout_start": holdout["period"]["start"], "holdout_end": holdout["period"]["end"],
        "threshold": (holdout["deployed"] or {}).get("threshold"), "deployed_variant": (holdout["deployed"] or {}).get("variant"),
        "runtime_seconds": summary["runtime_seconds"]}])
    reg = pd.read_csv(exp_dir / "registry.csv")
    reg["rr"] = reg["tp"].astype(str) + ":" + reg["sl"].astype(str)
    tables["fact_experiments"] = reg
    tables["fact_experiment_folds"] = pd.read_csv(exp_dir / "experiment_folds.csv")
    tables["fact_threshold_candidates"] = pd.read_csv(exp_dir / "threshold_candidates_all.csv")

    rows = [_stat_row("estrategia_desplegada", holdout["strategy"]), _stat_row("senal_primaria_sin_ml", holdout["primary_no_ml"]),
            {"population": "no_operar", "n_trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "profit_factor": 0.0, "net_pnl": 0.0,
             "total_cost": 0.0}]
    shadow = holdout.get("shadow_rejected_candidate")
    if shadow:
        rows.append(_stat_row("candidato_rechazado_sombra_diagnostico", shadow["holdout"]))
    tables["fact_holdout_summary"] = pd.DataFrame(rows)

    manifest = _read_json(PROJECT_ROOT / "data" / "raw" / "MANIFEST.json")["files"]
    tables["fact_data_quality"] = pd.DataFrame([{
        "file": name, "alias": e["alias"], "timeframe": e["timeframe"], "rows": e["rows"], "megabytes": round(e["bytes"] / 2**20, 2),
        "first_timestamp": e["first_timestamp"], "last_timestamp": e["last_timestamp"], "sha256": e["sha256"],
        "duplicates": e["audit"]["duplicates"], "unexpected_intraweek_gaps": e["audit"]["unexpected_intraweek_gaps"],
        "invalid_ohlc_bars": e["audit"]["invalid_ohlc_bars"], "flat_bars": e["audit"]["flat_bars_high_eq_low"],
        "spread_zero_share": e["audit"]["spread_field"]["zero_share"], "tz_verdict": e["audit"]["tz_verdict"],
        "coverage_vs_calendar": e["audit"]["coverage_vs_calendar"], "source": e["source"], "license": e["license"]}
        for name, e in manifest.items()])

    edge_ref = None
    if (reports / "EDGE_LATEST.json").exists():
        edge_dir = reports / "edge" / _read_json(reports / "EDGE_LATEST.json")["run_id"]
        t = pd.read_csv(edge_dir / "oos_trades_primary_no_ml.csv")
        if not t.empty:
            t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
            t["hour_utc"] = t["entry_time"].dt.hour
            t["session"] = np.select([t["hour_utc"] < 7, t["hour_utc"] < 12, t["hour_utc"] < 16, t["hour_utc"] < 21],
                                     ["Asia", "Londres", "Solape LDN-NY", "Nueva York"], default="Cierre")
            t["date"] = t["entry_time"].dt.date.astype(str)
            t["population"] = "senal_primaria_sin_ml_referencia"
            t["source_run"] = f"edge_research H1 · {edge_dir.name}"  # etapa 1 (H1); el holdout M15 está en fact_holdout_summary
            tables["fact_trades_reference"] = t[["population", "signal_time", "entry_time", "exit_time", "date", "hour_utc", "session",
                                                 "direction", "result", "pnl", "r_multiple", "cost_cash", "cost_pips", "net_pips",
                                                 "bars_held", "source_run"]]
            edge_ref = edge_dir

    # --- KPIs ------------------------------------------------------------------------------------------------
    strat, prim = holdout["strategy"], holdout["primary_no_ml"]
    executed = float(strat.get("n_trades") or 0)
    primary_signals = float(prim.get("n_trades") or 0)
    kpi = [
        {"kpi": "Estado de la estrategia", "value": decision["state"], "unit": "estado",
         "status": {"VALIDATED": "ok", "RESEARCH_ONLY": "warn", "ABSTAIN": "alert"}[decision["state"]]},
        {"kpi": "Expectativa neta por trade (estrategia, holdout)", "value": strat.get("expectancy_r"), "unit": "R", "status": "n/a" if not executed else "info"},
        {"kpi": "Expectativa neta por trade (señal sin ML, holdout)", "value": prim.get("expectancy_r"), "unit": "R",
         "status": "alert" if (prim.get("expectancy_r") or 0) <= 0 else "ok"},
        {"kpi": "Límite inferior IC de la expectativa (señal sin ML)", "value": prim.get("expectancy_lcb_r"), "unit": "R",
         "status": "alert" if (prim.get("expectancy_lcb_r") or -1) <= 0 else "ok"},
        {"kpi": "Profit factor neto (señal sin ML)", "value": prim.get("profit_factor"), "unit": "x", "status": "alert" if (prim.get("profit_factor") or 0) <= 1 else "ok"},
        {"kpi": "Costes acumulados (señal sin ML)", "value": prim.get("total_cost"), "unit": "USD", "status": "info"},
        {"kpi": "Cobertura de señales ejecutadas", "value": (executed / primary_signals) if primary_signals else 0.0, "unit": "fracción",
         "status": "info"},
        {"kpi": "Umbrales evaluados / aceptados", "value": f"{summary['n_candidates_tested_total']} / "
                  f"{int(tables['fact_threshold_candidates']['accepted'].sum())}", "unit": "n", "status": "info"},
    ]
    dq = tables["fact_data_quality"]
    kpi.append({"kpi": "Registros reales en el panel de datos", "value": int(dq["rows"].sum()), "unit": "filas", "status": "ok" if dq["rows"].sum() >= 100_000 else "alert"})
    kpi.append({"kpi": "Calidad de datos: duplicados + OHLC inválidas", "value": int(dq["duplicates"].sum() + dq["invalid_ohlc_bars"].sum()), "unit": "filas",
                "status": "ok" if dq["duplicates"].sum() + dq["invalid_ohlc_bars"].sum() == 0 else "alert"})
    if (reports / "REAL_BENCH_LATEST.json").exists():
        bench = pd.read_csv(reports / "real_benchmarks" / _read_json(reports / "REAL_BENCH_LATEST.json")["run_id"] / "scaling.csv")
        tail = bench.sort_values("speedup", ascending=False).iloc[0]
        kpi.append({"kpi": f"Speedup máximo ({tail['workload']}, n={int(tail['workers'])})", "value": float(tail["speedup"]), "unit": "x", "status": "info"})
        kpi.append({"kpi": "Eficiencia en ese punto", "value": float(tail["efficiency"]), "unit": "fracción", "status": "info"})
    tables["fact_kpi"] = pd.DataFrame(kpi)
    return tables


def validate_schema(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Devuelve la lista de problemas (vacía si cada tabla BI tiene las columnas que usan los dashboards)."""
    problems = []
    for name, cols in REQUIRED_TABLES.items():
        if name not in tables:
            problems.append(f"falta la tabla {name}")
            continue
        missing = [c for c in cols if c not in tables[name].columns]
        if missing:
            problems.append(f"{name}: faltan columnas {missing}")
        if tables[name].empty:
            problems.append(f"{name}: sin filas")
    return problems


def main() -> int:
    tables = build_validation_tables()
    problems = validate_schema(tables)
    if problems:
        raise SystemExit("Esquema BI inválido:\n  " + "\n  ".join(problems))
    for name, frame in tables.items():
        _atomic_csv(frame, BI_DIR / f"{name}.csv")
        print(f"{name}.csv: {len(frame):,} filas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
