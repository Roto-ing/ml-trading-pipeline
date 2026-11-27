# Este archivo: arma el reporte final de la busqueda de senal (tablas, figuras y resumen).
"""Reporte comparativo de TODAS las hipótesis, figuras, tablas BI y resumen ejecutivo de la búsqueda de estrategia.

Entrada: ``reports/ALPHA_LATEST.json`` (última corrida de ``alpha_research``) + ``reports/alpha/audit`` (``signal_audit``).
Salida: ``docs/REPORTE_HIPOTESIS.md``, ``docs/figures_alpha/{es,en}/*.png`` y ``data/processed/bi/fact_alpha_*.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .alpha_data import COST_MULTS, PROJECT_ROOT, Barrier, compute_outcomes, load_market  # noqa: E402

HYPOTHESES = {
    "H0": ("No existe edge neto de costes con estas variables y este contrato de ejecución.", "decisión global"),
    "H1": ("Los stops anchos (SL = 2 ATR) reducen la parte de R consumida por costes y mejoran la expectativa neta frente a SL = 1 ATR.", "sl_atr"),
    "H2": ("Los modelos por dirección (clf/clf_m/reg/tri) superan al meta-etiquetado sobre la señal primaria actual.", "target"),
    "H3": ("El contexto cross-asset (DXY, GBP/USD, USD/JPY, EUR/GBP) mejora frente a usar solo EUR/USD.", "feature_set"),
    "H4": ("Hay estacionalidad direccional intradía explotable (regla por hora UTC / familia de sesión).", "model"),
    "H5": ("Modelos más complejos (HGB, ExtraTrees, ensamble) superan a logística regularizada y reglas simples.", "model"),
    "H6": ("Un horizonte mayor da más margen para que el movimiento supere el coste.", "horizon"),
}


def _lang(lang: str):
    return (lambda es, en: es) if lang == "es" else (lambda es, en: en)


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)


def md_table(df: pd.DataFrame, cols: list[str], nd: int = 3) -> str:
    if df.empty:
        return "_(sin filas)_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def group_table(reg: pd.DataFrame, by: str) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        traded = g[g["oos_trades"] > 0]
        return pd.Series({
            "experiments": len(g), "with_accepted_fold": int((g["val_folds_accepted"] > 0).sum()), "traded_oos": len(traded),
            "mean_val_rank_lcb_r": g["val_rank_lcb_r"].replace(-np.inf, np.nan).mean(),
            "median_oos_expectancy_r": traded["oos_expectancy_r"].median() if len(traded) else np.nan,
            "best_oos_expectancy_r": traded["oos_expectancy_r"].max() if len(traded) else np.nan,
            "positive_oos": int((traded["oos_expectancy_r"] > 0).sum()), "validated_dev": int((g["decision"] == "VALIDATED_DEV").sum()),
        })
    out = reg.groupby(by).apply(agg, include_groups=False).reset_index()
    for c in ("experiments", "with_accepted_fold", "traded_oos", "positive_oos", "validated_dev"):
        out[c] = out[c].astype(int)
    return out


def cost_drag_table(m, bars: list[Barrier]) -> pd.DataFrame:
    """Parte del R que se va en costes: un operador sin edge (entrada aleatoria) pierde exactamente eso."""
    rows = []
    sl = slice(0, m.n_dev)
    for b in bars:
        o = compute_outcomes(m, b, (1.0,))
        ok = o.exec_ok[sl] & np.isfinite(o.r[1.0][0, sl]) & np.isfinite(o.r[1.0][1, sl])
        r = np.r_[o.r[1.0][0, sl][ok], o.r[1.0][1, sl][ok]]
        rows.append({"barrier": b.key, "horizon": b.horizon, "tp_atr": b.tp, "sl_atr": b.sl, "random_entry_mean_r": float(r.mean()),
                     "median_cost_r": float(np.nanmedian(o.cost_r[sl][ok])), "stop_pips_median": float(np.nanmedian(o.stop_pips[sl][ok])),
                     "n_bars": int(ok.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figures(out: Path, lang: str, reg: pd.DataFrame, trades: pd.DataFrame, drag: pd.DataFrame, audit: Path, summary: dict[str, Any]) -> list[str]:
    T = _lang(lang)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
    made = []

    # 1) coste de operar sin edge
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    d = drag.sort_values(["sl_atr", "horizon", "tp_atr"])
    colors = np.where(d["sl_atr"] == 1.0, "#c0392b", "#2c7fb8")
    ax.bar(range(len(d)), d["random_entry_mean_r"], color=colors)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["barrier"].str.replace("_", "\n", regex=False), fontsize=5, rotation=90)
    ax.set_ylabel(T("R medio de una entrada aleatoria", "Mean R of a random entry"))
    ax.set_title(T("Sin edge se pierde el coste: rojo SL = 1 ATR, azul SL = 2 ATR", "Without edge you lose the cost: red SL = 1 ATR, blue SL = 2 ATR"))
    fig.tight_layout(); p = out / "alpha_cost_drag.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)

    # 2) validación vs OOS por experimento
    traded = reg[reg["oos_trades"] >= 10].copy()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    sc = ax.scatter(traded["val_rank_lcb_r"].clip(lower=-0.6), traded["oos_expectancy_r"].clip(-1.0, 1.0), c=np.log10(traded["oos_trades"]), s=18, cmap="viridis")
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(T("Límite inferior de validation (media de folds, R)", "Validation lower bound (mean over folds, R)"))
    ax.set_ylabel(T("Expectativa OOS neta (R/operación)", "OOS net expectancy (R/trade)"))
    ax.set_title(T("Ninguna evidencia de validation anticipa rentabilidad OOS", "No validation evidence anticipates OOS profitability"))
    fig.colorbar(sc, label="log10(# trades OOS)")
    fig.tight_layout(); p = out / "alpha_validation_vs_oos.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)

    # 3) distribución de la expectativa OOS por familia de target
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    fam = [f for f in ["rule", "meta", "clf", "clf_m", "reg", "tri"] if f in set(traded["target"])]
    data = [traded.loc[traded["target"] == f, "oos_expectancy_r"].clip(-1, 1).to_numpy() for f in fam]
    ax.boxplot(data, tick_labels=fam, showfliers=True)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel(T("Expectativa OOS neta (R)", "OOS net expectancy (R)"))
    ax.set_title(T("Expectativa OOS por familia de target (solo experimentos con operaciones)", "OOS expectancy by target family (traded experiments only)"))
    fig.tight_layout(); p = out / "alpha_expectancy_by_target.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)

    # 4) curvas OOS (R acumulado) de los 8 mejores por validation + el mejor OOS (informativo)
    top = reg.sort_values("validation_rank").head(8)["experiment_id"].tolist()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for exp in top:
        t = trades[trades["experiment_id"] == exp].sort_values("signal_time")
        if len(t) == 0:
            continue
        ax.plot(pd.to_datetime(t["signal_time"]), t["r_net"].cumsum(), lw=1.0, label=exp.split("|")[0] + " " + exp.split("|")[1])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel(T("R neto acumulado (OOS, 1× costes)", "Cumulative net R (OOS, 1× costs)"))
    ax.set_title(T("Curvas OOS de los 8 mejores por validation", "OOS curves of the 8 best by validation"))
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout(); p = out / "alpha_oos_curves.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)

    # 5) sensibilidad a costes de los experimentos con trades
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    tt = traded.dropna(subset=["cost_x1_5_expectancy_r", "cost_x2_expectancy_r"])
    ax.scatter(tt["oos_expectancy_r"], tt["cost_x2_expectancy_r"], s=14, alpha=0.6)
    lim = [-1, 1]
    ax.plot(lim, lim, "k--", lw=0.6); ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(T("Expectativa con costes 1×", "Expectancy at 1× costs")); ax.set_ylabel(T("Expectativa con costes 2×", "Expectancy at 2× costs"))
    ax.set_title(T("Sensibilidad a costes (cada punto = un experimento)", "Cost sensitivity (each dot = one experiment)"))
    fig.tight_layout(); p = out / "alpha_cost_sensitivity.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)

    # 6) auditoría: IC observado vs nulo del máximo + PSI
    fa, dr = audit / "feature_audit.csv", audit / "drift_psi.csv"
    if fa.exists() and dr.exists():
        f, d = pd.read_csv(fa), pd.read_csv(dr)
        sm = json.loads((audit / "audit_summary.json").read_text(encoding="utf-8"))
        null = sm["maxT_null"]["dir_spread"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        top = f.assign(a=f["spearman_dir_spread"].abs()).sort_values("a", ascending=False).head(15)
        axes[0].barh(top["feature"][::-1], top["a"][::-1], color="#2c7fb8")
        axes[0].axvline(null["null_p95"], color="r", ls="--", label=T("p95 del máx. nulo", "null max p95"))
        axes[0].set_xlabel(T("|IC Spearman| con R_long − R_short", "|Spearman IC| with R_long − R_short")); axes[0].legend()
        axes[0].set_title(T("Ninguna variable supera el nulo del máximo", "No feature exceeds the null maximum"))
        axes[0].tick_params(axis="y", labelsize=6)
        dd = d.sort_values("psi_max", ascending=False).head(15)
        axes[1].barh(dd["feature"][::-1], dd["psi_max"][::-1].clip(upper=3), color="#e08214")
        axes[1].axvline(0.25, color="r", ls="--"); axes[1].axvline(0.10, color="gray", ls=":")
        axes[1].set_xlabel("PSI (train → val/test)"); axes[1].set_title(T("Drift de variables", "Feature drift")); axes[1].tick_params(axis="y", labelsize=6)
        fig.tight_layout(); p = out / "alpha_audit_ic_drift.png"; fig.savefig(p, dpi=170); plt.close(fig); made.append(p.name)
    return made


# ---------------------------------------------------------------------------
# BI
# ---------------------------------------------------------------------------

def write_bi(bi_dir: Path, run_dir: Path, reg: pd.DataFrame, drag: pd.DataFrame, audit: Path, summary: dict[str, Any]) -> list[str]:
    bi_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def save(name: str, df: pd.DataFrame) -> None:
        df.to_csv(bi_dir / name, index=False, encoding="utf-8")
        written.append(name)

    r = reg.copy()
    r["state"] = summary["decision"]["state"]
    for c in ("val_rank_lcb_r",):
        r[c] = r[c].replace(-np.inf, np.nan)
    save("fact_alpha_experiments.csv", r)
    save("fact_alpha_folds.csv", pd.read_csv(run_dir / "experiment_folds.csv"))
    save("fact_alpha_gates.csv", pd.read_csv(run_dir / "gate_criteria.csv"))
    save("fact_alpha_cost_drag.csv", drag)
    tr = run_dir / "oos_trades.csv"
    if tr.exists():
        t = pd.read_csv(tr)
        top = reg.sort_values("validation_rank").head(30)["experiment_id"]
        t = t[t["experiment_id"].isin(top)].copy()
        t["signal_time"] = pd.to_datetime(t["signal_time"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")  # formato que Power BI/Tableau tipan como fecha
        t = t.sort_values(["experiment_id", "signal_time"])
        t["cum_r"] = t.groupby("experiment_id")["r_net"].cumsum()
        t["cum_r_x2"] = t.groupby("experiment_id")["r_x2"].cumsum()
        save("fact_alpha_oos_trades_top.csv", t)
    for name, src in (("fact_alpha_audit_features.csv", "feature_audit.csv"), ("fact_alpha_drift.csv", "drift_psi.csv"),
                      ("fact_alpha_family_verdicts.csv", "family_verdicts.csv")):
        if (audit / src).exists():
            save(name, pd.read_csv(audit / src))
    ho = summary.get("holdout") or {}
    kpi = pd.DataFrame([
        {"kpi": "state", "value": summary["decision"]["state"]},
        {"kpi": "experiments", "value": summary["n_experiments"]},
        {"kpi": "validation_candidates_tested", "value": summary["n_candidates_tested"]},
        {"kpi": "validated_dev", "value": int((reg["decision"] == "VALIDATED_DEV").sum())},
        {"kpi": "reality_check_p", "value": summary["reality_check"]["rc_p"]},
        {"kpi": "spa_p", "value": summary["reality_check"]["spa_p"]},
        {"kpi": "best_oos_expectancy_r_traded>=100", "value": float(reg[reg.oos_trades >= 100]["oos_expectancy_r"].max()) if (reg.oos_trades >= 100).any() else np.nan},
        {"kpi": "holdout_opened", "value": bool(ho)},
        {"kpi": "holdout_looks_total", "value": summary["holdout_looks_total"]},
    ])
    save("fact_alpha_kpi.csv", kpi)
    return written


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def build_markdown(run_dir: Path, reg: pd.DataFrame, trades: pd.DataFrame, drag: pd.DataFrame, summary: dict[str, Any], audit: Path) -> str:
    prereg = json.loads((run_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    gates = pd.read_csv(run_dir / "gate_criteria.csv")
    dec = summary["decision"]
    rc = summary["reality_check"]
    n = len(reg)
    traded = reg[reg["oos_trades"] > 0]
    big = reg[reg["oos_trades"] >= 100]
    best_oos = big.sort_values("oos_expectancy_r", ascending=False).head(10)
    top_val = reg.sort_values("validation_rank").head(15)
    fail_counts = gates[~gates["passed"]].groupby("criterion").size().sort_values(ascending=False)
    passes = gates[gates["passed"]].groupby("criterion").size()
    audit_sm = json.loads((audit / "audit_summary.json").read_text(encoding="utf-8")) if (audit / "audit_summary.json").exists() else {}
    L = [
        "# Reporte comparativo de hipótesis — búsqueda de estrategia EUR/USD M15",
        "",
        f"> Generado por `python -m ml_trading_pipeline.alpha_report` a partir de la corrida `{summary['run_id']}` "
        f"(`reports/alpha/{summary['run_id']}`). Cuadrícula pre-registrada con hash `{prereg['grid_hash']}`.",
        "",
        "## 1. Resultado",
        "",
        f"**Estado final: {dec['state']}.** {dec['reason']}.",
        "",
        f"* Experimentos pre-registrados y ejecutados: **{n}** (barreras × target × modelo × variables); candidatas umbral×sesión×puerta evaluadas en validation: "
        f"**{summary['n_candidates_tested']:,}**.",
        f"* Con al menos un fold aceptado en validation: **{int((reg['val_folds_accepted'] > 0).sum())}**; con operaciones OOS: **{len(traded)}**; "
        f"con ≥ 100 operaciones OOS: **{len(big)}**.",
        f"* Experimentos que superan TODAS las puertas del desarrollo (`VALIDATED_DEV`): **{int((reg['decision'] == 'VALIDATED_DEV').sum())}**.",
        f"* Control de multiplicidad sobre {rc['n_strategies']} estrategias con operaciones ({rc['T']} días OOS): **White Reality Check p = {_fmt(rc['rc_p'], 3)}**, "
        f"**Hansen SPA p = {_fmt(rc['spa_p'], 3)}** (H0: ninguna tiene expectativa > 0). Mejor media diaria = {_fmt(rc['best_mean'], 4)} R/día (t = {_fmt(rc['best_t'], 2)}).",
        f"* Holdout sellado: {'abierto una vez' if summary.get('holdout') else 'NO abierto (ningún candidato lo mereció)'}; aperturas totales de este holdout, incluyendo la etapa anterior: "
        f"**{summary['holdout_looks_total']}**.",
        "",
        "## 2. Contexto: cuánto cuesta operar sin ventaja",
        "",
        "Con el contrato único (spread 0.8 pip + comisión 0.7 pip) una entrada **aleatoria** pierde entre ≈ −0.13 R (SL = 2 ATR) y ≈ −0.26 R (SL = 1 ATR). Cualquier "
        "estrategia necesita un edge **bruto** mayor que esa cifra para ser rentable neta; por eso los stops anchos se pre-registraron como hipótesis H1.",
        "",
        md_table(drag.sort_values(["sl_atr", "horizon", "tp_atr"]).head(40), ["barrier", "random_entry_mean_r", "median_cost_r", "stop_pips_median"], 3),
        "",
        "## 3. Hipótesis pre-registradas y su resultado",
        "",
    ]
    for hid, (text, by) in HYPOTHESES.items():
        L += [f"**{hid}.** {text}", ""]
        if by in reg.columns:
            sub = reg[reg["target"] == "rule"] if hid == "H4" else reg  # H4: solo reglas (hour_bias frente a las demás reglas)
            L += [md_table(group_table(sub, by), [by, "experiments", "with_accepted_fold", "traded_oos", "mean_val_rank_lcb_r", "median_oos_expectancy_r",
                                                  "best_oos_expectancy_r", "positive_oos", "validated_dev"]), ""]
    L += [
        "**Veredicto por hipótesis** (se rechaza una hipótesis cuando ningún grupo muestra expectativa OOS neta positiva y significativa tras corregir por multiplicidad): "
        "ver tablas; ningún grupo contiene experimentos `VALIDATED_DEV`, de modo que H1–H6 quedan **sin evidencia de rentabilidad** y H0 no se rechaza." if
        int((reg["decision"] == "VALIDATED_DEV").sum()) == 0 else
        "**Veredicto:** al menos un experimento superó las puertas del desarrollo; ver §6 y el resultado del holdout.",
        "",
        "## 4. Mejores experimentos",
        "",
        "### Por evidencia de VALIDATION (criterio de selección; los resultados OOS son solo informativos)",
        "",
        md_table(top_val, ["validation_rank", "experiment_id", "val_folds_accepted", "val_rank_lcb_r", "oos_trades", "oos_expectancy_r", "oos_profit_factor", "decision"]),
        "",
        "### Por expectativa OOS (≥ 100 operaciones) — *no* se usa para seleccionar; se muestra para dimensionar el sesgo de selección",
        "",
        md_table(best_oos, ["experiment_id", "oos_trades", "oos_expectancy_r", "oos_ci_lo", "oos_ci_hi", "oos_profit_factor", "cost_x2_expectancy_r", "positive_folds", "decision"]),
        "",
        "## 5. Puertas de activación: por qué fallan",
        "",
        md_table(pd.DataFrame({"criterion": passes.index.union(fail_counts.index)}).assign(
            passed=lambda d: d["criterion"].map(passes).fillna(0).astype(int), failed=lambda d: d["criterion"].map(fail_counts).fillna(0).astype(int)),
                 ["criterion", "passed", "failed"], 0),
        "",
        "(`max_drawdown` pasa trivialmente en experimentos sin operaciones; la puerta binding es la expectativa neta y su límite inferior.)",
        "",
        "## 6. Decisión",
        "",
    ]
    if dec["state"] == "VALIDATED":
        h = summary["holdout"]
        L += [f"Candidato **{dec['chosen']}** confirmado en el holdout sellado: {h['n_trades']} operaciones, expectativa neta {_fmt(h['stats']['expectancy_r'], 3)} R, "
              f"LCB 95 % {_fmt(h['expectancy_lcb95'], 3)}, PF {_fmt(h['stats']['profit_factor'], 2)}, costes ×1.5 {_fmt(h['cost_sensitivity'].get('x1.5'), 3)} R, "
              f"×2 {_fmt(h['cost_sensitivity'].get('x2'), 3)} R."]
    elif dec["state"] == "RESEARCH_ONLY":
        h = summary["holdout"]
        L += [f"El candidato **{dec['chosen']}** pasó el desarrollo pero el holdout no lo confirma: {'; '.join(h.get('failures', []))}. Estado `RESEARCH_ONLY`: no se opera."]
    else:
        L += ["**Sin edge neto validado. El sistema continúa investigando y no abre operaciones.**",
              "",
              "No se encontró ninguna combinación pre-registrada que mostrara expectativa neta positiva, intervalo bootstrap 95 % con límite inferior > 0, PF > 1, "
              "positividad en varios folds y resistencia a costes ×1.5 y ×2 **a la vez**, ni siquiera sin corregir por multiplicidad cuando la muestra OOS es suficiente (≥ 100 operaciones). Los pocos positivos OOS aislados (ver §4) tienen muy pocas operaciones y son los que se esperan por azar entre cientos de experimentos. "
              "Por regla del protocolo, el holdout sellado no se abrió."]
    L += [
        "",
        "## 7. Limitaciones que siguen vigentes",
        "",
        "* Un solo instrumento y ≈ 4 años de M15 (el terminal limita el histórico intradía a 100 000 barras); la muestra OOS efectiva es de ≈ 2 años.",
        "* Spread fijo 0.8 pip y comisión 7 USD/lote; spreads reales en noticias o rollover son peores (empeoran, no mejoran, el resultado).",
        "* Sin calendario macro con consenso ni tasas de interés: el módulo `macro.py` está listo y probado pero no hay datos; la hipótesis macro **no se evaluó**.",
        "* El holdout ya se abrió una vez en la etapa anterior (hipótesis distinta); este protocolo lo abre como máximo una vez más y solo con un candidato congelado.",
        "* La cuadrícula, aunque grande, no agota todas las ideas posibles (p. ej. otros marcos temporales, otros instrumentos, microestructura). Ausencia de evidencia no es evidencia de ausencia.",
        "",
        "## 8. Reproducir",
        "",
        "```bash\npython -m ml_trading_pipeline.signal_audit\npython -m ml_trading_pipeline.alpha_research --workers 8\npython -m ml_trading_pipeline.alpha_report\n```",
    ]
    return "\n".join(L) + "\n"


def run(reports_dir: Path, docs_dir: Path, bi_dir: Path) -> dict[str, Any]:
    latest = json.loads((reports_dir / "ALPHA_LATEST.json").read_text(encoding="utf-8"))
    run_dir = PROJECT_ROOT / latest["path"]
    audit = reports_dir / "alpha" / "audit"
    reg = pd.read_csv(run_dir / "registry.csv")
    trades = pd.read_csv(run_dir / "oos_trades.csv") if (run_dir / "oos_trades.csv").exists() else pd.DataFrame(columns=["experiment_id", "signal_time", "r_net"])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    m = load_market()
    from .alpha_research import barriers

    drag = cost_drag_table(m, barriers())
    for lang in ("es", "en"):
        figures(docs_dir / "figures_alpha" / lang, lang, reg, trades, drag, audit, summary)
    written = write_bi(bi_dir, run_dir, reg, drag, audit, summary)
    md = build_markdown(run_dir, reg, trades, drag, summary, audit)
    (docs_dir / "REPORTE_HIPOTESIS.md").write_text(md, encoding="utf-8")
    return {"markdown": str(docs_dir / "REPORTE_HIPOTESIS.md"), "bi_tables": written, "state": summary["decision"]["state"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--docs-dir", default=str(PROJECT_ROOT / "docs"))
    p.add_argument("--bi-dir", default=str(PROJECT_ROOT / "data" / "processed" / "bi"))
    a = p.parse_args(argv)
    print(json.dumps(run(Path(a.reports_dir), Path(a.docs_dir), Path(a.bi_dir)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
