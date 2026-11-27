# Este archivo: pagina del dashboard con la auditoria de ejecucion, costes y puertas de validacion.
"""Command Center · auditoría de ejecución, costes, paridad y puertas de validación PAPER (EUR/USD M15).

Lee los punteros ``reports/*_LATEST.json`` que escriben ``execution_parity_audit``, ``cost_audit``, ``multiplicity_report``, ``hypotheses``,
``signal_audit_v2`` y ``paper_validation`` y, si existe, ``runtime/execution_audit.csv`` (quote, fill y reconciliación del paper live).
Nada se pinta de verde salvo ``VALIDATED``. Sin estrategia validada el mensaje es siempre:
«Sin edge neto validado. El sistema continúa investigando y no abre operaciones.»
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REPORTS = Path(os.environ.get("ML_TRADING_REPORTS_DIR", ROOT / "reports"))
RUNTIME_DIR = Path(os.environ.get("ML_TRADING_RUNTIME_DIR", ROOT / "runtime"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui_theme as ui  # noqa: E402

st.set_page_config(page_title="Auditoría de ejecución", layout="wide")
ui.inject_css()
P = ui.PALETTE
STATE_TONE = {"VALIDATED": "gain", "RESEARCH_ONLY": "warn", "ABSTAIN": "loss"}
NO_EDGE = "Sin edge neto validado. El sistema continúa investigando y no abre operaciones."


def show_fig(fig: go.Figure, height: int = 330, **layout: Any) -> None:
    ui.style_figure(fig, height, **layout)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG)


def _num(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _fmt(v: Any, spec: str = ".3f", suffix: str = "") -> str:
    x = _num(v)
    return "—" if not math.isfinite(x) else f"{x:{spec}}{suffix}"


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return {}


def _run_dir(reports: Path, pointer: str, kind: str) -> Path | None:
    """Carpeta de una corrida a partir del puntero; usa ``<reports>/<kind>/<run_id>`` para no depender de rutas absolutas de otra máquina."""
    latest = _json(reports / pointer)
    if not latest:
        return None
    local = reports / kind / str(latest.get("run_id", ""))
    if local.exists():
        return local
    alt = Path(str(latest.get("path", "")))
    return alt if alt.exists() else None


@st.cache_data(ttl=120)
def load_all(reports_dir: str, runtime_dir: str) -> dict[str, Any]:
    reports = Path(reports_dir)
    out: dict[str, Any] = {}
    spec = {"paper": ("PAPER_VALIDATION_LATEST.json", "paper_validation"), "parity": ("PARITY_LATEST.json", "parity"), "costs": ("COSTS_LATEST.json", "costs"),
            "mult": ("MULTIPLICITY_LATEST.json", "multiplicity"), "hyp": ("HYPOTHESES_LATEST.json", "hypotheses"), "sig": ("SIGNAL_V2_LATEST.json", "signal_v2")}
    for key, (pointer, kind) in spec.items():
        d = _run_dir(reports, pointer, kind)
        out[key] = {"dir": str(d) if d else None}
        if d is None:
            continue
        out[key]["summary"] = _json(d / "summary.json")
        for f in d.glob("*.csv"):
            out[key][f.stem] = _csv(f)
        if (d / "decision.json").exists():
            out[key]["decision"] = _json(d / "decision.json")
    out["exec"] = _csv(Path(runtime_dir) / "execution_audit.csv")
    return out


D = load_all(str(REPORTS), str(RUNTIME_DIR))
paper = D["paper"]
if not paper.get("dir"):
    ui.render(ui.header("Auditoría de ejecución", "Paridad · costes · puertas PAPER", [ui.chip("Sin corrida", "warn")], ""))
    ui.render(ui.empty_state("Aún no hay una validación PAPER.", "Ejecuta las auditorías y la evaluación de puertas.",
                             "python -m ml_trading_pipeline.execution_parity_audit && python -m ml_trading_pipeline.cost_audit && "
                             "python -m ml_trading_pipeline.multiplicity_report && python -m ml_trading_pipeline.paper_validation"))
    st.stop()

dec = paper.get("decision", {})
state = str(dec.get("state", "ABSTAIN"))
good = state == "VALIDATED"
par = D["parity"].get("summary", {})
costs = D["costs"].get("summary", {})
mult = D["mult"].get("summary", {})
rc = mult.get("reality_check", {})
effn = mult.get("effective_trials", {})
sig = D["sig"].get("summary", {})
verdict = sig.get("verdict", {})

ui.render(ui.header("Auditoría de ejecución y validación PAPER", "Paridad etiqueta ↔ backtest ↔ paper ↔ live · costes · puertas pre-fijadas",
                    [ui.chip(state, STATE_TONE.get(state, "warn"), dot=True), ui.chip(f"Validación {dec.get('run_id', '—')}", "mono"),
                     ui.chip(f"{dec.get('variants_evaluated', 0):,} variantes", "mono"), ui.chip("Holdout sellado", "mono"), ui.chip("Paper", "warn")],
                    "Sin ejecución real: no existe ningún modo que envíe órdenes"))
if good:
    ui.render(ui.banner("Estrategia VALIDATED (paper).", f"{dec.get('reason')}. Sigue siendo paper trading de investigación.", "info"))
else:
    ui.render(ui.banner(NO_EDGE, f"{dec.get('reason')}.", "loss" if state == "ABSTAIN" else "warn"))

# --- resumen --------------------------------------------------------------------------------------------------------
parity_ok = bool(par.get("parity_passed", False))
ex = D["exec"]
rec = ex[ex["stage"] == "RECONCILED"] if len(ex) and "stage" in ex.columns else pd.DataFrame()
obs_spread = _num(pd.to_numeric(ex["spread_observed_pips"], errors="coerce").mean()) if len(ex) and "spread_observed_pips" in ex.columns else float("nan")
slip = pd.to_numeric(rec["entry_slippage_vs_contract_pips"], errors="coerce").dropna() if len(rec) and "entry_slippage_vs_contract_pips" in rec.columns else pd.Series(dtype=float)
cards = [
    ui.card("Estado de la estrategia", state, NO_EDGE if not good else "Confirmada fuera de muestra", STATE_TONE.get(state, "warn"), tile=True),
    ui.card("Paridad de ejecución", "APROBADA" if parity_ok else "FALLA", f"{par.get('n_samples', 0):,} operaciones ({par.get('n_long', 0)} LONG / {par.get('n_short', 0)} SHORT) · "
            f"{par.get('total_mismatches', '—')} discrepancias en {par.get('total_field_comparisons', 0):,} comparaciones", "neutral" if parity_ok else "loss", tile=True),
    ui.card("Variantes que pasan todas las puertas", f"{dec.get('variants_passing_all_gates', 0)} / {dec.get('variants_evaluated', 0):,}",
            f"mejor variante: {dec.get('best_gates_passed', 0)} de 9 puertas · RC p = {_fmt(rc.get('rc_p'), '.2f')} · SPA p = {_fmt(rc.get('spa_p'), '.2f')}", "neutral", tile=True),
    ui.card("Pruebas efectivas", _fmt(effn.get("n_eff_participation"), ".1f"), f"{mult.get('variants_total', 0):,} variantes brutas · |ρ| medio {_fmt(effn.get('mean_abs_corr'), '.3f')}", "neutral", tile=True),
    ui.card("Coste asumido (contrato)", "0.8 + 0.7 pip", "spread fijo + comisión 7 USD/lote ida y vuelta · ×1.5 como estrés", "neutral", tile=True),
    ui.card("Coste observado en paper live", _fmt(obs_spread, ".2f", " pip") if math.isfinite(obs_spread) else "sin datos",
            f"{len(ex):,} filas en execution_audit.csv" if len(ex) else "aún no hay quotes registrados: el coste real sigue siendo el mayor desconocido", "neutral", tile=True),
]
ui.render(ui.section("Resumen", "Holdout sellado: ninguna de estas auditorías lo leyó"))
ui.render(ui.grid(cards, wide=True))

# --- puertas ---------------------------------------------------------------------------------------------------------
ui.render(ui.section("Puertas de validación PAPER", "Cada puerta se fijó antes de mirar resultados; una variante necesita TODAS"))
gp = D["paper"].get("gate_pass_counts", pd.DataFrame())
if len(gp):
    fig = go.Figure(go.Bar(y=gp["gate"][::-1], x=gp["variants_passing"][::-1], orientation="h", marker={"color": [P["teal"] if v > 0 else P["coral"] for v in gp["variants_passing"][::-1]]},
                           text=gp["variants_passing"][::-1], textposition="outside"))
    fig.update_xaxes(title=f"Variantes que superan la puerta (de {int(gp['of'].iloc[0]):,})")
    show_fig(fig, 380, legend=False, hovermode="closest")
    st.caption("G9 (PSR/DSR) y G10 (Reality Check/SPA conjunto) no las supera ninguna variante: es el efecto de contar TODAS las pruebas, no de elegir la mejor.")
gv = D["paper"].get("gates_by_variant", pd.DataFrame())
if len(gv):
    with st.expander("Variantes con ≥ 100 operaciones (ordenadas por puertas superadas)"):
        view = gv[gv["n"] >= 100].sort_values(["gates_passed", "mean_r"], ascending=False)
        st.dataframe(view[["variant", "n", "mean_r", "ci_lo", "pf", "pos_folds", "mean_r_x1_5", "psr", "dsr_n_eff", "gates_passed"]].round(4), hide_index=True, use_container_width=True)

# --- paridad ---------------------------------------------------------------------------------------------------------
ui.render(ui.section("Paridad de ejecución", "Referencia independiente escrita desde el contrato vs etiqueta, backtest, paper y motor alpha"))
pd_tbl = D["parity"].get("parity_differences", pd.DataFrame())
if len(pd_tbl):
    agg = pd_tbl.groupby("impl").agg(comparaciones=("n_compared", "sum"), discrepancias=("n_mismatch", "sum"), max_dif=("max_abs_diff", "max")).reset_index()
    st.dataframe(agg, hide_index=True, use_container_width=True)
st_tbl = D["parity"].get("structural_differences", pd.DataFrame())
if len(st_tbl):
    st.markdown("**Diferencias estructurales alpha / backtest / paper / live**")
    st.dataframe(st_tbl, hide_index=True, use_container_width=True)
gap = par.get("gap_profile", {})
if gap:
    st.caption(f"Gaps > {gap.get('tolerance_pips')} pip entre cierre y apertura: {gap.get('gap_pct', 0):.2f} % de las barras ({gap.get('gap_bars_at_21_22_utc_pct', 0):.0f} % de ellos a las 21–22 UTC); "
               "la capa de órdenes pendientes cancela esas entradas (`NOT_EXECUTABLE`).")

drift = D["parity"].get("live_drift_scenarios", pd.DataFrame())
if len(drift):
    ui.render(ui.section("Discrepancia apertura histórica ↔ fill live (escenarios)", "Qué pasaría con deriva adversa, spread distinto o quote tardío"))
    d2 = drift.copy()
    fig = go.Figure(go.Bar(y=d2["scenario"][::-1], x=d2["mean_net_pips_live"][::-1], orientation="h", marker={"color": P["amber"]}))
    fig.add_vline(x=float(d2["mean_net_pips_backtest"].iloc[0]), line_color=P["muted"], line_dash="dash", annotation_text="backtest")
    fig.update_xaxes(title="Resultado neto medio por operación (pips)")
    show_fig(fig, 360, legend=False, hovermode="closest")
    st.dataframe(d2[["scenario", "filled", "cancelled", "mean_delta_net_pips_vs_backtest", "max_abs_delta_net_pips", "same_exit_reason_pct"]].round(3), hide_index=True, use_container_width=True)

# --- costes ----------------------------------------------------------------------------------------------------------
ui.render(ui.section("Costes: asumido vs observado", "El contrato fijo es el primario; los modelos empíricos son sensibilidades, nunca una rebaja"))
cs = D["costs"].get("cost_in_r_by_session", pd.DataFrame())
left, right = st.columns(2)
with left:
    if len(cs):
        fig = go.Figure(go.Bar(x=cs["session"], y=cs["cost_r_mean"], marker={"color": P["coral"]}, text=cs["cost_r_mean"].round(3), textposition="outside"))
        fig.update_yaxes(title="Coste en R (1.5 pip / stop)")
        show_fig(fig, 320, legend=False, hovermode="closest")
        st.caption("El coste medio ≈ 0.23–0.26 R por operación en M15: con stops de ~6 pips hace falta ~63 % de aciertos 1:1 solo para empatar.")
with right:
    models = costs.get("models", [])
    if models:
        rows = [{"modelo": m["name"], "evidencia": m["evidence"], "nota": m["note"]} for m in models]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    tfp = D["paper"].get("timeframe_cost_profile", pd.DataFrame())
    if len(tfp):
        st.dataframe(tfp.round(4), hide_index=True, use_container_width=True)
        st.caption("Misma fricción, distinta temporalidad: la palanca estructural más grande, no una promesa de edge.")

if len(rec):
    st.markdown("**Paper live: slippage y spread observado**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entradas reconciliadas", f"{len(rec):,}")
    c2.metric("Slippage vs contrato (media, pip)", _fmt(slip.mean(), "+.3f") if len(slip) else "—")
    adv = pd.to_numeric(rec["adverse_mid_vs_open_pips"], errors="coerce").dropna() if "adverse_mid_vs_open_pips" in rec.columns else pd.Series(dtype=float)
    c3.metric("Precio live peor que Open histórico (media, pip)", _fmt(adv.mean(), "+.3f") if len(adv) else "—")
    if len(slip):
        fig = go.Figure(go.Histogram(x=slip.clip(-5, 5), nbinsx=40, marker={"color": P["teal"]}))
        fig.update_xaxes(title="entry_slippage_vs_contract_pips")
        show_fig(fig, 260, legend=False)
else:
    ui.render(ui.empty_state("Aún no hay fills reconciliados del paper live.", "Cuando la capa de órdenes pendientes opere se registrará aquí el coste observado frente al asumido.",
                             "python -m ml_trading_pipeline.live --mode paper"))

# --- señal -----------------------------------------------------------------------------------------------------------
ui.render(ui.section("Dirección, timing y riesgo", "Veredicto con reglas fijadas a priori (auditoría de señal v2)"))
if verdict:
    v1, v2, v3 = st.columns(3)
    for col, name, key in ((v1, "Dirección", "direction"), (v2, "Timing / actividad", "timing"), (v3, "Riesgo / volatilidad", "risk")):
        val = verdict.get(key)
        col.metric(name, "sí" if val is True else "no" if val is False else str(val))
    st.caption("La volatilidad es predecible; la dirección no supera su regla a priori (IC en validación incluye 0.5, calibración mala, parte es estacionalidad horaria) y el coste la anula.")
ht = D["hyp"].get("results", pd.DataFrame())
if len(ht):
    with st.expander(f"Hipótesis económicas pre-registradas ({len(ht)} variantes; descubrimiento → confirmación)"):
        cols = [c for c in ("experiment_id", "disc_n", "disc_mean_r", "conf_n", "conf_mean_r", "conf_ci_lo", "conf_pf", "conf_mean_r_x1_5", "candidate_by_discovery") if c in ht.columns]
        st.dataframe(ht[cols].round(4), hide_index=True, use_container_width=True)

# --- próximas hipótesis ----------------------------------------------------------------------------------------------
fh = D["paper"].get("future_hypotheses", pd.DataFrame())
if len(fh):
    ui.render(ui.section("Próximas hipótesis priorizadas", "Derivadas de las auditorías, no de la mejor variante"))
    st.dataframe(fh, hide_index=True, use_container_width=True)

ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · no es asesoría financiera '
          '· «Sin edge validado» es un resultado, no un fallo.</div>')
