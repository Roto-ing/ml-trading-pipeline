# Este archivo: pagina del dashboard con los experimentos, los datos reales y la infraestructura.
"""Command Center · experimentos pre-registrados, datos reales trazables e infraestructura de procesamiento.

Lee ``reports/EXPERIMENTS_LATEST.json`` (registro de 24 experimentos + holdout sellado),
``data/raw/MANIFEST.json`` (auditoría y hashes) y ``reports/REAL_BENCH_LATEST.json`` (serial vs multiprocessing vs Spark).
No usa verde para ``ABSTAIN`` ni ``RESEARCH_ONLY``: el verde solo aparece con ``VALIDATED``.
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
MANIFEST = Path(os.environ.get("ML_TRADING_MANIFEST", ROOT / "data" / "raw" / "MANIFEST.json"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui_theme as ui  # noqa: E402

st.set_page_config(page_title="Experimentos, datos e infraestructura", layout="wide")
ui.inject_css()
P = ui.PALETTE
STATE_TONE = {"VALIDATED": "gain", "RESEARCH_ONLY": "warn", "ABSTAIN": "loss"}


def show_fig(fig: go.Figure, height: int = 330, **layout: Any) -> None:
    ui.style_figure(fig, height, **layout)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG)


def _num(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: Any, spec: str = ".2f", suffix: str = "") -> str:
    number = _num(value)
    if math.isinf(number):
        return "+∞" if number > 0 else "−∞"
    return "—" if not math.isfinite(number) else f"{number:{spec}}{suffix}"


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception:  # noqa: BLE001 - un CSV vacío o ausente no debe tumbar la página
        return pd.DataFrame()


@st.cache_data(ttl=120)
def load_experiments(reports_dir: str) -> dict[str, Any]:
    try:
        reports = Path(reports_dir)
        latest = json.loads((reports / "EXPERIMENTS_LATEST.json").read_text(encoding="utf-8"))
        run_dir = reports / "experiments" / latest["run_id"]
        data: dict[str, Any] = {"summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), "dir": str(run_dir)}
        data["registry"] = _csv(run_dir / "registry.csv")
        data["candidates"] = _csv(run_dir / "threshold_candidates_all.csv")
        data["folds"] = _csv(run_dir / "experiment_folds.csv")
        return data
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(ttl=120)
def load_manifest(path: str) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(ttl=120)
def load_bench(reports_dir: str) -> dict[str, Any]:
    try:
        reports = Path(reports_dir)
        latest = json.loads((reports / "REAL_BENCH_LATEST.json").read_text(encoding="utf-8"))
        run_dir = reports / "real_benchmarks" / latest["run_id"]
        return {"summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), "scaling": _csv(run_dir / "scaling.csv")}
    except Exception:  # noqa: BLE001
        return {}


exp, manifest, bench = load_experiments(str(REPORTS)), load_manifest(str(MANIFEST)), load_bench(str(REPORTS))

if not exp:
    ui.render(ui.header("Experimentos, datos e infraestructura", "Protocolo pre-registrado", [ui.chip("Sin corrida", "warn")], ""))
    ui.render(ui.empty_state("Aún no hay un registro de experimentos.", "Genera los 24 experimentos y el holdout sellado.",
                             "python -m ml_trading_pipeline.experiments"))
    st.stop()

summary = exp["summary"]
decision, holdout = summary["decision"], summary["holdout"]
state = str(decision.get("state", "ABSTAIN"))
tone = STATE_TONE.get(state, "warn")
reg, cand = exp["registry"], exp["candidates"]
strat, prim = holdout.get("strategy") or {}, holdout.get("primary_no_ml") or {}
shadow = holdout.get("shadow_rejected_candidate")
n_cand = int(summary.get("n_candidates_tested_total", len(cand)))
n_acc = int(cand["accepted"].sum()) if len(cand) and "accepted" in cand else 0

ui.render(ui.header(
    "Experimentos · datos · infraestructura", "Decisión final tras holdout sellado",
    [ui.chip(state, tone, dot=True), ui.chip(f"Corrida {summary.get('run_id')}", "mono"),
     ui.chip(f"{summary.get('n_experiments')} experimentos", "mono"), ui.chip("Paper", "warn")],
    f"Experimento elegido por validation: {summary.get('chosen')}"))

if state == "VALIDATED":
    ui.render(ui.banner("Estrategia VALIDATED.", f"{decision.get('reason')} Sigue siendo paper trading de investigación; "
                        "no garantiza rentabilidad futura.", "info"))
else:
    ui.render(ui.banner(f"Estrategia en {state}: NO opera.", f"{decision.get('reason')}. "
                        "Abstenerse es la decisión de control de riesgo: no hay evidencia neta de costes y repetida que justifique operar.",
                        "loss" if state == "ABSTAIN" else "warn"))

# --- tarjetas ----------------------------------------------------------------------------------------------
good = state == "VALIDATED"
cov = (_num(strat.get("n_trades"), 0) / _num(prim.get("n_trades"), 0)) if _num(prim.get("n_trades"), 0) else 0.0
ci = (prim.get("ci") or {}).get("expectancy_r", [float("nan"), float("nan")])
cards = [
    ui.card("Estado", state, str(decision.get("reason", ""))[:90], tone, tile=True),
    ui.card("Umbrales evaluados / aceptados", f"{n_cand:,} / {n_acc}", "Todos quedan con su motivo de descarte", "neutral", tile=True),
    ui.card("Señal primaria sin ML · holdout", _fmt(prim.get("expectancy_r"), "+.3f", " R"),
            f"IC [{_fmt(ci[0], '+.2f')}, {_fmt(ci[1], '+.2f')}] · {int(_num(prim.get('n_trades'), 0))} trades · PF {_fmt(prim.get('profit_factor'))}",
            "neutral", tile=True),
    ui.card("Estrategia desplegada · holdout", _fmt(strat.get("expectancy_r"), "+.3f", " R") if _num(strat.get("n_trades"), 0) else "no opera",
            f"{int(_num(strat.get('n_trades'), 0))} trades · cobertura {cov:.0%}", ("gain" if good else "neutral"), tile=True),
    ui.card("Costes (señal sin ML)", f"${_fmt(prim.get('total_cost'), ',.0f')}", f"Bruto ${_fmt(prim.get('gross_pnl'), ',.0f')} → neto ${_fmt(prim.get('net_pnl'), ',.0f')}",
            "neutral", tile=True),
    ui.card("Embargo / holdout", f"{summary.get('dev_fraction', 0):.0%} dev", f"Holdout {str((holdout.get('period') or {}).get('start', ''))[:10]} → "
            f"{str((holdout.get('period') or {}).get('end', ''))[:10]}", "neutral", tile=True),
]
ui.render(ui.section("Resultado del holdout sellado", "Evaluado una sola vez, con umbral y sesión congelados"))
ui.render(ui.grid(cards, wide=True))

# --- comparación estrategia / sin ML / no operar / candidato rechazado --------------------------------------
left, right = st.columns([3, 2])
with left:
    ui.render(ui.section("Expectativa neta por población (holdout)", "Con IC; «no operar» = 0 R por definición"))
    pops = [("No operar", 0.0, 0.0, 0.0, 0)]
    if prim:
        c = (prim.get("ci") or {}).get("expectancy_r", [float("nan"), float("nan")])
        pops.append(("Señal primaria sin ML", _num(prim.get("expectancy_r")), _num(c[0]), _num(c[1]), int(_num(prim.get("n_trades"), 0))))
    if _num(strat.get("n_trades"), 0) > 0:
        c = (strat.get("ci") or {}).get("expectancy_r", [float("nan"), float("nan")])
        pops.append(("Estrategia desplegada", _num(strat.get("expectancy_r")), _num(c[0]), _num(c[1]), int(strat["n_trades"])))
    if shadow:
        s = shadow.get("holdout") or {}
        if _num(s.get("n_trades"), 0) > 0:
            c = (s.get("ci") or {}).get("expectancy_r", [float("nan"), float("nan")])
            pops.append(("Candidato rechazado (sombra, diagnóstico)", _num(s.get("expectancy_r")), _num(c[0]), _num(c[1]), int(s["n_trades"])))
    names = [p[0] for p in pops]
    vals = [p[1] for p in pops]
    colors = [P["dim"] if v == 0 else (P["coral"] if v < 0 else (P["emerald"] if good else P["amber"])) for v in vals]
    err_lo = [v - lo if math.isfinite(lo) else 0 for _, v, lo, _, _ in pops]
    err_hi = [hi - v if math.isfinite(hi) else 0 for _, v, _, hi, _ in pops]
    fig = go.Figure(go.Bar(x=names, y=vals, marker={"color": colors}, error_y={"type": "data", "symmetric": False, "array": err_hi, "arrayminus": err_lo},
                           customdata=[p[4] for p in pops], hovertemplate="%{x}<br>%{y:+.3f} R · n=%{customdata}<extra></extra>"))
    fig.add_hline(y=0, line_color=P["muted"], line_dash="dot")
    fig.update_yaxes(title="Expectativa neta (R/trade)")
    show_fig(fig, legend=False, hovermode="closest")
with right:
    ui.render(ui.section("Compuertas del holdout"))
    fails = decision.get("holdout_failures") or []
    st.write(f"**Compuerta de desarrollo:** {decision.get('dev_state')}  ·  **Holdout superado:** {'sí' if decision.get('holdout_passed') else 'no'}")
    if fails:
        st.dataframe(pd.DataFrame({"motivo de rechazo": fails}), hide_index=True, use_container_width=True)
    st.caption("El holdout nunca promueve un resultado de desarrollo que se abstuvo; solo confirma o rechaza uno validado.")

# --- registro de experimentos ------------------------------------------------------------------------------------
ui.render(ui.section("Registro de experimentos pre-registrados", "Selección SOLO con evidencia de validation"))
if len(reg):
    reg = reg.copy()
    reg["rr"] = reg["tp"].astype(str) + ":" + reg["sl"].astype(str)
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for h, g in reg.groupby("horizon"):
            fig.add_trace(go.Scatter(x=g["val_rank_lcb_r"], y=g["val_folds_accepted"], mode="markers", name=f"h={h}",
                                     marker={"size": 11, "symbol": ["diamond" if c else "circle" for c in g["cross"]]},
                                     text=g["exp_id"], hovertemplate="%{text}<br>LCB val %{x:+.3f} R · folds aceptados %{y}<extra></extra>"))
        fig.add_vline(x=0, line_color=P["muted"], line_dash="dot")
        fig.update_xaxes(title="Mejor límite inferior de expectativa en validation (R, media de folds)")
        fig.update_yaxes(title="Folds con umbral aceptado", dtick=1)
        show_fig(fig, 340, hovermode="closest")
        st.caption("◆ = con features cross-asset. Para validar haría falta LCB > 0 de forma sostenida; ningún punto cruza la línea de 0.")
    with right:
        pivot = reg.pivot_table(index="rr", columns="horizon", values="val_rank_lcb_r", aggfunc="max")
        st.caption("Mejor LCB de validation por TP:SL × horizonte (M15)")
        st.dataframe(pivot.round(3), use_container_width=True)
    cols = [c for c in ("exp_id", "horizon", "rr", "cross", "val_folds_accepted", "val_rank_lcb_r", "dev_state", "decision",
                        "selected_for_holdout", "info_primary_expectancy_r", "info_auto_trades", "positive_rate_dev", "config_hash") if c in reg]
    st.dataframe(reg.sort_values("val_rank_lcb_r", ascending=False)[cols], hide_index=True, use_container_width=True)

if len(cand) and "discard_reasons" in cand:
    reasons = cand["discard_reasons"].fillna("").astype(str).str.split("|").explode()
    reasons = reasons[reasons != ""].str.replace(r"(<|>)=?-?\d+(\.\d+)?%?$", "", regex=True).value_counts().rename_axis("motivo").reset_index(name="umbrales")
    ui.render(ui.section("Motivos de filtrado de los umbrales", "Cada candidato rechazado conserva su motivo"))
    fig = go.Figure(go.Bar(y=reasons["motivo"], x=reasons["umbrales"], orientation="h", marker={"color": P["dim"]}))
    show_fig(fig, 300, legend=False, hovermode="closest")

# --- calidad de datos ---------------------------------------------------------------------------------------------
ui.render(ui.section("Datos reales trazables", "Origen, hash SHA-256, rango, auditoría UTC"))
files = (manifest or {}).get("files", {})
if files:
    dq = pd.DataFrame([{"archivo": n, "activo": e.get("alias"), "TF": e.get("timeframe"), "filas": e.get("rows"),
                        "MB": round(float(e.get("bytes", 0)) / 2**20, 2), "desde": str(e.get("first_timestamp"))[:16],
                        "hasta": str(e.get("last_timestamp"))[:16], "duplicados": (e.get("audit") or {}).get("duplicates"),
                        "OHLC inválidas": (e.get("audit") or {}).get("invalid_ohlc_bars"),
                        "huecos intrasemana": (e.get("audit") or {}).get("unexpected_intraweek_gaps"),
                        "zona horaria": str((e.get("audit") or {}).get("tz_verdict", ""))[:60],
                        "sha256": str(e.get("sha256", ""))[:12] + "…"} for n, e in files.items()])
    total_rows = int(dq["filas"].sum())
    bad = int(dq["duplicados"].fillna(0).sum() + dq["OHLC inválidas"].fillna(0).sum())
    a, b, c = st.columns(3)
    a.metric("Registros reales (todos los archivos)", f"{total_rows:,}")
    b.metric("Tamaño total", f"{dq['MB'].sum():.1f} MB")
    c.metric("Duplicados + OHLC inválidas", f"{bad}")
    st.dataframe(dq, hide_index=True, use_container_width=True)
    st.caption("Fuente: exportación de MetaTrader 5 (cuenta demo del broker), solo uso académico. Los activos cruzados se unen hacia atrás "
               "(forward-fill ≤ 2 velas, nunca bfill) para evitar fuga de información.")
else:
    ui.render(ui.empty_state("Sin manifiesto de datos.", "Registra los archivos reales con su hash.",
                             "python -m ml_trading_pipeline.data_sources --register-only"))

# --- rendimiento de procesamiento ---------------------------------------------------------------------------------
ui.render(ui.section("Procesamiento: serial vs multiprocessing vs Spark", "Sobre el panel real, con speedup y eficiencia"))
if bench and len(bench.get("scaling", [])):
    sc = bench["scaling"]
    bs = bench["summary"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for w, g in sc.groupby("workload"):
            g = g.sort_values("workers")
            fig.add_trace(go.Scatter(x=g["workers"], y=g["speedup"], mode="lines+markers", name=str(w).replace("_", " ")))
        mx = float(sc["workers"].max())
        fig.add_trace(go.Scatter(x=[1, mx], y=[1, mx], mode="lines", name="ideal", line={"dash": "dot", "color": P["muted"]}))
        fig.update_xaxes(title="Workers / núcleos")
        fig.update_yaxes(title="Speedup T₁/Tₙ")
        show_fig(fig, 320, hovermode="x unified")
    with right:
        fig = go.Figure()
        for w, g in sc.groupby("workload"):
            g = g.sort_values("workers")
            fig.add_trace(go.Scatter(x=g["workers"], y=g["efficiency"], mode="lines+markers", name=str(w).replace("_", " ")))
        fig.update_xaxes(title="Workers / núcleos")
        fig.update_yaxes(title="Eficiencia Sₙ/n", range=[0, 1.1])
        show_fig(fig, 320, hovermode="x unified")
    shown = [c for c in ("workload", "workers", "tasks", "wall_time_s", "speedup", "efficiency", "throughput_tasks_per_s", "peak_rss_mb", "karp_flatt")
             if c in sc]
    st.dataframe(sc[shown].round(3), hide_index=True, use_container_width=True)
    eq = bs.get("equivalence") or {}
    ft = bs.get("fault_tolerance") or {}
    st.caption("Equivalencia de resultados (serial = paralelo = Spark): " + " · ".join(f"{k}: {'✔' if v else '✘'}" for k, v in eq.items())
               + (f"  |  Tolerancia a fallos: {json.dumps(ft, ensure_ascii=False)}" if ft else ""))
    hw = bs.get("hardware") or {}
    if hw:
        st.caption(f"Hardware: {hw.get('processor', '—')} · {hw.get('physical_cpus', '—')} núcleos físicos / {hw.get('logical_cpus', '—')} lógicos · "
                   f"{hw.get('ram_gb', '—')} GB RAM. El speedup se mide contra T₁ en proceso fresco.")
else:
    ui.render(ui.empty_state("Sin benchmark real.", "Mide serial vs multiprocessing vs Spark sobre el panel real.",
                             "python -m ml_trading_pipeline.benchmark_real"))

ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · no es asesoría financiera '
          'ni garantiza rentabilidad.</div>')
