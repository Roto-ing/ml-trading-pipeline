# Este archivo: pagina del dashboard que dice si la estrategia tiene evidencia de ganar o se abstiene.
"""Validación de estrategia: ¿existe evidencia OOS, neta de costes, para operar?

Lee la última corrida de ``python -m ml_trading_pipeline.edge_research`` (``reports/EDGE_LATEST.json``)
y el runtime paper. No colorea de verde nada mientras el estado sea ``ABSTAIN`` o ``RESEARCH_ONLY``:
el verde solo aparece con ``VALIDATED``.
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

st.set_page_config(page_title="Validación de estrategia", layout="wide")
ui.inject_css()

P = ui.PALETTE
STATE_TONE = {"VALIDATED": "gain", "RESEARCH_ONLY": "warn", "ABSTAIN": "loss"}


def show_fig(fig: go.Figure, height: int = 330, **layout: Any) -> None:
    ui.style_figure(fig, height, **layout)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG)


def _num(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out


def _fmt(value: Any, spec: str = ".2f", suffix: str = "") -> str:
    number = _num(value)
    if math.isinf(number):
        return "+∞" if number > 0 else "−∞"
    return "—" if not math.isfinite(number) else f"{number:{spec}}{suffix}"


@st.cache_data(ttl=120)
def load_run(reports_dir: str) -> dict[str, Any]:
    try:
        reports = Path(reports_dir)
        latest = json.loads((reports / "EDGE_LATEST.json").read_text(encoding="utf-8"))
        run_dir = reports / "edge" / latest["run_id"]
        data: dict[str, Any] = {"run_id": latest["run_id"], "dir": str(run_dir)}
        data["validation"] = json.loads((run_dir / "strategy_validation.json").read_text(encoding="utf-8"))
        data["summary"] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        for name in ("fold_table", "oos_trades_auto", "oos_trades_primary_no_ml", "segments_exploratory",
                     "cost_sensitivity", "threshold_candidates", "comparison_before_after", "model_comparison",
                     "ablation_by_family"):
            path = run_dir / f"{name}.csv"
            try:  # un CSV vacío (p. ej. 0 trades OOS) no debe tumbar la página
                data[name] = pd.read_csv(path, encoding="utf-8")
            except Exception:  # noqa: BLE001
                data[name] = pd.DataFrame()
        return data
    except Exception:  # noqa: BLE001 - la página debe renderizar sin corrida
        return {}


@st.cache_data(ttl=15)
def load_runtime(runtime_dir: str) -> tuple[dict[str, Any], pd.DataFrame]:
    status: dict[str, Any] = {}
    directory = Path(runtime_dir)
    try:
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    try:
        signals = pd.read_csv(directory / "signals.csv")
    except Exception:  # noqa: BLE001
        signals = pd.DataFrame()
    return status, signals


run = load_run(str(REPORTS))
status, signals = load_runtime(str(RUNTIME_DIR))

if not run:
    ui.render(ui.header("Validación de estrategia", "Evidencia OOS neta de costes", [ui.chip("Sin corrida", "warn")], ""))
    ui.render(ui.empty_state(
        "Aún no hay una corrida de validación.",
        "Ejecuta la investigación de edge para generar el estado de la estrategia.",
        "python -m ml_trading_pipeline.edge_research --csv data\\raw\\eurusd.csv --folds 6"))
    st.stop()

val = run["validation"]["activation"]
summary = run["summary"]
state = str(val.get("state", "RESEARCH_ONLY"))
tone = STATE_TONE.get(state, "warn")
pooled = val.get("pooled", {})
ci = val.get("ci", {})
threshold = val.get("threshold")
threshold_text = "+inf" if threshold in (None, "+inf") else f"{float(threshold):.4f}"
session = val.get("session")
if isinstance(session, dict) and session.get("start_hour_utc") is not None:
    session_text = f"{int(session['start_hour_utc']):02d}–{int(session['end_hour_utc']):02d} UTC"
elif isinstance(session, (list, tuple)) and len(session) == 2:
    session_text = f"{int(session[0]):02d}–{int(session[1]):02d} UTC"
else:
    session_text = "— (ninguna validada)"
oos_trades = run["oos_trades_auto"]
primary = run["oos_trades_primary_no_ml"]

ui.render(ui.header(
    "Validación de estrategia", "Evidencia fuera de muestra · neta de costes",
    [ui.chip(state, tone, dot=True), ui.chip(f"Corrida {run['run_id']}", "mono"),
     ui.chip(f"{val.get('n_folds')} folds", "mono"), ui.chip("Paper", "warn")],
    f"Umbral congelado {val.get('frozen_at') or '—'}"))

# --- advertencia visual clara (nunca verde si no hay edge validado) -----------------------------------------
if state == "VALIDATED":
    ui.render(ui.banner("Estrategia VALIDATED.", val["reason"] + " Esto sigue siendo paper trading de investigación; "
                        "no garantiza rentabilidad futura.", "info"))
else:
    ui.render(ui.banner(
        f"Estrategia en {state}: NO opera.",
        f"{val['reason']}. No existe evidencia OOS, neta de costes y repetida entre folds que respalde abrir posiciones.",
        "loss" if state == "ABSTAIN" else "warn"))
if threshold in (None, "+inf"):
    ui.render(ui.banner("Umbral +inf.", "El modelo desplegado se abstiene por construcción: ninguna probabilidad lo supera. "
                        "Cualquier señal que veas en el dashboard live es solo diagnóstica.", "warn"))

# --- tarjetas ---------------------------------------------------------------------------------------------------
n_trades = int(_num(pooled.get("n_trades"), 0))
exp_r = _num(pooled.get("expectancy_r"))
ci_r = ci.get("expectancy_r", [float("nan"), float("nan")])
ci_text = f"IC{int(val.get('ci_level', 0.9) * 100)}% [{_fmt(ci_r[0], '+.2f')}, {_fmt(ci_r[1], '+.2f')}] R"
good = state == "VALIDATED"
cards = [
    ui.card("Estado", state, val.get("deployed_variant") and f"modelo {val['deployed_variant']} · fold {val.get('deployed_fold')}" or "",
            tone, tile=True),
    ui.card("Umbral congelado", threshold_text, f"Congelado {str(val.get('frozen_at') or '—')[:16]} (fin de validation)",
            "warn" if threshold in (None, "+inf") else "neutral", tile=True),
    ui.card("Sesión validada", session_text, "Elegida solo con validation", "neutral", tile=True),
    ui.card("Trades OOS", f"{n_trades}", f"{val.get('n_folds')} folds · costes 1×", "neutral", tile=True),
    ui.card("Expectativa neta", _fmt(exp_r, "+.3f", " R"), ci_text, ("gain" if good and exp_r > 0 else "neutral"), tile=True),
    ui.card("Profit factor", _fmt(pooled.get("profit_factor")), "Neto de costes",
            ("gain" if good else "neutral"), tile=True),
    ui.card("Win rate vs break-even", f"{_fmt(_num(pooled.get('win_rate')) * 100, '.1f', '%')} / "
            f"{_fmt(_num(pooled.get('breakeven_win_rate')) * 100, '.1f', '%')}",
            f"Payoff {_fmt(pooled.get('payoff_ratio'))} (ganancia media / pérdida media)", "neutral", tile=True),
    ui.card("Costes acumulados", f"${_fmt(pooled.get('total_cost'), ',.0f')}",
            f"PnL bruto ${_fmt(pooled.get('gross_pnl'), ',.0f')} → neto ${_fmt(pooled.get('net_pnl'), ',.0f')}", "neutral", tile=True),
    ui.card("Máx. drawdown OOS", _fmt(_num(val.get("max_drawdown")) * 100, ".1f", "%"), "Curva encadenada de folds", "neutral", tile=True),
    ui.card("PSR / DSR", f"{_fmt(val.get('psr_vs_0'))} / {_fmt(val.get('dsr'))}",
            f"DSR con {val.get('n_trials')} pruebas de selección", "neutral", tile=True),
]
ui.render(ui.section("Evidencia agregada OOS", "Todo neto de spread, slippage y comisión"))
ui.render(ui.grid(cards, wide=True))

# --- criterios -----------------------------------------------------------------------------------------------------
ui.render(ui.section("Criterios de activación", "Todos deben cumplirse; accuracy no interviene"))
criteria = pd.DataFrame(val.get("criteria", []))
if not criteria.empty:
    criteria["resultado"] = np.where(criteria["passed"], "✔ cumple", "✘ no cumple")
    criteria["value"] = criteria["value"].map(lambda v: "—" if v is None or (isinstance(v, float) and not math.isfinite(v))
                                              else f"{v:.4g}")
    st.dataframe(criteria[["criterion", "value", "rule", "resultado"]].rename(
        columns={"criterion": "criterio", "value": "valor", "rule": "exigido"}), hide_index=True, use_container_width=True)

# --- distribución de PnL / break-even ---------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    ui.render(ui.section("Distribución del PnL por operación"))
    source, label = (oos_trades, "operaciones OOS de la estrategia") if len(oos_trades) else (primary, "REFERENCIA: señal primaria sin ML (NO operada)")
    if len(source) and "pnl" in source:
        pnl = source["pnl"].astype(float)
        fig = go.Figure(go.Histogram(x=pnl, nbinsx=40, marker={"color": P["teal"] if len(oos_trades) else P["dim"]},
                                     hovertemplate="PnL %{x:$,.0f}<br>%{y} operaciones<extra></extra>"))
        fig.add_vline(x=0, line_color=P["muted"], line_dash="dot")
        fig.add_vline(x=float(pnl.mean()), line_color=P["amber"], annotation_text=f"media {pnl.mean():+.1f}")
        fig.update_xaxes(title="PnL neto por operación (USD)")
        show_fig(fig, legend=False, hovermode="closest")
        st.caption(f"Muestra: {label}, n={len(pnl)}.")
    else:
        ui.render(ui.empty_state("Sin operaciones OOS.", "La estrategia se abstuvo en todos los folds."))
with right:
    ui.render(ui.section("Win rate frente al break-even"))
    ref = oos_trades if len(oos_trades) else primary
    if len(ref) and "pnl" in ref:
        if not len(oos_trades):
            st.caption("Referencia: señal primaria sin ML (la estrategia no operó).")
        wins = ref["pnl"] > 0
        win = float(wins.mean())
        avg_win = float(ref.loc[wins, "pnl"].mean()) if wins.any() else 0.0
        avg_loss = float(-ref.loc[~wins, "pnl"].mean()) if (~wins).any() else 0.0
        payoff = avg_win / avg_loss if avg_loss > 0 else float("nan")
        breakeven = 1 / (1 + payoff) if np.isfinite(payoff) else float("nan")
        fig = go.Figure(go.Bar(x=["Win rate", "Break-even (neto)"], y=[win * 100, breakeven * 100],
                               marker={"color": [P["teal"], P["amber"]]}, text=[f"{win:.1%}", f"{breakeven:.1%}"],
                               textposition="outside"))
        fig.update_yaxes(title="%", range=[0, max(60, win * 100 + 10, (breakeven or 0) * 100 + 10)])
        show_fig(fig, legend=False, hovermode="closest")
        st.caption(f"Ganancia media ${avg_win:,.1f} · pérdida media ${avg_loss:,.1f} · payoff {_fmt(payoff)}. "
                   + ("Win rate por debajo del break-even = expectativa negativa." if win < breakeven else
                      "Win rate por encima del break-even en esta muestra."))

# --- sensibilidad a costes y por segmentos ---------------------------------------------------------------------
left, right = st.columns(2)
with left:
    ui.render(ui.section("Sensibilidad a costes", "×1, ×1.5, ×2 spread/comisión/slippage"))
    cs_map = val.get("cost_sensitivity") or {}
    cs_rows = [(k, v) for k, v in cs_map.items() if _num(v.get("n_trades"), 0) > 0]
    if cs_rows:
        fig = go.Figure(go.Bar(x=[k.replace("x", "×") for k, _ in cs_rows], y=[_num(v["expectancy_r"]) for _, v in cs_rows],
                               marker={"color": [P["coral"] if _num(v["expectancy_r"]) <= 0 else P["emerald"] if good else P["amber"]
                                                 for _, v in cs_rows]},
                               hovertemplate="%{x}: %{y:+.3f} R<extra></extra>"))
        fig.add_hline(y=0, line_color=P["muted"], line_dash="dot")
        fig.update_yaxes(title="Expectativa neta (R)")
        show_fig(fig, legend=False, hovermode="closest")
    else:
        ui.render(ui.empty_state("Sin operaciones para estresar costes.", "Con 0 trades OOS no hay expectativa que sensibilizar."))
with right:
    ui.render(ui.section("Rendimiento por LONG/SHORT, sesión y régimen", "Exploratorio: no se usa para seleccionar"))
    seg = run["segments_exploratory"]
    if len(seg):
        populations = sorted(seg["population"].unique())
        pop = st.radio("Población", populations, horizontal=True, key="seg_pop",
                       help="auto = operaciones de la estrategia; primary_no_ml = todas las señales primarias (referencia).")
        dims = {"direction": "LONG / SHORT", "hour_utc": "Hora UTC", "regime_adx": "Régimen (ADX)",
                "atr_pips": "Volatilidad ATR", "h4_trend_alignment": "Tendencia H4", "d1_trend_alignment": "Tendencia D1"}
        dim = st.selectbox("Dimensión", [k for k in dims if k in set(seg["dimension"])], format_func=lambda k: dims[k], key="seg_dim")
        sub = seg[(seg["population"] == pop) & (seg["dimension"] == dim)].sort_values("segment")
        if len(sub):
            fig = go.Figure(go.Bar(x=sub["segment"], y=sub["expectancy_r"],
                                   marker={"color": [P["coral"] if v <= 0 else P["amber"] for v in sub["expectancy_r"]]},
                                   customdata=np.stack([sub["trades"], sub["win_rate"] * 100], axis=-1),
                                   hovertemplate="%{x}<br>%{y:+.3f} R · %{customdata[0]} trades · win %{customdata[1]:.1f}%<extra></extra>"))
            fig.add_hline(y=0, line_color=P["muted"], line_dash="dot")
            fig.update_yaxes(title="Expectativa neta (R)")
            show_fig(fig, legend=False, hovermode="closest")
        else:
            st.caption("Sin operaciones en esta población.")
    else:
        ui.render(ui.empty_state("Sin segmentos.", "No hay operaciones para segmentar."))

# --- comparación con baseline y modelos ------------------------------------------------------------------------
ui.render(ui.section("Comparación antes / después y contra baselines", "Métricas OOS agregadas"))
comp = run["comparison_before_after"]
if len(comp):
    show = comp.copy()
    for c in ("return", "max_drawdown", "win_rate", "accuracy"):
        if c in show:
            show[c] = show[c].map(lambda v: _fmt(_num(v) * 100, ".2f", "%"))
    st.dataframe(show, hide_index=True, use_container_width=True)
mc = run["model_comparison"]
if len(mc):
    st.caption("Modelos de referencia (misma ejecución de costes): base_rate · logreg regularizada · random forest · ensamble · auto (elegido solo en validation).")
    st.dataframe(mc.round(4), hide_index=True, use_container_width=True)

# --- folds y candidatos de umbral ------------------------------------------------------------------------------------
ui.render(ui.section("Detalle por fold", "Cuatro planos separados: probabilidades · clasificación · selección · finanzas"))
ft = run["fold_table"]
if len(ft):
    models = sorted(ft["variant"].unique(), key=lambda m: (m != "auto", m))
    pick = st.selectbox("Modelo", models, key="fold_model")
    sub = ft[ft["variant"] == pick]
    groups = {
        "Calidad probabilística": ["fold", "brier", "brier_reference_base_rate", "brier_skill", "ece", "log_loss", "pr_auc", "prevalence_test"],
        "Clasificación": ["fold", "threshold", "precision", "recall", "mcc", "balanced_accuracy"],
        "Selección de trades": ["fold", "primary_signals", "pct_outside_session", "pct_low_volatility", "pct_below_threshold",
                                "pct_position_busy_or_risk", "pct_executed", "trades"],
        "Rendimiento neto": ["fold", "trades", "win_rate", "payoff_ratio", "breakeven_win_rate", "expectancy_net_r",
                             "profit_factor", "return", "max_drawdown", "sharpe", "total_costs", "net_pnl"],
        "Períodos y umbral": ["fold", "train_end", "val_start", "val_end", "test_start", "test_end", "threshold_accepted",
                              "threshold_reason", "session", "frozen_at"],
    }
    tabs = st.tabs(list(groups))
    for tab, (name, cols) in zip(tabs, groups.items()):
        with tab:
            st.dataframe(sub[[c for c in cols if c in sub]], hide_index=True, use_container_width=True)

cand = run["threshold_candidates"]
if len(cand):
    ui.render(ui.section("Candidatos de umbral descartados", "Todos quedan registrados con su motivo"))
    reasons = cand["discard_reasons"].fillna("").str.split("|").explode()
    reasons = reasons[reasons != ""].value_counts().rename_axis("motivo").reset_index(name="candidatos")
    reasons["motivo"] = reasons["motivo"].str.replace(r"(<|>)=?\d+(\.\d+)?%?$", "", regex=True)
    reasons = reasons.groupby("motivo", as_index=False)["candidatos"].sum().sort_values("candidatos")
    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(go.Bar(y=reasons["motivo"], x=reasons["candidatos"], orientation="h", marker={"color": P["dim"]}))
        show_fig(fig, 280, legend=False, hovermode="closest")
    with right:
        st.metric("Candidatos evaluados", f"{len(cand):,}")
        st.metric("Candidatos aceptados", f"{int(cand['accepted'].sum()):,}")
        st.caption("Aceptar exige: trades mínimos, expectativa neta > 0, límite inferior bootstrap > 0, profit factor y drawdown acotados.")

# --- últimos NO_TRADE del runtime -----------------------------------------------------------------------------------------
ui.render(ui.section("Últimos motivos NO_TRADE (paper live)", f"Runtime: {RUNTIME_DIR}"))
if status:
    live_state = status.get("strategy_status", "RESEARCH_ONLY")
    st.caption(f"Servicio live: estado {live_state} · umbral {status.get('threshold')} · modelo {status.get('model_version')}")
if len(signals) and "reason" in signals:
    notrade = signals[signals["signal"].astype(str).eq("NO_TRADE")].tail(25).iloc[::-1]
    cols = [c for c in ("timestamp", "reason", "probability", "threshold", "strategy_status", "diagnostic_signal",
                        "filters", "spread_pips") if c in notrade]
    st.dataframe(notrade[cols], hide_index=True, use_container_width=True)
    counts = signals["reason"].fillna("").value_counts().head(8)
    st.caption("Motivos más frecuentes: " + " · ".join(f"{k or '—'} ({v})" for k, v in counts.items()))
else:
    ui.render(ui.empty_state("Sin señales live registradas.", "Arranca el servicio paper para registrar motivos.",
                             "python -m ml_trading_pipeline.live --symbol EURUSD --timeframe H1 --mode paper "
                             "--artifacts-dir artifacts\\model_edge"))

ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · no es asesoría financiera '
          'ni garantiza rentabilidad.</div>')
