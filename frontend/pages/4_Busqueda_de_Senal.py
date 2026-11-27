# Este archivo: pagina del dashboard con la busqueda de senal (los 930 experimentos).
"""Command Center · auditoría de señal y búsqueda pre-registrada de estrategia (target × modelo × barrera × variables).

Lee ``reports/ALPHA_LATEST.json`` (``alpha_research``), ``reports/alpha/audit`` (``signal_audit``) y ``docs/REPORTE_HIPOTESIS.md``.
Sin verde salvo ``VALIDATED``. Si no hay estrategia validada el mensaje es siempre:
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui_theme as ui  # noqa: E402

st.set_page_config(page_title="Búsqueda de señal", layout="wide")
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


@st.cache_data(ttl=120)
def load_alpha(reports_dir: str) -> dict[str, Any]:
    try:
        reports = Path(reports_dir)
        latest = json.loads((reports / "ALPHA_LATEST.json").read_text(encoding="utf-8"))
        run_dir = Path(reports_dir).parent / latest["path"] if not (reports / "alpha" / latest["run_id"]).exists() else reports / "alpha" / latest["run_id"]
        return {"summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), "registry": _csv(run_dir / "registry.csv"),
                "folds": _csv(run_dir / "experiment_folds.csv"), "gates": _csv(run_dir / "gate_criteria.csv"), "trades": _csv(run_dir / "oos_trades.csv"),
                "audit": {"summary": json.loads((reports / "alpha" / "audit" / "audit_summary.json").read_text(encoding="utf-8")),
                          "features": _csv(reports / "alpha" / "audit" / "feature_audit.csv"), "drift": _csv(reports / "alpha" / "audit" / "drift_psi.csv"),
                          "verdicts": _csv(reports / "alpha" / "audit" / "family_verdicts.csv"), "ablation": _csv(reports / "alpha" / "audit" / "ablation.csv")}}
    except Exception:  # noqa: BLE001
        return {}


data = load_alpha(str(REPORTS))
if not data:
    ui.render(ui.header("Búsqueda de señal", "Auditoría y cuadrícula pre-registrada", [ui.chip("Sin corrida", "warn")], ""))
    ui.render(ui.empty_state("Aún no hay una corrida de búsqueda de estrategia.", "Audita la señal y ejecuta la cuadrícula pre-registrada.",
                             "python -m ml_trading_pipeline.signal_audit && python -m ml_trading_pipeline.alpha_research"))
    st.stop()

summary, reg, gates, trades, audit = data["summary"], data["registry"].copy(), data["gates"], data["trades"], data["audit"]
decision = summary["decision"]
state = str(decision.get("state", "ABSTAIN"))
rc = summary["reality_check"]
holdout = summary.get("holdout")
good = state == "VALIDATED"

ui.render(ui.header("Búsqueda de señal EUR/USD M15", "Auditoría de señal · cuadrícula pre-registrada · multiplicidad",
                    [ui.chip(state, STATE_TONE.get(state, "warn"), dot=True), ui.chip(f"Corrida {summary['run_id']}", "mono"),
                     ui.chip(f"{summary['n_experiments']} experimentos", "mono"), ui.chip("Paper", "warn")],
                    f"Datos {summary['fingerprint']['cut_time'][:10]} = inicio del holdout sellado"))
if good:
    ui.render(ui.banner("Estrategia VALIDATED (paper).", f"{decision.get('reason')}. Sigue siendo paper trading de investigación.", "info"))
else:
    ui.render(ui.banner(NO_EDGE, f"{decision.get('reason')}.", "loss" if state == "ABSTAIN" else "warn"))

big = reg[reg["oos_trades"] >= 100]
best = big.sort_values("oos_expectancy_r", ascending=False).head(1)
cards = [
    ui.card("Estado", state, NO_EDGE if not good else "Confirmado en holdout sellado", STATE_TONE.get(state, "warn"), tile=True),
    ui.card("Experimentos / candidatas", f"{summary['n_experiments']:,} / {summary['n_candidates_tested']:,}", "Todo pre-registrado; cada uno con su motivo de descarte", "neutral", tile=True),
    ui.card("Con fold aceptado en validation", f"{int((reg['val_folds_accepted'] > 0).sum())}", f"{int((reg['oos_trades'] > 0).sum())} operaron OOS · {len(big)} con ≥100 trades", "neutral", tile=True),
    ui.card("Pasan puertas del desarrollo", f"{int((reg['decision'] == 'VALIDATED_DEV').sum())}", "VALIDATED_DEV: expectativa, LCB 95 %, PF, folds, costes ×1.5/×2, DSR, RC", "gain" if good else "neutral", tile=True),
    ui.card("Reality Check / SPA (p)", f"{_fmt(rc['rc_p'], '.2f')} / {_fmt(rc['spa_p'], '.2f')}", f"{rc['n_strategies']} estrategias con operaciones · H0: ninguna tiene edge", "neutral", tile=True),
    ui.card("Mejor expectativa OOS (≥100 trades)", _fmt(best["oos_expectancy_r"].iloc[0], "+.3f", " R") if len(best) else "—",
            (f"IC95 [{_fmt(best['oos_ci_lo'].iloc[0], '+.2f')}, {_fmt(best['oos_ci_hi'].iloc[0], '+.2f')}] · sesgo de selección sin corregir") if len(best) else "", "neutral", tile=True),
]
ui.render(ui.section("Resumen", "El holdout sellado " + ("se abrió una vez" if holdout else "no se abrió: ningún candidato superó el desarrollo")))
ui.render(ui.grid(cards, wide=True))

# --- auditoría ---------------------------------------------------------------------------------------------------
ui.render(ui.section("Auditoría de señal (solo train)", "IC, información mutua, condicional, drift y ablación por familia"))
asum, feats, drift, verd = audit["summary"], audit["features"], audit["drift"], audit["verdicts"]
nul = asum["maxT_null"]["dir_spread"]
left, right = st.columns(2)
with left:
    top = feats.assign(a=feats["spearman_dir_spread"].abs()).sort_values("a", ascending=False).head(15)
    fig = go.Figure(go.Bar(y=top["feature"][::-1], x=top["a"][::-1], orientation="h", marker={"color": P["teal"]}))
    fig.add_vline(x=nul["null_p95"], line_color=P["coral"], line_dash="dash", annotation_text="p95 del máximo nulo")
    fig.update_xaxes(title="|IC Spearman| con R_long − R_short (dirección)")
    show_fig(fig, 380, legend=False, hovermode="closest")
    st.caption(f"Máximo observado {nul['observed_max_abs_ic']:.3f} vs nulo p95 {nul['null_p95']:.3f} (p = {nul['p_value']:.2f}). "
               "Los IC más altos contra R neto de un solo lado son el efecto mecánico del coste/ATR, no dirección.")
with right:
    dd = drift.sort_values("psi_max", ascending=False).head(15)
    fig = go.Figure(go.Bar(y=dd["feature"][::-1], x=dd["psi_max"][::-1].clip(upper=3), orientation="h", marker={"color": P["amber"]}))
    fig.add_vline(x=0.25, line_color=P["coral"], line_dash="dash")
    fig.update_xaxes(title="PSI máximo train → val/test")
    show_fig(fig, 380, legend=False, hovermode="closest")
    st.caption(f"Drift severo (PSI > 0.25): {int((drift['drift_flag'] == 'severo').sum())} variables; moderado: {int((drift['drift_flag'] == 'moderado').sum())}.")
st.dataframe(verd.round(4), hide_index=True, use_container_width=True)

# --- hipótesis ---------------------------------------------------------------------------------------------------
ui.render(ui.section("Comparación de hipótesis", "Todas las combinaciones pre-registradas, agrupadas por factor"))
factor = st.selectbox("Factor", ["target", "model", "feature_set", "horizon", "sl_atr", "tp_atr"], index=0)


def _agg(g: pd.DataFrame) -> pd.Series:
    t = g[g["oos_trades"] > 0]
    return pd.Series({"experimentos": len(g), "con fold aceptado": int((g["val_folds_accepted"] > 0).sum()), "operaron OOS": len(t),
                      "LCB validation medio": g["val_rank_lcb_r"].replace(-np.inf, np.nan).mean(),
                      "mediana exp. OOS (R)": t["oos_expectancy_r"].median() if len(t) else np.nan,
                      "mejor exp. OOS (R)": t["oos_expectancy_r"].max() if len(t) else np.nan,
                      "exp. OOS > 0": int((t["oos_expectancy_r"] > 0).sum()), "VALIDATED_DEV": int((g["decision"] == "VALIDATED_DEV").sum())})


grp = reg.groupby(factor).apply(_agg, include_groups=False).reset_index()
st.dataframe(grp.round(3), hide_index=True, use_container_width=True)
fig = go.Figure(go.Bar(x=grp[factor].astype(str), y=grp["mediana exp. OOS (R)"], marker={"color": [P["coral"] if (v or 0) < 0 else P["amber"] for v in grp["mediana exp. OOS (R)"]]}))
fig.add_hline(y=0, line_color=P["muted"], line_dash="dot")
fig.update_yaxes(title="Mediana de expectativa OOS neta (R)")
show_fig(fig, 300, legend=False, hovermode="closest")

# --- registro con filtros ----------------------------------------------------------------------------------------
ui.render(ui.section("Registro de experimentos", "Filtros y detalle por experimento"))
c1, c2, c3, c4 = st.columns(4)
f_target = c1.multiselect("Target", sorted(reg["target"].unique()))
f_model = c2.multiselect("Modelo", sorted(reg["model"].unique()))
f_fset = c3.multiselect("Variables", sorted(reg["feature_set"].unique()))
f_dec = c4.multiselect("Decisión", sorted(reg["decision"].unique()))
view = reg
for col, sel in (("target", f_target), ("model", f_model), ("feature_set", f_fset), ("decision", f_dec)):
    if sel:
        view = view[view[col].isin(sel)]
cols = ["validation_rank", "experiment_id", "val_folds_accepted", "val_rank_lcb_r", "oos_trades", "oos_expectancy_r", "oos_ci_lo", "oos_ci_hi",
        "oos_profit_factor", "cost_x1_5_expectancy_r", "cost_x2_expectancy_r", "dsr", "decision", "config_hash"]
st.dataframe(view.sort_values("validation_rank")[cols], hide_index=True, use_container_width=True)

if len(view):
    pick = st.selectbox("Experimento (drill-down)", view.sort_values("validation_rank")["experiment_id"].tolist())
    left, right = st.columns([3, 2])
    with left:
        t = trades[trades["experiment_id"] == pick].sort_values("signal_time") if len(trades) else pd.DataFrame()
        if len(t):
            fig = go.Figure()
            for k, name in (("r_net", "costes 1×"), ("r_x1_5", "costes 1.5×"), ("r_x2", "costes 2×")):
                fig.add_trace(go.Scatter(x=pd.to_datetime(t["signal_time"]), y=t[k].cumsum(), mode="lines", name=name, line={"width": 1.4}))
            fig.add_hline(y=0, line_color=P["muted"], line_dash="dot")
            fig.update_yaxes(title="R neto acumulado OOS")
            show_fig(fig, 320)
        else:
            st.info("Este experimento no abrió operaciones OOS (la validación no aceptó ningún umbral).")
        f = data["folds"][data["folds"]["experiment_id"] == pick]
        st.dataframe(f.round(3), hide_index=True, use_container_width=True)
    with right:
        g = gates[gates["experiment_id"] == pick][["criterion", "value", "rule", "passed"]]
        st.dataframe(g, hide_index=True, use_container_width=True)
        st.caption("Cada puerta fallida es la razón específica por la que el experimento no es VALIDATED.")

ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · no es asesoría financiera '
          '· «Sin edge validado» es un resultado, no un fallo.</div>')
