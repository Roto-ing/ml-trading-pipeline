# Este archivo: pagina del dashboard con la analitica general: resultados, calibracion y rendimiento paralelo.
"""Dashboard analítico integral: estrategia OOS, calibración, rendimiento paralelo e infraestructura.

Lee el modelo estrella exportado por ``python -m ml_trading_pipeline.research``
(``data/processed/bi/*.csv``) — la misma fuente que usan Power BI y Tableau.

Interactividad:
  1. Selector temporal (rango de fechas) y de variante del modelo.
  2. Filtros cruzados por régimen de volatilidad, sesión y dirección: afectan KPIs y
     todas las visualizaciones basadas en operaciones.
  3. Drill-down: sunburst Año → Mes → Sesión y clic en el heatmap mensual, que
     filtra la tabla de operaciones al mes seleccionado.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
BI = ROOT / "data" / "processed" / "bi"
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui_theme as ui  # noqa: E402

st.set_page_config(page_title="Analítica integrada EUR/USD", layout="wide")
ui.inject_css()

# Series neutrales: el verde/rojo queda reservado para ganancias/pérdidas.
COLORS = {"optimized": ui.PALETTE["ivory"], "baseline": ui.PALETTE["teal"], "Buy & Hold": ui.PALETTE["dim"]}
TEMPLATE = "none"  # el tema real lo aplica ui.style_figure
INITIAL = 10_000.0


def show_fig(fig, container=None, **kwargs):
    """Aplica el tema warm charcoal y dibuja la figura a ancho completo."""
    ui.style_figure(fig, int(fig.layout.height or 360))
    target = container if container is not None else st
    return target.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG, **kwargs)


@st.cache_data(ttl=300)
def load_bi() -> dict[str, pd.DataFrame]:
    tables = {}
    for path in BI.glob("*.csv"):
        try:
            tables[path.stem] = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            tables[path.stem] = pd.DataFrame()
    return tables


@st.cache_data(ttl=300)
def load_summary() -> dict:
    try:
        latest = json.loads((REPORTS / "LATEST.json").read_text(encoding="utf-8"))
        return json.loads((ROOT / latest["path"] / "summary.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def kpis_from_trades(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {"ret": 0.0, "pf": float("nan"), "mdd": 0.0, "win": float("nan"), "n": 0, "pnl": 0.0}
    pnl = trades.sort_values("exit_time")["pnl"].astype(float)
    curve = INITIAL + pnl.cumsum()
    curve = pd.concat([pd.Series([INITIAL]), curve], ignore_index=True)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "ret": float(curve.iloc[-1] / INITIAL - 1),
        "pf": float(gains / losses) if losses > 0 else float("inf"),
        "mdd": float((curve / curve.cummax() - 1).min()),
        "win": float((pnl > 0).mean()),
        "n": int(len(pnl)),
        "pnl": float(pnl.sum()),
    }


def fmt_pf(x: float) -> str:
    return "∞" if np.isinf(x) else "—" if not np.isfinite(x) else f"{x:.2f}"


tables = load_bi()
summary = load_summary()
if not tables or "fact_equity" not in tables:
    st.title("Analítica integrada")
    ui.render(ui.banner("Sin datos BI.", "Ejecuta primero la corrida de investigación:", "warn"))
    st.code("python -m ml_trading_pipeline.research --csv data/raw/eurusd.csv --save-model", language="bash")
    st.stop()

equity = tables["fact_equity"].copy()
equity["timestamp"] = pd.to_datetime(equity["timestamp"], utc=True)
trades = tables.get("fact_trades", pd.DataFrame()).copy()
if not trades.empty:
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
preds = tables.get("fact_predictions", pd.DataFrame())
folds = tables.get("fact_folds", pd.DataFrame())
mc = tables.get("fact_montecarlo", pd.DataFrame())
perf = tables.get("fact_performance", pd.DataFrame())
net = tables.get("dim_network", pd.DataFrame())

# ---------------------------------------------------------------------------
# Barra lateral: interactividad
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filtros")
    variants = sorted(equity["variant"].unique(), key=lambda v: v != "optimized")
    variant = st.radio("Variante del modelo", variants, format_func=lambda v: {"optimized": "Optimizado v2 (ensamble)",
                       "baseline": "Baseline rf_v001"}.get(v, v))
    tmin, tmax = equity["timestamp"].min().date(), equity["timestamp"].max().date()
    date_range = st.slider("Ventana temporal OOS", min_value=tmin, max_value=tmax, value=(tmin, tmax), format="YYYY-MM")
    regimes = st.multiselect("Régimen de volatilidad", ["Baja", "Media", "Alta"], default=["Baja", "Media", "Alta"])
    sessions_all = ["Asia", "Londres", "Solape LDN-NY", "Nueva York", "Cierre"]
    sessions = st.multiselect("Sesión de mercado", sessions_all, default=sessions_all)
    directions = st.multiselect("Dirección", ["LONG", "SHORT"], default=["LONG", "SHORT"])
    st.caption(f"Corrida: `{summary.get('run_id', '—')}`")

lo, hi = pd.Timestamp(date_range[0], tz="UTC"), pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1)
eq_v = equity[(equity["variant"] == variant) & equity["timestamp"].between(lo, hi)]
tr_v = trades[(trades["variant"] == variant)] if not trades.empty else trades
if not tr_v.empty:
    tr_v = tr_v[tr_v["entry_time"].between(lo, hi) & tr_v["vol_regime"].isin(regimes) &
                tr_v["session"].isin(sessions) & tr_v["direction_label"].isin(directions)]

# ---------------------------------------------------------------------------
# Encabezado + KPIs estratégicos
# ---------------------------------------------------------------------------
st.title("Sistema de analítica EUR/USD — evidencia fuera de muestra")
st.caption("Walk-forward expansivo con embargo · calibración B-Spline monótona · costos de spread y comisión · "
           "las cifras cambian con los filtros de la barra lateral.")

k = kpis_from_trades(tr_v)
wf = summary.get("walkforward", {}).get(variant, {})
adv = wf.get("advanced", {})
sharpe = wf.get("financial", {}).get("sharpe_ratio")
brier, ref = adv.get("brier_score"), wf.get("brier_reference")
pf_tone = "neutral" if not np.isfinite(k["pf"]) else "gain" if k["pf"] > 1 else "loss" if k["pf"] < 1 else "neutral"
ret_tone = "gain" if k["ret"] > 0 else "loss" if k["ret"] < 0 else "neutral"
ui.render(ui.grid([
    ui.card("Retorno acumulado", f"{k['ret']:.2%}", "Σ PnL filtrado / capital inicial", ret_tone),
    ui.card("Profit factor", fmt_pf(k["pf"]), "Ganancia bruta / pérdida bruta, neto de costos", pf_tone),
    ui.card("Drawdown máximo", f"{k['mdd']:.2%}", "Caída máxima de la curva filtrada", "loss" if k["mdd"] < 0 else "neutral"),
    ui.card("Operaciones", str(k["n"]), "Trades en el filtro actual"),
    ui.card("Tasa de acierto", "—" if not np.isfinite(k["win"]) else f"{k['win']:.1%}", "Operaciones ganadoras"),
    ui.card("Sharpe OOS (global)", "—" if sharpe is None else f"{sharpe:.2f}", "Frecuencia real del índice; sin filtros"),
    ui.card("Brier OOS", "—" if brier is None else f"{brier:.4f}",
            "" if brier is None or ref is None else f"{brier - ref:+.4f} vs tasa base"),
]))

if not folds.empty:
    fv = folds[folds["variant"] == variant]
    idle = int((fv["trades"] == 0).sum())
    if idle:
        ui.render(ui.banner(
            "Abstención validada.",
            f"En {idle} de {len(fv)} folds la ventana de validación no confirmó un edge neto de costos "
            "(PF ≥ 1.25, ≥ 20 trades), así que el sistema no operó. Es la política de riesgo funcionando, "
            "no un error. Compara con la otra variante en la barra lateral.", "warn"))

tab_story, tab_model, tab_perf, tab_infra, tab_ods = st.tabs(
    ["Estrategia", "Modelo y calibración", "Rendimiento paralelo", "Infraestructura", "ODS 9"])

# ---------------------------------------------------------------------------
with tab_story:
    left, right = st.columns([1.6, 1])
    with left:
        st.subheader("1 · Curva de capital OOS y drawdown")
        fig = go.Figure()
        for v, grp in equity[equity["timestamp"].between(lo, hi)].groupby("variant"):
            fig.add_trace(go.Scatter(x=grp["timestamp"], y=grp["equity"], name=v, mode="lines",
                                     line={"width": 2.4 if v == variant else 1.2, "color": COLORS.get(v)},
                                     opacity=1 if v == variant else 0.55))
        fig.update_layout(template=TEMPLATE, height=330, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                          yaxis_title="USD", legend=dict(orientation="h", y=1.08))
        show_fig(fig)
        dd = (eq_v["equity"] / eq_v["equity"].cummax() - 1) * 100
        fig = go.Figure(go.Scatter(x=eq_v["timestamp"], y=dd, fill="tozeroy", line={"color": ui.PALETTE["coral"], "width": 1.6},
                                 fillcolor="rgba(232,104,90,.16)", name="DD"))
        fig.update_layout(template=TEMPLATE, height=170, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="DD %")
        show_fig(fig)
    with right:
        st.subheader("2 · Drill-down Año → Mes → Sesión")
        if tr_v.empty:
            ui.render(ui.empty_state("Sin operaciones", "Ninguna operación cumple el filtro actual."))
        else:
            sb = tr_v.assign(year=tr_v["entry_time"].dt.year.astype(str), month=tr_v["entry_time"].dt.strftime("%m-%b"),
                             abs_pnl=tr_v["pnl"].abs())
            fig = px.sunburst(sb, path=["year", "month", "session"], values="abs_pnl", color="pnl",
                              color_continuous_scale=ui.DIVERGING, color_continuous_midpoint=0,
                              hover_data={"pnl": ":.2f"})
            fig.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0))
            show_fig(fig)
            st.caption("Clic en un sector para profundizar; tamaño = |PnL|, color = PnL neto.")

    st.subheader("3 · Retorno mensual (clic en una celda → filtra la tabla)")
    monthly = eq_v.set_index("timestamp")["equity"].resample("ME").last().pct_change().dropna() * 100
    selected_month = None
    if not monthly.empty:
        mframe = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "r": monthly.values})
        lim = max(1e-9, float(mframe["r"].abs().max()))
        # Rejilla de marcadores cuadrados (no imshow): los heatmaps de Plotly no emiten selección por clic.
        fig = go.Figure(go.Scatter(
            x=mframe["month"], y=mframe["year"].astype(str), mode="markers+text",
            text=[f"{v:.1f}" for v in mframe["r"]], textfont={"size": 10},
            marker={"symbol": "square", "size": 38, "color": mframe["r"], "colorscale": ui.DIVERGING,
                    "cmin": -lim, "cmax": lim, "colorbar": {"title": "%"}},
            hovertemplate="%{y}-%{x:02d}: %{marker.color:.2f}%<extra></extra>"))
        fig.update_layout(template=TEMPLATE, height=90 + 45 * mframe["year"].nunique(),
                          margin=dict(l=10, r=10, t=10, b=10),
                          xaxis={"tickmode": "array", "tickvals": list(range(1, 13)), "title": "Mes", "range": [0.5, 12.5]},
                          yaxis={"title": "Año", "type": "category"}, clickmode="event+select")
        event = show_fig(fig, on_select="rerun", selection_mode="points", key="monthly_grid")
        try:
            pts = event.selection.points if event else []
            if pts:
                selected_month = (int(pts[0]["y"]), int(pts[0]["x"]))
        except Exception:  # noqa: BLE001
            selected_month = None
        if selected_month is None:
            options = ["Todos"] + [f"{y}-{m:02d}" for y, m in zip(mframe["year"], mframe["month"])]
            pick = st.selectbox("Drill-down a un mes", options, index=0)
            if pick != "Todos":
                selected_month = (int(pick[:4]), int(pick[5:]))

    a, b = st.columns(2)
    with a:
        st.subheader("4 · PnL por sesión y régimen")
        if not tr_v.empty:
            agg = tr_v.groupby(["session", "vol_regime"], as_index=False)["pnl"].sum()
            fig = px.bar(agg, x="session", y="pnl", color="vol_regime", barmode="group",
                         category_orders={"session": sessions_all, "vol_regime": ["Baja", "Media", "Alta"]},
                         color_discrete_map={"Baja": "#3d6f6b", "Media": "#5aa9a3", "Alta": "#a6d6d1"},
                         template=TEMPLATE)
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="PnL (USD)")
            show_fig(fig)
    with b:
        st.subheader("5 · Distribución del retorno por operación")
        if not tr_v.empty:
            fig = px.histogram(tr_v, x=tr_v["return_pct"] * 100, color="result", nbins=30, template=TEMPLATE,
                               labels={"x": "Retorno por trade (%)"},
                               color_discrete_map={"TP": ui.PALETTE["emerald"], "SL": ui.PALETTE["coral"], "TIME": ui.PALETTE["dim"]})
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            show_fig(fig)

    st.subheader("Operaciones" + (f" — {selected_month[0]}-{selected_month[1]:02d}" if selected_month else ""))
    view = tr_v
    if selected_month and not view.empty:
        view = view[(view["entry_time"].dt.year == selected_month[0]) & (view["entry_time"].dt.month == selected_month[1])]
    cols = [c for c in ["trade_id", "fold", "entry_time", "exit_time", "direction_label", "session", "vol_regime",
                        "result", "lots", "pnl", "return_pct", "bars_held"] if c in view]
    st.dataframe(view[cols].sort_values("entry_time", ascending=False) if not view.empty else view,
                 hide_index=True, use_container_width=True,
                 column_config={"pnl": st.column_config.NumberColumn("PnL", format="$%.2f"),
                                "return_pct": st.column_config.NumberColumn("Ret.", format="%.4f")})

# ---------------------------------------------------------------------------
with tab_model:
    a, b = st.columns(2)
    with a:
        st.subheader("6 · Diagrama de confiabilidad (calibración)")
        if not preds.empty:
            from ml_trading_pipeline.advanced_metrics import reliability_table

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "grey"},
                                     name="Perfecta"))
            pv = preds[preds["variant"] == variant]
            for col, name in (("p_raw", "Bruta (pre-calibración)"), ("p", "Calibrada B-Spline")):
                t = reliability_table(pv["y"], np.clip(pv[col], 0, 1), 10)
                fig.add_trace(go.Scatter(x=t["mean_predicted"], y=t["fraction_positive"], mode="lines+markers",
                                         name=name, text=t["count"], hovertemplate="p=%{x:.2f} obs=%{y:.2f} n=%{text}"))
            fig.update_layout(template=TEMPLATE, height=360, xaxis_title="Probabilidad predicha",
                              yaxis_title="Frecuencia observada", margin=dict(l=10, r=10, t=10, b=10))
            show_fig(fig)
    with b:
        st.subheader("7 · Métricas por fold walk-forward")
        if not folds.empty:
            metric = st.selectbox("Métrica", ["return", "sharpe", "brier", "profit_factor", "max_drawdown", "wei", "madl"])
            fig = px.bar(folds, x="fold", y=metric, color="variant", barmode="group", template=TEMPLATE,
                         color_discrete_map=COLORS)
            if metric == "brier":
                fig.add_scatter(x=folds["fold"], y=folds["brier_reference"], mode="markers", name="Referencia tasa base",
                                marker={"symbol": "x", "size": 10, "color": "black"})
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
            show_fig(fig)
    a, b = st.columns(2)
    with a:
        st.subheader("8 · Monte Carlo OOS (bootstrap de bloques)")
        if not mc.empty:
            m = st.selectbox("Distribución", ["sharpe", "return", "brier", "max_drawdown", "profit_factor"])
            fig = px.histogram(mc, x=m, color="variant", nbins=20, barmode="overlay", template=TEMPLATE,
                               color_discrete_map=COLORS)
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            show_fig(fig)
    with b:
        st.subheader("Métricas avanzadas (OOS global)")
        rows = []
        for v, w in summary.get("walkforward", {}).items():
            if not isinstance(w, dict) or "advanced" not in w:
                continue
            ad = w["advanced"]
            rows.append({"variante": v, "Brier": ad.get("brier_score"), "Brier bruto": ad.get("brier_raw"),
                         "BSS": ad.get("brier_skill_vs_train_rate"), "ECE": ad.get("ece"), "MADL (pb)": ad.get("madl"),
                         "GMADL₂": ad.get("gmadl_2"), "WEI": ad.get("wei"), "PSR": ad.get("psr_vs_0"),
                         "DSR": ad.get("dsr"), "CVaR95 trade": ad.get("trade_cvar_95"), "Sortino": ad.get("sortino_ratio")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("MADL/GMADL en puntos básicos (negativo = el pronóstico captura retorno). "
                   "WEI = error direccional ponderado por |R| (0.5 ≈ azar). PSR/DSR: probabilidad de Sharpe > 0.")

# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("9 · Speedup y eficiencia (multiprocessing y Spark)")
    if perf.empty:
        ui.render(ui.empty_state("Sin benchmarks", "Esta corrida no incluye mediciones de rendimiento."))
    else:
        workloads = st.multiselect("Cargas de trabajo", sorted(perf["workload"].unique()),
                                   default=sorted(perf["workload"].unique()))
        pf = perf[perf["workload"].isin(workloads)]
        a, b = st.columns(2)
        fig = px.line(pf, x="workers", y="speedup", color="workload", markers=True, template=TEMPLATE)
        mx = int(pf["workers"].max()) if not pf.empty else 1
        fig.add_scatter(x=[1, mx], y=[1, mx], mode="lines", line={"dash": "dash", "color": "grey"}, name="Ideal")
        fig.update_layout(height=340, yaxis_title="S_n = T₁/T_n", xaxis_title="n", margin=dict(l=10, r=10, t=10, b=10))
        show_fig(fig, a)
        fig = px.line(pf, x="workers", y="efficiency", color="workload", markers=True, template=TEMPLATE)
        fig.update_layout(height=340, yaxis_title="E_n = S_n/n", yaxis_range=[0, 1.1], margin=dict(l=10, r=10, t=10, b=10))
        show_fig(fig, b)
        perf_table = pf[["workload", "workers", "tasks", "wall_time_s", "speedup", "efficiency", "karp_flatt",
                   "amdahl_serial_fraction", "load_imbalance"]]
        st.dataframe(perf_table, hide_index=True, use_container_width=True)
        hw = summary.get("hardware", {})
        st.caption(f"Hardware: {hw.get('processor', '')} · {hw.get('logical_cpus', '?')} CPUs lógicas · "
                   f"Python {hw.get('python', '')}. Karp–Flatt creciente con n ⇒ overhead de comunicación.")

# ---------------------------------------------------------------------------
with tab_infra:
    st.subheader("10 · Topología Enterprise (OSPF área 0, VLSM 172.16.0.0/23)")
    st.graphviz_chart("""
    graph G { rankdir=LR; bgcolor="transparent"; edge [color="#6f6a60", fontcolor="#a39e92"];
      node [shape=box, style="rounded,filled", fillcolor="#262421", color="#34312c", fontcolor="#ece7dc", fontname="Helvetica"];
      subgraph cluster1 { label="Zona 1 · Ingesta (VLAN 10)"; MT5 [label="ING-MT5-01/02\\nBuffer · NTP"]; SW1; }
      subgraph cluster2 { label="Zona 2 · Procesamiento (VLAN 20/99)"; SPK [label="Spark master + 4 workers\\nMP-NODE-01/02"]; SW2; }
      subgraph cluster3 { label="Zona 3 · Datos y visualización (VLAN 30/31/40)"; DB [label="PostgreSQL · Data lake"];
                          VIS [label="Streamlit · Power BI GW · Tableau"]; AN [label="Analistas (DHCP)"]; SW3; }
      R1 [shape=circle, fillcolor="#3d6f6b", fontcolor="#ece7dc"]; R2 [shape=circle, fillcolor="#3d6f6b", fontcolor="#ece7dc"];
      R3 [shape=circle, fillcolor="#3d6f6b", fontcolor="#ece7dc"]; R4 [shape=circle, fillcolor="#8a6a26", fontcolor="#ece7dc", label="R4\\nNAT"];
      BRK [label="Broker MT5\\n198.51.100.2", fillcolor="#34312c"];
      MT5 -- SW1 -- R1; SPK -- SW2 -- R2; DB -- SW3; VIS -- SW3; AN -- SW3; SW3 -- R3;
      R1 -- R2 [label="GigE c=10", penwidth=2.5]; R2 -- R3 [label="GigE c=10", penwidth=2.5];
      R1 -- R3 [label="Serial respaldo c=6476", style=dashed]; R1 -- R4 [label="Serial"]; R4 -- BRK; }
    """)
    if not net.empty:
        st.dataframe(net, hide_index=True, use_container_width=True,
                     column_config={"utilization": st.column_config.ProgressColumn("Uso", min_value=0, max_value=1)})
        fig = px.bar(net, x="segment", y=["hosts_required", "usable_hosts"], barmode="group", template=TEMPLATE)
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Hosts")
        show_fig(fig)

# ---------------------------------------------------------------------------
with tab_ods:
    st.subheader("ODS 9 · Industria, innovación e infraestructura — y ODS 8")
    st.markdown("""
- **Infraestructura resiliente:** la red segmentada con OSPF y enlace de respaldo mantiene el flujo de datos ante la
  caída de un enlace (re-convergencia automática).
- **Uso eficiente del cómputo:** el overhead de paralelizar se mide como `1/E_n − 1` (CPU-tiempo extra sobre la
  ejecución serial). Una eficiencia alta significa que reducir el tiempo de respuesta no desperdicia energía.
- **Democratización con disciplina de riesgo (ODS 8.10):** un sistema reproducible que *se abstiene* cuando no hay
  evidencia validada protege al inversionista minorista, que en productos apalancados pierde mayoritariamente.
""")
    if not perf.empty:
        o = perf.assign(overhead_pct=(1 / perf["efficiency"] - 1) * 100)
        fig = px.bar(o[o["workers"] > 1], x="workers", y="overhead_pct", color="workload", barmode="group",
                     template=TEMPLATE, labels={"overhead_pct": "Overhead de CPU-tiempo (%)"})
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        show_fig(fig)
