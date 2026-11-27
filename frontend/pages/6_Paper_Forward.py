# Este archivo: pagina del dashboard del paper forward (seguimiento sin ordenes reales).
"""Command Center · paper forward H1/H4 (sin órdenes reales).

Lee ``reports/paper_forward/``: el registro congelado (``REGISTRY.json``), ``STATUS_LATEST.json``, ``EVIDENCE_LATEST.csv``, las particiones por fecha del ledger, el registro de eventos
(``EVENTS.jsonl``), el estado del servicio (``runtime/``) y los informes (``reports/``) que escribe ``python -m ml_trading_pipeline.paper_forward``. Es solo lectura: no ejecuta nada ni
envía órdenes. Nada se pinta de verde salvo ``VALIDATED`` y ningún candidato lo es: la evidencia forward informa, nunca promueve. Sin evidencia el mensaje es siempre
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
FORWARD_DIR = Path(os.environ.get("ML_TRADING_PAPER_FORWARD_DIR", ROOT / "reports" / "paper_forward"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui_theme as ui  # noqa: E402
from ml_trading_pipeline.execution_monitor import daily_open_vs_fill, observed_vs_assumed, spread_by_hour  # noqa: E402
from ml_trading_pipeline.paper_health import ALERTS, EventLog  # noqa: E402
from ml_trading_pipeline.paper_promotion import GATE_IDS, GATE_TEXT, classify_trades  # noqa: E402
from ml_trading_pipeline.paper_protocol import EVIDENCE_CLASS_NOTE, EVIDENCE_CLASSES  # noqa: E402

st.set_page_config(page_title="Paper forward", layout="wide")
ui.inject_css()
P = ui.PALETTE
STATE_TONE = {"VALIDATED": "gain", "RESEARCH_ONLY": "warn", "ABSTAIN": "loss", "MIXED": "warn"}
EVIDENCE_NOTE ={"INSUFFICIENT_DATA": "menos de 100 operaciones forward", "NOT_SUPPORTED": "no cumple expectativa > 0, LCB95 > 0 o ×1.5 > 0",
                 "PENDING_LIVE_COSTS": "cumple F1–F4; faltan órdenes observadas con spread real para la divergencia live", "DIVERGENT": "la ejecución observada se aleja del contrato",
                 "INITIAL_EVIDENCE_MET": "evidencia inicial (no es validación)", "DATA_QUALITY_SUSPECT": "convención horaria dudosa: no interpretable"}
NO_EDGE = "Sin edge neto validado. El sistema continúa investigando y no abre operaciones."
MIN_TRADES = 100
MIN_REPORT_N = 30
HEARTBEAT_STALE_S = 600.0
RUNTIME_DIR = FORWARD_DIR / "runtime"
REPORT_DIR = FORWARD_DIR / "reports"
LEDGER_TABLES = ("trades", "execution_audit", "signals", "htf_bars", "quotes", "bars_m15")
SERVICE_LABEL = {"STARTING": ("Iniciando", "warn"), "RUNNING": ("En marcha", ""), "IDLE_MARKET_CLOSED": ("En marcha · mercado cerrado", ""), "RECONNECTING": ("Reconectando con MT5", "warn"),
                 "BLOCKED_TIME_GUARD": ("Ingestión bloqueada por la guarda horaria", "loss"), "ERROR": ("Error en el ciclo", "loss")}
CLASS_LABEL = {"VALID_FORWARD": "4A válida", "INFORMATIVE_NO_OBSERVED_QUOTE": "4B sin quote observado", "INFORMATIVE_ZERO_SPREAD": "4B spread ≈ 0", "EXCLUDED_NOT_EXECUTABLE": "4C no ejecutable"}


def show_fig(fig: go.Figure, height: int = 330, **layout: Any) -> None:
    ui.style_figure(fig, height, **layout)
    fig.update_layout(margin={"l": 8, "r": 8, "t": 28, "b": 56})                  # sitio para el título del eje x (con el margen del tema se solapa con las marcas)
    fig.update_xaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG)


def _num(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _fmt(v: Any, spec: str = ".3f", suffix: str = "") -> str:
    x = _num(v)
    return "—" if not math.isfinite(x) else f"{x:{spec}}{suffix}"


def _tri(v: Any) -> str:
    """Booleano tri-estado de una celda (True/False/None/NaN) como texto, para que la tabla no mezcle tipos."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return "sin evaluar"
    return "cumple" if bool(v) else "falla"


def _sym(v: Any) -> str:
    """Puerta de promoción como símbolo: ✓ cumple, ✗ falla, — no aplicable / sin evaluar (nunca un color)."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return "—"
    return "✓" if bool(v) else "✗"


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception:  # noqa: BLE001 - archivo ausente o a medio escribir
        return pd.DataFrame()


def _json(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        return doc if isinstance(doc, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except Exception:  # noqa: BLE001
        return []


def _partitions(base: Path, table: str) -> pd.DataFrame:
    frames = []
    for p in sorted(base.glob(f"????-??-??/{table}.csv")):
        f = _csv(p)
        if len(f):
            frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(ttl=60)
def load_forward(root: str) -> dict[str, Any]:
    base = Path(root)
    return {"registry": _json(base / "REGISTRY.json"), "status": _json(base / "STATUS_LATEST.json"), "evidence": _csv(base / "EVIDENCE_LATEST.csv"),
            "seals": _jsonl(base / "SEALS.jsonl"), "anomalies": _jsonl(base / "ANOMALIES.jsonl"),
            "trades": _partitions(base, "trades"), "audit": _partitions(base, "execution_audit"), "quotes": _partitions(base, "quotes")}


@st.cache_data(ttl=5)
def load_runtime(root: str) -> dict[str, Any]:
    """Estado vivo del servicio (latido, alertas, Telegram) y registro de eventos. Caché corta: es lo primero que se mira cuando algo falla."""
    base = Path(root)
    log = EventLog(base)
    events = log.read()
    return {"heartbeat": _json(base / "runtime" / "heartbeat.json"), "health": _json(base / "runtime" / "health_state.json"), "telegram": _json(base / "runtime" / "notifications.json"),
            "events": events[-300:], "events_ver": log.verify(), "stop_flag": (base / "runtime" / "STOP").exists()}


@st.cache_data(ttl=30)
def load_table(root: str, table: str, day: str) -> pd.DataFrame:
    base = Path(root)
    return _partitions(base, table) if day == "todas" else _csv(base / day / f"{table}.csv")


def service_view(hb: dict[str, Any], now: pd.Timestamp) -> tuple[str, str, float | None]:
    """(texto, tono, edad del latido en segundos). El tono es ``loss`` solo si el servicio falla; un servicio sano no se pinta de verde."""
    if not hb or not hb.get("time_utc"):
        return "Nunca iniciado", "mono", None
    age = float((now - pd.Timestamp(hb["time_utc"])) / pd.Timedelta(seconds=1))
    mode = str(hb.get("state", "?"))
    if mode == "STOPPED_CLEAN":
        return "Detenido (parada ordenada)", "mono", age
    if age > HEARTBEAT_STALE_S:
        return "SIN LATIDO: el servicio parece detenido", "loss", age
    if mode in SERVICE_LABEL:
        return (*SERVICE_LABEL[mode], age)
    return (f"Degradado: {mode[9:]}", "warn", age) if mode.startswith("DEGRADED_") else (mode, "warn", age)


D = load_forward(str(FORWARD_DIR))
reg, stt = D["registry"], D["status"]
if not reg:
    ui.render(ui.header("Paper forward H1/H4", "Evidencia independiente · sin órdenes reales", [ui.chip("Sin registro", "warn")], ""))
    ui.render(ui.empty_state("Aún no se ha congelado el registro de candidatos.", "Se congela una sola vez; después el ledger acumula velas, quotes y operaciones hipotéticas.",
                             "python -m ml_trading_pipeline.paper_forward freeze"))
    st.stop()

state = str(stt.get("global_state", reg.get("global_state", "ABSTAIN")))
sha = str(reg.get("registry_sha256", ""))
data = stt.get("data", {})
ledger_ok = stt.get("ledger", {})
tzc = stt.get("time_convention", {})
warm = stt.get("warmup", {})
cands = stt.get("candidates", [])
promotion = {str(p.get("candidate_id")): p for p in stt.get("promotion", [])}
addendum = stt.get("protocol_addendum", {})
audit, quotes, trades = D["audit"], D["quotes"], D["trades"]
suspect = tzc.get("ok") is False
drift = stt.get("code_drift", []) or stt.get("protocol_drift", [])
RT = load_runtime(str(FORWARD_DIR))
NOW = pd.Timestamp.now(tz="UTC")
svc_text, svc_tone, hb_age = service_view(RT["heartbeat"], NOW)
active_alerts = (RT["health"].get("active") or {}) if isinstance(RT["health"].get("active"), dict) else {}
tg = RT["telegram"]
zero_spread_cands = [cid for cid, p in promotion.items() if p.get("cost_observation") == "NOT_PROMOTABLE_ZERO_SPREAD"]
cost_att = addendum.get("cost_attestation") or {}
addendum_2 = addendum.get("addendum_2") or {}
attested = bool(cost_att.get("ok") and cost_att.get("commission_only") and cost_att.get("period_start") and cost_att.get("period_end"))      # adenda 2: cuenta commission-only atestada y registrada

ui.render(ui.header("Paper forward H1/H4", "Candidatos congelados · ejecución observada · evidencia forward",
                    [ui.chip(state, STATE_TONE.get(state, "warn"), dot=True), ui.chip(f"Registro {sha[:10]}", "mono"), ui.chip(f"{len(reg.get('candidates', []))} candidatos", "mono"),
                     ui.chip("Holdout sellado", "mono"), ui.chip("Paper", "warn"), ui.chip(f"Servicio: {svc_text}", svc_tone)],
                    "Sin ejecución real: no existe ningún modo que envíe órdenes"))
if suspect:
    ui.render(ui.banner("Convención horaria sospechosa.", str(tzc.get("detail", "")), "loss"))
elif drift:
    ui.render(ui.banner("El código de decisión o el protocolo cambiaron después del congelado.", f"Elementos: {', '.join(map(str, drift))}. El procesado se niega hasta restaurarlos.", "loss"))
else:
    ui.render(ui.banner(NO_EDGE, "La evidencia forward informa, pero nunca promueve un candidato.", "loss" if state == "ABSTAIN" else "warn"))
if svc_tone == "loss":
    ui.render(ui.banner("Servicio PAPER con problemas.", f"{svc_text}. Revise «Salud del servicio» y reinícielo con `python -m ml_trading_pipeline.paper_forward run`.", "loss"))
if zero_spread_cands:
    ui.render(ui.banner("Spread observado ≈ 0 (típico de una cuenta demo).", "Esas observaciones son solo informativas: no cuentan para promoción y el coste pre-registrado se usa como referencia. "
                        "Se necesita una cuenta con spread y comisión reales y un atestado humano de costes (P12).", "warn"))
if attested:
    ui.render(ui.banner("Cuenta commission-only atestada (adenda 2 del protocolo).",
                        f"Las entradas con spread ≈ 0 del periodo {cost_att['period_start']} a {cost_att['period_end']} cuentan como VALID_FORWARD por atestado del titular: spread "
                        f"{_num(cost_att.get('avg_spread_pips'), 0):g} pip + comisión {_num(cost_att.get('commission_usd_per_lot')):g} USD/lote = {_num(cost_att.get('total_cost_pips')):.2f} pip (≤ 1.5 pip del contrato). "
                        "Las puertas se siguen calculando con el coste del contrato; ni la comisión ni el spread de la cuenta real se observan en PAPER.", "warn"))
if stt and not addendum.get("present"):
    ui.render(ui.banner("Adenda 1 del protocolo no escrita.", "Sin la adenda (clases de evidencia y puertas P1–P12 fijadas) ningún candidato puede ser elegible. "
                        "Escríbala una vez con `python -m ml_trading_pipeline.paper_forward amend-protocol` antes de recolectar.", "warn"))

# --- salud del servicio -----------------------------------------------------------------------------------------------------
ui.render(ui.section("Salud del servicio", "Latido, alertas activas, Telegram (solo estado de salud, sin señales de compra/venta) y registro de eventos con hash encadenado"))
hb = RT["heartbeat"]
crit = [k for k in active_alerts if ALERTS.get(k, ("WARNING", ""))[0] == "CRITICAL"]
tg_status = str(tg.get("status", "sin estado")) if tg else "sin estado"
ev_ver = RT["events_ver"]
health_cards = [
    ui.card("Servicio PAPER", svc_text, (f"latido hace {hb_age:.0f} s · ciclos {hb.get('cycles', '—')} · PID {hb.get('pid', '—')} · símbolo {hb.get('symbol', '—')}" if hb_age is not None else
                                         "arranque: python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz"), svc_tone if svc_tone != "mono" else "muted", tile=True),
    ui.card("Última vela / último quote", str(hb.get("last_bar_open") or "—")[:16].replace("T", " "), f"último quote: {str(hb.get('last_quote_utc') or '—')[:19].replace('T', ' ')} UTC · "
            f"mercado FX {'abierto' if hb.get('market_open') else 'cerrado'}" if hb else "sin latido", "neutral", tile=True),
    ui.card("Alertas activas", str(len(active_alerts)), (", ".join(f"{k} (desde {str((v or {}).get('since', ''))[:16].replace('T', ' ')})" for k, v in active_alerts.items()) if active_alerts else "ninguna"),
            "loss" if crit else ("warn" if active_alerts else "neutral"), tile=True),
    ui.card("Telegram (solo HEALTH)", tg_status, (f"último envío {str(tg.get('last_sent_utc'))[:16].replace('T', ' ')} UTC" if tg.get("last_sent_utc") else
                                                  "defina TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en .env para recibir avisos de salud") + " · sin recomendaciones de compra/venta"
            + (" · con error" if tg.get("last_error") else ""), "warn" if tg_status in ("error", "unconfigured", "sin estado") else "neutral", tile=True),
    ui.card("Registro de eventos", "íntegro" if ev_ver.get("ok") else "PROBLEMAS", f"{ev_ver.get('n', 0)} eventos · cadena SHA-256 · parada solicitada: {'sí' if RT['stop_flag'] else 'no'}",
            "neutral" if ev_ver.get("ok") else "loss", tile=True),
]
ui.render(ui.grid(health_cards, wide=True))
events = pd.DataFrame(RT["events"][-15:][::-1])
if len(events):
    cols = [c for c in ("time_utc", "severity", "kind", "detail") if c in events.columns]
    with st.expander(f"Últimos eventos ({len(RT['events'])} cargados)", expanded=bool(active_alerts)):
        ev_show = events[cols].copy()
        ev_show["time_utc"] = ev_show["time_utc"].astype(str).str[:19].str.replace("T", " ", regex=False)
        st.dataframe(ev_show.rename(columns={"time_utc": "UTC", "severity": "severidad", "kind": "evento", "detail": "detalle"}), hide_index=True, use_container_width=True)
else:
    st.caption("Sin eventos operativos todavía: el servicio los escribe al arrancar, al detectar un problema y al recuperarse.")

# --- resumen --------------------------------------------------------------------------------------------------------
obs = observed_vs_assumed(audit) if len(audit) else {"orders": 0}
n_tr = int(sum(_num(c.get("n"), 0) for c in cands))
n_valid = int(sum(_num(c.get("n_valid"), 0) for c in cands))
rem = {tf: int(_num(w.get("remaining"), 0)) for tf, w in warm.items()}
ledger_tone = "neutral" if ledger_ok.get("ok", True) else "loss"
cards = [
    ui.card("Estado global", state, NO_EDGE if state != "VALIDATED" else "Confirmada fuera de muestra", STATE_TONE.get(state, "warn"), tile=True),
    ui.card("Registro congelado", f"{sha[:12]}…", f"{str(reg.get('frozen_utc', ''))[:16].replace('T', ' ')} UTC · motor {reg.get('engine_version', '—')} · deriva de código: {'NINGUNA' if not drift else 'SÍ'}",
            "loss" if drift else "neutral", tile=True),
    ui.card("Velas M15 forward", f"{int(_num(data.get('n_m15'), 0)):,}", (f"{str(data.get('first_m15'))[:16]} → {str(data.get('last_m15'))[:16]}" if data.get("first_m15") else
                                                                          f"solo velas de fechas posteriores al {str(reg.get('forward_after', ''))[:10]}"), "neutral", tile=True),
    ui.card("Calentamiento (barras que faltan)", " · ".join(f"{tf} {r}" for tf, r in rem.items()) or "—", f"{(reg.get('warmup', {}).get('bars') or {}).get('H1', '—')} barras HTF contiguas por temporalidad; "
            "hasta entonces solo se registra `warmup`", "neutral", tile=True),
    ui.card("Operaciones de contrato (suma)", f"{n_tr:,}", f"VALID_FORWARD (las únicas que cuentan para promoción): {n_valid:,} · cada candidato necesita ≥ {MIN_TRADES}", "neutral", tile=True),
    ui.card("Spread observado", _fmt(obs.get("mean_spread_observed"), ".2f", " pip") if obs.get("filled") else "sin quotes",
            f"asumido {_fmt(obs.get('mean_spread_assumed', 0.8), '.2f')} pip · {int(obs.get('orders', 0))} órdenes observadas" if obs.get("orders") else
            "el coste real sigue siendo el mayor desconocido: arranque la captura en vivo", "warn" if zero_spread_cands else "neutral", tile=True),
    ui.card("Ledger", f"{int(_num(ledger_ok.get('n_sealed'), 0))} sellos", ("íntegro" if ledger_ok.get("ok", True) else f"{len(ledger_ok.get('problems', []))} problemas / {ledger_ok.get('replay_mismatches', 0)} discrepancias de re-cálculo")
            + f" · {len(D['anomalies'])} anomalías", ledger_tone, tile=True),
    ui.card("Convención horaria", {True: "UTC consistente", False: "SOSPECHOSA", None: "sin evaluar"}.get(tzc.get("ok")), str(tzc.get("detail", "")), "loss" if suspect else "neutral", tile=True),
]
ui.render(ui.section("Resumen", "Todo se re-calcula desde las velas crudas y el registro congelado: no hay reentrenamiento ni lectura de desarrollo/holdout"))
ui.render(ui.grid(cards, wide=True))

# --- candidatos y evidencia ----------------------------------------------------------------------------------------------
ui.render(ui.section("Candidatos congelados y evidencia forward", f"≥ {MIN_TRADES} operaciones · expectativa neta > 0 · LCB95 por bloques > 0 · positiva con ×1.5 · sin divergencia live"))
ev = D["evidence"]
if cands:
    flags = ev.set_index("candidate_id") if len(ev) and "candidate_id" in ev.columns else pd.DataFrame()
    rows = []
    for c in cands:
        f = flags.loc[c["id"]] if len(flags) and c["id"] in flags.index else None
        withheld = bool(c.get("estimates_withheld"))
        rows.append({"candidato": c["id"], "rol": c.get("role"), "post hoc": bool(c.get("post_hoc")), "estado": c.get("state"), "señales tomadas": c.get("signals_taken"), "n": int(_num(c.get("n"), 0)),
                     "n válidas": int(_num(c.get("n_valid"), 0)), "muestra": f"n < {MIN_REPORT_N}: sin estimaciones" if withheld else "estimaciones publicadas",
                     "R neto medio": c.get("mean_r"), "LCB95": c.get("lcb95"), "LCB99": c.get("lcb99"), "PF": c.get("pf"), "R ×1.5": c.get("mean_r_x1_5"), "evidencia": c.get("evidence_status"),
                     "nota": EVIDENCE_NOTE.get(str(c.get("evidence_status")), ""), "F5 divergencia": _tri(None if f is None else f.get("F5_divergence_ok")),
                     "puertas": f"{int(_num(c.get('gates_passed'), 0))}/12", "revisión humana": "elegible" if c.get("eligible_for_review") else "no"})
    table = pd.DataFrame(rows)
    st.dataframe(table.round(4), hide_index=True, use_container_width=True)
    fig = go.Figure(go.Bar(y=[r["candidato"] for r in rows][::-1], x=[min(r["n"], 10 * MIN_TRADES) for r in rows][::-1], orientation="h",
                           marker={"color": [P["amber"] if r["n"] < MIN_TRADES else P["teal"] for r in rows][::-1]}, text=[r["n"] for r in rows][::-1], textposition="outside"))
    fig.add_vline(x=MIN_TRADES, line_color=P["muted"], line_dash="dash", annotation_text=f"{MIN_TRADES} operaciones")
    fig.update_xaxes(title="Operaciones forward cerradas (coste del contrato)")
    show_fig(fig, 280, legend=False, hovermode="closest")
    st.caption("`INITIAL_EVIDENCE_MET` no es una validación: con 5 candidatos se informa también el LCB99, el resultado no activa nada solo y pasar a `VALIDATED` exige una decisión humana y un registro nuevo. "
               f"Con menos de {MIN_REPORT_N} operaciones no se publica ninguna estimación (media, IC, PF): solo recuentos.")
    open_rows = [c for c in cands if c.get("open_trade")]
    if open_rows:
        st.caption("Operaciones hipotéticas aún abiertas: " + ", ".join(f"{c['id']} (entrada {str(c['open_trade'].get('entry_time', ''))[:16]})" for c in open_rows))

# --- clases de evidencia -------------------------------------------------------------------------------------------------------
ui.render(ui.section("Clases de evidencia", "Solo la clase 4A (VALID_FORWARD: quote observado, spread real y vela conciliada) cuenta para promoción"))
if cands and any("evidence_classes" in c for c in cands):
    class_rows = [{"candidato": c["id"], **{CLASS_LABEL[k]: int((c.get("evidence_classes") or {}).get(k, 0)) for k in EVIDENCE_CLASSES}} for c in cands]
    class_table = pd.DataFrame(class_rows)
    if attested:
        class_table.insert(2, "4A por atestado (adenda 2)", [int(_num(c.get("n_valid_by_commission_only_attestation"), 0)) for c in cands])
    st.dataframe(class_table, hide_index=True, use_container_width=True)
    if attested:
        st.caption("Adenda 2: «4A por atestado» son entradas observadas con spread ≈ 0 que cuentan como válidas porque el titular atestó una cuenta commission-only; el ledger las conserva como "
                   "`INFORMATIVE_ZERO_SPREAD` (clase observada) y fuera del periodo atestado siguen siendo informativas.")
    fig = go.Figure()
    colors = {"VALID_FORWARD": P["teal"], "INFORMATIVE_NO_OBSERVED_QUOTE": P["amber"], "INFORMATIVE_ZERO_SPREAD": P["violet"], "EXCLUDED_NOT_EXECUTABLE": P["dim"]}
    for k in EVIDENCE_CLASSES:
        fig.add_trace(go.Bar(y=[r["candidato"] for r in class_rows][::-1], x=[r[CLASS_LABEL[k]] for r in class_rows][::-1], orientation="h", name=CLASS_LABEL[k], marker={"color": colors[k]}))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Operaciones de contrato por clase de evidencia")
    show_fig(fig, 260, hovermode="closest")
    with st.expander("Qué significa cada clase"):
        for k in EVIDENCE_CLASSES:
            st.markdown(f"**{CLASS_LABEL[k]} · `{k}`** — {EVIDENCE_CLASS_NOTE[k]}")
else:
    ui.render(ui.empty_state("Aún no hay operaciones clasificadas por evidencia.", "Aparecen cuando termine el calentamiento y se procese el ledger.",
                             "python -m ml_trading_pipeline.paper_forward process"))

# --- puertas de promoción --------------------------------------------------------------------------------------------------------
ui.render(ui.section("Puertas de promoción P1–P12", "RESEARCH_ONLY → VALIDATED: todas a la vez, con datos forward válidos y una decisión humana; ninguna es automática y no se bajan umbrales"))
if promotion:
    n_elig = sum(1 for p in promotion.values() if p.get("eligible_for_review"))
    if n_elig:
        ui.render(ui.banner(f"{n_elig} candidato(s) elegible(s) para REVISIÓN HUMANA.", "No es una promoción: VALIDATED exige una decisión humana explícita, un registro nuevo y revisar la multiplicidad (5 candidatos).", "warn"))
    else:
        ui.render(ui.banner("Ningún candidato es elegible para revisión.", "Mientras alguna puerta falle se mantiene ABSTAIN; no se relajan los criterios ni se retiran candidatos.", "loss"))
    gate_rows = []
    for cid, p in promotion.items():
        gate_rows.append({"candidato": cid + (" ⚠ post hoc" if p.get("post_hoc") else ""), **{g: _sym(p.get(g)) for g in GATE_IDS}, "cumple": f"{int(_num(p.get('gates_passed'), 0))}/12",
                          "elegible": "sí (revisión humana)" if p.get("eligible_for_review") else "no"})
    st.dataframe(pd.DataFrame(gate_rows), hide_index=True, use_container_width=True)
    st.caption("✓ cumple · ✗ falla · — no aplicable o sin evaluar. " + " · ".join(f"{g}: {GATE_TEXT[g]}" for g in GATE_IDS))
    with st.expander("Bloqueos por candidato"):
        for cid, p in promotion.items():
            st.markdown(f"**`{cid}`** — {p.get('promotion_blockers') or 'sin bloqueos'}" + (f" · _{p['review_note']}_" if p.get("review_note") else ""))
    att = addendum.get("cost_attestation") or {}
    st.caption(f"Adenda 1: {'presente · ' + str(addendum.get('addendum_sha256', ''))[:12] + '…' if addendum.get('present') else 'NO ESCRITA'}"
               + (f" · deriva: {', '.join(addendum['drift'])}" if addendum.get("drift") else "")
               + (f" · Adenda 2 (commission-only): presente · {str(addendum_2.get('addendum_sha256', ''))[:12]}…" + (f" · deriva: {', '.join(map(str, addendum_2['drift']))}" if addendum_2.get("drift") else "")
                  if addendum_2.get("present") else "")
               + f" · P12 (costes reales atestados): {att.get('detail', 'sin atestado')}"
               + f" · incidentes que invalidan: {sum((stt.get('invalidating_incidents') or {}).values())}")
else:
    ui.render(ui.empty_state("Aún no hay evaluación de puertas.", "Se calcula al procesar el ledger.", "python -m ml_trading_pipeline.paper_forward process"))

# --- plazo hacia 100 operaciones -----------------------------------------------------------------------------------------------------
ui.render(ui.section(f"Plazo para {MIN_TRADES} operaciones por candidato", "Ritmo de investigación hasta tener ≥ 30 días tras el calentamiento y ≥ 10 operaciones; después, el ritmo observado (Poisson 80 %)"))
eta = pd.DataFrame(stt.get("eta", []))
if len(eta):
    show = pd.DataFrame({"candidato": eta["candidate_id"], "base": eta["basis"].map({"n_total": "contrato", "n_valid": "VALID_FORWARD"}), "n": eta["n"], "ritmo usado": eta["pace_source"],
                         "operaciones/año": (pd.to_numeric(eta["rate_used_per_day"], errors="coerce") * 365.25).round(0),
                         "plazo (meses)": (pd.to_numeric(eta["eta_days"], errors="coerce").replace([np.inf, -np.inf], np.nan) / 30.44).round(1), "fecha estimada": eta["eta_date"].fillna("no estimable")})
    st.dataframe(show, hide_index=True, use_container_width=True)
    for r in eta[eta["basis"] == "n_total"].itertuples():
        st.caption(f"**{r.candidate_id}**: {r.explanation}")
    if attested:
        st.caption(f"La base VALID_FORWARD avanza con las entradas de spread ≈ 0 cubiertas por el atestado commission-only solo dentro de su periodo ({cost_att['period_start']} a {cost_att['period_end']}); "
                   "después vuelven a ser informativas hasta que el titular registre un atestado que cubra el periodo nuevo.")
    else:
        st.caption("La base VALID_FORWARD solo avanza con quotes observados de spread real: con una demo de spread ≈ 0 no crece y su plazo es indefinido.")
else:
    st.caption("El plazo se calcula al procesar el ledger.")

with st.expander("Qué está congelado"):
    reg_rows = [{"candidato": c["id"], "tipo": c["kind"], "TF": c["tf"], "regla / modelo": c.get("rule", f"logística θ={c.get('threshold')}"), "horizonte": c["barrier"]["horizon"], "TP (ATR)": c["barrier"]["tp"],
                 "SL (ATR)": c["barrier"]["sl"], "puerta vol": c["gate"], "rol": c["role"], "post hoc": c["post_hoc"]} for c in reg.get("candidates", [])]
    st.dataframe(pd.DataFrame(reg_rows), hide_index=True, use_container_width=True)
    st.caption(f"Costes: {reg.get('costs', {}).get('spread_pips')} pip de spread + {reg.get('costs', {}).get('round_trip_commission_usd_per_lot')} USD/lote ida y vuelta; estrés ×1.5 y ×2. "
               f"Tolerancia de ejecución: {reg.get('tolerance', {})}. Velas válidas: solo fechas posteriores a {str(reg.get('forward_after', ''))[:10]}. "
               f"Hashes de código: {', '.join(f'{k} {v[:8]}' for k, v in reg.get('code', {}).items())}.")

# --- R acumulado -----------------------------------------------------------------------------------------------------------
ui.render(ui.section("R acumulado forward por candidato", "Operaciones hipotéticas; cada multiplicador de coste tiene su propio calendario"))
if len(trades):
    mult = st.radio("Multiplicador de coste", [1.0, 1.5, 2.0], horizontal=True, format_func=lambda m: f"×{m:g}", key="cost_mult")
    classes = ["Todas las operaciones de contrato"] + (["Solo VALID_FORWARD"] if "evidence_class" in trades.columns else [])
    only_valid = st.radio("Clase de evidencia", classes, horizontal=True, key="evidence_class_filter") == "Solo VALID_FORWARD"
    t = trades[trades["cost_mult"] == mult].copy()
    if only_valid:                                                            # clase EFECTIVA: con la adenda 2 incluye las entradas de spread ≈ 0 cubiertas por el atestado
        if mult != 1.0 or not len(t):
            t = t.iloc[0:0]
        elif attested:
            t = t[(classify_trades(t, cost_att) == "VALID_FORWARD").to_numpy()]
        else:
            t = t[t["evidence_class"] == "VALID_FORWARD"]
        if mult != 1.0:
            st.caption("La clase de evidencia solo existe en la cadena ×1: las cadenas ×1.5 y ×2 son estrés del contrato.")
    t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True, errors="coerce")
    if len(t):
        fig = go.Figure()
        for cid, g in t.sort_values("exit_time").groupby("candidate_id"):
            fig.add_trace(go.Scatter(x=g["exit_time"], y=g["r_net"].cumsum(), mode="lines", name=cid, line={"width": 1.6}))
        fig.update_yaxes(title="R acumulado")
        show_fig(fig, 340)
        st.caption("Resultado de contrato con costes netos. Es una curva descriptiva: con menos de 30 operaciones por candidato no se interpreta ni se resume en una cifra.")
    else:
        ui.render(ui.empty_state("No hay operaciones VALID_FORWARD todavía.", "Requieren un quote observado en la apertura de la vela de entrada, con spread real y dentro de las tolerancias."))
else:
    ui.render(ui.empty_state("Aún no hay operaciones forward cerradas.", "Aparecerán cuando termine el calentamiento y se cierre la primera operación hipotética."))

# --- coste observado ---------------------------------------------------------------------------------------------------------
ui.render(ui.section("Coste asumido vs observado", "Solo se observa la ENTRADA; la salida se supone simétrica. El coste observado puede vetar la evidencia, nunca mejorarla"))
if len(audit) and obs.get("orders"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Órdenes observadas", f"{obs['orders']:,}", help=f"{obs['filled']:,} con fill · {obs['cancelled']:,} canceladas")
    c2.metric("Spread observado (media)", _fmt(obs.get("mean_spread_observed"), ".2f", " pip"), help=f"asumido por el contrato: {_fmt(obs.get('mean_spread_assumed'), '.2f')} pip")
    c3.metric("Slippage de entrada vs contrato", _fmt(obs.get("mean_entry_slippage_vs_contract_pips"), "+.3f", " pip"), help="> 0 = la entrada observada fue peor que la del contrato")
    c4.metric("Round-trip implícito (estimación)", _fmt(obs.get("implied_round_trip_pips_estimate"), ".2f", " pip"), help=f"contrato: {_fmt(obs.get('assumed_round_trip_pips'), '.1f')} pip; la salida se supone simétrica")
    st.caption(f"{obs['filled']:,} órdenes con fill y {obs['cancelled']:,} canceladas; el round-trip implícito es una estimación (solo la entrada está medida). "
               "La comisión no es observable en PAPER: se usa la del contrato (0.7 pip) como referencia.")
    if _num(obs.get("mean_spread_observed")) < 0.1 and attested:
        st.caption(f"Spread observado ≈ 0: coherente con la cuenta commission-only atestada (adenda 2). El coste real declarado es la comisión ({_num(cost_att.get('commission_pips')):.2f} pip), que no se observa "
                   "en PAPER; las puertas usan el coste del contrato (1.5 pip).")
    elif _num(obs.get("mean_spread_observed")) < 0.1:
        st.caption("Spread observado ≈ 0: típico de una cuenta demo. Eso no valida el coste del contrato ni mejora la evidencia; hace falta una cuenta con spread y comisión reales.")
    left, right = st.columns(2)
    sh = spread_by_hour(audit)
    with left:
        if len(sh):
            fig = go.Figure()
            fig.add_trace(go.Bar(x=sh["hour_utc"], y=sh["mean_spread"], name="media observada", marker={"color": P["teal"]}))
            fig.add_trace(go.Scatter(x=sh["hour_utc"], y=sh["p95_spread"], name="p95 observado", mode="lines+markers", line={"color": P["amber"]}))
            fig.add_hline(y=float(np.nanmean(sh["spread_assumed"])) if sh["spread_assumed"].notna().any() else 0.8, line_color=P["coral"], line_dash="dash", annotation_text="asumido")
            fig.update_xaxes(title="Hora UTC de la vela de entrada")
            fig.update_yaxes(title="Spread (pip)")
            show_fig(fig, 320)
    with right:
        rec = audit[audit["stage"] == "RECONCILED"] if "stage" in audit.columns else pd.DataFrame()
        slip = pd.to_numeric(rec.get("entry_slippage_vs_contract_pips"), errors="coerce").dropna() if len(rec) else pd.Series(dtype=float)
        if len(slip):
            fig = go.Figure(go.Histogram(x=slip.clip(-5, 5), nbinsx=40, marker={"color": P["violet"]}))
            fig.update_xaxes(title="Deslizamiento de entrada vs contrato (pip; > 0 = peor)")
            show_fig(fig, 320, legend=False)
    daily = daily_open_vs_fill(audit)
    if len(daily):
        st.markdown("**Open[t+1] histórico vs fill observado, por día**")
        st.dataframe(daily.round(3), hide_index=True, use_container_width=True)
else:
    ui.render(ui.empty_state("Aún no hay órdenes con quotes registrados.", "El grabador de quotes toma el primer quote de cada vela nueva; sin él solo existe el resultado de contrato.",
                             "python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz"))

# --- integridad ------------------------------------------------------------------------------------------------------------------
ui.render(ui.section("Integridad del ledger", "Sellos con hash encadenado: cualquier archivo modificado, añadido o eliminado en una fecha sellada se detecta"))
seals = D["seals"]
a, b = st.columns(2)
with a:
    st.markdown(f"**Sellos:** {len(seals)} fechas selladas" + (f" (última: {seals[-1]['date']}, `{seals[-1]['seal_sha256'][:12]}…`)" if seals else ""))
    for p in ledger_ok.get("problems", [])[:10]:
        st.error(p)
    if not seals:
        st.caption("Una fecha se sella cuando ya ha pasado más de un día completo desde ella (según el reloj de datos); hasta entonces sus archivos se re-calculan.")
    st.markdown(f"**Registro de eventos:** {'íntegro' if ev_ver.get('ok') else 'CON PROBLEMAS'} ({ev_ver.get('n', 0)} eventos)")
    for p in (ev_ver.get("problems") or [])[:5]:
        st.error(p)
with b:
    an = pd.DataFrame(D["anomalies"][-10:])
    if len(an):
        st.markdown("**Últimas anomalías**")
        st.dataframe(an, hide_index=True, use_container_width=True)
    else:
        st.caption("Sin anomalías registradas (conflictos de velas, datos tardíos rechazados, convención horaria).")
if stt.get("generated_utc"):
    st.caption(f"Estado generado {str(stt['generated_utc'])[:19].replace('T', ' ')} UTC · reloj de datos {str(data.get('data_clock'))[:19].replace('T', ' ') if data.get('data_clock') else '—'}")

# --- explorador del ledger ---------------------------------------------------------------------------------------------------------
ui.render(ui.section("Explorador del ledger", "Solo lectura: las tablas tal como están en disco, por partición diaria sellada con hash encadenado; exportables a CSV"))
day_options = ["todas"] + sorted((p.name for p in FORWARD_DIR.glob("????-??-??") if p.is_dir()), reverse=True)
e1, e2, e3 = st.columns([1.2, 1.2, 1])
table_name = e1.selectbox("Tabla", LEDGER_TABLES, index=0, key="ledger_table", help="trades y execution_audit son derivadas (se recalculan hasta sellar la fecha); bars_m15 y quotes son crudas")
day = e2.selectbox("Partición (fecha UTC)", day_options, index=0, key="ledger_day")
n_rows = int(e3.number_input("Filas a mostrar (las últimas)", min_value=10, max_value=5000, value=200, step=50, key="ledger_rows"))
frame = load_table(str(FORWARD_DIR), table_name, day)
if len(frame):
    st.dataframe(frame.tail(n_rows), hide_index=True, use_container_width=True)
    st.caption(f"{len(frame):,} filas en total · se muestran las últimas {min(n_rows, len(frame)):,}")
    st.download_button("Descargar CSV de la selección completa", frame.to_csv(index=False).encode("utf-8"), file_name=f"{table_name}_{day}.csv", mime="text/csv")
else:
    st.caption("La selección no tiene filas (aún no se ha escrito esa tabla o esa fecha).")
if day != "todas":
    seal = next((s for s in seals if s.get("date") == day), None)
    st.caption(f"Partición {day}: " + (f"SELLADA el {str(seal.get('sealed_utc', ''))[:19].replace('T', ' ')} UTC · sello `{seal['seal_sha256'][:16]}…` · {len(seal.get('files', {}))} archivos"
                                       if seal else "sin sellar todavía (sus tablas derivadas se recalculan con cada procesado)"))

# --- informes --------------------------------------------------------------------------------------------------------------------------
ui.render(ui.section("Informes", "Diario, semanal y estado final: funciones puras del ledger, regenerables con `python -m ml_trading_pipeline.paper_forward report`"))
report_files: dict[str, Path] = {}
if (REPORT_DIR / "FINAL_STATUS.md").exists():
    report_files["Estado final (fase 2)"] = REPORT_DIR / "FINAL_STATUS.md"
for p in sorted((REPORT_DIR / "daily").glob("*.md"), reverse=True):
    report_files["Día en curso" if p.stem == "LATEST" else f"Diario {p.stem}"] = p
for p in sorted((REPORT_DIR / "weekly").glob("*.md"), reverse=True):
    report_files[f"Semanal {p.stem}"] = p
if report_files:
    pick = st.selectbox("Informe", list(report_files), key="report_pick")
    try:
        report_text = report_files[pick].read_text(encoding="utf-8")
    except OSError:
        report_text = ""
    if report_text:
        st.download_button("Descargar informe (.md)", report_text.encode("utf-8"), file_name=report_files[pick].name, mime="text/markdown")
        with st.expander("Ver el informe", expanded=False):
            st.markdown(report_text)
else:
    ui.render(ui.empty_state("Aún no hay informes generados.", "El servicio escribe el informe diario al cerrar el día; también se pueden generar a mano.",
                             "python -m ml_trading_pipeline.paper_forward report --daily"))

ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · no es asesoría financiera '
          '· «Sin edge validado» es un resultado, no un fallo.</div>')
