# Este archivo: pagina principal del dashboard (Streamlit): muestra el estado del paper trading.
"""Terminal de monitoreo paper trading (solo lectura sobre el directorio runtime).

Lee ``state.json``, ``status.json`` (heartbeat del servicio), ``notifications.json``
y los CSV de ``runtime/``. Si algun archivo falta o esta a medio escribir, la
interfaz muestra un estado vacio en lugar de fallar. No contiene ni muestra
secretos: el estado de Telegram se deriva unicamente de ``notifications.json``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui_theme as ui  # noqa: E402

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - depende del entorno de despliegue
    go = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = Path(os.environ.get("ML_TRADING_RUNTIME_DIR", PROJECT_ROOT / "runtime"))
LOGGER = logging.getLogger(__name__)
P = ui.PALETTE
FORCED_LABEL = "FORCED PAPER SIGNALS"
HEARTBEAT_TOLERANCE_SECONDS = 180
TIMEFRAME_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}

st.set_page_config(page_title="ML Trading Terminal", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()


# ---------------------------------------------------------------------------
# Lectura tolerante de runtime
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any]:
    """Lee JSON sin romperse durante una escritura concurrente."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return {}


def _read_csv(path: Path) -> pd.DataFrame:
    """Devuelve un DataFrame vacio si el CSV falta, esta vacio o incompleto."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def load_runtime(directory: Path = RUNTIME_DIR) -> dict[str, Any]:
    return {
        "state": _read_json(directory / "state.json"),
        "status": _read_json(directory / "status.json"),
        "notifications": _read_json(directory / "notifications.json"),
        "trades": _read_csv(directory / "trades.csv"),
        "signals": _read_csv(directory / "signals.csv"),
        "equity": _read_csv(directory / "equity.csv"),
        "ohlcv": _read_csv(directory / "ohlcv.csv"),
    }


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _timestamps(frame: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    result = frame.copy()
    if column in result:
        result[column] = pd.to_datetime(result[column], utc=True, errors="coerce")
        result = result.dropna(subset=[column]).sort_values(column)
    return result


def _closed_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    result = trades.copy()
    if "status" in result:
        result = result[result["status"].astype(str).str.upper().eq("CLOSED")]
    return _timestamps(result, "exit_time" if "exit_time" in result else "timestamp")


def _metrics(state: dict[str, Any], trades: pd.DataFrame, equity: pd.DataFrame) -> dict[str, Any]:
    closed = _closed_trades(trades)
    pnl = _numeric(closed, "pnl").dropna()
    gains = float(pnl[pnl > 0].sum()) if not pnl.empty else 0.0
    losses = float(pnl[pnl < 0].sum()) if not pnl.empty else 0.0
    profit_factor = gains / abs(losses) if losses < 0 else (float("inf") if gains > 0 else np.nan)

    series = _timestamps(equity)
    equity_values = _numeric(series, "equity").dropna() if not series.empty else pd.Series(dtype=float)
    if equity_values.empty:
        balance = _safe_float(state.get("balance", 0.0))
        current_equity = _safe_float(state.get("equity", balance), balance)
        initial = balance
        max_drawdown = 0.0
    else:
        current_equity = float(equity_values.iloc[-1])
        peak = equity_values.cummax().replace(0, np.nan)
        max_drawdown = float(((equity_values / peak) - 1.0).min() * 100.0)
        balances = _numeric(series, "balance").dropna()
        balance = float(balances.iloc[-1]) if not balances.empty else current_equity
        # El capital inicial es el primer balance (el primer equity ya incluye costos flotantes).
        initial = float(balances.iloc[0]) if not balances.empty else float(equity_values.iloc[0])

    net_total = current_equity - initial
    win_rate = float((pnl > 0).mean() * 100.0) if not pnl.empty else float("nan")
    streak = 0
    for value in reversed(pnl.tolist()):
        sign = 1 if value > 0 else -1 if value < 0 else 0
        if not streak:
            streak = sign
        elif np.sign(streak) == sign:
            streak += sign
        else:
            break
    return {
        "closed": closed,
        "balance": balance,
        "equity": current_equity,
        "initial": initial,
        "net_total": net_total,
        "return_pct": (net_total / initial * 100.0) if initial else 0.0,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "streak": streak,
        "max_drawdown": max_drawdown,
        "last_pnl": float(pnl.iloc[-1]) if not pnl.empty else None,
    }


# ---------------------------------------------------------------------------
# Estado operativo derivado
# ---------------------------------------------------------------------------
def _parse_utc(value: Any) -> pd.Timestamp | None:
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp


def _fmt_utc(stamp: pd.Timestamp | None) -> str:
    return "—" if stamp is None else stamp.strftime("%Y-%m-%d %H:%M UTC")


def _age(stamp: pd.Timestamp | None, now: pd.Timestamp) -> str:
    if stamp is None:
        return "sin datos"
    seconds = max((now - stamp).total_seconds(), 0)
    if seconds < 90:
        return f"hace {int(seconds)} s"
    if seconds < 5400:
        return f"hace {int(seconds // 60)} min"
    if seconds < 172800:
        return f"hace {seconds / 3600:.1f} h"
    return f"hace {seconds / 86400:.1f} d"


def _money(value: float | None, signed: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:+,.2f}".replace("+", "+$").replace("-", "-$") if signed else f"${value:,.2f}"


def _tone_for(value: float | None) -> str:
    if value is None or not np.isfinite(value) or value == 0:
        return "neutral"
    return "gain" if value > 0 else "loss"


def derive_service(state: dict[str, Any], status: dict[str, Any], now: pd.Timestamp) -> dict[str, Any]:
    """Resume LIVE/OFFLINE, feed y metadatos a partir de status.json (y state.json legado)."""
    heartbeat = _parse_utc(status.get("heartbeat_utc"))
    last_candle = _parse_utc(status.get("last_candle_utc") or state.get("last_processed_candle"))
    timeframe = str(status.get("timeframe") or "—").upper()
    interval = TIMEFRAME_SECONDS.get(timeframe, 3600)
    if heartbeat is not None:
        live = (now - heartbeat).total_seconds() <= HEARTBEAT_TOLERANCE_SECONDS
    elif last_candle is not None:  # runtime legado sin heartbeat
        live = (now - last_candle).total_seconds() <= 2 * interval + 300
    else:
        live = False
    has_data = bool(state or status)
    return {
        "has_data": has_data,
        "live": live,
        "heartbeat": heartbeat,
        "last_candle": last_candle,
        "timeframe": timeframe,
        "symbol": str(status.get("symbol") or state.get("symbol") or "EURUSD"),
        "feed": str(status.get("feed") or "—"),
        "error": status.get("service_error"),
        "model": str(status.get("model_version") or "—"),
        "threshold_inf": bool(status.get("threshold_is_infinite")),
        "threshold": status.get("threshold"),
        "forced": False,  # el modo forzado ya no abre posiciones (solo diagnóstico)
        "diagnostic_only": bool(status.get("diagnostic_only_policy")),
        "strategy_status": str(status.get("strategy_status") or "RESEARCH_ONLY"),
        "strategy_reason": str(status.get("strategy_reason") or "sin metadata de validación (artefacto legado)"),
        "may_trade": bool(status.get("may_trade")),
        "policy": str(status.get("signal_policy") or "validated"),
        "max_spread": status.get("max_spread_pips"),
        "session": status.get("session") or {},
    }


def _threshold_text(service: dict[str, Any], signals: pd.DataFrame) -> str:
    value = service["threshold"]
    if service["threshold_inf"] or value in ("+inf", "inf"):
        return "+inf"
    if value is None and not signals.empty and "threshold" in signals:
        value = _numeric(signals, "threshold").dropna().iloc[-1] if _numeric(signals, "threshold").notna().any() else None
    number = _safe_float(value, float("nan"))
    if math.isinf(_safe_float(value, 0.0)):
        return "+inf"
    return "—" if not np.isfinite(number) else f"{number:.4f}"


NOTIFICATION_LABELS = {
    "active": ("Activas", "gain"),
    "disabled": ("Desactivadas", "muted"),
    "unconfigured": ("Sin credenciales", "warn"),
    "error": ("Error reciente", "loss"),
}


# ---------------------------------------------------------------------------
# Componentes visuales
# ---------------------------------------------------------------------------
def show_chart(fig: Any) -> None:
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=ui.PLOTLY_CONFIG)
    except TypeError:  # Streamlit antiguo sin width="stretch"
        st.plotly_chart(fig, use_container_width=True, theme=None, config=ui.PLOTLY_CONFIG)


def show_table(frame: pd.DataFrame, **kwargs: Any) -> None:
    try:
        st.dataframe(frame, hide_index=True, width="stretch", **kwargs)
    except (TypeError, st.errors.StreamlitAPIException):
        st.dataframe(frame, hide_index=True, use_container_width=True, **kwargs)


def _style(frame: pd.DataFrame) -> Any:
    """Colorea PnL y direccion de forma semantica (esmeralda / coral)."""
    def pnl_color(value: Any) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return ""
        return f"color: {P['emerald']}" if number > 0 else f"color: {P['coral']}" if number < 0 else ""

    def side_color(value: Any) -> str:
        text = str(value).upper()
        return f"color: {P['emerald']}" if text == "LONG" else f"color: {P['coral']}" if text == "SHORT" else ""

    styler = frame.style
    for column, func in (("pnl", pnl_color), ("direction", side_color), ("signal", side_color)):
        if column in frame:
            apply_cell = styler.map if hasattr(styler, "map") else styler.applymap  # pandas < 2.1
            styler = apply_cell(func, subset=[column])
    return styler


POSITION_COLUMNS = ("trade_id", "direction", "entry_time", "entry", "stop", "take_profit", "lots", "spread_pips")
TRADE_COLUMNS = ("trade_id", "status", "direction", "entry_time", "exit_time", "entry", "exit", "stop",
                 "take_profit", "lots", "result", "pnl", "balance", "equity")


def _select(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Muestra solo columnas relevantes y acorta el id para que la tabla sea legible."""
    view = frame[[c for c in columns if c in frame]].copy()
    if "trade_id" in view:
        view["trade_id"] = view["trade_id"].astype(str).str[:8]
    return view


def _column_config(frame: pd.DataFrame) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if "pnl" in frame:
        config["pnl"] = st.column_config.NumberColumn("PnL ($)", format="$%.2f")
    for column in ("entry", "exit", "stop", "take_profit", "price"):
        if column in frame:
            config[column] = st.column_config.NumberColumn(column.replace("_", " ").title(), format="%.5f")
    for column in ("balance", "equity"):
        if column in frame:
            config[column] = st.column_config.NumberColumn(column.title(), format="$%.2f")
    if "probability" in frame:
        config["probability"] = st.column_config.ProgressColumn(
            "Probabilidad", min_value=0.0, max_value=1.0, format="percent")
    if "threshold" in frame:
        config["threshold"] = st.column_config.NumberColumn("Umbral", format="%.4f")
    for column in ("timestamp", "entry_time", "exit_time"):
        if column in frame:
            config[column] = st.column_config.DatetimeColumn(
                column.replace("_", " ").title(), format="YYYY-MM-DD HH:mm")
    return config


def _equity_chart(equity: pd.DataFrame, initial: float) -> None:
    data = _timestamps(equity)
    if data.empty or "equity" not in data:
        render_empty("Sin historial de equity", "Aparecerá cuando el servicio procese su primera vela.")
        return
    if go is None:
        st.warning("Instala `plotly` para habilitar los gráficos interactivos.")
        return
    fig = go.Figure()
    fig.add_hline(y=initial, line={"color": P["dim"], "width": 1, "dash": "dash"})
    if "balance" in data:
        fig.add_trace(go.Scatter(
            x=data["timestamp"], y=_numeric(data, "balance"), name="Balance", mode="lines",
            line={"color": P["muted"], "width": 1.4, "dash": "dot", "shape": "hv"},
            hovertemplate="Balance  $%{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=data["timestamp"], y=_numeric(data, "equity"), name="Equity", mode="lines",
        line={"color": P["ivory"], "width": 2},
        hovertemplate="Equity  $%{y:,.2f}<extra></extra>"))
    ui.style_figure(fig, 340, yaxis_title="Capital (USD)", yaxis_tickprefix="$", yaxis_tickformat=",.0f")
    show_chart(fig)


def _drawdown_chart(equity: pd.DataFrame) -> None:
    data = _timestamps(equity)
    if data.empty or "equity" not in data:
        render_empty("Sin datos para drawdown", "Se calcula a partir del historial de equity.")
        return
    values = _numeric(data, "equity")
    data["drawdown_pct"] = (values / values.cummax() - 1.0) * 100.0
    if go is None:
        show_table(data[["timestamp", "drawdown_pct"]].tail(100))
        return
    fig = go.Figure(go.Scatter(
        x=data["timestamp"], y=data["drawdown_pct"], name="Drawdown", mode="lines",
        line={"color": P["coral"], "width": 1.8}, fill="tozeroy", fillcolor="rgba(232,104,90,.16)",
        hovertemplate="Drawdown  %{y:.2f}%<extra></extra>"))
    ui.style_figure(fig, 300, legend=False, yaxis_title="Desde el pico (%)", yaxis_ticksuffix="%")
    show_chart(fig)


def _pnl_histogram(closed: pd.DataFrame) -> None:
    pnl = _numeric(closed, "pnl").dropna()
    if pnl.empty:
        render_empty("Sin PnL realizado", "La distribución aparece tras el primer cierre.")
        return
    if go is None:
        return
    bins = {"start": float(pnl.min()), "end": float(pnl.max()) + 1e-9, "size": max((pnl.max() - pnl.min()) / 15, 0.01)}
    fig = go.Figure()
    for label, subset, color in (("Ganancias", pnl[pnl > 0], P["emerald"]), ("Pérdidas", pnl[pnl <= 0], P["coral"])):
        if not subset.empty:
            fig.add_trace(go.Histogram(x=subset, name=label, marker_color=color, opacity=0.85, xbins=bins,
                                       hovertemplate="PnL %{x:$,.2f} · %{y} trades<extra></extra>"))
    ui.style_figure(fig, 300, barmode="overlay", hovermode="closest", xaxis_title="PnL por trade (USD)",
                    yaxis_title="Trades")
    show_chart(fig)


def _candlestick(ohlcv: pd.DataFrame, signals: pd.DataFrame, closed: pd.DataFrame, bars: int) -> None:
    required = {"Open", "High", "Low", "Close"}
    data = _timestamps(ohlcv).tail(bars) if not ohlcv.empty else ohlcv
    if go is None or data.empty or not required.issubset(data.columns):
        render_empty("Sin velas disponibles",
                     "El servicio escribe `ohlcv.csv` en cada vela cerrada; inícialo para ver el gráfico de precio.")
        return
    fig = go.Figure(go.Candlestick(
        x=data["timestamp"], open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"],
        name="Precio",
        increasing={"line": {"color": "#cfc8b8"}, "fillcolor": "rgba(207,200,184,.55)"},
        decreasing={"line": {"color": "#6f6a60"}, "fillcolor": "rgba(111,106,96,.75)"}))
    start = data["timestamp"].iloc[0]
    if not signals.empty and {"timestamp", "signal", "price"}.issubset(signals.columns):
        marks = _timestamps(signals)
        marks = marks[marks["signal"].isin(["LONG", "SHORT"]) & (marks["timestamp"] >= start)]
        for direction, color, symbol in (("LONG", P["emerald"], "triangle-up"), ("SHORT", P["coral"], "triangle-down")):
            subset = marks[marks["signal"].eq(direction)]
            if not subset.empty:
                fig.add_trace(go.Scatter(
                    x=subset["timestamp"], y=_numeric(subset, "price"), mode="markers", name=direction,
                    marker={"color": color, "size": 12, "symbol": symbol, "line": {"color": P["bg"], "width": 1}},
                    hovertemplate=f"{direction} @ %{{y:.5f}}<extra></extra>"))
    if not closed.empty and {"exit_time", "exit"}.issubset(closed.columns):
        exits = closed[pd.to_datetime(closed["exit_time"], utc=True, errors="coerce") >= start]
        if not exits.empty:
            win = _numeric(exits, "pnl") > 0
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(exits["exit_time"], utc=True), y=_numeric(exits, "exit"), mode="markers",
                name="Cierre", marker={"symbol": "x", "size": 9, "color": np.where(win, P["emerald"], P["coral"])},
                hovertemplate="Cierre @ %{y:.5f}<extra></extra>"))
    ui.style_figure(fig, 400, xaxis_rangeslider_visible=False, hovermode="x")
    show_chart(fig)


def _no_trade_reasons(signals: pd.DataFrame) -> None:
    if signals.empty or not {"signal", "reason"}.issubset(signals.columns):
        render_empty("Sin señales registradas", "Los motivos de NO_TRADE aparecerán aquí.")
        return
    skipped = signals[signals["signal"].astype(str).eq("NO_TRADE")].tail(500)
    counts = skipped["reason"].fillna("sin motivo").astype(str).value_counts().sort_values()
    if counts.empty or go is None:
        render_empty("Sin NO_TRADE recientes", "Todas las velas recientes generaron una operación.")
        return
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index, orientation="h", marker_color=P["teal"], opacity=0.85,
        hovertemplate="%{y}: %{x} velas<extra></extra>"))
    ui.style_figure(fig, max(220, 34 * len(counts) + 70), legend=False, hovermode="closest",
                    xaxis_title="Velas (últimas 500)")
    show_chart(fig)


def render_empty(title: str, body: str, command: str | None = None) -> None:
    ui.render(ui.empty_state(title, body, command))


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def render_header(service: dict[str, Any], now: pd.Timestamp) -> None:
    if not service["has_data"]:
        status_chip = ui.chip("Sin datos", "", dot=True)
    elif service["live"]:
        status_chip = ui.chip("Live", "gain", dot=True)
    else:
        status_chip = ui.chip("Offline", "loss", dot=True)
    chips = [
        ui.chip(service["symbol"], "mono"),
        ui.chip(service["timeframe"], "mono"),
        status_chip,
        ui.chip("Paper", "warn"),
    ]
    if service["has_data"]:
        state_tone = "gain" if service["may_trade"] else "warn" if service["strategy_status"] == "RESEARCH_ONLY" else "loss"
        chips.append(ui.chip(service["strategy_status"], state_tone))
    stamp = f"Actualizado {now.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    ui.render(ui.header("ML Trading Terminal", "Paper trading · investigación", chips, stamp))


def render_banners(service: dict[str, Any], notifications: dict[str, Any]) -> None:
    if not service["has_data"]:
        ui.render(ui.banner(
            "Servicio sin iniciar.",
            f"No hay archivos en {RUNTIME_DIR}. Arranca el servicio en modo paper para ver datos.", "info"))
    elif not service["live"]:
        ui.render(ui.banner(
            "Servicio fuera de línea.",
            f"Último latido {_age(service['heartbeat'], pd.Timestamp.now(tz='UTC'))}. "
            "Los datos mostrados son la última instantánea guardada.", "loss"))
    if service["error"]:
        ui.render(ui.banner("Error del servicio.", str(service["error"])[:240], "loss"))
    if service["has_data"] and not service["may_trade"]:
        ui.render(ui.banner(
            f"Estrategia en {service['strategy_status']}: NO se abren operaciones.",
            f"{service['strategy_reason']}. Solo hay señales diagnósticas; no existe evidencia fuera de muestra, "
            "neta de costes, que respalde operar. Detalle en la página «Validación de estrategia».", "warn"))
    if service["threshold_inf"]:
        ui.render(ui.banner(
            "Umbral +inf.",
            "El artefacto se abstiene: la validación no encontró un umbral con expectativa neta positiva."
            + (" La política always-on solo registra señales diagnósticas, nunca opera." if service["diagnostic_only"] else ""),
            "warn"))
    if notifications.get("status") == "error":
        ui.render(ui.banner(
            "Telegram con error reciente.",
            str(notifications.get("last_error") or "fallo de envío")[:200]
            + " · Los mensajes pendientes se reintentan en el siguiente ciclo.", "loss"))


def render_kpis(kpi: dict[str, Any]) -> None:
    pf = kpi["profit_factor"]
    pf_text = "∞" if np.isinf(pf) else "—" if not np.isfinite(pf) else f"{pf:.2f}"
    pf_tone = "neutral" if not np.isfinite(pf) else "gain" if pf > 1 else "loss" if pf < 1 else "neutral"
    streak = kpi["streak"]
    streak_text = "—" if not streak else f"{abs(streak)} {'W' if streak > 0 else 'L'}"
    win = kpi["win_rate"]
    cards = [
        ui.card("Equity", _money(kpi["equity"]), f"Inicial {_money(kpi['initial'])}"),
        ui.card("Balance", _money(kpi["balance"]), "Cerrado, sin flotante"),
        ui.card("PnL neto", _money(kpi["net_total"], signed=True), f"{kpi['return_pct']:+.2f}% retorno",
                _tone_for(kpi["net_total"])),
        ui.card("Profit factor", pf_text, "Bruto ganado / perdido", pf_tone),
        ui.card("Win rate", "—" if not np.isfinite(win) else f"{win:.1f}%", f"{len(kpi['closed'])} trades cerrados"),
        ui.card("Máx. drawdown", f"{kpi['max_drawdown']:.2f}%", "Sobre equity registrado",
                "loss" if kpi["max_drawdown"] < 0 else "neutral"),
        ui.card("Racha", streak_text, "Cierres consecutivos",
                _tone_for(float(np.sign(streak)) if streak else 0.0)),
    ]
    ui.render(ui.section("Rendimiento"))
    ui.render(ui.grid(cards))


def render_operational(
    service: dict[str, Any], state: dict[str, Any], signals: pd.DataFrame,
    notifications: dict[str, Any], now: pd.Timestamp,
) -> None:
    last_signal = service_last_signal(signals)
    # Posicion abierta
    positions = state.get("open_positions") or []
    if positions:
        position = positions[-1]
        direction = str(position.get("direction", "")).upper()
        pos_value = f"{direction} · {_safe_float(position.get('lots')):.2f} lotes"
        pos_sub = (f"E {_safe_float(position.get('entry')):.5f} · SL {_safe_float(position.get('stop')):.5f} · "
                   f"TP {_safe_float(position.get('take_profit')):.5f}")
        pos_tone = "gain" if direction == "LONG" else "loss"
    else:
        pos_value, pos_sub, pos_tone = "Ninguna", "Sin exposición abierta", "muted"
    # Feed
    if not service["has_data"]:
        feed_value, feed_sub, feed_tone = "Sin datos", "Servicio no iniciado", "muted"
    elif service["error"]:
        feed_value, feed_sub, feed_tone = f"{service['feed']} · Error", _age(service["heartbeat"], now), "loss"
    elif service["live"]:
        feed_value, feed_sub, feed_tone = f"{service['feed']} · OK", f"Latido {_age(service['heartbeat'], now)}", "gain"
    else:
        feed_value, feed_sub, feed_tone = f"{service['feed']} · Sin latido", _age(service["heartbeat"], now), "loss"
    # Senal
    if last_signal is not None:
        signal_name = str(last_signal.get("signal", "—"))
        probability = _safe_float(last_signal.get("probability"), float("nan"))
        prob_text = "" if not np.isfinite(probability) else f" · p={probability:.3f}"
        signal_sub = f"{last_signal.get('reason') or '—'}{prob_text}"
        signal_tone = "gain" if signal_name == "LONG" else "loss" if signal_name == "SHORT" else "muted"
        spread = _safe_float(last_signal.get("spread_pips"), float("nan"))
        spread_value = "—" if not np.isfinite(spread) else f"{spread:.2f} pips"
    else:
        signal_name, signal_sub, signal_tone, spread_value = "—", "Sin señales aún", "muted", "—"
    max_spread = service["max_spread"]
    spread_sub = "Último observado" if max_spread is None else f"Máx. permitido {float(max_spread):.1f} pips"
    # Umbral / politica
    threshold_text = _threshold_text(service, signals)
    if service["threshold_inf"]:
        thr_sub, thr_tone = "Abstención: sin edge validado", "warn"
    else:
        thr_sub, thr_tone = "Fijo del artefacto, sin reentrenar", "neutral"
    policy_value = "Always-on (diagnóstico)" if service["diagnostic_only"] else "Validated"
    policy_sub = "Registra señales sin umbral · nunca opera" if service["diagnostic_only"] else "Respeta el umbral del artefacto"
    # Notificaciones
    label, tone = NOTIFICATION_LABELS.get(str(notifications.get("status") or "disabled"),
                                          ("Sin información", "muted"))
    if not notifications:
        label, tone = "Sin información", "muted"
    notif_sub = "Canal activo: Telegram" if tone in ("gain", "loss") else "Canal: Telegram"
    last_sent = _parse_utc(notifications.get("last_sent_utc"))
    if last_sent is not None:
        notif_sub += f" · último envío {_age(last_sent, now)}"
    session = service["session"]
    session_text = (f"{session.get('start_hour_utc')}–{session.get('end_hour_utc')} UTC"
                    if session.get("enabled") else "Sin restricción" if session else "—")

    tiles = [
        ui.card("Última vela procesada", _fmt_utc(service["last_candle"]), _age(service["last_candle"], now), tile=True),
        ui.card("Estado del feed", feed_value, feed_sub, feed_tone, tile=True),
        ui.card("Modelo / versión", service["model"], f"Timeframe {service['timeframe']}", tile=True),
        ui.card("Umbral", threshold_text, thr_sub, thr_tone, tile=True),
        ui.card("Spread", spread_value, spread_sub, tile=True),
        ui.card("Posición abierta", pos_value, pos_sub, pos_tone, tile=True),
        ui.card("Última señal", signal_name, signal_sub, signal_tone, tile=True),
        ui.card("Política de señal", policy_value, policy_sub, "warn" if service["diagnostic_only"] else "neutral", tile=True),
        ui.card("Estado de la estrategia", service["strategy_status"], service["strategy_reason"][:70],
                "gain" if service["may_trade"] else "warn", tile=True),
        ui.card("Notificaciones", label, notif_sub, tone, tile=True),
        ui.card("Sesión operativa", session_text, "Ventana de trading", tile=True),
    ]
    ui.render(ui.section("Estado operativo", "Se actualiza con cada vela cerrada"))
    ui.render(ui.grid(tiles, wide=True))


def service_last_signal(signals: pd.DataFrame) -> dict[str, Any] | None:
    data = _timestamps(signals)
    return None if data.empty else data.iloc[-1].to_dict()


def render_dashboard(bars: int) -> None:
    now = pd.Timestamp.now(tz="UTC")
    try:
        with st.spinner("Leyendo runtime…"):
            runtime = load_runtime()
        state, status, notifications = runtime["state"], runtime["status"], runtime["notifications"]
        trades, signals, equity, ohlcv = runtime["trades"], runtime["signals"], runtime["equity"], runtime["ohlcv"]
        service = derive_service(state, status, now)
        kpi = _metrics(state, trades, equity)

        render_header(service, now)
        render_banners(service, notifications)
        render_kpis(kpi)
        render_operational(service, state, signals, notifications, now)

        ui.render(ui.section("Análisis"))
        overview, risk, operations = st.tabs(["Mercado", "Riesgo", "Operativa"])
        with overview:
            left, right = st.columns([1, 1])
            with left:
                st.caption("Equity y balance")
                _equity_chart(equity, kpi["initial"])
            with right:
                st.caption(f"Precio · últimas {bars} velas")
                _candlestick(ohlcv, signals, kpi["closed"], bars)
        with risk:
            left, right = st.columns([1.3, 1])
            with left:
                st.caption("Curva underwater")
                _drawdown_chart(equity)
            with right:
                st.caption("Distribución de PnL")
                _pnl_histogram(kpi["closed"])
        with operations:
            st.caption("Posiciones abiertas")
            positions = pd.DataFrame(state.get("open_positions") or [])
            if positions.empty:
                render_empty("Sin posiciones abiertas", "El motor mantiene como máximo una posición simultánea.")
            else:
                positions = _select(positions, POSITION_COLUMNS)
                show_table(_style(positions), column_config=_column_config(positions))
            st.caption("Historial de operaciones")
            if trades.empty:
                render_empty("Sin operaciones registradas", "Cada apertura y cierre paper queda en `trades.csv`.")
            else:
                view = trades.copy()
                for column in ("entry_time", "exit_time"):
                    if column in view:
                        view[column] = pd.to_datetime(view[column], utc=True, errors="coerce")
                view = _select(view.tail(50).iloc[::-1], TRADE_COLUMNS)
                show_table(_style(view), column_config=_column_config(view))
            left, right = st.columns([1.5, 1])
            with left:
                st.caption("Historial de señales")
                if signals.empty:
                    render_empty("Sin señales registradas", "Una fila por vela cerrada procesada.")
                else:
                    columns = [c for c in ("timestamp", "signal", "reason", "probability", "threshold", "price",
                                           "spread_pips", "signal_policy") if c in signals]
                    view = _timestamps(signals)[columns].tail(60).sort_values("timestamp", ascending=False)
                    show_table(_style(view), column_config=_column_config(view))
            with right:
                st.caption("Motivos de NO_TRADE")
                _no_trade_reasons(signals)
        ui.render('<div class="mt-footer">Repositorio de investigación · paper trading sin ejecución real · '
                  'no es asesoría financiera ni garantiza rentabilidad.</div>')
    except Exception as exc:  # noqa: BLE001 - la UI nunca debe quedar en blanco
        LOGGER.exception("Fallo al renderizar el dashboard")
        ui.render(ui.banner("No se pudo renderizar el dashboard.", f"{type(exc).__name__}: {exc}", "loss"))


# ---------------------------------------------------------------------------
# Barra lateral y refresco controlado
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Controles**")
    auto_refresh = st.toggle("Actualización automática", value=True,
                             help="Vuelve a leer el runtime sin recargar la página.")
    refresh_seconds = st.select_slider("Intervalo", options=[5, 10, 15, 30, 60, 120, 300], value=30,
                                       format_func=lambda s: f"{s} s", disabled=not auto_refresh)
    bars = st.select_slider("Velas en el gráfico", options=[50, 100, 150, 200, 300], value=150)
    st.button("Actualizar ahora", help="Relee el runtime de inmediato.")
    st.caption(f"Runtime: {RUNTIME_DIR}")
    st.caption("Modo PAPER. No existe ejecución real en este sistema.")

run_every = f"{refresh_seconds}s" if auto_refresh else None
if hasattr(st, "fragment"):
    st.fragment(run_every=run_every)(render_dashboard)(bars)
else:  # Compatibilidad con Streamlit anterior a los fragmentos.
    render_dashboard(bars)
