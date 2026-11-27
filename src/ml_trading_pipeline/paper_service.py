# Este archivo: servicio del paper forward: captura velas y cotizaciones y las guarda en el ledger.
"""Servicio PAPER: captura de velas y quotes (solo lectura), procesado determinista del ledger, salud operativa e informes. NO envía órdenes.

Ciclo (cada vela M15, ``grace_seconds`` después del cierre):

1. el terminal debe seguir conectado (si no: ``MT5_DISCONNECTED`` + reconexión con espera creciente + captura de recuperación que rellena los huecos);
2. guarda horaria: la hora del último tick debe cuadrar con el reloj local; si no, no se ingiere nada (``DATA_BLOCKED_TIME_GUARD``);
3. se graba el quote de la vela nueva (el último tick disponible al consultar: la ejecución alcanzable por este sistema, no necesariamente el primer tick de la vela);
4. se ingieren las velas cerradas nuevas (solo posteriores a ``FORWARD_AFTER``);
5. ``paper_forward.process`` re-calcula los derivados (si el código/protocolo/adenda derivó, la captura cruda continúa pero no se procesa: ``CODE_DRIFT`` etc.);
6. salud: datos tardíos, spread anómalo o ≈ 0, ledger/hora/velas sospechosas, señales nuevas (aviso neutro) e informes diarios/semanales.

Cada parada, reconexión y alerta queda en ``EVENTS.jsonl``. El servicio escribe un latido en ``runtime/heartbeat.json`` incluso mientras espera o con el mercado cerrado, para que el vigilante
(otro proceso, ``paper_forward watchdog``) detecte que se detuvo. Una parada ordenada se pide con ``paper_forward stop`` (archivo ``runtime/STOP``).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import paper_forward as PF
from .live import seconds_until_next_candle
from .paper_health import HealthMonitor, Heartbeat, clear_stop, contains_trade_advice, format_signal_logged, stop_requested
from .paper_mt5 import M15, MT5DataError, MT5Disconnected, MT5Error, MT5Unavailable, NotDemoAccount, StrictMT5Provider, import_mt5, run_preflight
from .paper_protocol import (ADDENDUM_2_FILE, ATTESTATION_FILE, ATTESTATION_LOG_FILE, CONTRACT_TOTAL_COST_PIPS, ZERO_SPREAD_EPS_PIPS, addendum_2_drift, cost_context, fx_market_open, load_addendum,
                             load_addendum_2, verify_attestation_log)

PIP = 1e-4
SERVICE_VERSION = "paper-service-v1"


@dataclass
class ServiceConfig:
    symbol: str = "EURUSDz"
    source: str = ""
    count: int = 2000
    grace_seconds: float = 2.0
    quote_wait_seconds: float = 45.0                  # espera del primer quote de la vela nueva (la ventana de ejecución del contrato es de 30 s)
    quote_poll_seconds: float = 1.0
    idle_wake_seconds: float = 60.0                   # el latido se refresca al menos cada minuto mientras espera
    stale_bar_minutes: float = 35.0                   # DATA_LATE si la última vela cerrada acumula más de ~2 velas de retraso con el mercado abierto
    reconnect_backoff: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 120.0)
    spread_anomaly_pips: float = 3.0                  # = tolerancia de ejecución congelada en el registro (max_spread_pips)
    spread_anomaly_cycles: int = 2                    # ciclos consecutivos por encima del umbral antes de avisar (evita avisar por el cambio de rollover)
    n_boot: int = 2000
    daily_reports: bool = True
    max_consecutive_errors: int = 5

    def __post_init__(self) -> None:
        if not self.source:
            self.source = f"mt5:{self.symbol}"


@dataclass
class ServiceState:
    started_utc: str
    cycles: int = 0
    consecutive_errors: int = 0
    last_cycle_utc: str | None = None
    last_ok_utc: str | None = None
    last_quote_utc: str | None = None
    last_spread_pips: float | None = None
    last_bar_open: str | None = None
    spread_hits: int = 0
    baseline_pending: bool = False
    process_blocked: str | None = None
    mode: str = "STARTING"


def _utc(ts: Any = None) -> pd.Timestamp:
    t = pd.Timestamp(ts) if ts is not None else pd.Timestamp.now(tz="UTC")
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# ---------------------------------------------------------------------------
# Un ciclo de captura
# ---------------------------------------------------------------------------

def _capture_quotes(provider: Any, ledger: PF.Ledger, cfg: ServiceConfig, boundary: pd.Timestamp, now_fn: Callable[[], pd.Timestamp], sleep: Callable[[float], None],
                    state: ServiceState) -> int:
    """Graba los quotes disponibles desde el cierre hasta obtener uno de la vela nueva (o agotar la espera). Devuelve cuántos quotes nuevos se guardaron."""
    added = 0
    deadline = boundary + pd.Timedelta(seconds=cfg.quote_wait_seconds)
    for _ in range(int(cfg.quote_wait_seconds / max(cfg.quote_poll_seconds, 0.1)) + 3):          # acotado: un feed congelado no puede colgar el ciclo
        q = provider.get_quote()
        added += int(PF.ingest_quote(ledger, q.bid, q.ask, q.timestamp, cfg.source, now_fn()))
        state.last_quote_utc = _utc(q.timestamp).isoformat()
        state.last_spread_pips = float((q.ask - q.bid) / PIP)
        if _utc(q.timestamp) >= boundary or _utc(now_fn()) >= deadline:
            break
        sleep(cfg.quote_poll_seconds)
    return added


def _commission_only_attested(ledger: PF.Ledger, reg: dict[str, Any]) -> bool:
    """Adenda 2: hay un atestado commission-only válido y registrado (el spread ≈ 0 es entonces el comportamiento declarado de la cuenta, no un aviso)."""
    try:
        ctx = cost_context(ledger.root, reg["registry_sha256"])
    except Exception:                                                          # noqa: BLE001 - una lectura fallida no puede detener la captura: se trata como «sin atestado»
        return False
    return bool(ctx.get("ok") and ctx.get("commission_only"))


def _spread_health(monitor: HealthMonitor, cfg: ServiceConfig, state: ServiceState, now: pd.Timestamp, fresh: bool, attested_commission_only: bool = False) -> None:
    sp = state.last_spread_pips
    if sp is None or not fresh:
        return
    just_opened = not fx_market_open(now - pd.Timedelta(minutes=30))
    if sp > cfg.spread_anomaly_pips and not just_opened:
        state.spread_hits += 1
        if state.spread_hits >= cfg.spread_anomaly_cycles:
            monitor.raise_alert("SPREAD_ANOMALY", f"spread observado {sp:.1f} pip (tolerancia de ejecución {cfg.spread_anomaly_pips:g} pip): las órdenes pendientes se cancelarían por spread excesivo")
    else:
        state.spread_hits = 0
        monitor.clear_alert("SPREAD_ANOMALY", f"spread normal otra vez ({sp:.1f} pip)")
    if sp < ZERO_SPREAD_EPS_PIPS and not attested_commission_only:           # con un atestado commission-only vigente (adenda 2) el spread ≈ 0 es lo esperado: no se avisa
        monitor.info("SPREAD_ZERO_DEMO", "el spread observado es ≈ 0 (típico de una demo): las observaciones de ejecución quedan como INFORMATIVE_ZERO_SPREAD y no cuentan para promoción; "
                     "el coste pre-registrado (0.8 pip + 0.7 pip de comisión) se usa solo como referencia", key=f"SPREAD_ZERO_DEMO:{now:%Y-%m-%d}")


def _signal_alerts(monitor: HealthMonitor, ledger: PF.Ledger, now: pd.Timestamp, state: ServiceState) -> int:
    """Una alerta neutra por cada señal tomada nueva (clave idempotente: un reinicio no la repite). En el primer arranque las señales ya existentes solo se marcan como vistas."""
    sig = ledger.read("signals")
    baseline = state.baseline_pending
    state.baseline_pending = False                                             # la línea base solo vale para lo que ya existía en el primer ciclo
    if sig.empty:
        return 0
    taken = sig[(pd.to_numeric(sig["signal"], errors="coerce").fillna(0) != 0) & (sig["taken"].astype(str).str.lower() == "true")]
    n = 0
    for r in taken.itertuples():
        key = f"SIGNAL_LOGGED:{r.candidate_id}:{r.signal_bar_open}"
        if baseline:
            monitor.mark_seen(key)
            continue
        text = format_signal_logged(str(r.candidate_id), str(r.signal_bar_open), now)
        assert not contains_trade_advice(text)
        n += int(monitor.info("SIGNAL_LOGGED", f"{r.candidate_id} · {str(r.signal_bar_open)[:16]} UTC", key, text=text))
    return n


def run_cycle(provider: Any, ledger: PF.Ledger, reg: dict[str, Any], monitor: HealthMonitor, cfg: ServiceConfig, now_fn: Callable[[], pd.Timestamp], sleep: Callable[[float], None],
              state: ServiceState, poll_quotes: bool = True) -> dict[str, Any]:
    """Una iteración completa. Las excepciones de MT5 (``MT5Disconnected``...) se propagan al bucle, que decide reconexión o parada."""
    now = _utc(now_fn())
    boundary = now.floor("15min")
    out: dict[str, Any] = {"time_utc": now.isoformat(), "boundary": boundary.isoformat(), "quotes_added": 0, "candles": {}, "skipped": "", "signals_logged": 0, "process": None}
    open_prev = fx_market_open(boundary - pd.Timedelta(minutes=1))               # incluye el cierre de la última vela de la semana (viernes 22:00 UTC)
    open_now = fx_market_open(boundary)
    state.cycles += 1
    state.last_cycle_utc = now.isoformat()
    if poll_quotes and not (open_prev or open_now):                            # ciclo periódico con el mercado cerrado: no hay nada nuevo que capturar
        out["skipped"] = "market_closed"
        state.mode = "IDLE_MARKET_CLOSED"
        return out
    if not provider.terminal_connected():
        raise MT5Disconnected("el terminal MT5 no está conectado al servidor del broker")
    fresh = False
    if open_prev or open_now:
        guard = provider.guard()
        out["guard"] = guard
        just_opened = not fx_market_open(now - pd.Timedelta(minutes=20))
        if guard["status"] == "SUSPECT" and not (just_opened and guard["kind"] == "STALE_FEED"):
            monitor.raise_alert("DATA_BLOCKED_TIME_GUARD", guard["detail"])
            out["skipped"] = "time_guard"
            state.mode = "BLOCKED_TIME_GUARD"
            return out
        if guard["status"] == "SUSPECT":                                         # primeros minutos tras la apertura semanal: todavía no hay ticks nuevos
            out["skipped"] = "waiting_first_tick_of_the_week"
            return out
        monitor.clear_alert("DATA_BLOCKED_TIME_GUARD", "la hora del último tick vuelve a cuadrar con el reloj local")
        fresh = guard["status"] == "OK"
        if poll_quotes and open_now:
            out["quotes_added"] = _capture_quotes(provider, ledger, cfg, boundary, now_fn, sleep, state)
    bars = ledger.bars()
    since = bars.index.max() if len(bars) else None
    candles = provider.get_closed_candles(cfg.count, since=since)
    res = PF.ingest_candles(ledger, candles, cfg.source, now_fn())
    out["candles"] = res
    if res.get("conflicts"):
        monitor.raise_alert("BAR_CONFLICT", f"{res['conflicts']} velas recibidas difieren de las almacenadas (se conserva la original): la evidencia queda invalidada hasta revisión humana")
    if res.get("rejected_sealed"):
        monitor.event("LATE_BARS_REJECTED", f"{res['rejected_sealed']} velas pertenecen a particiones selladas y no se añaden", severity="WARNING")
    bars = ledger.bars()
    state.last_bar_open = bars.index.max().isoformat() if len(bars) else None
    if len(bars) and fx_market_open(now - pd.Timedelta(minutes=cfg.stale_bar_minutes)):
        lag = float((now - (bars.index.max() + M15)) / pd.Timedelta(minutes=1))
        if lag > cfg.stale_bar_minutes:
            monitor.raise_alert("DATA_LATE", f"la última vela cerrada ({bars.index.max():%Y-%m-%d %H:%M} UTC) tiene {lag:.0f} min de retraso con el mercado abierto")
        else:
            monitor.clear_alert("DATA_LATE", "las velas vuelven a llegar a tiempo")
    _spread_health(monitor, cfg, state, now, fresh, _commission_only_attested(ledger, reg))
    try:
        status = PF.process(ledger, reg, now=now_fn(), n_boot=cfg.n_boot)
    except PF.DriftError as exc:                                               # la captura cruda sigue; el procesado se detiene hasta que un humano lo revise
        monitor.raise_alert(exc.kind, str(exc))
        state.process_blocked = exc.kind
        state.mode = f"DEGRADED_{exc.kind}"
        out["process"] = exc.kind
        return out
    state.process_blocked = None
    out["process"] = "OK"
    ver = status["ledger"]
    if not ver["ok"]:
        monitor.raise_alert("LEDGER_CORRUPT", "; ".join(ver["problems"][:3]) or f"{ver['replay_mismatches']} discrepancias de re-cálculo en particiones selladas")
    else:
        monitor.clear_alert("LEDGER_CORRUPT", "el ledger vuelve a verificar")
    if status["time_convention"]["ok"] is False:
        monitor.raise_alert("TIME_CONVENTION_SUSPECT", status["time_convention"]["detail"])
    out["signals_logged"] = _signal_alerts(monitor, ledger, now, state)
    out["status"] = {"n_m15": status["data"]["n_m15"], "candidates": [(c["id"], c["n"], c["evidence_status"]) for c in status["candidates"]]}
    state.mode = "RUNNING"
    return out


# ---------------------------------------------------------------------------
# Bucle del servicio
# ---------------------------------------------------------------------------

def _heartbeat(hb: Heartbeat, now: pd.Timestamp, state: ServiceState, cfg: ServiceConfig, reg: dict[str, Any], mode: str | None = None) -> None:
    hb.write(now, mode or state.mode, service=SERVICE_VERSION, symbol=cfg.symbol, registry_sha256=reg["registry_sha256"][:16], cycles=state.cycles, last_ok_utc=state.last_ok_utc,
             last_bar_open=state.last_bar_open, last_quote_utc=state.last_quote_utc, market_open=fx_market_open(now), process_blocked=state.process_blocked, started_utc=state.started_utc)


def run_service(provider: Any, ledger: PF.Ledger, reg: dict[str, Any], monitor: HealthMonitor, cfg: ServiceConfig | None = None, *, now_fn: Callable[[], pd.Timestamp] | None = None,
                sleep: Callable[[float], None] = time.sleep, max_iterations: int | None = None, once: bool = False, reports: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Bucle principal. ``once``: una captura de recuperación y fin. ``max_iterations``: ciclos de vela a ejecutar tras la captura inicial (pruebas)."""
    cfg = cfg or ServiceConfig()
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
    hb = Heartbeat(monitor.runtime)
    state = ServiceState(started_utc=_utc(now_fn()).isoformat(), baseline_pending=monitor.first_run)
    clear_stop(monitor.runtime)
    monitor.info("SERVICE_STARTED", f"símbolo {cfg.symbol}, registro {reg['registry_sha256'][:12]}, versión {SERVICE_VERSION}", key=f"SERVICE_STARTED:{state.started_utc}")
    _heartbeat(hb, _utc(now_fn()), state, cfg, reg, "STARTING")
    reason = "stop"

    def sleep_hb(seconds: float, mode: str | None = None) -> bool:
        """Espera refrescando el latido; ``False`` si se pidió una parada."""
        left = float(seconds)
        while left > 0:
            if stop_requested(monitor.runtime):
                return False
            step = min(cfg.idle_wake_seconds, left)
            _heartbeat(hb, _utc(now_fn()), state, cfg, reg, mode or ("IDLE_MARKET_CLOSED" if not fx_market_open(_utc(now_fn())) else "RUNNING"))
            sleep(step)
            left -= step
        return not stop_requested(monitor.runtime)

    def guarded(poll_quotes: bool) -> str:
        """``OK`` / ``RECONNECTED`` (necesita captura de recuperación) / ``FAILED`` (sin conexión tras agotar los reintentos: se repite la captura de recuperación) / ``ERROR`` (fallo no
        relacionado con la conexión, p. ej. del cálculo: se registra y se sigue con la vela siguiente, sin dejar de capturar quotes) / ``STOP``."""
        try:
            run_cycle(provider, ledger, reg, monitor, cfg, now_fn, sleep, state, poll_quotes)
            state.consecutive_errors = 0
            state.last_ok_utc = _utc(now_fn()).isoformat()
            monitor.clear_alert("MT5_DISCONNECTED", "conexión con MT5 recuperada; los huecos se rellenan con velas del historial del terminal")
            monitor.clear_alert("SERVICE_ERROR", "los ciclos vuelven a completarse")
            if reports is not None and cfg.daily_reports:
                try:
                    reports(ledger, reg, _utc(now_fn()))
                except Exception as exc:                                       # noqa: BLE001 - un informe fallido no detiene la captura
                    monitor.event("REPORT_ERROR", f"{type(exc).__name__}: {exc}", severity="WARNING")
            _heartbeat(hb, _utc(now_fn()), state, cfg, reg)
            return "OK"
        except NotDemoAccount as exc:
            monitor.raise_alert("NOT_DEMO_ACCOUNT", str(exc))
            raise
        except (MT5Disconnected, MT5Unavailable) as exc:
            monitor.raise_alert("MT5_DISCONNECTED", str(exc))
            state.mode = "RECONNECTING"
            for wait in cfg.reconnect_backoff:
                if not sleep_hb(wait, "RECONNECTING"):
                    return "STOP"
                try:
                    provider.reconnect()
                    return "RECONNECTED"
                except NotDemoAccount:
                    raise
                except MT5Error as exc2:
                    monitor.event("MT5_RECONNECT_FAILED", f"{type(exc2).__name__}: {exc2}", severity="WARNING")
            return "FAILED"
        except Exception as exc:                                               # noqa: BLE001 - un ciclo fallido no debe tumbar el servicio
            state.consecutive_errors += 1
            state.mode = "ERROR"
            monitor.event("SERVICE_ERROR", f"{type(exc).__name__}: {exc}", severity="WARNING")
            if state.consecutive_errors >= cfg.max_consecutive_errors:
                monitor.raise_alert("SERVICE_ERROR", f"{state.consecutive_errors} ciclos seguidos con error ({type(exc).__name__}: {exc})")
            return "ERROR"

    try:
        pending = "CATCHUP"
        i = 0
        while True:
            if stop_requested(monitor.runtime):
                reason = "stop_flag"
                break
            if pending:
                r = guarded(poll_quotes=False)
                if r == "STOP":
                    reason = "stop_flag"
                    break
                pending = "CATCHUP" if r in ("RECONNECTED", "FAILED") else ""
                if once and r in ("FAILED", "ERROR"):
                    reason = "once_failed"
                    break
                if r == "FAILED" and not sleep_hb(cfg.reconnect_backoff[-1]):
                    reason = "stop_flag"
                    break
                if once and not pending:
                    reason = "once"
                    break
                continue
            if max_iterations is not None and i >= max_iterations:
                reason = "max_iterations"
                break
            wait = seconds_until_next_candle("M15", now=_utc(now_fn()), grace_seconds=cfg.grace_seconds)
            if not sleep_hb(wait):
                reason = "stop_flag"
                break
            r = guarded(poll_quotes=True)
            i += 1
            if r == "STOP":
                reason = "stop_flag"
                break
            if r in ("RECONNECTED", "FAILED"):
                pending = "CATCHUP"
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    except NotDemoAccount as exc:                                              # también si el cambio de cuenta se detecta durante una reconexión (la excepción nace dentro de otro manejador)
        reason = "not_demo_account"
        monitor.raise_alert("NOT_DEMO_ACCOUNT", str(exc))
        raise
    finally:
        _heartbeat(hb, _utc(now_fn()), state, cfg, reg, "STOPPED_CLEAN")
        monitor.info("SERVICE_STOPPED", f"parada ordenada ({reason}); ciclos ejecutados: {state.cycles}", key=f"SERVICE_STOPPED:{state.started_utc}")
        try:
            provider.close()
        except Exception:                                                      # noqa: BLE001
            pass
    return {"reason": reason, "cycles": state.cycles, "last_ok_utc": state.last_ok_utc, "last_bar_open": state.last_bar_open, "process_blocked": state.process_blocked}


# ---------------------------------------------------------------------------
# Preflight completo (MT5 + ledger + entorno)
# ---------------------------------------------------------------------------

def _chk(id_: str, status: str, title: str, detail: str = "", fix: str = "") -> dict[str, str]:
    return {"id": id_, "status": status, "title": title, "detail": detail, "fix": fix}


def local_checks(ledger: PF.Ledger, env: dict[str, str] | None = None, now: Any = None) -> list[dict[str, str]]:
    """Comprobaciones de registro, protocolo, ledger y entorno (no tocan MT5)."""
    from .notifications import TelegramConfig

    now = _utc(now)
    out: list[dict[str, str]] = []
    try:
        reg = PF.load_registry()
        out.append(_chk("registry", "PASS", "Registro congelado íntegro", f"sha256 {reg['registry_sha256'][:16]}…"))
    except Exception as exc:                                                       # noqa: BLE001
        return [_chk("registry", "FAIL", "Registro congelado íntegro", str(exc), "Restaure REGISTRY.json (no se puede regenerar sin crear un registro nuevo).")]
    drift = PF.code_drift(reg)
    out.append(_chk("code_drift", "PASS" if not drift else "FAIL", "Código de decisión sin cambios desde el congelado", ", ".join(drift), "" if not drift else "Restaure los archivos de decisión o cree un registro nuevo."))
    pd_ = PF.protocol_drift(reg)
    out.append(_chk("protocol_drift", "PASS" if not pd_ else "FAIL", "Protocolo de evidencia sin cambios", ", ".join(pd_)))
    try:
        add = load_addendum(ledger.root)
    except RuntimeError as exc:
        add, out = None, out + [_chk("addendum", "FAIL", "Adenda 1 del protocolo íntegra", str(exc))]
    else:
        if add is None:
            out.append(_chk("addendum", "FAIL", "Adenda 1 del protocolo escrita", "falta PROTOCOL_ADDENDUM_1.json",
                            "Ejecute `python -m ml_trading_pipeline.paper_forward amend-protocol` ANTES de recoger datos (solo endurece criterios; no cambia candidatos ni costes)."))
        else:
            from .paper_protocol import addendum_drift

            ad = addendum_drift(add, reg["registry_sha256"], PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES)
            out.append(_chk("addendum", "PASS" if not ad else "FAIL", "Adenda 1 del protocolo íntegra y vigente", ", ".join(ad) or f"sha256 {add['addendum_sha256'][:16]}…"))
    if (ledger.root / ADDENDUM_2_FILE).exists():                                   # la adenda 2 (cuentas commission-only) es opcional: solo se comprueba si existe
        try:
            add2 = load_addendum_2(ledger.root)
            ad2 = addendum_2_drift(add2, add, reg["registry_sha256"])
        except RuntimeError as exc:
            add2, ad2 = None, [str(exc)]
        out.append(_chk("addendum_2", "PASS" if not ad2 else "FAIL", "Adenda 2 (commission-only) íntegra y encadenada a la adenda 1", ", ".join(ad2) or f"sha256 {add2['addendum_sha256'][:16]}…",      # type: ignore[index]
                        "" if not ad2 else "Restaure PROTOCOL_ADDENDUM_2.json y las constantes commission-only de paper_protocol.py; no se puede reescribir una adenda."))
    if (ledger.root / ATTESTATION_FILE).exists() or (ledger.root / ATTESTATION_LOG_FILE).exists():
        ctx = cost_context(ledger.root, reg["registry_sha256"])
        log = verify_attestation_log(ledger.root)
        if not log["ok"]:
            out.append(_chk("cost_attestation", "FAIL", "Atestado de costes (P12) y su registro encadenado", "; ".join(log["problems"][:3]), "COST_ATTESTATION_LOG.jsonl fue modificado: restáurelo; no se edita a mano."))
        else:
            out.append(_chk("cost_attestation", "PASS" if ctx["ok"] else "WARN", "Atestado de costes (P12) y su registro encadenado", str(ctx["detail"]),
                            "" if ctx["ok"] else "Corrija COST_ATTESTATION.json y ejecute `paper_forward attest-costs --recorded-by <quién>`; mientras tanto rige la adenda 1 (spread ≈ 0 = informativo)."))
    ver = ledger.verify()
    out.append(_chk("ledger_integrity", "PASS" if ver["ok"] else "FAIL", "Ledger íntegro", f"{ver['n_sealed']} sellos; {ver['replay_mismatches']} discrepancias" if ver["ok"] else "; ".join(ver["problems"][:3])))
    probe = ledger.root / "runtime" / ".write_probe"
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        out.append(_chk("runtime_writable", "PASS", "Directorio runtime escribible"))
    except OSError as exc:
        out.append(_chk("runtime_writable", "FAIL", "Directorio runtime escribible", str(exc)))
    try:
        free = shutil.disk_usage(ledger.root if ledger.root.exists() else ledger.root.parent).free / 1e9
        out.append(_chk("disk_space", "PASS" if free >= 1.0 else ("WARN" if free >= 0.1 else "FAIL"), "Espacio en disco", f"{free:.1f} GB libres"))
    except OSError:
        out.append(_chk("disk_space", "WARN", "Espacio en disco", "no se pudo medir"))
    hb = Heartbeat(ledger.root / "runtime")
    age = hb.age_seconds(now)
    doc = hb.read()
    if doc and doc.get("state") not in ("STOPPED_CLEAN",) and age is not None and age < 180:
        out.append(_chk("single_instance", "WARN", "Un único servicio en ejecución", f"ya hay un servicio con latido de hace {age:.0f} s (estado {doc.get('state')}); no arranque otro"))
    else:
        out.append(_chk("single_instance", "PASS", "Un único servicio en ejecución", "no hay otro servicio activo"))
    cfg = TelegramConfig.from_env(env)
    if cfg.enabled and cfg.configured:
        out.append(_chk("telegram", "PASS", "Telegram (alertas HEALTH) configurado", "credenciales presentes en el entorno (no se muestran)"))
    else:
        out.append(_chk("telegram", "WARN", "Telegram (alertas HEALTH) configurado", "desactivado o sin TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID: el servicio funciona y registra los eventos, pero no avisará al móvil",
                        "Defina TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en .env (git-ignorado) y ejecute `paper_forward telegram-test`."))
    out.append(_chk("holdout_sealed", "PASS", "Holdout histórico sellado", "el adaptador solo pide velas posteriores a FORWARD_AFTER (copy_rates_range desde la primera vela forward); no se lee historial anterior"))
    return out


def preflight_all(symbol: str, ledger: PF.Ledger, now_fn: Callable[[], pd.Timestamp] | None = None, module: Any = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    mod = module if module is not None else import_mt5()
    rep = run_preflight(mod, symbol, now_fn, salt_path=ledger.root / "runtime" / "account_salt.txt")
    local = local_checks(ledger, env, now_fn() if now_fn else None)
    try:
        ctx = cost_context(ledger.root, PF.load_registry()["registry_sha256"])
    except Exception:                                                              # noqa: BLE001 - sin registro legible las comprobaciones locales ya fallan
        ctx = {"ok": False, "commission_only": False}
    if ctx.get("ok") and ctx.get("commission_only"):                               # adenda 2: en una cuenta commission-only atestada el spread ≈ 0 es el comportamiento declarado
        for c in rep["checks"]:
            if c["id"] == "spread_realism" and c["status"] == "WARN":
                c.update(status="PASS", title="Spread observado coherente con la cuenta commission-only atestada", fix="",
                         detail=(f"spread ≈ 0 y comisión atestada {ctx['commission_usd_per_lot']:g} USD/lote = {ctx['total_cost_pips']:.2f} pip de coste total (≤ 1.5 pip del contrato); periodo atestado "
                                 f"{ctx['period_start']} a {ctx['period_end']}. Las entradas de spread ≈ 0 de ese periodo cuentan como VALID_FORWARD (adenda 2); las puertas siguen usando 1.5 pip."))
        sp_now = (rep.get("facts") or {}).get("spread_pips_now")
        if sp_now is not None and float(sp_now) >= ZERO_SPREAD_EPS_PIPS:             # la cuenta atestada NO muestra spread cero ahora mismo (p. ej. rollover diario): se dice cuánto costaría de verdad
            total_now = float(sp_now) + float(ctx["commission_pips"])
            over = total_now > CONTRACT_TOTAL_COST_PIPS + 1e-9
            for c in rep["checks"]:
                if c["id"] == "spread_realism" and c["status"] == "PASS":
                    c.update(status="WARN" if over else "PASS", title="Spread observado frente a la cuenta commission-only atestada",
                             detail=f"spread {float(sp_now):.2f} pip + comisión atestada {float(ctx['commission_pips']):.2f} pip = {total_now:.2f} pip de coste real ahora"
                                    + (f", por encima de los {CONTRACT_TOTAL_COST_PIPS:g} pip del contrato: en este momento la cuenta no es de spread cero (típico del rollover diario). Una entrada así se clasifica "
                                       "por su spread observado y la divergencia (P10) descuenta la diferencia; si ocurre a menudo, el atestado de spread medio ≈ 0 no describe la cuenta." if over
                                       else f" (dentro de los {CONTRACT_TOTAL_COST_PIPS:g} pip del contrato)."))
    checks = rep["checks"] + local
    fails = [c for c in checks if c["status"] == "FAIL"]
    rep.update(checks=checks, ok=not fails, n_fail=len(fails), n_warn=sum(1 for c in checks if c["status"] == "WARN"), n_skip=sum(1 for c in checks if c["status"] == "SKIP"))
    return rep


def format_preflight(rep: dict[str, Any]) -> str:
    icon = {"PASS": "[ OK ]", "FAIL": "[FALLA]", "WARN": "[AVISO]", "SKIP": "[ -- ]"}
    lines = [f"PREFLIGHT PAPER · {rep['symbol']} · {rep['generated_utc'][:16].replace('T', ' ')} UTC", ""]
    for c in rep["checks"]:
        lines.append(f"{icon[c['status']]} {c['title']}" + (f" — {c['detail']}" if c.get("detail") else ""))
        if c["status"] in ("FAIL", "WARN") and c.get("fix"):
            lines.append(f"         → {c['fix']}")
    lines += ["", f"Resultado: {'LISTO para iniciar el servicio' if rep['ok'] else 'NO LISTO: corrija los puntos [FALLA]'} · fallos {rep['n_fail']} · avisos {rep['n_warn']} · omitidos {rep['n_skip']}"]
    if rep["n_skip"]:
        lines.append("Los puntos omitidos dependen del mercado abierto (hora del servidor, quote, spread): el servicio los verifica en el primer ciclo y no ingiere nada si no cuadran.")
    return "\n".join(lines)


def build_provider(symbol: str, ledger: PF.Ledger, module: Any = None, now_fn: Callable[[], pd.Timestamp] | None = None) -> StrictMT5Provider:
    return StrictMT5Provider(symbol, module=module, now_fn=now_fn, salt_path=ledger.root / "runtime" / "account_salt.txt")


def build_monitor(ledger: PF.Ledger, env_file: str | Path | None = ".env", enabled: bool = True, now_fn: Callable[[], pd.Timestamp] | None = None, watchdog: bool = False) -> HealthMonitor:
    """Monitor de salud con Telegram desde el entorno (``.env`` solo para claves TELEGRAM_*). Sin credenciales funciona igual: los eventos quedan en EVENTS.jsonl."""
    from .notifications import TelegramConfig, TelegramNotifier, load_env_file

    if env_file:
        load_env_file(env_file)
    cfg = TelegramConfig.from_env()
    if not enabled:
        cfg = TelegramConfig(token=cfg.token, chat_id=cfg.chat_id, enabled=False)
    runtime = ledger.root / "runtime"
    notifier = TelegramNotifier(cfg, runtime / ("notifications_watchdog.json" if watchdog else "notifications.json"))
    return HealthMonitor(ledger.root, runtime, notifier, now_fn, state_file="health_state_watchdog.json" if watchdog else "health_state.json")


# ---------------------------------------------------------------------------
# Comandos de la CLI (``python -m ml_trading_pipeline.paper_forward <comando>``)
# ---------------------------------------------------------------------------

def cli_amend_protocol() -> int:
    from .paper_health import EventLog
    from .paper_protocol import write_addendum

    led = PF.Ledger()
    reg = PF.load_registry()
    cur = load_addendum(led.root)
    if cur is not None:
        print(f"La adenda 1 ya existe (sha256 {cur['addendum_sha256']}); no se sobrescribe.")
        return 0
    add = write_addendum(led.root, reg["registry_sha256"], PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, pd.Timestamp.now(tz="UTC").isoformat())
    EventLog(led.root).append("ADDENDUM_WRITTEN", "INFO", f"adenda 1 escrita (sha256 {add['addendum_sha256'][:16]}); particiones del ledger en ese momento: {len(led.dates())}, selladas: {len(led.seals())}",
                              data={"addendum_sha256": add["addendum_sha256"], "ledger_dates": len(led.dates())})
    print(json.dumps({"addendum_sha256": add["addendum_sha256"], "registry_sha256": add["registry_sha256"], "created_utc": add["created_utc"], "ledger_partitions_at_creation": len(led.dates()),
                      "note": "solo endurece criterios; el registro, los candidatos, los costes y los umbrales no cambian"}, indent=1, ensure_ascii=False))
    return 0


def ledger_state(led: PF.Ledger) -> dict[str, Any]:
    """Foto del ledger: deja constancia de cuántos datos y operaciones existían cuando se tomó una decisión de protocolo (adenda 2, registro de un atestado)."""
    dates = led.dates()
    trades, audit = led.read("trades"), led.read("execution_audit")
    t1 = trades[trades["cost_mult"] == 1.0] if len(trades) else trades
    by_class = t1["evidence_class"].value_counts().to_dict() if len(t1) and "evidence_class" in t1.columns else {}
    return {"partitions": len(dates), "sealed_partitions": len(led.seals()), "first_partition": dates[0] if dates else None, "last_partition": dates[-1] if dates else None,
            "m15_bars": int(len(led.read("bars_m15"))), "quotes": int(len(led.read("quotes"))), "orders_observed": int((audit["stage"] == "EXECUTION").sum()) if len(audit) else 0,
            "closed_trades_x1": int(len(t1)), "closed_trades_x1_by_observed_class": {str(k): int(v) for k, v in by_class.items()}}


def cli_amend_protocol_2(decided_by: str | None, note: str = "") -> int:
    """Adenda 2 (cuentas commission-only): escritura única, encadenada a la adenda 1. Es una decisión humana que relaja reglas de la adenda 1, así que exige identificar a quien decide."""
    from .paper_health import EventLog
    from .paper_protocol import write_addendum_2

    led = PF.Ledger()
    reg = PF.load_registry()
    try:
        cur = load_addendum_2(led.root)
    except RuntimeError as exc:
        print(f"NO SE ESCRIBE la adenda 2: {exc}")
        return 2
    if cur is not None:
        print(f"La adenda 2 ya existe (sha256 {cur['addendum_sha256']}); no se sobrescribe.")
        return 0
    if not (decided_by or "").strip():
        print('La adenda 2 relaja reglas de la adenda 1 para cuentas commission-only: es una decisión humana. Indique quién la toma con --decided-by "<nombre o rol>".')
        return 2
    state = ledger_state(led)
    try:
        add = write_addendum_2(led.root, reg["registry_sha256"], pd.Timestamp.now(tz="UTC").isoformat(),
                               {"decided_by": str(decided_by).strip(), "note": str(note), "command": "paper_forward amend-protocol --addendum 2"}, state)
    except (RuntimeError, ValueError) as exc:
        print(f"NO SE ESCRIBE la adenda 2: {exc}")
        return 2
    EventLog(led.root).append("ADDENDUM_2_WRITTEN", "INFO", f"adenda 2 (commission-only) escrita (sha256 {add['addendum_sha256'][:16]}), encadenada a la adenda 1 ({add['prev_addendum_sha256'][:16]}); "
                              f"operaciones cerradas en ese momento: {state['closed_trades_x1']}", data={"addendum_sha256": add["addendum_sha256"], "prev_addendum_sha256": add["prev_addendum_sha256"], "ledger_state": state})
    print(json.dumps({"addendum_sha256": add["addendum_sha256"], "prev_addendum_sha256": add["prev_addendum_sha256"], "registry_sha256": add["registry_sha256"], "created_utc": add["created_utc"],
                      "decided_by": add["decision"]["decided_by"], "ledger_state_at_creation": state,
                      "note": "relaja la clasificación de spread cero y el límite por componente de P12 SOLO para cuentas commission-only atestadas; el registro, los candidatos, el coste del contrato y P1-P11 no cambian"},
                     indent=1, ensure_ascii=False))
    return 0


def cli_attest_costs(recorded_by: str, note: str = "") -> int:
    """Valida ``COST_ATTESTATION.json`` y lo registra en la cadena de hashes. El contenido lo firma ``attested_by``; ``recorded_by`` es quien ejecuta el registro."""
    from .paper_health import EventLog
    from .paper_protocol import record_cost_attestation

    led = PF.Ledger()
    reg = PF.load_registry()
    before = verify_attestation_log(led.root)
    try:
        entry = record_cost_attestation(led.root, reg["registry_sha256"], pd.Timestamp.now(tz="UTC").isoformat(), recorded_by, note, ledger_state(led))
    except (ValueError, RuntimeError) as exc:
        print(f"ATESTADO NO REGISTRADO: {exc}")
        return 2
    new = int(entry["n"]) > int(before["n"])
    if new:
        EventLog(led.root).append("COST_ATTESTATION_RECORDED", "INFO", f"atestado de costes n.º {entry['n']} registrado (sha256 {entry['attestation_sha256'][:16]}): {entry['validation']}",
                                  data={"n": entry["n"], "attestation_sha256": entry["attestation_sha256"], "entry_sha256": entry["entry_sha256"]})
    ctx = cost_context(led.root, reg["registry_sha256"])
    print(json.dumps({"recorded": True, "new_entry": new, "n": entry["n"], "attestation_sha256": entry["attestation_sha256"], "entry_sha256": entry["entry_sha256"], "recorded_utc": entry["recorded_utc"],
                      "recorded_by": entry["recorded_by"], "validation": entry["validation"], "p12_ok": bool(ctx["ok"]), "commission_only": bool(ctx["commission_only"]),
                      "note": "si edita COST_ATTESTATION.json deja de valer hasta que vuelva a ejecutar attest-costs; las puertas siguen calculándose con el coste del contrato (1.5 pip)"},
                     indent=1, ensure_ascii=False))
    return 0


def cli_preflight(symbol: str, as_json: bool, now_fn: Callable[[], pd.Timestamp] | None = None) -> int:
    """``now_fn``: reloj inyectable (solo para pruebas; por defecto, la hora UTC real)."""
    from .notifications import load_env_file

    load_env_file(".env")
    rep = preflight_all(symbol, PF.Ledger(), now_fn)
    print(json.dumps(PF.jsonable(rep), indent=1, ensure_ascii=False) if as_json else format_preflight(rep))
    return 0 if rep["ok"] else 2


def cli_run(symbol: str, once: bool, max_iterations: int | None, env_file: str, no_telegram: bool, force: bool) -> int:
    led = PF.Ledger()
    reg = PF.load_registry()
    local = local_checks(led)
    blocking = [c for c in local if c["status"] == "FAIL" or (c["id"] == "single_instance" and c["status"] == "WARN" and not force)]
    if blocking:
        print(format_preflight({"symbol": symbol, "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "checks": blocking, "ok": False, "n_fail": len(blocking), "n_warn": 0, "n_skip": 0}))
        return 2
    monitor = build_monitor(led, env_file, enabled=not no_telegram)
    provider = build_provider(symbol, led)
    try:
        facts = provider.connect()
    except NotDemoAccount as exc:
        monitor.raise_alert("NOT_DEMO_ACCOUNT", str(exc))
        print(f"NO SE INICIA: {exc}")
        return 2
    except MT5Error as exc:
        print(f"NO SE INICIA ({type(exc).__name__}): {exc}\nEjecute `python -m ml_trading_pipeline.paper_forward preflight` para ver el diagnóstico completo.")
        return 2
    print(f"Conectado a MT5 · cuenta {facts.get('account_type')} · servidor {facts.get('server')} · símbolo {symbol} · M15. Solo lectura: no se envían órdenes.")
    print("Detener: Ctrl+C en esta ventana, o `python -m ml_trading_pipeline.paper_forward stop` desde otra. Supervisar: `paper_forward health`.", flush=True)
    refresh = None
    try:
        from . import paper_reports as R

        def refresh(ledger: PF.Ledger, registry: dict[str, Any], now: pd.Timestamp) -> Any:                  # una vez por hora: un informe fallido nunca detiene la captura
            return R.refresh_reports(ledger, registry, now) if now.minute < 15 else None
    except ImportError:
        refresh = None
    try:
        res = run_service(provider, led, reg, monitor, ServiceConfig(symbol=symbol), once=once, max_iterations=max_iterations, reports=refresh)
    except NotDemoAccount as exc:
        print(f"SERVICIO DETENIDO: {exc}\nLa cuenta conectada ya no es DEMO: el PAPER no continúa. Vuelva a abrir una cuenta demo en MT5 y ejecute `preflight` antes de reiniciar.")
        return 2
    print(json.dumps(PF.jsonable(res), indent=1, ensure_ascii=False))
    return 0


def cli_stop(wait: float) -> int:
    from .paper_health import request_stop

    runtime = PF.Ledger().root / "runtime"
    request_stop(runtime)
    print("Parada solicitada (runtime/STOP). El servicio termina el paso en curso y escribe STOPPED_CLEAN.")
    if wait > 0:
        hb = Heartbeat(runtime)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            doc = hb.read()
            if doc and doc.get("state") == "STOPPED_CLEAN":
                print("Servicio detenido de forma ordenada.")
                return 0
            time.sleep(1.0)
        print("Sin confirmación todavía: el servicio puede estar esperando a la siguiente vela (hasta 15 min) o ya no estar en ejecución.")
        return 1
    return 0


def cli_watchdog(loop: bool, interval: float, stale_after: float, env_file: str) -> int:
    from .paper_health import watchdog_once

    led = PF.Ledger()
    monitor = build_monitor(led, env_file, watchdog=True)
    while True:
        res = watchdog_once(monitor, stale_after_seconds=stale_after, ledger=led)
        print(json.dumps({k: res[k] for k in ("time_utc", "status", "age_seconds", "market_open", "ledger_ok") if k in res}, default=str), flush=True)
        if not loop:
            return 0 if res["status"] in ("OK", "STOPPED_CLEAN", "NEVER_STARTED") else 1
        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            return 0


def cli_health() -> int:
    from .paper_health import EventLog

    led = PF.Ledger()
    now = pd.Timestamp.now(tz="UTC")
    hb = Heartbeat(led.root / "runtime")
    doc = hb.read()
    age = hb.age_seconds(now)
    print(f"Hora UTC: {now:%Y-%m-%d %H:%M:%S} · mercado FX abierto (calendario): {fx_market_open(now)}")
    if doc is None:
        print("Servicio: sin latido (nunca se ha iniciado, o se borró runtime/).")
    else:
        print(f"Servicio: estado {doc.get('state')} · latido hace {age:.0f} s · ciclos {doc.get('cycles')} · última vela {doc.get('last_bar_open')} · último quote {doc.get('last_quote_utc')}")
        if doc.get("state") not in ("STOPPED_CLEAN",) and age is not None and age > 600:
            print("  AVISO: el latido está viejo: el servicio parece detenido. Reinícielo con `paper_forward run`.")
    mon = HealthMonitor(led.root, led.root / "runtime")
    act = mon.active()
    print("Alertas activas: " + (", ".join(f"{k} (desde {v['since'][:16]})" for k, v in act.items()) if act else "ninguna"))
    ver = led.verify()
    print(f"Ledger: {'íntegro' if ver['ok'] else 'PROBLEMAS: ' + '; '.join(ver['problems'][:3])} · {ver['n_sealed']} sellos · {len(led.dates())} particiones")
    try:                                                                       # protocolo: adendas y atestado de costes (nunca rompe el comando de salud)
        reg_sha = PF.load_registry()["registry_sha256"]
        ctx = cost_context(led.root, reg_sha)
        a1 = "escrita" if load_addendum(led.root) is not None else "NO ESCRITA"
        a2 = "escrita" if load_addendum_2(led.root) is not None else "no escrita"
        print(f"Protocolo: adenda 1 {a1} · adenda 2 (commission-only) {a2} · P12: {ctx['detail']}")
    except Exception as exc:                                                   # noqa: BLE001
        print(f"Protocolo: no se pudo leer ({type(exc).__name__}: {exc})")
    evl = EventLog(led.root)
    ev_ver = evl.verify()
    print(f"Registro de eventos: {'íntegro' if ev_ver['ok'] else 'PROBLEMAS'} ({ev_ver['n']} eventos)")
    for e in evl.read()[-12:]:
        print(f"  {str(e.get('time_utc', '?'))[:19]} {str(e.get('severity', '?')):<8} {e.get('kind', '?')}: {str(e.get('detail', ''))[:110]}")
    sp = led.root / "STATUS_LATEST.json"
    if sp.exists():
        st = json.loads(sp.read_text(encoding="utf-8"))
        print(f"Estado global: {st['global_state']} · velas {st['data']['n_m15']} · reloj de datos {st['data']['data_clock']}")
        for c in st["candidates"]:
            print(f"  {c['id']}: n={c['n']} válidas={c.get('n_valid')} puertas={c.get('gates_passed')}/12 estado={c['evidence_status']}")
    return 0 if ver["ok"] and ev_ver["ok"] else 1


def cli_report(kind: str, date: str | None, do_process: bool, path: str | None) -> int:
    from . import paper_reports as R

    led = PF.Ledger()
    reg = PF.load_registry()
    if do_process:
        PF.process(led, reg)
    dates = led.dates()
    day = date or (dates[-1] if dates else pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"))
    if kind == "daily":
        p = R.write_daily(led, reg, day)
    elif kind == "weekly":
        p = R.write_weekly(led, reg, R.week_start_of(day))
    else:
        p = R.write_final(led, reg, Path(path) if path else None)
    print(str(p))
    return 0


def cli_telegram_test(env_file: str) -> int:
    from .paper_health import format_alert

    led = PF.Ledger()
    monitor = build_monitor(led, env_file)
    n = monitor.notifier
    if n is None or not n.active:
        print("Telegram no está activo: defina TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en .env (y TELEGRAM_ENABLED distinto de false). No se envió nada.")
        return 2
    now = pd.Timestamp.now(tz="UTC")
    n.notify(f"HEALTH:TEST:{now.isoformat()}", format_alert("SERVICE_STARTED", "mensaje de prueba del canal HEALTH (no hay ninguna señal ni recomendación)", now))
    st = n.status()
    print(json.dumps({"status": st["status"], "last_sent_utc": st["last_sent_utc"], "last_error": st["last_error"]}, indent=1))
    return 0 if st["status"] == "active" else 1
