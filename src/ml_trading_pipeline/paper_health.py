# Este archivo: salud del servicio paper: latido, alertas y eventos.
"""Salud operativa del PAPER forward: registro de eventos con hash encadenado, latido, alertas HEALTH por Telegram y vigilante.

Principios:

* Telegram SOLO para salud operativa (servicio detenido o sin latido, MT5 desconectado, datos tardíos, ledger corrupto, spread anómalo, deriva de código/protocolo, señal registrada).
  Los mensajes son neutros: nunca incluyen «compra», «venta», lado, entrada, TP ni SL. Una señal se anuncia como «registrada en el ledger» (estado RESEARCH_ONLY). Este módulo no
  implementa notificaciones direccionales: solo tendrían sentido con un candidato VALIDATED, que no existe (y que solo puede crear una decisión humana con un registro nuevo).
* Todo evento queda en ``EVENTS.jsonl`` (hash encadenado, append-only) aunque Telegram no esté configurado; la alerta es un extra, el registro es la fuente de verdad.
* Alertas idempotentes y con enfriamiento: una condición abierta avisa una vez (y recuerda cada ``cooldown_hours``); su recuperación avisa una vez. Un reinicio no repite avisos.
* Un fallo de Telegram nunca afecta a la captura (el notificador reintenta y se rinde sin propagar excepciones). Ninguna credencial entra en eventos, estado ni mensajes (``redact``).
* El vigilante (``watchdog_once``) corre en OTRO proceso y avisa si el latido del servicio se detuvo (un servicio caído no puede avisar de que está caído).
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import pandas as pd

from .notifications import TelegramNotifier, redact
from .paper_protocol import _canonical, fx_market_open, sha256_text

EVENTS_FILE = "EVENTS.jsonl"
SEVERITIES = ("INFO", "WARNING", "CRITICAL")
STOP_FLAG = "STOP"
HEARTBEAT_STALE_SECONDS = 600.0
DEFAULT_COOLDOWN_HOURS = 6.0

# tipo de alerta → (severidad, título). Las condiciones con recuperación se abren con ``raise_alert`` y se cierran con ``clear_alert``; las puntuales usan ``info``.
ALERTS: dict[str, tuple[str, str]] = {
    "SERVICE_STARTED": ("INFO", "Servicio PAPER iniciado"),
    "SERVICE_STOPPED": ("WARNING", "Servicio PAPER detenido"),
    "SERVICE_STALLED": ("CRITICAL", "Servicio PAPER sin latido"),
    "SERVICE_ERROR": ("WARNING", "Error en el ciclo del servicio PAPER"),
    "MT5_DISCONNECTED": ("CRITICAL", "MT5 desconectado"),
    "DATA_LATE": ("WARNING", "Datos tardíos"),
    "DATA_BLOCKED_TIME_GUARD": ("CRITICAL", "Ingestión bloqueada por la guarda horaria"),
    "LEDGER_CORRUPT": ("CRITICAL", "Ledger corrupto"),
    "SPREAD_ANOMALY": ("WARNING", "Spread anómalo"),
    "SPREAD_ZERO_DEMO": ("INFO", "Spread ≈ 0 en la cuenta demo"),
    "SIGNAL_LOGGED": ("INFO", "Señal registrada"),
    "TIME_CONVENTION_SUSPECT": ("CRITICAL", "Convención horaria sospechosa"),
    "CODE_DRIFT": ("CRITICAL", "Código de decisión modificado"),
    "PROTOCOL_DRIFT": ("CRITICAL", "Protocolo de evidencia modificado"),
    "ADDENDUM_DRIFT": ("CRITICAL", "Adenda del protocolo modificada"),
    "NOT_DEMO_ACCOUNT": ("CRITICAL", "La cuenta conectada no es DEMO"),
    "BAR_CONFLICT": ("CRITICAL", "Vela recibida distinta de la almacenada"),
    "DAILY_REPORT": ("INFO", "Informe diario generado"),
}
RECOVERY_TITLES = {k: f"{v[1]}: recuperado" for k, v in ALERTS.items()}

# palabras que un mensaje de Telegram NO puede contener (recomendaciones direccionales): el estado actual es RESEARCH_ONLY / ABSTAIN
_ADVICE = re.compile(r"\b(compra|compras|comprar|compre|vende|vender|venta|ventas|venda|buy|sell|long|short|largo|corto|entrar|entrada\s+recomendada|take\s*profit|stop\s*loss)\b", re.IGNORECASE)
FOOTER = "Estado: ABSTAIN · candidatos RESEARCH_ONLY · sin órdenes reales (solo observación)."


def contains_trade_advice(text: str) -> bool:
    return bool(_ADVICE.search(text))


def _utc(ts: Any = None) -> pd.Timestamp:
    t = pd.Timestamp(ts) if ts is not None else pd.Timestamp.now(tz="UTC")
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def format_alert(kind: str, detail: str, now: Any, recovered: bool = False, since: str | None = None, reminder: bool = False) -> str:
    """Texto neutro de una alerta. ``detail`` que contuviera lenguaje direccional se sustituye (el detalle completo queda en EVENTS.jsonl)."""
    severity, title = ALERTS.get(kind, ("WARNING", kind))
    icon = "\N{LARGE GREEN CIRCLE}" if (recovered or severity == "INFO") else ("\N{LARGE RED CIRCLE}" if severity == "CRITICAL" else "\N{LARGE ORANGE CIRCLE}")
    head = f"{icon} PAPER · HEALTH · {RECOVERY_TITLES.get(kind, title) if recovered else title}"
    if reminder:
        head += " (sigue activa)"
    body = detail.strip()
    if contains_trade_advice(body):
        body = "(detalle omitido por la política de mensajes neutros; consulte EVENTS.jsonl)"
    lines = [head, body] if body else [head]
    if since:
        lines.append(f"Desde: {since[:16].replace('T', ' ')} UTC")
    lines += [f"Hora: {_utc(now):%Y-%m-%d %H:%M} UTC", FOOTER]
    text = "\n".join(lines)
    assert not contains_trade_advice(text), "una plantilla de alerta contiene lenguaje direccional"
    return text


def format_signal_logged(candidate_id: str, signal_bar_open: str, now: Any) -> str:
    """«Señal registrada»: solo dice que el ledger registró una señal hipotética de investigación; no indica lado, precio, TP ni SL."""
    body = f"Candidato {candidate_id} · barra {signal_bar_open[:16].replace('T', ' ')} UTC. Registro de investigación: no es una recomendación ni una orden."
    return format_alert("SIGNAL_LOGGED", body, now)


# ---------------------------------------------------------------------------
# Registro de eventos con hash encadenado
# ---------------------------------------------------------------------------

class EventLog:
    """``EVENTS.jsonl`` en la raíz del ledger: append-only, hash encadenado, con bloqueo de archivo (el servicio y el vigilante escriben desde procesos distintos)."""

    def __init__(self, root: Path | str, secrets: tuple[str, ...] = ()) -> None:
        self.root = Path(root)
        self.path = self.root / EVENTS_FILE
        self.lock = self.root / "EVENTS.lock"
        self.secrets = secrets

    @contextmanager
    def _locked(self, timeout: float = 15.0) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        while True:
            try:
                os.close(os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except (FileExistsError, PermissionError):                       # en Windows, otro proceso que acaba de borrar el bloqueo lo deja «pendiente de borrado» y abrirlo da PermissionError
                try:
                    if time.time() - self.lock.stat().st_mtime > 30:          # bloqueo huérfano de un proceso caído
                        self.lock.unlink()
                        continue
                except OSError:
                    pass
                if time.monotonic() - t0 > timeout:
                    raise TimeoutError("no se pudo bloquear EVENTS.jsonl") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            try:
                self.lock.unlink()
            except OSError:
                pass

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        last_time = "1970-01-01T00:00:00+00:00"
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise ValueError("no es un objeto")
                    last_time = str(rec.get("time_utc", last_time))
                    out.append(rec)
                except ValueError:                                              # registro con todos los campos que esperan los consumidores (informes, panel), situado donde ocurrió
                    out.append({"seq": -1, "time_utc": last_time, "kind": "LEDGER_CORRUPT", "severity": "CRITICAL", "detail": "línea ilegible en EVENTS.jsonl", "data": {}, "prev": "", "event_sha256": ""})
        return out

    def append(self, kind: str, severity: str, detail: str = "", now: Any = None, data: dict[str, Any] | None = None) -> dict[str, Any]:
        if severity not in SEVERITIES:
            raise ValueError(f"severidad inválida: {severity}")
        with self._locked():
            prior = self.read()
            last = prior[-1] if prior else None
            clean_data = json.loads(redact(json.dumps(data or {}, default=str, ensure_ascii=False), self.secrets))          # tampoco en los datos adjuntos
            rec = {"seq": (int(last["seq"]) + 1) if last else 1, "time_utc": _utc(now).isoformat(), "kind": kind, "severity": severity, "detail": redact(detail, self.secrets)[:500],
                   "data": clean_data, "prev": last["event_sha256"] if last else "GENESIS"}
            rec["event_sha256"] = sha256_text(_canonical({k: v for k, v in rec.items() if k != "event_sha256"}))
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def verify(self) -> dict[str, Any]:
        problems, prev, n = [], "GENESIS", 0
        for rec in self.read():
            n += 1
            if rec.get("seq") != n:
                problems.append(f"evento {n}: secuencia rota")
            if rec.get("prev") != prev:
                problems.append(f"evento {n}: cadena rota (prev)")
            if rec.get("event_sha256") != sha256_text(_canonical({k: v for k, v in rec.items() if k != "event_sha256"})):
                problems.append(f"evento {n}: hash alterado")
            prev = rec.get("event_sha256", "")
        return {"ok": not problems, "n": n, "problems": problems}


# ---------------------------------------------------------------------------
# Latido y parada ordenada
# ---------------------------------------------------------------------------

class Heartbeat:
    """``runtime/heartbeat.json``: lo reescribe el servicio en cada ciclo y mientras espera; lo leen el vigilante y el panel."""

    def __init__(self, runtime_dir: Path | str) -> None:
        self.path = Path(runtime_dir) / "heartbeat.json"

    def write(self, now: Any, state: str, **fields: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"time_utc": _utc(now).isoformat(), "state": state, "pid": os.getpid(), **fields}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(self.path)

    def read(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def age_seconds(self, now: Any) -> float | None:
        hb = self.read()
        if not hb or not hb.get("time_utc"):
            return None
        return float((_utc(now) - _utc(hb["time_utc"])) / pd.Timedelta(seconds=1))


def request_stop(runtime_dir: Path | str, now: Any = None) -> Path:
    p = Path(runtime_dir) / STOP_FLAG
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"stop solicitado {_utc(now).isoformat()}\n", encoding="utf-8")
    return p


def stop_requested(runtime_dir: Path | str) -> bool:
    return (Path(runtime_dir) / STOP_FLAG).exists()


def clear_stop(runtime_dir: Path | str) -> None:
    try:
        (Path(runtime_dir) / STOP_FLAG).unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Monitor de salud
# ---------------------------------------------------------------------------

class HealthMonitor:
    """Convierte condiciones operativas en eventos del registro y alertas de Telegram idempotentes."""

    def __init__(self, ledger_root: Path | str, runtime_dir: Path | str | None = None, notifier: TelegramNotifier | None = None,
                 now_fn: Callable[[], pd.Timestamp] | None = None, cooldown_hours: float = DEFAULT_COOLDOWN_HOURS, state_file: str = "health_state.json") -> None:
        """``state_file`` distinto para el vigilante: dos procesos no pueden reescribirse el mismo archivo de estado (el registro de eventos sí es compartido y está bloqueado)."""
        self.root = Path(ledger_root)
        self.runtime = Path(runtime_dir) if runtime_dir else self.root / "runtime"
        self.notifier = notifier
        self.now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self.cooldown = pd.Timedelta(hours=cooldown_hours)
        self.events = EventLog(self.root, notifier.config.secrets() if notifier is not None else ())
        self.state_path = self.runtime / state_file
        self.state = self._load()

    # -- estado persistente ---------------------------------------------------
    def _load(self) -> dict[str, Any]:
        state: dict[str, Any] = {"active": {}, "seen": [], "first_run": True}
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update({k: loaded[k] for k in ("active", "seen", "first_run") if k in loaded})
                state["first_run"] = False
        except (OSError, ValueError):
            pass
        return state

    def _persist(self) -> None:
        self.runtime.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        self.state["seen"] = self.state["seen"][-2000:]
        tmp.write_text(json.dumps(self.state, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)

    @property
    def first_run(self) -> bool:
        return bool(self.state.get("first_run", False)) and not self.state_path.exists()

    def active(self) -> dict[str, Any]:
        return dict(self.state["active"])

    # -- envío ----------------------------------------------------------------
    def _clean(self, text: str) -> str:
        """Ninguna credencial entra en un mensaje, en el estado persistente ni en el registro de eventos, aunque llegara dentro de un detalle (por ejemplo, el texto de una excepción)."""
        return redact(text, self.events.secrets)

    def _notify(self, key: str, text: str) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.enqueue(key, self._clean(text))
            self.notifier.flush()
        except Exception:                                              # noqa: BLE001 - Telegram jamás afecta a la captura
            pass

    # -- API --------------------------------------------------------------------
    def event(self, kind: str, detail: str = "", severity: str | None = None, data: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.events.append(kind, severity or ALERTS.get(kind, ("INFO", ""))[0], detail, self.now_fn(), data)

    def raise_alert(self, kind: str, detail: str, data: dict[str, Any] | None = None) -> bool:
        """Condición abierta. Devuelve ``True`` si generó un aviso nuevo (primera vez, o recordatorio tras el enfriamiento)."""
        now = self.now_fn()
        detail = self._clean(detail)
        cur = self.state["active"].get(kind)
        if cur is None:
            self.state["active"][kind] = {"since": _utc(now).isoformat(), "last_alert": _utc(now).isoformat(), "count": 1, "detail": detail[:200]}
            self.event(kind, detail, data=data)
            self._notify(f"HEALTH:{kind}:{_utc(now).isoformat()}", format_alert(kind, detail, now))
            self._persist()
            return True
        cur["count"] = int(cur.get("count", 1)) + 1
        sent = False
        if _utc(now) - _utc(cur["last_alert"]) >= self.cooldown:
            cur["last_alert"] = _utc(now).isoformat()
            self.event(kind, f"sigue activa: {detail}", data=data)
            self._notify(f"HEALTH:{kind}:{_utc(now).isoformat()}:r", format_alert(kind, detail, now, since=cur["since"], reminder=True))
            sent = True
        self._persist()
        return sent

    def clear_alert(self, kind: str, detail: str = "") -> bool:
        cur = self.state["active"].pop(kind, None)
        if cur is None:
            return False
        now = self.now_fn()
        detail = self._clean(detail)
        self.event(f"{kind}_RECOVERED", detail or "condición resuelta", severity="INFO", data={"since": cur["since"]})
        self._notify(f"HEALTH:{kind}:recovered:{_utc(now).isoformat()}", format_alert(kind, detail, now, recovered=True, since=cur["since"]))
        self._persist()
        return True

    def mark_seen(self, key: str) -> None:
        """Marca una clave como ya vista sin generar evento ni aviso (línea base de señales previas al primer arranque)."""
        if key not in self.state["seen"]:
            self.state["seen"].append(key)
            self._persist()

    def info(self, kind: str, detail: str, key: str, text: str | None = None, data: dict[str, Any] | None = None, notify: bool = True) -> bool:
        """Evento puntual idempotente por ``key`` (por ejemplo ``SIGNAL_LOGGED:<candidato>:<barra>``). ``False`` si ya se había registrado."""
        if key in self.state["seen"]:
            return False
        detail = self._clean(detail)
        self.state["seen"].append(key)
        self.event(kind, detail, data=data)
        if notify:
            self._notify(f"HEALTH:{key}", text or format_alert(kind, detail, self.now_fn()))
        self._persist()
        return True


# ---------------------------------------------------------------------------
# Vigilante (otro proceso)
# ---------------------------------------------------------------------------

def watchdog_once(monitor: HealthMonitor, now: Any = None, stale_after_seconds: float = HEARTBEAT_STALE_SECONDS, ledger: Any = None) -> dict[str, Any]:
    """Comprueba el latido (y, si se pasa el ledger, su integridad). Avisa de ``SERVICE_STALLED`` si el servicio dejó de latir sin una parada ordenada."""
    now = _utc(now if now is not None else monitor.now_fn())
    hb = Heartbeat(monitor.runtime)
    doc = hb.read()
    out: dict[str, Any] = {"time_utc": now.isoformat(), "market_open": fx_market_open(now), "heartbeat": doc, "status": "OK", "age_seconds": hb.age_seconds(now)}
    if doc is None:
        out["status"] = "NEVER_STARTED"
        return out
    if doc.get("state") == "STOPPED_CLEAN":
        out["status"] = "STOPPED_CLEAN"
        monitor.clear_alert("SERVICE_STALLED", "parada ordenada")
    elif out["age_seconds"] is not None and out["age_seconds"] > stale_after_seconds:
        out["status"] = "STALLED"
        monitor.raise_alert("SERVICE_STALLED", f"sin latido desde hace {out['age_seconds'] / 60:.0f} min (último estado: {doc.get('state')}). Reinicie el servicio con `paper_forward run`.")
    else:
        monitor.clear_alert("SERVICE_STALLED", "el servicio vuelve a latir")
    if ledger is not None:
        ver = ledger.verify()
        out["ledger_ok"] = bool(ver["ok"])
        if not ver["ok"]:
            monitor.raise_alert("LEDGER_CORRUPT", "; ".join(ver["problems"][:3]) or f"{ver['replay_mismatches']} discrepancias de re-cálculo en particiones selladas")
        else:
            monitor.clear_alert("LEDGER_CORRUPT", "el ledger vuelve a verificar")
    return out
