# Este archivo: conexion de solo lectura a MetaTrader 5 para el paper forward.
"""Adaptador MT5 ESTRICTO y de SOLO LECTURA para el paper forward, más la comprobación previa (preflight).

Garantías (probadas en ``tests/test_paper_mt5.py``):

* Solo se invocan las funciones de ``READ_ONLY_API``: el proxy ``ReadOnlyMT5`` lanza ``PermissionError`` ante cualquier otra (ni órdenes, ni posiciones, ni historial de
  operaciones, ni ``symbol_select``). El adaptador nunca cambia el estado del terminal.
* El símbolo es EXACTO (``EURUSDz``): no se activa ni se sustituye por otro parecido y debe estar visible en Observación de mercado (lo añade el usuario).
* La cuenta debe ser DEMO (``NotDemoAccount`` en caso contrario). De la cuenta solo se lee el modo, el servidor y la empresa; nunca el nombre, el saldo ni el equity.
* No se piden velas anteriores a ``FORWARD_AFTER``: ni el historial de desarrollo ni el holdout se leen. Las peticiones usan ``copy_rates_range`` desde la primera vela forward.
* Una vela solo se entrega si está cerrada según ``min(reloj local, hora del último tick)``: un reloj local adelantado no puede producir velas parciales.
* La hora de servidor del broker debe ser UTC (``time_guard``): una zona horaria distinta contaminaría el ledger (sus sellos son definitivos), así que el servicio no ingiere nada mientras
  el desfase entre el último tick y el reloj local sea sospechoso.

El adaptador implementa la interfaz que usa ``paper_forward.capture_once`` (``get_quote``, ``get_closed_candles``, ``close``).
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .market import Quote
from .paper_protocol import ZERO_SPREAD_EPS_PIPS, fx_market_open

PIP = 1e-4
M15 = pd.Timedelta(minutes=15)
EXPECTED_DIGITS = 5
EXPECTED_POINT = 1e-5

# Funciones de la API de MetaTrader5 que este módulo puede invocar. Todo lo demás (order_send, order_check, positions_get, orders_get, history_*, symbol_select...) está vetado.
READ_ONLY_API = ("initialize", "shutdown", "last_error", "version", "terminal_info", "account_info", "symbol_info", "symbol_info_tick", "symbols_get", "copy_rates_range")
ALLOWED_CONSTANT_PREFIXES = ("TIMEFRAME_", "ACCOUNT_TRADE_MODE_")
TRADE_MODES = {0: "DEMO", 1: "CONTEST", 2: "REAL"}

# umbrales de la guarda horaria (segundos entre el último tick y el reloj local, con el mercado abierto)
SKEW_OK_SECONDS = 120.0
SKEW_SUSPECT_SECONDS = 1500.0
HOUR_ALIGNMENT_TOLERANCE_SECONDS = 300.0
TICK_FRESH_SECONDS = 120.0


class MT5Error(RuntimeError):
    """Error del adaptador MT5 (su texto es seguro para logs y alertas)."""


class MT5Unavailable(MT5Error):
    """El paquete o el terminal no están disponibles (no se pudo inicializar)."""


class MT5Disconnected(MT5Error):
    """El terminal no está conectado al servidor del broker, o dejó de responder."""


class MT5DataError(MT5Error):
    """El terminal devolvió datos inválidos o vacíos donde debía haberlos."""


class NotDemoAccount(MT5Error):
    """La cuenta conectada no es DEMO: este sistema nunca corre contra una cuenta real."""


class SymbolNotReady(MT5Error):
    """El símbolo no existe con ese nombre exacto, no está visible en Observación de mercado o sus especificaciones no encajan."""


class ReadOnlyMT5:
    """Proxy del módulo ``MetaTrader5`` que solo deja pasar la lista blanca de solo lectura."""

    def __init__(self, module: Any) -> None:
        object.__setattr__(self, "_module", module)

    def __getattr__(self, name: str) -> Any:
        if name in READ_ONLY_API or name.startswith(ALLOWED_CONSTANT_PREFIXES):
            return getattr(object.__getattribute__(self, "_module"), name)
        raise PermissionError(f"MT5.{name} no está permitido: el paper forward es de solo lectura (permitidos: {', '.join(READ_ONLY_API)})")

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError("el proxy de solo lectura de MT5 no admite asignaciones")


def import_mt5() -> Any:
    """Importa el paquete ``MetaTrader5`` (``None`` si no está instalado)."""
    try:
        import importlib

        return importlib.import_module("MetaTrader5")
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Utilidades puras
# ---------------------------------------------------------------------------

def account_fingerprint(login: Any, server: str, salt: str) -> str:
    """Huella corta y con sal local del par (login, servidor): permite detectar un cambio de cuenta sin guardar ni mostrar el número de cuenta."""
    return hashlib.sha256(f"{salt}|{server}|{login}".encode("utf-8")).hexdigest()[:12]


def load_or_create_salt(path: Path | str) -> str:
    p = Path(path)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    p.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(16)
    p.write_text(salt, encoding="utf-8")
    return salt


def tick_timestamp(tick: Any) -> pd.Timestamp:
    """Hora del tick: milisegundos si el terminal los entrega; la hora de servidor se interpreta como UTC (``time_guard`` comprueba que lo sea)."""
    msc = getattr(tick, "time_msc", 0)
    return pd.Timestamp(int(msc), unit="ms", tz="UTC") if msc else pd.Timestamp(int(tick.time), unit="s", tz="UTC")


def time_guard(tick_time: pd.Timestamp, local_now: pd.Timestamp, market_open: bool) -> dict[str, Any]:
    """Compara la hora del último tick (hora de servidor tomada como UTC) con el reloj local.

    ``status``: ``SKIP`` (mercado cerrado: no se puede comprobar), ``OK`` (≤ 2 min), ``WARN`` (2-25 min: feed tranquilo o reloj algo desviado) o ``SUSPECT`` (≥ 25 min con el mercado abierto):
    una zona horaria de servidor distinta de UTC, un reloj local mal puesto o un feed congelado. Con ``SUSPECT`` el servicio no ingiere nada."""
    skew = float((pd.Timestamp(tick_time) - pd.Timestamp(local_now)) / pd.Timedelta(seconds=1))
    out: dict[str, Any] = {"skew_seconds": skew, "market_open": bool(market_open), "status": "OK", "kind": "", "detail": ""}
    if not market_open:
        out.update(status="SKIP", detail="mercado cerrado: la hora de servidor no se puede comprobar hasta la apertura")
        return out
    a = abs(skew)
    hours = int(round(skew / 3600.0))
    shifted = hours != 0 and abs(skew - hours * 3600.0) <= HOUR_ALIGNMENT_TOLERANCE_SECONDS
    if a <= SKEW_OK_SECONDS:
        out["detail"] = f"último tick a {skew:+.0f} s del reloj local"
    elif a < SKEW_SUSPECT_SECONDS:
        out.update(status="WARN", kind="STALE_OR_DRIFT", detail=f"último tick a {skew:+.0f} s del reloj local (feed tranquilo o reloj desviado)")
    elif shifted:
        out.update(status="SUSPECT", kind="TIMEZONE_OR_CLOCK", detail=f"la hora del servidor difiere {hours:+d} h de UTC (zona horaria del broker distinta de UTC o reloj local mal puesto): no se ingiere nada")
    else:
        out.update(status="SUSPECT", kind="STALE_FEED" if skew < 0 else "TIMEZONE_OR_CLOCK",
                   detail=f"último tick a {skew:+.0f} s del reloj local (feed congelado, reloj local mal puesto o zona horaria del servidor): no se ingiere nada")
    return out


def _fmt_error(mt5: Any) -> str:
    try:
        return str(mt5.last_error())
    except Exception:                                                  # noqa: BLE001 - el diagnóstico nunca debe romper el flujo
        return "(sin detalle)"


def _check(id_: str, status: str, title: str, detail: str = "", fix: str = "") -> dict[str, str]:
    return {"id": id_, "status": status, "title": title, "detail": detail, "fix": fix}


# ---------------------------------------------------------------------------
# Inspección del entorno (la comparten ``preflight`` y ``StrictMT5Provider.connect``)
# ---------------------------------------------------------------------------

def inspect_environment(mt5: ReadOnlyMT5, symbol: str, now: pd.Timestamp, forward_floor: pd.Timestamp, salt: str | None = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Comprobaciones de solo lectura. Devuelve ``(checks, facts)``; ``facts`` solo contiene datos no sensibles."""
    checks: list[dict[str, str]] = []
    facts: dict[str, Any] = {"symbol": symbol}
    market_open = fx_market_open(now)
    facts["market_open_by_calendar"] = bool(market_open)

    if not mt5.initialize():
        checks.append(_check("terminal_initialize", "FAIL", "Terminal MT5 inicializable", _fmt_error(mt5),
                             "Abra el terminal MetaTrader 5, inicie sesión en la cuenta DEMO y vuelva a ejecutar el preflight."))
        return checks, facts
    checks.append(_check("terminal_initialize", "PASS", "Terminal MT5 abierto e inicializable"))

    ti = mt5.terminal_info()
    if ti is None:
        checks.append(_check("terminal_connected", "FAIL", "Terminal conectado al servidor", "terminal_info() devolvió None", "Reinicie el terminal MT5."))
        return checks, facts
    facts.update(terminal_build=int(getattr(ti, "build", 0) or 0), terminal_company=str(getattr(ti, "company", "") or "")[:60])
    if getattr(ti, "connected", False):
        checks.append(_check("terminal_connected", "PASS", "Terminal conectado al servidor del broker"))
    else:
        checks.append(_check("terminal_connected", "FAIL", "Terminal conectado al servidor del broker", "El terminal indica que no hay conexión con el servidor de trading.",
                             "Compruebe la conexión a internet y que la sesión de la cuenta demo siga abierta (indicador inferior derecho de MT5)."))
        return checks, facts

    ai = mt5.account_info()
    if ai is None:
        checks.append(_check("account_demo", "FAIL", "Cuenta DEMO", "account_info() devolvió None", "Inicie sesión en una cuenta demo en el terminal."))
        return checks, facts
    mode = int(getattr(ai, "trade_mode", -1))                           # solo modo, servidor y empresa: nunca nombre, saldo ni equity
    server, company, login = str(getattr(ai, "server", "") or "")[:60], str(getattr(ai, "company", "") or "")[:60], getattr(ai, "login", "")
    facts.update(account_type=TRADE_MODES.get(mode, f"DESCONOCIDO({mode})"), server=server, company=company, account_fingerprint=account_fingerprint(login, server, salt) if salt else None)
    del ai
    if mode == getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0):
        checks.append(_check("account_demo", "PASS", "Cuenta DEMO (PAPER)", f"servidor {server}"))
    else:
        checks.append(_check("account_demo", "FAIL", "Cuenta DEMO (PAPER)", f"la cuenta conectada es {facts['account_type']}: este sistema solo corre con cuentas DEMO y no envía órdenes.",
                             "Cambie a una cuenta demo en el terminal (Archivo → Iniciar sesión con una cuenta de trading)."))
        return checks, facts

    si = mt5.symbol_info(symbol)
    if si is None:
        near = []
        try:
            near = sorted(s.name for s in (mt5.symbols_get(f"*{symbol[:6]}*") or ()))[:8]
        except Exception:                                              # noqa: BLE001 - solo diagnóstico
            near = []
        checks.append(_check("symbol_exact", "FAIL", f"Símbolo {symbol} existe con ese nombre exacto", f"el broker no tiene {symbol}" + (f"; parecidos: {', '.join(near)}" if near else ""),
                             "Use --symbol con el nombre exacto del broker. El sistema no sustituye símbolos por otros parecidos."))
        return checks, facts
    checks.append(_check("symbol_exact", "PASS", f"Símbolo {symbol} existe con ese nombre exacto"))
    if getattr(si, "visible", False):
        checks.append(_check("symbol_visible", "PASS", "Símbolo visible en Observación de mercado"))
    else:
        checks.append(_check("symbol_visible", "FAIL", "Símbolo visible en Observación de mercado", f"{symbol} no está en Observación de mercado (el sistema no lo activa por usted).",
                             f"En MT5: Ver → Símbolos (Ctrl+U) → busque {symbol} → «Mostrar símbolo»; o clic derecho en Observación de mercado → Símbolos."))
        return checks, facts
    digits, point = int(getattr(si, "digits", -1)), float(getattr(si, "point", 0.0))
    facts.update(digits=digits, point=point, contract_size=float(getattr(si, "trade_contract_size", 0.0) or 0.0), spread_points_listed=int(getattr(si, "spread", 0) or 0))
    if digits == EXPECTED_DIGITS and abs(point - EXPECTED_POINT) < 1e-12:
        checks.append(_check("symbol_spec", "PASS", "Especificación del símbolo (5 decimales, pip = 10 puntos)"))
    else:
        checks.append(_check("symbol_spec", "FAIL", "Especificación del símbolo (5 decimales, pip = 10 puntos)", f"digits={digits}, point={point}: el modelo de costes asume pip = 0.0001 con 5 decimales.",
                             "Use un símbolo EURUSD con 5 decimales."))
        return checks, facts

    if not market_open:                                                 # con el mercado cerrado el último tick es de la semana anterior (anterior al periodo forward): no se lee
        checks.append(_check("quote_valid", "SKIP", "Quote bid/ask válido y reciente", "mercado cerrado por calendario: no se lee el último tick (pertenece al periodo anterior al forward)"))
        checks.append(_check("server_time_utc", "SKIP", "Hora del servidor = UTC y reloj local correcto", "con el mercado cerrado no se puede comprobar; el servicio lo verifica con el primer tick tras la apertura y no ingiere nada si no cuadra"))
        checks.append(_check("spread_realism", "SKIP", "Spread observado realista", "requiere mercado abierto y un tick reciente"))
    else:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or not (float(tick.bid) > 0 and float(tick.ask) >= float(tick.bid)):
            checks.append(_check("quote_valid", "FAIL", "Quote bid/ask válido y reciente", "sin tick válido con el mercado abierto", "Compruebe la conexión; reinicie el terminal si persiste."))
            checks.append(_check("server_time_utc", "SKIP", "Hora del servidor = UTC y reloj local correcto", "sin tick no se puede comprobar"))
            checks.append(_check("spread_realism", "SKIP", "Spread observado realista", "sin tick"))
        else:
            t = tick_timestamp(tick)
            spread = (float(tick.ask) - float(tick.bid)) / PIP
            guard = time_guard(t, now, market_open)
            facts.update(last_tick_utc=t.isoformat(), spread_pips_now=round(spread, 3), time_guard=guard)
            age = abs(guard["skew_seconds"])
            if age <= TICK_FRESH_SECONDS:
                checks.append(_check("quote_valid", "PASS", "Quote bid/ask válido y reciente", f"spread actual {spread:.2f} pip"))
            else:
                checks.append(_check("quote_valid", "WARN", "Quote bid/ask válido y reciente", f"el último tick tiene {age:.0f} s respecto al reloj local"))
            st = {"OK": "PASS", "WARN": "WARN", "SUSPECT": "FAIL", "SKIP": "SKIP"}[guard["status"]]
            checks.append(_check("server_time_utc", st, "Hora del servidor = UTC y reloj local correcto", guard["detail"],
                                 "" if st in ("PASS", "SKIP") else "Sincronice el reloj de Windows (Configuración → Hora e idioma → Sincronizar ahora) y use un broker cuyo servidor MT5 esté en UTC; este sistema no convierte zonas horarias."))
            if age > TICK_FRESH_SECONDS:
                checks.append(_check("spread_realism", "SKIP", "Spread observado realista", "requiere un tick reciente"))
            elif spread < ZERO_SPREAD_EPS_PIPS:
                checks.append(_check("spread_realism", "WARN", "Spread observado realista", f"spread {spread:.2f} pip ≈ 0 (típico de una demo): las observaciones de ejecución quedarán marcadas "
                                     "INFORMATIVE_ZERO_SPREAD y no servirán para promoción; el coste pre-registrado (0.8 pip + 0.7 pip de comisión) queda solo como referencia."))
            else:
                checks.append(_check("spread_realism", "PASS", "Spread observado realista", f"spread {spread:.2f} pip"))

    # velas M15 forward (nunca se piden velas anteriores a la primera vela forward)
    tf = getattr(mt5, "TIMEFRAME_M15", 15)
    start = max(forward_floor, (now - pd.Timedelta(hours=3)).floor("15min"))
    rates = None
    try:
        rates = mt5.copy_rates_range(symbol, tf, start.to_pydatetime(), now.to_pydatetime())
    except Exception as exc:                                           # noqa: BLE001
        checks.append(_check("bars_m15", "FAIL", "Velas M15 disponibles", f"{type(exc).__name__}: {exc}", "Reinicie el terminal."))
        return checks, facts
    if rates is None:
        checks.append(_check("bars_m15", "FAIL", "Velas M15 disponibles", f"copy_rates_range devolvió None: {_fmt_error(mt5)}", "Compruebe la conexión y el historial del terminal."))
    elif len(rates) == 0:
        checks.append(_check("bars_m15", "SKIP" if not market_open else "WARN", "Velas M15 forward disponibles", "sin velas forward en la ventana consultada" + (" (mercado cerrado)" if not market_open else "")))
    else:
        times = pd.to_datetime(pd.DataFrame(rates)["time"], unit="s", utc=True)
        aligned = bool(((times.dt.minute % 15 == 0) & (times.dt.second == 0)).all())          # independiente de la resolución (s/ns) que use pandas
        last_open = times.max()
        lag = (now - (last_open + M15)) / pd.Timedelta(minutes=1)
        facts.update(last_bar_open_utc=last_open.isoformat(), bars_checked=int(len(times)))
        if not aligned:
            checks.append(_check("bars_m15", "FAIL", "Velas M15 en la rejilla de 15 minutos", "hay velas fuera de la rejilla :00/:15/:30/:45", "Compruebe que el gráfico/historial sea M15."))
        elif market_open and lag > 35:
            checks.append(_check("bars_m15", "WARN", "Velas M15 recientes", f"la última vela cerrada tiene {lag:.0f} min de retraso"))
        else:
            checks.append(_check("bars_m15", "PASS", "Velas M15 en rejilla y recientes", f"última apertura {last_open:%Y-%m-%d %H:%M} UTC"))
    return checks, facts


def run_preflight(module: Any, symbol: str = "EURUSDz", now_fn: Callable[[], pd.Timestamp] | None = None, salt_path: Path | str | None = None) -> dict[str, Any]:
    """Comprobación previa de solo lectura. ``ok`` = ningún FAIL; los SKIP/WARN se explican (por ejemplo, con el mercado cerrado la hora del servidor no se puede verificar)."""
    from .paper_forward import FORWARD_AFTER

    now = pd.Timestamp(now_fn() if now_fn else pd.Timestamp.now(tz="UTC"))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    if module is None:
        checks = [_check("mt5_package", "FAIL", "Paquete MetaTrader5 instalado", "no se pudo importar MetaTrader5", "pip install MetaTrader5 (solo Windows, Python de 64 bits).")]
        facts: dict[str, Any] = {"symbol": symbol}
    else:
        mt5 = ReadOnlyMT5(module)
        salt = load_or_create_salt(salt_path) if salt_path else None
        checks, facts = inspect_environment(mt5, symbol, now, FORWARD_AFTER + M15, salt)
        checks.insert(0, _check("mt5_package", "PASS", "Paquete MetaTrader5 instalado"))
        try:
            mt5.shutdown()
        except Exception:                                              # noqa: BLE001
            pass
    fails = [c for c in checks if c["status"] == "FAIL"]
    return {"generated_utc": now.isoformat(), "symbol": symbol, "ok": not fails, "n_fail": len(fails), "n_warn": sum(1 for c in checks if c["status"] == "WARN"),
            "n_skip": sum(1 for c in checks if c["status"] == "SKIP"), "checks": checks, "facts": facts,
            "note": "preflight de solo lectura: no envía órdenes, no modifica el terminal y no lee velas anteriores al inicio del periodo forward"}


# ---------------------------------------------------------------------------
# Adaptador de datos de mercado
# ---------------------------------------------------------------------------

_TYPED = {"terminal_initialize": MT5Unavailable, "terminal_connected": MT5Disconnected, "account_demo": NotDemoAccount, "symbol_exact": SymbolNotReady, "symbol_visible": SymbolNotReady,
          "symbol_spec": SymbolNotReady}


class StrictMT5Provider:
    """Proveedor de velas M15 cerradas y quotes con las garantías del módulo (ver su docstring)."""

    def __init__(self, symbol: str, module: Any = None, now_fn: Callable[[], pd.Timestamp] | None = None, salt_path: Path | str | None = None) -> None:
        raw = module if module is not None else import_mt5()
        if raw is None:
            raise MT5Unavailable("No se pudo importar MetaTrader5: instálelo (pip install MetaTrader5) y abra el terminal.")
        self.mt5 = ReadOnlyMT5(raw)
        self.symbol = symbol
        self.now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self.salt = load_or_create_salt(salt_path) if salt_path else None
        self.facts: dict[str, Any] = {}

    # -- conexión -----------------------------------------------------------
    def _now(self) -> pd.Timestamp:
        t = pd.Timestamp(self.now_fn())
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

    def connect(self) -> dict[str, Any]:
        """Inicializa y valida el entorno; lanza el error tipado de la primera comprobación crítica que falle. Devuelve datos no sensibles de la conexión."""
        from .paper_forward import FORWARD_AFTER

        checks, facts = inspect_environment(self.mt5, self.symbol, self._now(), FORWARD_AFTER + M15, self.salt)
        for c in checks:
            if c["status"] == "FAIL" and c["id"] in _TYPED:
                raise _TYPED[c["id"]](f"{c['title']}: {c['detail'] or c['fix']}".strip())
        self.facts = facts
        return facts

    def terminal_connected(self) -> bool:
        try:
            ti = self.mt5.terminal_info()
            return bool(ti is not None and getattr(ti, "connected", False))
        except Exception:                                              # noqa: BLE001
            return False

    def reconnect(self) -> dict[str, Any]:
        try:
            self.mt5.shutdown()
        except Exception:                                              # noqa: BLE001
            pass
        return self.connect()

    def close(self) -> None:
        try:
            self.mt5.shutdown()
        except Exception:                                              # noqa: BLE001
            pass

    # -- datos --------------------------------------------------------------
    def _tick(self) -> Any:
        try:
            tick = self.mt5.symbol_info_tick(self.symbol)
        except Exception as exc:                                       # noqa: BLE001
            raise MT5Disconnected(f"symbol_info_tick falló: {type(exc).__name__}") from None
        if tick is None:
            raise (MT5Disconnected if not self.terminal_connected() else MT5DataError)(f"sin tick para {self.symbol}: {_fmt_error(self.mt5)}")
        return tick

    def tick_time(self) -> pd.Timestamp:
        return tick_timestamp(self._tick())

    def get_quote(self) -> Quote:
        tick = self._tick()
        bid, ask = float(tick.bid), float(tick.ask)
        if not (np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask >= bid):
            raise MT5DataError(f"quote inválido bid={bid} ask={ask}")
        return Quote(bid, ask, tick_timestamp(tick))

    def guard(self) -> dict[str, Any]:
        """Guarda horaria actual (ver ``time_guard``); lanza si no hay tick."""
        now = self._now()
        return time_guard(tick_timestamp(self._tick()), now, fx_market_open(now))

    def get_closed_candles(self, count: int = 2000, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Velas M15 cerradas posteriores a ``FORWARD_AFTER`` (nunca se piden anteriores). ``since``: apertura de la última vela conocida (se solapa 2 h para detectar conflictos)."""
        from .paper_forward import FORWARD_AFTER

        now = self._now()
        cutoff = min(now, tick_timestamp(self._tick()))                  # cerrada según el reloj local Y el feed del broker
        floor = FORWARD_AFTER + M15
        if since is not None:
            start = max(floor, (pd.Timestamp(since).floor("15min") - pd.Timedelta(hours=2)))
        else:
            start = max(floor, cutoff.floor("15min") - pd.Timedelta(minutes=15 * int(max(count, 1))))
        if start >= cutoff:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC"))
        tf = getattr(self.mt5, "TIMEFRAME_M15", 15)
        try:
            rates = self.mt5.copy_rates_range(self.symbol, tf, start.to_pydatetime().astimezone(timezone.utc), cutoff.to_pydatetime().astimezone(timezone.utc))
        except Exception as exc:                                       # noqa: BLE001
            raise MT5Disconnected(f"copy_rates_range falló: {type(exc).__name__}") from None
        if rates is None:
            raise (MT5Disconnected if not self.terminal_connected() else MT5DataError)(f"copy_rates_range devolvió None: {_fmt_error(self.mt5)}")
        empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC"))
        if len(rates) == 0:
            return empty
        frame = pd.DataFrame(rates)
        frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
        out = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume"})[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        out = out[~out.index.duplicated(keep="first")].sort_index()
        out = out[(out.index > FORWARD_AFTER) & (out.index + M15 <= cutoff)]          # cerradas y forward; la vela en formación nunca sale
        return out
