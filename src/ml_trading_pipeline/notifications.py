# Este archivo: manda alertas por Telegram si hay credenciales (si no, no hace nada).
"""Notificaciones Telegram para el sistema paper; sin secretos en código ni en disco.

Diseño:
  * Las credenciales llegan solo por variables de entorno (``TELEGRAM_BOT_TOKEN``,
    ``TELEGRAM_CHAT_ID``, opcional ``TELEGRAM_ENABLED``).
  * Cada evento tiene una clave determinística (``OPEN:<trade_id>``,
    ``CLOSE:<trade_id>``...). Las claves enviadas y los envíos pendientes se
    persisten en ``<runtime>/notifications.json`` (nunca el token ni el chat id),
    así un reinicio no repite alertas.
  * Un fallo de red o de la API de Telegram jamás se propaga al ciclo de
    trading: se registra (con secretos redactados) y el mensaje queda pendiente
    para reintentarse en el siguiente ciclo, con un máximo de intentos.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

LOGGER = logging.getLogger("ml_trading_pipeline.notifications")

CHANNEL = "telegram"
TELEGRAM_API = "https://api.telegram.org"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_ATTEMPTS = 5
MAX_SENT_KEYS = 1000
ENV_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_ENABLED")

# Estados que consume el dashboard.
STATUS_DISABLED = "disabled"
STATUS_UNCONFIGURED = "unconfigured"
STATUS_ACTIVE = "active"
STATUS_ERROR = "error"

_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}


class TelegramError(RuntimeError):
    """Fallo de envío ya sanitizado; su texto es seguro para logs y disco."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
def load_env_file(path: str | Path = ".env", environ: dict[str, str] | None = None) -> bool:
    """Carga solo claves ``TELEGRAM_*`` desde un ``.env`` sin pisar el entorno real."""
    target = os.environ if environ is None else environ
    file_path = Path(path)
    if not file_path.is_file():
        return False
    try:
        lines = file_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        if key in ENV_KEYS and value and not target.get(key):
            target[key] = value
    return True


@dataclass(frozen=True)
class TelegramConfig:
    token: str = ""
    chat_id: str = ""
    enabled: bool = True
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "TelegramConfig":
        env = os.environ if environ is None else environ
        flag = env.get("TELEGRAM_ENABLED", "").strip().lower()
        # Sin flag: activo si hay credenciales. ``false`` desactiva el canal.
        enabled = False if flag in _FALSE else True
        return cls(
            token=env.get("TELEGRAM_BOT_TOKEN", "").strip(),
            chat_id=env.get("TELEGRAM_CHAT_ID", "").strip(),
            enabled=enabled,
        )

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def secrets(self) -> tuple[str, ...]:
        return tuple(value for value in (self.token, self.chat_id) if value)

    def __repr__(self) -> str:  # nunca exponer valores
        return f"TelegramConfig(enabled={self.enabled}, configured={self.configured})"


def redact(text: object, secrets: tuple[str, ...]) -> str:
    """Elimina token/chat id de cualquier texto antes de loguearlo o guardarlo."""
    result = str(text)
    for secret in secrets:
        if secret:
            result = result.replace(secret, "***")
    # El token viaja en la ruta ``/bot<token>/``; cubre cualquier valor aunque
    # no coincida con el secreto configurado (por ejemplo, URL-encoded).
    return re.sub(r"/bot[^/\s\"']+", "/bot***", result)


# ---------------------------------------------------------------------------
# Formato de mensajes
# ---------------------------------------------------------------------------
GREEN = "\N{LARGE GREEN CIRCLE}"
RED = "\N{LARGE RED CIRCLE}"
CHECK = "\N{WHITE HEAVY CHECK MARK}"
CROSS = "\N{CROSS MARK}"
FORCED_LABEL = "FORCED PAPER SIGNALS"


def _utc_text(value: Any) -> str:
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return "-" if pd.isna(stamp) else stamp.strftime("%Y-%m-%d %H:%M UTC")


def _price(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:.5f}" if math.isfinite(number) else "-"


def _number(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:,.{digits}f}" if math.isfinite(number) else "-"


def format_threshold(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if math.isinf(number):
        return "+inf" if number > 0 else "-inf"
    return f"{number:.4f}"


def format_open_message(
    position: Mapping[str, Any],
    *,
    symbol: str,
    probability: float | None,
    threshold: float,
    spread_pips: float | None,
    model_version: str,
    forced: bool = False,
) -> str:
    direction = str(position.get("direction", "")).upper()
    icon = GREEN if direction == "LONG" else RED
    probability_text = "-" if probability is None else f"{float(probability):.4f}"
    lines = [
        f"{icon} PAPER TRADE OPENED",
        f"Símbolo: {symbol}",
        f"Dirección: {direction}",
        f"Hora UTC: {_utc_text(position.get('entry_time'))}",
        f"Entrada: {_price(position.get('entry'))}",
        f"Stop loss: {_price(position.get('stop'))}",
        f"Take profit: {_price(position.get('take_profit'))}",
        f"Lotes: {_number(position.get('lots'))}",
        f"Probabilidad / umbral: {probability_text} / {format_threshold(threshold)}",
        f"Spread: {_number(spread_pips, 1)} pips",
        f"Modelo: {model_version}",
    ]
    if forced:
        lines.append(f"Política: {FORCED_LABEL} (no es un edge validado)")
    return "\n".join(lines)


def format_close_message(trade: Mapping[str, Any], *, symbol: str, forced: bool = False) -> str:
    try:
        pnl = float(trade.get("pnl"))
    except (TypeError, ValueError):
        pnl = float("nan")
    icon = CHECK if math.isfinite(pnl) and pnl > 0 else CROSS
    pnl_text = f"{pnl:+,.2f} USD" if math.isfinite(pnl) else "-"
    lines = [
        f"{icon} PAPER TRADE CLOSED",
        f"Símbolo: {symbol}",
        f"Dirección: {str(trade.get('direction', '')).upper()}",
        f"Resultado: {trade.get('result', '-')}",
        f"PnL: {pnl_text}",
        f"Balance: {_number(trade.get('balance'))} USD",
        f"Equity: {_number(trade.get('equity'))} USD",
        f"Hora UTC: {_utc_text(trade.get('exit_time'))}",
    ]
    if forced:
        lines.append(f"Política: {FORCED_LABEL}")
    return "\n".join(lines)


def format_lifecycle_message(title: str, details: Mapping[str, Any]) -> str:
    lines = [title] + [f"{key}: {value}" for key, value in details.items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Transporte
# ---------------------------------------------------------------------------
class TelegramSender:
    """Cliente mínimo de ``sendMessage`` sobre HTTPS con la biblioteca estándar."""

    def __init__(self, config: TelegramConfig):
        self.config = config

    def __call__(self, text: str) -> None:
        url = f"{TELEGRAM_API}/bot{self.config.token}/sendMessage"
        payload = urllib.parse.urlencode(
            {"chat_id": self.config.chat_id, "text": text, "disable_web_page_preview": "true"}
        ).encode("utf-8")
        request = urllib.request.Request(url, data=payload, method="POST")
        secrets = self.config.secrets()
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:  # noqa: S310
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("description", "")
            except Exception:  # noqa: BLE001 - el cuerpo de error es opcional
                detail = ""
            raise TelegramError(redact(f"HTTP {exc.code} {detail}".strip(), secrets)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise TelegramError(redact(f"network error: {type(exc).__name__} {reason}", secrets)) from None
        try:
            ok = bool(json.loads(body.decode("utf-8")).get("ok"))
        except (ValueError, UnicodeDecodeError, AttributeError):
            ok = False
        if not ok:
            raise TelegramError("Telegram respondió sin ok=true")


# ---------------------------------------------------------------------------
# Notificador con idempotencia persistente
# ---------------------------------------------------------------------------
class TelegramNotifier:
    """Cola idempotente: ``enqueue`` registra el evento y ``flush`` intenta enviarlo."""

    def __init__(
        self,
        config: TelegramConfig,
        state_path: str | Path,
        sender: Callable[[str], None] | None = None,
        logger: logging.Logger | None = None,
        max_attempts: int = MAX_ATTEMPTS,
    ):
        self.config = config
        self.state_path = Path(state_path)
        self.sender = sender or TelegramSender(config)
        self.logger = logger or LOGGER
        self.max_attempts = max_attempts
        self._warned = False
        self._state = self._load()
        self._write()

    # -- estado -----------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.config.enabled and self.config.configured

    def status_label(self) -> str:
        if not self.config.enabled:
            return STATUS_DISABLED
        if not self.config.configured:
            return STATUS_UNCONFIGURED
        return STATUS_ERROR if self._state.get("last_error") else STATUS_ACTIVE

    def _load(self) -> dict[str, Any]:
        state: dict[str, Any] = {"sent": [], "pending": {}, "sent_count": 0}
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update({k: loaded[k] for k in loaded if k in (
                    "sent", "pending", "sent_count", "last_sent_utc", "last_error", "last_error_utc")})
        except (OSError, ValueError):
            pass
        if not isinstance(state["sent"], list):
            state["sent"] = []
        if not isinstance(state["pending"], dict):
            state["pending"] = {}
        return state

    def _write(self) -> None:
        document = {
            "channel": CHANNEL,
            "status": self.status_label(),
            "enabled": self.config.enabled,
            "configured": self.config.configured,
            "updated_utc": _utc_now(),
            "pending_count": len(self._state["pending"]),
            **{k: v for k, v in self._state.items() if v not in (None, "")},
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(self.state_path)
        except OSError as exc:
            self.logger.warning("No se pudo persistir notifications.json: %s", exc)

    def status(self) -> dict[str, Any]:
        """Resumen sin datos sensibles para ``status.json`` y el dashboard."""
        return {
            "channel": CHANNEL,
            "status": self.status_label(),
            "enabled": self.config.enabled,
            "configured": self.config.configured,
            "last_sent_utc": self._state.get("last_sent_utc"),
            "last_error": self._state.get("last_error"),
            "last_error_utc": self._state.get("last_error_utc"),
            "pending_count": len(self._state["pending"]),
        }

    def set_logger(self, logger: logging.Logger) -> None:
        self.logger = logger

    def announce_configuration(self) -> None:
        """Registra una sola vez el estado de configuración, sin valores sensibles."""
        if self._warned:
            return
        self._warned = True
        if not self.config.enabled:
            self.logger.info("NOTIFICATIONS channel=telegram status=disabled (TELEGRAM_ENABLED=false)")
        elif not self.config.configured:
            self.logger.warning(
                "NOTIFICATIONS channel=telegram status=unconfigured: define TELEGRAM_BOT_TOKEN y "
                "TELEGRAM_CHAT_ID para recibir alertas; el sistema continua sin notificaciones."
            )
        else:
            self.logger.info("NOTIFICATIONS channel=telegram status=active")
        self._write()

    # -- API --------------------------------------------------------------
    def was_sent(self, key: str) -> bool:
        return key in self._state["sent"]

    def enqueue(self, key: str, text: str) -> bool:
        """Registra el evento una sola vez. Devuelve ``True`` si quedó pendiente."""
        if not self.active:
            self.announce_configuration()
            return False
        if self.was_sent(key) or key in self._state["pending"]:
            return False
        self._state["pending"][key] = {"text": text, "attempts": 0, "created_utc": _utc_now()}
        self._write()
        return True

    def flush(self) -> int:
        """Envía pendientes en orden. Nunca lanza; devuelve cuántos se enviaron."""
        if not self.active or not self._state["pending"]:
            return 0
        sent_now = 0
        try:
            for key in list(self._state["pending"]):
                item = self._state["pending"][key]
                try:
                    self.sender(item["text"])
                except Exception as exc:  # noqa: BLE001 - Telegram nunca debe afectar el ciclo
                    message = redact(exc, self.config.secrets())[:200]
                    item["attempts"] = int(item.get("attempts", 0)) + 1
                    self._state["last_error"] = message
                    self._state["last_error_utc"] = _utc_now()
                    self.logger.error(
                        "NOTIFICATION FAILED key=%s attempt=%d/%d error=%s",
                        key, item["attempts"], self.max_attempts, message,
                    )
                    if item["attempts"] >= self.max_attempts:
                        del self._state["pending"][key]
                        self.logger.error("NOTIFICATION DROPPED key=%s tras %d intentos", key, self.max_attempts)
                    break  # preserva el orden y no multiplica timeouts en una caida de red
                else:
                    del self._state["pending"][key]
                    self._state["sent"].append(key)
                    self._state["sent"] = self._state["sent"][-MAX_SENT_KEYS:]
                    self._state["sent_count"] = int(self._state.get("sent_count", 0)) + 1
                    self._state["last_sent_utc"] = _utc_now()
                    self._state.pop("last_error", None)
                    self._state.pop("last_error_utc", None)
                    sent_now += 1
                    self.logger.info("NOTIFICATION SENT key=%s", key)
        finally:
            self._write()
        return sent_now

    def notify(self, key: str, text: str) -> bool:
        queued = self.enqueue(key, text)
        self.flush()
        return queued


def build_notifier(
    runtime_dir: str | Path,
    environ: Mapping[str, str] | None = None,
    sender: Callable[[str], None] | None = None,
) -> TelegramNotifier:
    """Crea el notificador desde el entorno; funciona aunque falten credenciales."""
    return TelegramNotifier(
        TelegramConfig.from_env(environ),
        Path(runtime_dir) / "notifications.json",
        sender=sender,
    )
