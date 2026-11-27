# Este archivo: imprime en consola sin que falle por la codificacion de Windows.
"""Salida de consola a prueba de codificaciones.

En Windows, cuando la salida no es una consola UTF-8 (cp1252 en una consola heredada, o al redirigir/canalizar la salida), ``print`` lanza ``UnicodeEncodeError`` con cualquier símbolo
que la página de códigos no tenga (⚠, ≈, ≥, →, ✓…). Un comando de supervisión no puede romperse por eso. ``make_console_safe`` deja la codificación de la consola como está y
registra un manejador de errores que sustituye SOLO los caracteres no representables por un equivalente ASCII legible (``⚠`` → ``[!]``, ``≥`` → ``>=``…); en una consola UTF-8
no cambia nada. Los archivos (informes, ledger, eventos) se escriben siempre en UTF-8 y no pasan por aquí.

Alternativa sin tocar nada: ejecutar con ``PYTHONUTF8=1`` (la guía operativa lo recomienda), que hace que Python use UTF-8 en toda la entrada/salida.
"""

from __future__ import annotations

import codecs
import sys
import unicodedata
from typing import Any

ERRORS_NAME = "mlp_console_ascii"
ASCII_EQUIVALENT = {
    "⚠": "[!]", "✓": "[ok]", "✔": "[ok]", "✗": "[x]", "✘": "[x]", "→": "->", "←": "<-", "↔": "<->", "⇒": "=>", "≥": ">=", "≤": "<=",
    "≈": "~", "≠": "!=", "−": "-", "×": "x", "·": "-", "…": "...", "—": "-", "–": "-", "«": '"', "»": '"', "“": '"', "”": '"',
    "‘": "'", "’": "'", "Δ": "delta ", "€": "EUR", "±": "+/-", "️": "",
    "\U0001f7e2": "[ok]", "\U0001f534": "[!!]", "\U0001f7e0": "[!]", "\U0001f7e1": "[!]",
}
_UTF = {"utf8", "utf8sig", "utf16", "utf16le", "utf16be", "utf32", "utf32le", "utf32be", "utf7", "cp65001"}


def ascii_equivalent(ch: str) -> str:
    """Equivalente ASCII de un carácter no representable: tabla explícita, luego la letra sin acento, y ``?`` como último recurso."""
    if ch in ASCII_EQUIVALENT:
        return ASCII_EQUIVALENT[ch]
    plain = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode("ascii")
    return plain or "?"


def _fallback(err: UnicodeError) -> tuple[str, int]:
    if not isinstance(err, UnicodeEncodeError):
        raise err
    return "".join(ascii_equivalent(ch) for ch in err.object[err.start:err.end]), err.end


codecs.register_error(ERRORS_NAME, _fallback)


def make_stream_safe(stream: Any) -> bool:
    """Hace que ``stream`` no pueda lanzar ``UnicodeEncodeError``. Devuelve ``True`` si cambió algo (``False`` si ya era UTF o no es reconfigurable, p. ej. la captura de pytest)."""
    enc = str(getattr(stream, "encoding", "") or "").lower().replace("-", "").replace("_", "")
    if not enc or enc in _UTF or getattr(stream, "errors", None) == ERRORS_NAME:
        return False
    try:
        stream.reconfigure(errors=ERRORS_NAME)
    except (AttributeError, ValueError, OSError, LookupError):
        return False
    return True


def make_console_safe() -> bool:
    """Aplica ``make_stream_safe`` a ``sys.stdout`` y ``sys.stderr``. Idempotente."""
    changed = False
    for stream in (sys.stdout, sys.stderr):
        changed = make_stream_safe(stream) or changed
    return changed
