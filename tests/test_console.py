# Este archivo: pruebas de la salida por consola en Windows.
"""Consola de Windows (cp1252): ningún comando de supervisión puede romperse por un símbolo que la página de códigos no tiene (regresión de ``UnicodeEncodeError`` en ``health``)."""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pandas as pd
import pytest
from pf_helpers import add_addendum, service_env

from ml_trading_pipeline import console as C
from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_health as H
from ml_trading_pipeline import paper_service as S


def stream(encoding: str) -> tuple[io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding=encoding, errors="strict", newline="")


def test_a_cp1252_stream_breaks_on_symbols_until_it_is_made_safe_and_then_only_those_symbols_change():
    raw, s = stream("cp1252")
    with pytest.raises(UnicodeEncodeError):                                         # el fallo original: «⚠» no existe en cp1252
        s.write("⚠ el latido está viejo")
        s.flush()
    raw, s = stream("cp1252")
    assert C.make_stream_safe(s) is True and C.make_stream_safe(s) is False        # idempotente
    s.write("⚠ n ≥ 100 → ✓ ✗ ≈ 0 · «señal» — … ΔR − 1")
    s.flush()
    assert raw.getvalue().decode("cp1252") == "[!] n >= 100 -> [ok] [x] ~ 0 · «señal» — … delta R - 1"      # lo que cp1252 sí tiene (· « ñ » — …) no se toca


def test_an_ascii_stream_keeps_readable_text_and_utf8_or_captured_streams_are_left_alone():
    raw, s = stream("ascii")
    assert C.make_stream_safe(s) is True
    s.write("señal — éxito ≥ 50 % \U0001f7e2 中")
    s.flush()
    assert raw.getvalue().decode("ascii") == "senal - exito >= 50 % [ok] ?"          # sin acento antes que «?»; un carácter sin equivalente queda como «?»
    raw, s = stream("utf-8")
    assert C.make_stream_safe(s) is False
    s.write("⚠ ≥")
    s.flush()
    assert raw.getvalue().decode("utf-8") == "⚠ ≥"
    assert C.make_stream_safe(io.StringIO()) is False and C.make_stream_safe(object()) is False
    assert C.ascii_equivalent("⚠") == "[!]" and C.ascii_equivalent("ñ") == "n" and C.ascii_equivalent("中") == "?"


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    env = service_env(tmp_path, with_addendum=False, spread_pips=0.0)
    monkeypatch.chdir(tmp_path)
    root = env.ledger.root

    class TmpLedger(PF.Ledger):
        def __init__(self, r: Any = None) -> None:
            super().__init__(root)

    monkeypatch.setattr(PF, "Ledger", TmpLedger)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    monkeypatch.setattr(S, "import_mt5", lambda: env.fake)
    return env


def test_health_no_longer_prints_the_warning_sign_and_survives_a_cp1252_console(cli, monkeypatch):
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3), "RUNNING")       # latido viejo: la línea que imprimía «⚠»
    H.EventLog(cli.ledger.root).append("SPREAD_ZERO_DEMO", "INFO", "el spread observado es ≈ 0 → no cuenta si ≥ 50 %")
    raw, s = stream("cp1252")
    monkeypatch.setattr(sys, "stdout", s)
    assert PF.main(["health"]) == 0                                                # antes: UnicodeEncodeError
    s.flush()
    text = raw.getvalue().decode("cp1252")
    assert "AVISO: el latido está viejo" in text and "⚠" not in text and "~ 0 -> no cuenta si >= 50 %" in text and "Protocolo: adenda 1 NO ESCRITA" in text


def test_preflight_and_verify_also_print_on_a_cp1252_console(cli, monkeypatch):
    raw, s = stream("cp1252")
    monkeypatch.setattr(sys, "stdout", s)
    assert C.make_console_safe() is True                                           # lo que hace ``paper_forward.main`` al arrancar cualquier comando
    assert S.cli_preflight("EURUSDz", False, now_fn=cli.clock) == 2                # falta la adenda 1: [FALLA] con su remedio («→») y el aviso de spread «≈ 0»
    s.flush()
    text = raw.getvalue().decode("cp1252")
    assert "[FALLA] Adenda 1 del protocolo escrita" in text and "-> Ejecute" in text and "pip ~ 0" in text and "NO LISTO" in text
    add_addendum(cli.ledger, cli.reg)
    raw, s = stream("cp1252")
    monkeypatch.setattr(sys, "stdout", s)
    assert PF.main(["verify"]) == 0
    s.flush()
    rep = json.loads(raw.getvalue().decode("cp1252"))
    assert rep["ok"] is True and rep["problems"] == [] and rep["addendum"]["present"] is True and rep["addendum_2"]["present"] is False
