# Este archivo: pruebas de la salud del servicio paper.
"""Salud operativa del PAPER forward: registro de eventos encadenado, latido, alertas HEALTH neutras e idempotentes, vigilante en otro proceso."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pf_helpers import CHAT, TOKEN, Clock, telegram_into

from ml_trading_pipeline import paper_health as H
from ml_trading_pipeline.notifications import TelegramConfig, TelegramNotifier

NOW = pd.Timestamp("2026-11-09 10:00:00", tz="UTC")


def monitor(tmp_path: Path, clock: Clock, box: list[str] | None = None, fail: list[bool] | None = None, **kw) -> H.HealthMonitor:
    notifier = telegram_into(tmp_path / "runtime", box, fail=fail) if box is not None else None
    return H.HealthMonitor(tmp_path, tmp_path / "runtime", notifier, clock, **kw)


def events_text(tmp_path: Path) -> str:
    p = tmp_path / H.EVENTS_FILE
    return p.read_text(encoding="utf-8") if p.exists() else ""


# ---------------------------------------------------------------------------
# Registro de eventos con hash encadenado
# ---------------------------------------------------------------------------

def test_event_log_chains_every_event_and_verifies(tmp_path):
    log = H.EventLog(tmp_path)
    for i in range(5):
        log.append("X", "INFO", f"e{i}", now=f"2026-11-09 10:0{i}", data={"i": i})
    recs = log.read()
    assert [r["seq"] for r in recs] == [1, 2, 3, 4, 5] and recs[0]["prev"] == "GENESIS" and all(recs[i]["prev"] == recs[i - 1]["event_sha256"] for i in range(1, 5))
    assert log.verify() == {"ok": True, "n": 5, "problems": []}


def test_event_log_detects_a_tampered_deleted_or_unreadable_event(tmp_path):
    log = H.EventLog(tmp_path)
    for i in range(4):
        log.append("X", "INFO", f"e{i}", now=NOW)
    original = log.path.read_text(encoding="utf-8").splitlines()
    log.path.write_text("\n".join([original[0], original[1].replace('"e1"', '"e1-editado"'), original[2], original[3]]) + "\n", encoding="utf-8")
    bad = log.verify()
    assert not bad["ok"] and any("hash alterado" in p for p in bad["problems"])
    log.path.write_text("\n".join([original[0], original[2], original[3]]) + "\n", encoding="utf-8")            # evento borrado
    bad = log.verify()
    assert not bad["ok"] and any("secuencia rota" in p for p in bad["problems"]) and any("cadena rota" in p for p in bad["problems"])
    log.path.write_text("\n".join(original) + "\n{esto no es json\n", encoding="utf-8")                          # línea ilegible
    assert not log.verify()["ok"] and log.read()[-1]["kind"] == "LEDGER_CORRUPT"


def test_event_log_rejects_unknown_severities_and_redacts_secrets_everywhere(tmp_path):
    log = H.EventLog(tmp_path, secrets=(TOKEN, CHAT))
    with pytest.raises(ValueError):
        log.append("X", "FATAL", "no existe")
    log.append("X", "WARNING", f"fallo con {TOKEN} y el chat {CHAT}; https://api.telegram.org/bot{TOKEN}/sendMessage", now=NOW, data={"url": f"https://api.telegram.org/bot{TOKEN}/getMe", "chat": CHAT})
    text = events_text(tmp_path)
    assert TOKEN not in text and CHAT not in text and "/bot***" in text and log.verify()["ok"]


def test_event_log_stays_valid_with_concurrent_writers(tmp_path):
    """El servicio y el vigilante escriben desde procesos distintos: el bloqueo de archivo debe mantener la cadena intacta (también en Windows)."""
    errors: list[BaseException] = []

    def worker(k: int) -> None:
        try:
            lg = H.EventLog(tmp_path)
            for i in range(12):
                lg.append("T", "INFO", f"{k}-{i}", now=NOW)
        except BaseException as exc:                                                       # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    v = H.EventLog(tmp_path).verify()
    assert v["ok"] and v["n"] == 48 and not (tmp_path / "EVENTS.lock").exists()


def test_a_stale_lock_left_by_a_crashed_process_is_taken_over(tmp_path):
    log = H.EventLog(tmp_path)
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "EVENTS.lock").write_text("", encoding="utf-8")
    old = time.time() - 120
    os.utime(tmp_path / "EVENTS.lock", (old, old))
    log.append("X", "INFO", "tras un bloqueo huérfano", now=NOW)
    assert log.verify()["n"] == 1 and not (tmp_path / "EVENTS.lock").exists()


# ---------------------------------------------------------------------------
# Latido y parada ordenada
# ---------------------------------------------------------------------------

def test_heartbeat_roundtrip_age_and_corrupt_file(tmp_path):
    hb = H.Heartbeat(tmp_path / "runtime")
    assert hb.read() is None and hb.age_seconds(NOW) is None
    hb.write(NOW, "RUNNING", cycles=3, symbol="EURUSDz")
    doc = hb.read()
    assert doc["state"] == "RUNNING" and doc["cycles"] == 3 and doc["pid"] == os.getpid() and hb.age_seconds(NOW + pd.Timedelta(minutes=5)) == pytest.approx(300.0)
    hb.path.write_text("{roto", encoding="utf-8")
    assert hb.read() is None and hb.age_seconds(NOW) is None


def test_stop_flag_lifecycle(tmp_path):
    rt = tmp_path / "runtime"
    assert not H.stop_requested(rt)
    p = H.request_stop(rt, NOW)
    assert H.stop_requested(rt) and p.name == "STOP" and "stop solicitado" in p.read_text(encoding="utf-8")
    H.clear_stop(rt)
    H.clear_stop(rt)                                                                         # idempotente
    assert not H.stop_requested(rt)


# ---------------------------------------------------------------------------
# Mensajes neutros: ninguna recomendación direccional
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("word", ["compra", "COMPRA ahora", "comprar", "venta", "vende", "buy", "SELL", "long", "short", "largo", "corto", "entrar", "entrada recomendada", "take profit", "Stop Loss"])
def test_the_advice_filter_catches_directional_language(word):
    assert H.contains_trade_advice(f"hay una señal de {word} en EURUSD")


@pytest.mark.parametrize("text", ["Señal registrada en el ledger", "MT5 desconectado", "Spread anómalo: 4.2 pip", "Datos tardíos", "H1|MOM16_mom|h16_tp1.5_sl1|F0.9 · barra 2026-11-09 10:00"])
def test_the_advice_filter_lets_operational_language_through(text):
    assert not H.contains_trade_advice(text)


@pytest.mark.parametrize("kind", sorted(H.ALERTS))
def test_every_alert_template_is_neutral_and_carries_the_state_footer(kind):
    for kw in ({}, {"recovered": True}, {"reminder": True, "since": "2026-11-09T09:00:00+00:00"}):
        text = H.format_alert(kind, "detalle operativo de prueba", NOW, **kw)
        assert not H.contains_trade_advice(text) and "PAPER · HEALTH" in text and "ABSTAIN" in text and "sin órdenes reales" in text and "2026-11-09 10:00 UTC" in text


def test_directional_text_in_a_detail_is_replaced_in_the_message_but_the_event_keeps_the_original(tmp_path):
    text = H.format_alert("SERVICE_ERROR", "señal de COMPRA en 1.1000 con take profit 1.1020", NOW)
    assert "COMPRA" not in text and "1.1000" not in text and "1.1020" not in text and "política de mensajes neutros" in text
    clock = Clock("2026-11-09 10:00")
    box: list[str] = []
    m = monitor(tmp_path, clock, box)
    m.raise_alert("SERVICE_ERROR", "señal de COMPRA en 1.1000")
    assert "COMPRA" not in box[-1] and "COMPRA" in events_text(tmp_path)


def test_a_logged_signal_never_names_a_side_a_price_a_target_or_a_stop():
    text = H.format_signal_logged("H1|MOM16_mom|h16_tp1.5_sl1|F0.9", "2026-11-09T10:00:00+00:00", NOW)
    assert not H.contains_trade_advice(text) and "no es una recomendación ni una orden" in text and "2026-11-09 10:00 UTC" in text
    assert not re.search(r"\b\d\.\d{4,5}\b", text)                                                         # ningún precio
    assert not re.search(r"\b(TP|SL|bid|ask|lado|dirección)\b", text)                                      # ni objetivo, ni stop, ni lado


# ---------------------------------------------------------------------------
# Monitor de salud
# ---------------------------------------------------------------------------

def test_an_alert_is_sent_once_reminded_after_the_cooldown_and_recovery_is_announced_once(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    m = monitor(tmp_path, clock, box)
    assert m.raise_alert("MT5_DISCONNECTED", "el terminal no responde") is True
    assert len(box) == 1 and "MT5 desconectado" in box[0] and "\N{LARGE RED CIRCLE}" in box[0]
    clock.sleep(600)
    assert m.raise_alert("MT5_DISCONNECTED", "el terminal no responde") is False and len(box) == 1             # dentro del enfriamiento
    clock.sleep(6 * 3600)
    assert m.raise_alert("MT5_DISCONNECTED", "el terminal no responde") is True and len(box) == 2 and "(sigue activa)" in box[1] and "Desde: 2026-11-09 10:00 UTC" in box[1]
    assert m.clear_alert("MT5_DISCONNECTED", "conexión recuperada") is True and len(box) == 3 and "recuperado" in box[2] and "\N{LARGE GREEN CIRCLE}" in box[2]
    assert m.clear_alert("MT5_DISCONNECTED") is False and len(box) == 3 and m.active() == {}
    kinds = [e["kind"] for e in H.EventLog(tmp_path).read()]
    assert kinds == ["MT5_DISCONNECTED", "MT5_DISCONNECTED", "MT5_DISCONNECTED_RECOVERED"] and H.EventLog(tmp_path).verify()["ok"]


def test_a_restart_does_not_repeat_an_open_alert_and_still_announces_its_recovery(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    m1 = monitor(tmp_path, clock, box)
    m1.raise_alert("DATA_LATE", "la última vela tiene 50 min")
    clock.sleep(300)
    m2 = monitor(tmp_path, clock, box)                                                                  # proceso nuevo, mismo disco
    assert "DATA_LATE" in m2.active() and m2.raise_alert("DATA_LATE", "la última vela tiene 55 min") is False and len(box) == 1
    assert m2.clear_alert("DATA_LATE", "vuelven a llegar") is True and len(box) == 2 and "recuperado" in box[1]


def test_signal_style_events_are_idempotent_by_key_across_restarts(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    m1 = monitor(tmp_path, clock, box)
    text = H.format_signal_logged("H1|c", "2026-11-09T10:00:00+00:00", clock())
    assert m1.info("SIGNAL_LOGGED", "H1|c", key="SIGNAL_LOGGED:H1|c:2026-11-09T10:00", text=text) is True
    assert m1.info("SIGNAL_LOGGED", "H1|c", key="SIGNAL_LOGGED:H1|c:2026-11-09T10:00", text=text) is False
    m2 = monitor(tmp_path, clock, box)
    assert m2.info("SIGNAL_LOGGED", "H1|c", key="SIGNAL_LOGGED:H1|c:2026-11-09T10:00", text=text) is False and len(box) == 1
    assert m2.info("SIGNAL_LOGGED", "H1|c", key="SIGNAL_LOGGED:H1|c:2026-11-09T10:15", text=text) is True and len(box) == 2


def test_first_run_flag_and_baseline_marks_emit_no_events_or_messages(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    m1 = monitor(tmp_path, clock, box)
    assert m1.first_run is True
    m1.mark_seen("SIGNAL_LOGGED:old:2026-11-09T09:00")
    assert box == [] and events_text(tmp_path) == ""
    m2 = monitor(tmp_path, clock, box)
    assert m2.first_run is False and m2.info("SIGNAL_LOGGED", "old", key="SIGNAL_LOGGED:old:2026-11-09T09:00") is False and box == []


def test_a_telegram_outage_never_breaks_the_monitor_and_pending_alerts_are_delivered_in_order_afterwards(tmp_path):
    clock, box, fail = Clock("2026-11-09 10:00"), [], [True]
    m = monitor(tmp_path, clock, box, fail=fail)
    assert m.raise_alert("MT5_DISCONNECTED", "primera") is True and box == []                           # el envío falló: nada salió, nada se propagó
    clock.sleep(60)
    assert m.raise_alert("DATA_LATE", "segunda") is True and box == []
    fail[0] = False
    clock.sleep(60)
    assert m.raise_alert("SPREAD_ANOMALY", "tercera") is True
    assert [("MT5 desconectado" in t, "Datos tardíos" in t, "Spread anómalo" in t) for t in box] == [(True, False, False), (False, True, False), (False, False, True)]
    assert len(H.EventLog(tmp_path).read()) == 3                                                         # el registro de eventos no depende de Telegram


def test_no_credential_reaches_events_state_messages_or_the_notifier_state_even_if_it_is_in_a_detail_or_a_failure(tmp_path):
    clock, box, fail = Clock("2026-11-09 10:00"), [], [True]
    m = monitor(tmp_path, clock, box, fail=fail)
    m.raise_alert("SERVICE_ERROR", f"excepción con credenciales {TOKEN} / {CHAT} en https://api.telegram.org/bot{TOKEN}/sendMessage", data={"token": TOKEN})
    fail[0] = False
    m.info("SIGNAL_LOGGED", f"detalle con {TOKEN}", key="k1")
    m.clear_alert("SERVICE_ERROR", f"resuelto; antes falló con {TOKEN}")
    blobs = [events_text(tmp_path), *(p.read_text(encoding="utf-8") for p in (tmp_path / "runtime").glob("*.json")), *box]
    assert blobs and all(TOKEN not in b and CHAT not in b for b in blobs)


def test_the_monitor_works_without_telegram_and_with_a_disabled_notifier(tmp_path):
    clock = Clock("2026-11-09 10:00")
    m = monitor(tmp_path / "a", clock)                                                                   # sin notificador
    assert m.raise_alert("MT5_DISCONNECTED", "x") is True and m.clear_alert("MT5_DISCONNECTED") is True and len(H.EventLog(tmp_path / "a").read()) == 2
    box: list[str] = []
    disabled = TelegramNotifier(TelegramConfig(token=TOKEN, chat_id=CHAT, enabled=False), tmp_path / "b" / "runtime" / "n.json", sender=lambda t: box.append(t))
    m2 = H.HealthMonitor(tmp_path / "b", tmp_path / "b" / "runtime", disabled, clock)
    assert m2.raise_alert("MT5_DISCONNECTED", "x") is True and box == [] and len(H.EventLog(tmp_path / "b").read()) == 1


# ---------------------------------------------------------------------------
# Vigilante (otro proceso)
# ---------------------------------------------------------------------------

def watchdog_monitor(tmp_path: Path, clock: Clock, box: list[str]) -> H.HealthMonitor:
    return H.HealthMonitor(tmp_path, tmp_path / "runtime", telegram_into(tmp_path / "runtime", box, name="notifications_watchdog.json"), clock, state_file="health_state_watchdog.json")


def test_watchdog_reports_never_started_without_raising_alerts(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    out = H.watchdog_once(watchdog_monitor(tmp_path, clock, box))
    assert out["status"] == "NEVER_STARTED" and box == []


def test_watchdog_alerts_when_the_service_stops_beating_and_announces_the_recovery(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    hb, wd = H.Heartbeat(tmp_path / "runtime"), watchdog_monitor(tmp_path, clock, box)
    hb.write(clock(), "RUNNING")
    clock.sleep(120)
    assert H.watchdog_once(wd, stale_after_seconds=600)["status"] == "OK" and box == []
    clock.sleep(900)                                                                                      # 17 min sin latido
    out = H.watchdog_once(wd, stale_after_seconds=600)
    assert out["status"] == "STALLED" and len(box) == 1 and "Servicio PAPER sin latido" in box[0] and "paper_forward run" in box[0]
    clock.sleep(300)
    H.watchdog_once(wd, stale_after_seconds=600)
    assert len(box) == 1                                                                                  # no insiste dentro del enfriamiento
    hb.write(clock(), "RUNNING")
    assert H.watchdog_once(wd, stale_after_seconds=600)["status"] == "OK" and len(box) == 2 and "recuperado" in box[1]


def test_watchdog_does_not_mistake_a_clean_stop_or_a_sleeping_weekend_service_for_a_failure(tmp_path):
    clock, box = Clock("2026-11-14 12:00"), []                                                            # sábado: el servicio duerme pero sigue latiendo
    hb, wd = H.Heartbeat(tmp_path / "runtime"), watchdog_monitor(tmp_path, clock, box)
    hb.write(clock(), "IDLE_MARKET_CLOSED")
    clock.sleep(240)
    out = H.watchdog_once(wd, stale_after_seconds=600)
    assert out["status"] == "OK" and out["market_open"] is False and box == []
    hb.write(clock(), "STOPPED_CLEAN")
    clock.sleep(5 * 3600)
    assert H.watchdog_once(wd, stale_after_seconds=600)["status"] == "STOPPED_CLEAN" and box == []


def test_watchdog_flags_a_corrupt_ledger_and_clears_it_when_it_verifies_again(tmp_path):
    clock, box = Clock("2026-11-09 10:00"), []
    H.Heartbeat(tmp_path / "runtime").write(clock(), "RUNNING")
    wd = watchdog_monitor(tmp_path, clock, box)
    state = {"ok": False}
    ledger = SimpleNamespace(verify=lambda: {"ok": state["ok"], "problems": [] if state["ok"] else ["partición 2026-11-09: hash distinto del sello"], "replay_mismatches": 0})
    out = H.watchdog_once(wd, ledger=ledger)
    assert out["ledger_ok"] is False and len(box) == 1 and "Ledger corrupto" in box[0] and "hash distinto del sello" in box[0]
    state["ok"] = True
    out = H.watchdog_once(wd, ledger=ledger)
    assert out["ledger_ok"] is True and len(box) == 2 and "recuperado" in box[1]


def test_service_and_watchdog_keep_separate_state_files_over_the_shared_event_log(tmp_path):
    clock, box_s, box_w = Clock("2026-11-09 10:00"), [], []
    svc = monitor(tmp_path, clock, box_s)
    wd = watchdog_monitor(tmp_path, clock, box_w)
    svc.raise_alert("DATA_LATE", "x")
    wd.raise_alert("SERVICE_STALLED", "y")
    assert (tmp_path / "runtime" / "health_state.json").exists() and (tmp_path / "runtime" / "health_state_watchdog.json").exists()
    assert set(svc.active()) == {"DATA_LATE"} and set(wd.active()) == {"SERVICE_STALLED"} and H.EventLog(tmp_path).verify() == {"ok": True, "n": 2, "problems": []}
