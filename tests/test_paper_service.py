# Este archivo: pruebas del servicio paper con un MetaTrader 5 simulado.
"""Servicio PAPER contra un MT5 simulado de solo lectura: desconexión, datos tardíos, feed congelado, zona horaria, spread cero/anómalo, duplicados, reinicios, deriva y CLI."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Callable

import pandas as pd
import pytest
from pf_helpers import CHAT, FWD, TOKEN, Clock, add_addendum, fx_m15, restarted, service_env, telegram_into

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_health as H
from ml_trading_pipeline import paper_mt5 as M
from ml_trading_pipeline import paper_protocol as PROTO
from ml_trading_pipeline import paper_service as S


def T(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def run(env: SimpleNamespace, hooks: list[tuple[pd.Timestamp, Callable[[], Any]]] | None = None, connect: bool = True, states: list[str] | None = None, **kw: Any) -> dict[str, Any]:
    """Ejecuta el servicio con el reloj simulado: ``sleep`` avanza el reloj y dispara los ``hooks`` (instante, función) que simulan cortes, congelaciones o cambios de cuenta."""
    pending = list(hooks or [])
    calls = [0]

    def sleep(seconds: float) -> None:
        calls[0] += 1
        if calls[0] > 5000:                                                                  # red de seguridad: un fallo de diseño debe romper el test, no colgarlo
            raise AssertionError("el servicio no termina: bucle sin fin con el reloj simulado")
        if states is not None:
            doc = H.Heartbeat(env.monitor.runtime).read()
            states.append(doc["state"] if doc else "?")
        env.clock.sleep(seconds)
        for item in list(pending):
            if env.clock.now >= item[0]:
                pending.remove(item)
                item[1]()

    if connect:
        env.provider.connect()
    return S.run_service(env.provider, env.ledger, env.reg, env.monitor, env.cfg, now_fn=env.clock, sleep=sleep, **kw)


def kinds(env: SimpleNamespace) -> list[str]:
    return [e["kind"] for e in H.EventLog(env.ledger.root).read()]


def texts(env: SimpleNamespace, needle: str) -> list[str]:
    return [m for m in env.messages if needle in m]


def raw(env: SimpleNamespace, table: str) -> pd.DataFrame:
    return env.ledger.read(table)


# ---------------------------------------------------------------------------
# Funcionamiento normal
# ---------------------------------------------------------------------------

def test_a_normal_run_captures_candles_and_quotes_processes_and_stops_cleanly(tmp_path):
    env = service_env(tmp_path)
    res = run(env, max_iterations=3)
    assert res["reason"] == "max_iterations" and res["cycles"] == 4 and res["process_blocked"] is None
    bars = env.ledger.bars()
    assert bars.index.is_unique and bars.index.min() == T("2026-11-09 00:00") and bars.index.max() == T("2026-11-09 10:30")
    assert bars.index.equals(pd.date_range("2026-11-09 00:00", "2026-11-09 10:30", freq="15min", tz="UTC"))
    q = env.ledger.quotes()
    assert list(q["time"]) == [T("2026-11-09 10:15:01"), T("2026-11-09 10:30:01"), T("2026-11-09 10:45:01")]                 # un quote por vela nueva, ~1 s tras el cierre
    modes = raw(env, "bars_m15")["capture_mode"].value_counts().to_dict()
    assert modes.get("live", 0) >= 4 and modes.get("backfill", 0) >= 30
    assert kinds(env) == ["SERVICE_STARTED", "SERVICE_STOPPED"] and H.EventLog(env.ledger.root).verify()["ok"]
    assert set(env.fake.calls) <= set(M.READ_ONLY_API) and "SERVICE_ERROR" not in kinds(env)
    hb = H.Heartbeat(env.monitor.runtime).read()
    assert hb["state"] == "STOPPED_CLEAN" and hb["cycles"] == 4 and hb["symbol"] == "EURUSDz"
    status = json.loads((env.ledger.root / "STATUS_LATEST.json").read_text(encoding="utf-8"))
    assert status["global_state"] == "ABSTAIN" and all(c["state"] == "RESEARCH_ONLY" and c["may_open_positions"] is False for c in status["candidates"])
    assert [("iniciado" in m, "detenido" in m) for m in env.messages] == [(True, False), (False, True)] and not any(H.contains_trade_advice(m) for m in env.messages)


def test_the_service_never_calls_order_position_or_symbol_selection_functions_over_a_long_run(tmp_path):
    env = service_env(tmp_path, bars=fx_m15(FWD, 8), start="2026-11-09 06:00:30")
    run(env, max_iterations=12)
    assert set(env.fake.calls) <= set(M.READ_ONLY_API) and not [c for c in env.fake.calls if c.startswith(("order", "position", "history", "symbol_select", "copy_ticks"))]
    assert "SERVICE_ERROR" not in kinds(env)


# ---------------------------------------------------------------------------
# Desconexión de MT5
# ---------------------------------------------------------------------------

def test_a_disconnection_is_alerted_retried_and_the_gap_is_backfilled_from_the_terminal_history(tmp_path):
    env = service_env(tmp_path)
    env.fake.down = [(T("2026-11-09 10:20"), T("2026-11-09 10:50"))]
    states: list[str] = []
    res = run(env, max_iterations=6, states=states)
    assert res["reason"] == "max_iterations"
    k = kinds(env)
    assert "MT5_DISCONNECTED" in k and k.count("MT5_RECONNECT_FAILED") >= 5 and "MT5_DISCONNECTED_RECOVERED" in k and k.index("MT5_DISCONNECTED") < k.index("MT5_DISCONNECTED_RECOVERED")
    assert len(texts(env, "MT5 desconectado")) == 2 and "recuperado" in texts(env, "MT5 desconectado")[-1]                       # un aviso al caer y otro al recuperarse, sin avisos intermedios
    assert "RECONNECTING" in states and states.count("RECONNECTING") >= 5                                                      # el latido sigue vivo durante la reconexión
    bars = env.ledger.bars()
    assert bars.index.equals(pd.date_range(bars.index.min(), bars.index.max(), freq="15min")) and bars.index.max() >= T("2026-11-09 11:00")      # el hueco se rellenó con el historial del terminal
    qt = set(env.ledger.quotes()["time"])
    assert T("2026-11-09 10:15:01") in qt and not any(T("2026-11-09 10:20") <= t < T("2026-11-09 10:50") for t in qt)                # los quotes perdidos no se inventan
    assert PF.invalidating_incidents(env.ledger) == {}                                                                          # un corte con velas recuperadas no invalida la evidencia


def test_a_terminal_that_never_comes_back_keeps_retrying_and_can_be_stopped_cleanly(tmp_path):
    env = service_env(tmp_path)
    env.fake.down = [(T("2026-11-09 10:20"), T("2026-11-10 10:00"))]
    res = run(env, hooks=[(T("2026-11-09 12:00"), lambda: H.request_stop(env.monitor.runtime))])
    assert res["reason"] == "stop_flag" and H.Heartbeat(env.monitor.runtime).read()["state"] == "STOPPED_CLEAN"
    assert len(texts(env, "MT5 desconectado")) >= 1 and "SERVICE_STOPPED" in kinds(env)
    assert len(texts(env, "MT5 desconectado")) <= 3                                                                             # recordatorios espaciados, no un aviso por reintento


# ---------------------------------------------------------------------------
# Datos tardíos, feed congelado y zona horaria
# ---------------------------------------------------------------------------

def test_late_candle_history_raises_a_data_late_alert_and_clears_when_candles_catch_up(tmp_path):
    env = service_env(tmp_path)
    env.fake.rates_stop_at = T("2026-11-09 09:50")                                                                               # el historial de velas se atasca; los ticks siguen
    res = run(env, max_iterations=4, hooks=[(T("2026-11-09 10:50"), lambda: setattr(env.fake, "rates_stop_at", None))])
    assert res["reason"] == "max_iterations"
    ev = H.EventLog(env.ledger.root).read()
    late = [e for e in ev if e["kind"] == "DATA_LATE"]
    assert len(late) == 1 and pd.Timestamp(late[0]["time_utc"]) >= T("2026-11-09 10:45") and "retraso" in late[0]["detail"]
    assert [e["kind"] for e in ev].count("DATA_LATE_RECOVERED") == 1 and len(texts(env, "Datos tardíos")) == 2
    assert env.ledger.bars().index.max() == T("2026-11-09 10:45")


def test_a_frozen_feed_is_blocked_by_the_time_guard_without_ingesting_and_recovers_with_a_backfill(tmp_path):
    env = service_env(tmp_path)
    env.fake.feed_stops_at = T("2026-11-09 10:20")
    res = run(env, max_iterations=4, hooks=[(T("2026-11-09 10:50"), lambda: setattr(env.fake, "feed_stops_at", None))])
    assert res["reason"] == "max_iterations"
    k = kinds(env)
    assert "DATA_BLOCKED_TIME_GUARD" in k and "DATA_BLOCKED_TIME_GUARD_RECOVERED" in k and k.index("DATA_BLOCKED_TIME_GUARD") < k.index("DATA_BLOCKED_TIME_GUARD_RECOVERED")
    assert "Ingestión bloqueada por la guarda horaria" in texts(env, "guarda horaria")[0]
    bars = env.ledger.bars()
    assert bars.index.equals(pd.date_range("2026-11-09 00:00", "2026-11-09 10:45", freq="15min", tz="UTC"))                       # contigua y sin la vela en formación
    q = env.ledger.quotes()
    assert q["time"].is_unique and (q["time"] == T("2026-11-09 10:19:59")).sum() == 1                                           # el mismo tick consultado muchas veces se guarda una sola vez
    assert PF.invalidating_incidents(env.ledger) == {}


def test_a_server_clock_in_another_timezone_blocks_every_ingestion(tmp_path):
    env = service_env(tmp_path, utc_offset_hours=2.0)
    env.provider.connect()
    before = len(env.fake.rate_requests)
    res = run(env, connect=False, max_iterations=2)
    assert res["reason"] == "max_iterations"
    assert raw(env, "bars_m15").empty and raw(env, "quotes").empty and len(env.fake.rate_requests) == before                    # ni una vela pedida, ni un quote guardado
    assert "DATA_BLOCKED_TIME_GUARD" in kinds(env) and any("+2 h" in m for m in env.messages)
    assert not (env.ledger.root / "STATUS_LATEST.json").exists()


def test_the_market_closed_cycle_does_not_touch_mt5_and_the_service_keeps_beating_through_the_weekend(tmp_path):
    env = service_env(tmp_path, start="2026-11-14 12:00:00", bars=fx_m15(FWD, 8))
    state = S.ServiceState(started_utc="x")
    out = S.run_cycle(env.provider, env.ledger, env.reg, env.monitor, env.cfg, env.clock, env.clock.sleep, state, poll_quotes=True)
    assert out["skipped"] == "market_closed" and env.fake.calls == [] and state.mode == "IDLE_MARKET_CLOSED"
    wd_box: list[str] = []
    wd = H.HealthMonitor(env.ledger.root, env.monitor.runtime, telegram_into(env.monitor.runtime, wd_box, name="notifications_watchdog.json"), env.clock, state_file="health_state_watchdog.json")
    seen: list[str] = []
    env.provider.connect()
    S.run_service(env.provider, env.ledger, env.reg, env.monitor, env.cfg, now_fn=env.clock, max_iterations=3,
                  sleep=lambda s: (seen.append(H.watchdog_once(wd, env.clock.now, stale_after_seconds=600)["status"]), env.clock.sleep(s))[-1])
    assert seen and set(seen) == {"OK"} and wd_box == []                                                                         # el sábado el servicio duerme pero late: el vigilante no avisa


def test_the_last_candle_of_the_week_is_not_lost_it_is_ingested_when_the_market_reopens(tmp_path):
    env = service_env(tmp_path, start="2026-11-13 22:00:02", bars=fx_m15(FWD, 8), tick_lag_s=3.0)                                # último tick de la semana a las 21:59:59
    state = S.ServiceState(started_utc="x")
    S.run_cycle(env.provider, env.ledger, env.reg, env.monitor, env.cfg, env.clock, env.clock.sleep, state, poll_quotes=True)
    assert env.ledger.bars().index.max() == T("2026-11-13 21:30")                                                               # la 21:45 cierra a las 22:00:00, después del último tick: aún no es «cerrada»
    env.clock.now = T("2026-11-15 22:15:02")
    S.run_cycle(env.provider, env.ledger, env.reg, env.monitor, env.cfg, env.clock, env.clock.sleep, state, poll_quotes=True)
    idx = env.ledger.bars().index
    assert T("2026-11-13 21:45") in idx and T("2026-11-15 22:00") in idx and not idx.duplicated().any()


# ---------------------------------------------------------------------------
# Spread
# ---------------------------------------------------------------------------

def test_a_zero_spread_demo_is_flagged_once_a_day_as_informative_and_never_as_realistic_cost(tmp_path):
    env = service_env(tmp_path, spread_pips=0.0)
    run(env, max_iterations=3)
    q = raw(env, "quotes")
    assert len(q) == 3 and (q["ask"] == q["bid"]).all()
    assert kinds(env).count("SPREAD_ZERO_DEMO") == 1 and len(texts(env, "Spread ≈ 0")) == 1
    msg = texts(env, "Spread ≈ 0")[0]
    assert "INFORMATIVE_ZERO_SPREAD" in msg and "no cuentan para promoción" in msg and "referencia" in msg and not H.contains_trade_advice(msg)


def test_a_sustained_wide_spread_alerts_after_two_cycles_and_recovers_but_a_single_spike_does_not(tmp_path):
    env = service_env(tmp_path / "sustained", spread_pips=5.0)
    run(env, max_iterations=4, hooks=[(T("2026-11-09 10:35"), lambda: setattr(env.fake, "spread_pips", 0.8))])
    k = kinds(env)
    assert k.count("SPREAD_ANOMALY") == 1 and k.count("SPREAD_ANOMALY_RECOVERED") == 1 and len(texts(env, "Spread anómalo")) == 2
    spike = service_env(tmp_path / "spike", spread_pips=0.8)
    run(spike, max_iterations=4, hooks=[(T("2026-11-09 10:20"), lambda: setattr(spike.fake, "spread_pips", 6.0)), (T("2026-11-09 10:35"), lambda: setattr(spike.fake, "spread_pips", 0.8))])
    assert "SPREAD_ANOMALY" not in kinds(spike)


def test_wide_spreads_right_after_the_weekly_open_are_not_anomalies(tmp_path):
    env = service_env(tmp_path)
    cfg, state = env.cfg, S.ServiceState(started_utc="x", last_spread_pips=6.0)
    for _ in range(4):
        S._spread_health(env.monitor, cfg, state, T("2026-11-08 22:10"), fresh=True)                                         # domingo 22:10 UTC: 10 minutos después de la apertura semanal
    assert state.spread_hits == 0 and "SPREAD_ANOMALY" not in kinds(env)
    for _ in range(2):
        S._spread_health(env.monitor, cfg, state, T("2026-11-09 10:15"), fresh=True)
    assert "SPREAD_ANOMALY" in kinds(env)
    stale = S.ServiceState(started_utc="x", last_spread_pips=9.0)
    env2 = service_env(tmp_path / "b")
    for _ in range(3):
        S._spread_health(env2.monitor, env2.cfg, stale, T("2026-11-09 10:15"), fresh=False)                                  # sin tick fresco no se juzga el spread
    assert "SPREAD_ANOMALY" not in kinds(env2)


# ---------------------------------------------------------------------------
# Reinicios, duplicados y parada
# ---------------------------------------------------------------------------

def test_a_restart_never_duplicates_candles_quotes_or_alerts_and_continues_where_it_stopped(tmp_path):
    env = service_env(tmp_path, spread_pips=0.0)
    run(env, max_iterations=2)
    n_bars, n_quotes = len(env.ledger.bars()), len(env.ledger.quotes())
    env2 = restarted(env)
    run(env2, max_iterations=2)
    bars, q = env2.ledger.bars(), env2.ledger.quotes()
    assert bars.index.is_unique and bars.index.equals(pd.date_range(bars.index.min(), bars.index.max(), freq="15min")) and len(bars) == n_bars + 2
    assert q["time"].is_unique and len(q) == n_quotes + 2
    k = kinds(env2)
    assert k.count("SERVICE_STARTED") == 2 and k.count("SERVICE_STOPPED") == 2 and k.count("SPREAD_ZERO_DEMO") == 1                  # el aviso de «spread cero» es por día: el reinicio no lo repite
    raw_bars = raw(env2, "bars_m15")
    assert not raw_bars["time"].duplicated().any() and env2.ledger.verify()["ok"] and H.EventLog(env2.ledger.root).verify()["ok"]
    assert len(env2.messages) == 5                                                                                              # 2 inicios + 2 paradas + 1 aviso de spread cero


def test_a_stale_stop_flag_does_not_kill_a_new_run_and_a_requested_stop_ends_it_between_cycles(tmp_path):
    env = service_env(tmp_path)
    H.request_stop(env.monitor.runtime)
    res = run(env, max_iterations=1)
    assert res["reason"] == "max_iterations"                                                                                    # el STOP de una ejecución anterior se descarta al arrancar
    env2 = service_env(tmp_path / "b")
    res2 = run(env2, hooks=[(T("2026-11-09 10:20"), lambda: H.request_stop(env2.monitor.runtime))])
    assert res2["reason"] == "stop_flag" and H.Heartbeat(env2.monitor.runtime).read()["state"] == "STOPPED_CLEAN" and "stop_flag" in H.EventLog(env2.ledger.root).read()[-1]["detail"]


def test_once_mode_does_a_single_recovery_capture_and_exits(tmp_path):
    env = service_env(tmp_path)
    res = run(env, once=True)
    assert res["reason"] == "once" and res["cycles"] == 1 and len(env.ledger.bars()) >= 40 and raw(env, "quotes").empty


def test_a_failing_cycle_is_logged_and_alerts_only_after_repeated_errors(tmp_path, monkeypatch):
    env = service_env(tmp_path)
    monkeypatch.setattr(PF, "process", lambda *a, **k: (_ for _ in ()).throw(ValueError("fallo simulado del cálculo")))
    env.cfg.max_consecutive_errors = 3
    res = run(env, max_iterations=4, once=False)
    k = kinds(env)
    assert res["reason"] == "max_iterations" and k.count("SERVICE_ERROR") >= 4 and len(texts(env, "Error en el ciclo")) == 1          # muchos eventos, un solo aviso
    assert not env.ledger.bars().empty and len(env.ledger.quotes()) == 4                                                         # la captura cruda (velas y un quote por vela) continúa aunque falle el procesado
    assert H.Heartbeat(env.monitor.runtime).read()["state"] == "STOPPED_CLEAN"


# ---------------------------------------------------------------------------
# Cuenta no DEMO y deriva del código congelado
# ---------------------------------------------------------------------------

def test_if_the_account_stops_being_demo_during_a_reconnection_the_service_stops_alerts_and_does_not_continue(tmp_path):
    env = service_env(tmp_path)
    env.fake.down = [(T("2026-11-09 10:20"), T("2026-11-09 10:40"))]
    with pytest.raises(M.NotDemoAccount):
        run(env, hooks=[(T("2026-11-09 10:25"), lambda: setattr(env.fake, "trade_mode", 2))])
    k = kinds(env)
    assert "NOT_DEMO_ACCOUNT" in k and k[-1] == "SERVICE_STOPPED" and "not_demo_account" in H.EventLog(env.ledger.root).read()[-1]["detail"]
    assert H.Heartbeat(env.monitor.runtime).read()["state"] == "STOPPED_CLEAN" and texts(env, "no es DEMO")
    assert not any(H.contains_trade_advice(m) for m in env.messages)


def test_a_code_drift_keeps_the_raw_capture_alive_but_stops_processing_and_invalidates_the_evidence(tmp_path):
    env = service_env(tmp_path)
    env.reg = dict(env.reg, code={**env.reg["code"], "forward_engine.py": "0" * 64})
    res = run(env, max_iterations=2)
    assert res["process_blocked"] == "CODE_DRIFT" and H.Heartbeat(env.monitor.runtime).read()["process_blocked"] == "CODE_DRIFT"
    assert len(env.ledger.bars()) >= 40 and len(env.ledger.quotes()) == 2                                                       # velas y quotes siguen entrando
    assert raw(env, "signals").empty and not (env.ledger.root / "STATUS_LATEST.json").exists()                                    # nada derivado se calcula con código distinto del congelado
    assert "CODE_DRIFT" in kinds(env) and texts(env, "Código de decisión modificado") and PF.invalidating_incidents(env.ledger).get("CODE_DRIFT", 0) >= 1


def test_an_addendum_drift_also_stops_processing_and_raises_its_own_alert(tmp_path, monkeypatch):
    env = service_env(tmp_path)
    monkeypatch.setitem(PROTO.PROMOTION_GATES, "P4_min_profit_factor", 1.0)                                                      # alguien «suaviza» una puerta después de fijar la adenda
    res = run(env, max_iterations=1)
    assert res["process_blocked"] == "ADDENDUM_DRIFT" and "ADDENDUM_DRIFT" in kinds(env) and texts(env, "Adenda del protocolo modificada")
    assert PF.invalidating_incidents(env.ledger).get("ADDENDUM_DRIFT", 0) >= 1


# ---------------------------------------------------------------------------
# Alertas de señal: neutras, con línea base e idempotentes
# ---------------------------------------------------------------------------

def test_signal_alerts_are_baselined_neutral_and_idempotent_across_restarts(tmp_path):
    clock, box = Clock("2026-11-09 12:00"), []
    mon = H.HealthMonitor(tmp_path, tmp_path / "runtime", telegram_into(tmp_path / "runtime", box), clock)
    rows = [("H1|a", "2026-11-09T08:00:00+00:00", 1, True), ("H1|a", "2026-11-09T09:00:00+00:00", 0, False), ("H4|b", "2026-11-09T08:00:00+00:00", -1, True), ("H1|a", "2026-11-09T10:00:00+00:00", 1, False)]
    frame = lambda r: pd.DataFrame(r, columns=["candidate_id", "signal_bar_open", "signal", "taken"])         # noqa: E731
    ledger = SimpleNamespace(rows=list(rows), read=lambda table: frame(ledger.rows))
    state = S.ServiceState(started_utc="x", baseline_pending=True)
    assert S._signal_alerts(mon, ledger, clock(), state) == 0 and box == [] and state.baseline_pending is False                # lo que ya existía al arrancar no se anuncia
    ledger.rows.append(("H1|a", "2026-11-09T11:00:00+00:00", -1, True))
    assert S._signal_alerts(mon, ledger, clock(), state) == 1 and len(box) == 1
    text = box[0]
    assert "H1|a" in text and "11:00" in text and not H.contains_trade_advice(text) and "no es una recomendación ni una orden" in text
    assert not re.search(r"(?<![\w-])[-+]1(?![\w-])", text) and "signal" not in text.lower()                                      # el signo de la señal (−1 / +1) nunca viaja en el mensaje
    assert S._signal_alerts(mon, ledger, clock(), state) == 0
    mon2 = H.HealthMonitor(tmp_path, tmp_path / "runtime", telegram_into(tmp_path / "runtime", box), clock)
    assert S._signal_alerts(mon2, ledger, clock(), S.ServiceState(started_utc="y")) == 0 and len(box) == 1                      # el reinicio no repite el aviso
    empty = SimpleNamespace(read=lambda table: pd.DataFrame())
    assert S._signal_alerts(mon2, empty, clock(), S.ServiceState(started_utc="z")) == 0


# ---------------------------------------------------------------------------
# Preflight completo y comprobaciones locales
# ---------------------------------------------------------------------------

def test_local_checks_say_what_is_missing_and_how_to_fix_it(tmp_path, monkeypatch):
    env = service_env(tmp_path, with_addendum=False)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    by = lambda: {c["id"]: c for c in S.local_checks(env.ledger, env={}, now=env.clock())}                                       # noqa: E731
    c = by()
    assert c["registry"]["status"] == c["code_drift"]["status"] == c["protocol_drift"]["status"] == c["ledger_integrity"]["status"] == c["holdout_sealed"]["status"] == "PASS"
    assert c["addendum"]["status"] == "FAIL" and "amend-protocol" in c["addendum"]["fix"] and c["telegram"]["status"] == "WARN" and c["single_instance"]["status"] == "PASS"
    add_addendum(env.ledger, env.reg)
    assert by()["addendum"]["status"] == "PASS"
    ok = {x["id"]: x for x in S.local_checks(env.ledger, env={"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": CHAT}, now=env.clock())}
    assert ok["telegram"]["status"] == "PASS" and TOKEN not in json.dumps(ok) and CHAT not in json.dumps(ok)
    H.Heartbeat(env.ledger.root / "runtime").write(env.clock.now - pd.Timedelta(seconds=30), "RUNNING")
    assert by()["single_instance"]["status"] == "WARN"
    H.Heartbeat(env.ledger.root / "runtime").write(env.clock.now - pd.Timedelta(seconds=30), "STOPPED_CLEAN")
    assert by()["single_instance"]["status"] == "PASS"


def test_local_checks_fail_on_a_missing_registry_code_drift_protocol_drift_and_addendum_drift(tmp_path, monkeypatch):
    env = service_env(tmp_path)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: (_ for _ in ()).throw(RuntimeError("REGISTRY.json fue modificado")))
    only = S.local_checks(env.ledger, env={}, now=env.clock())
    assert len(only) == 1 and only[0]["id"] == "registry" and only[0]["status"] == "FAIL"
    drifted = dict(env.reg, code={**env.reg["code"], "labeling.py": "1" * 64}, evidence_protocol={**env.reg["evidence_protocol"], "min_trades": 50})
    monkeypatch.setattr(PF, "load_registry", lambda path=None: drifted)
    c = {x["id"]: x for x in S.local_checks(env.ledger, env={}, now=env.clock())}
    assert c["code_drift"]["status"] == "FAIL" and "labeling.py" in c["code_drift"]["detail"] and c["protocol_drift"]["status"] == "FAIL"
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    monkeypatch.setitem(PROTO.PROMOTION_GATES, "P2_mean_r_gt", -1.0)
    c = {x["id"]: x for x in S.local_checks(env.ledger, env={}, now=env.clock())}
    assert c["addendum"]["status"] == "FAIL" and "promotion_gates" in c["addendum"]["detail"]


def test_preflight_all_combines_mt5_and_local_checks_and_formats_a_readable_verdict(tmp_path, monkeypatch):
    env = service_env(tmp_path)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    rep = S.preflight_all("EURUSDz", env.ledger, env.clock, module=env.fake, env={"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": CHAT})
    ids = {c["id"] for c in rep["checks"]}
    assert rep["ok"] and rep["n_fail"] == 0 and {"account_demo", "symbol_exact", "server_time_utc", "registry", "addendum", "telegram", "holdout_sealed"} <= ids
    text = S.format_preflight(rep)
    assert "LISTO para iniciar el servicio" in text and TOKEN not in text and "SECRET" not in text and "98765" not in text
    env2 = service_env(tmp_path / "b", with_addendum=False)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env2.reg)
    bad = S.preflight_all("EURUSDz", env2.ledger, env2.clock, module=env2.fake, env={})
    out = S.format_preflight(bad)
    assert not bad["ok"] and "NO LISTO" in out and "amend-protocol" in out and "[FALLA]" in out and "[AVISO]" in out


def test_build_monitor_reads_telegram_from_the_environment_and_the_watchdog_uses_its_own_files(tmp_path, monkeypatch):
    led = PF.Ledger(tmp_path / "ledger")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    mon = S.build_monitor(led, env_file=None)
    assert mon.notifier.active and mon.state_path.name == "health_state.json" and mon.notifier.state_path.name == "notifications.json"
    wd = S.build_monitor(led, env_file=None, watchdog=True)
    assert wd.state_path.name == "health_state_watchdog.json" and wd.notifier.state_path.name == "notifications_watchdog.json"
    assert not S.build_monitor(led, env_file=None, enabled=False).notifier.active
    assert TOKEN not in repr(mon.notifier.config) and CHAT not in repr(mon.notifier.config)


# ---------------------------------------------------------------------------
# CLI: nunca tocan el ledger real, el terminal real ni Telegram
# ---------------------------------------------------------------------------

@pytest.fixture()
def cli(tmp_path, monkeypatch):
    env = service_env(tmp_path, with_addendum=False)
    monkeypatch.chdir(tmp_path)
    root = env.ledger.root

    class TmpLedger(PF.Ledger):
        def __init__(self, r: Any = None) -> None:
            super().__init__(root)

    monkeypatch.setattr(PF, "Ledger", TmpLedger)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: env.reg)
    monkeypatch.setattr(S, "import_mt5", lambda: env.fake)
    monkeypatch.setattr(S, "build_provider", lambda symbol, ledger, module=None, now_fn=None: env.provider)
    env.calls = []
    monkeypatch.setattr(S, "run_service", lambda provider, led, reg, mon, cfg, **kw: env.calls.append(kw) or {"reason": "stub", "cycles": 0})
    return env


def test_cli_amend_protocol_writes_the_addendum_once_read_only_and_logs_it(cli, capsys):
    assert S.cli_amend_protocol() == 0
    out = json.loads(capsys.readouterr().out)
    p = cli.ledger.root / PROTO.ADDENDUM_FILE
    assert out["addendum_sha256"] == PROTO.load_addendum(cli.ledger.root)["addendum_sha256"] and out["registry_sha256"] == cli.reg["registry_sha256"] and "solo endurece" in out["note"]
    with pytest.raises(PermissionError):
        p.write_text("{}", encoding="utf-8")
    assert S.cli_amend_protocol() == 0 and "ya existe" in capsys.readouterr().out
    assert kinds(cli) == ["ADDENDUM_WRITTEN"]


def test_cli_run_refuses_to_start_without_the_addendum_and_never_builds_a_provider(cli, monkeypatch, capsys):
    monkeypatch.setattr(S, "build_provider", lambda *a, **k: pytest.fail("no se debe abrir MT5 si las comprobaciones locales fallan"))
    assert S.cli_run("EURUSDz", once=True, max_iterations=None, env_file=".env", no_telegram=True, force=False) == 2
    assert "amend-protocol" in capsys.readouterr().out and cli.calls == []


def test_cli_run_connects_read_only_and_starts_the_service_with_the_requested_options(cli, capsys):
    add_addendum(cli.ledger, cli.reg)
    assert S.cli_run("EURUSDz", once=True, max_iterations=7, env_file=".env", no_telegram=True, force=False) == 0
    out = capsys.readouterr().out
    assert "Solo lectura: no se envían órdenes" in out and "DEMO" in out and len(cli.calls) == 1 and cli.calls[0]["once"] is True and cli.calls[0]["max_iterations"] == 7 and callable(cli.calls[0]["reports"])
    assert TOKEN not in out and "SECRET" not in out and "12345678" not in out


def test_cli_run_refuses_real_accounts_and_reports_connection_failures_without_a_traceback(cli, capsys):
    add_addendum(cli.ledger, cli.reg)
    cli.fake.trade_mode = 2
    assert S.cli_run("EURUSDz", once=True, max_iterations=None, env_file=".env", no_telegram=True, force=False) == 2
    assert "NO SE INICIA" in capsys.readouterr().out and "NOT_DEMO_ACCOUNT" in kinds(cli) and cli.calls == []
    cli.fake.trade_mode = 0
    cli.fake.initialize_ok = False
    assert S.cli_run("EURUSDz", once=True, max_iterations=None, env_file=".env", no_telegram=True, force=False) == 2
    assert "preflight" in capsys.readouterr().out and cli.calls == []


def test_cli_run_blocks_a_second_instance_unless_forced(cli, capsys):
    add_addendum(cli.ledger, cli.reg)
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC"), "RUNNING")
    assert S.cli_run("EURUSDz", once=True, max_iterations=None, env_file=".env", no_telegram=True, force=False) == 2
    assert "Un único servicio" in capsys.readouterr().out and cli.calls == []
    assert S.cli_run("EURUSDz", once=True, max_iterations=None, env_file=".env", no_telegram=True, force=True) == 0 and len(cli.calls) == 1


def test_cli_run_reports_an_account_change_during_the_run_as_a_stop_not_a_crash(cli, monkeypatch, capsys):
    add_addendum(cli.ledger, cli.reg)
    monkeypatch.setattr(S, "run_service", lambda *a, **k: (_ for _ in ()).throw(M.NotDemoAccount("la cuenta cambió a REAL")))
    assert S.cli_run("EURUSDz", once=False, max_iterations=None, env_file=".env", no_telegram=True, force=False) == 2
    assert "SERVICIO DETENIDO" in capsys.readouterr().out


def test_cli_preflight_uses_the_fake_terminal_and_never_prints_credentials(cli, capsys):
    add_addendum(cli.ledger, cli.reg)
    assert S.cli_preflight("EURUSDz", as_json=False, now_fn=cli.clock) == 0
    out = capsys.readouterr().out
    assert "PREFLIGHT PAPER" in out and "LISTO" in out and "98765" not in out and "SECRET" not in out
    assert S.cli_preflight("EURUSDz", as_json=True, now_fn=cli.clock) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and any(c["id"] == "account_demo" for c in doc["checks"]) and "98765" not in json.dumps(doc)
    cli.fake.trade_mode = 2
    assert S.cli_preflight("EURUSDz", as_json=False, now_fn=cli.clock) == 2


def test_cli_stop_requests_a_clean_stop_and_confirms_it_only_when_the_heartbeat_says_so(cli, capsys):
    assert S.cli_stop(0) == 0 and H.stop_requested(cli.ledger.root / "runtime")
    assert "Parada solicitada" in capsys.readouterr().out
    assert S.cli_stop(0.3) == 1 and "Sin confirmación" in capsys.readouterr().out
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC"), "STOPPED_CLEAN")
    assert S.cli_stop(2.0) == 0 and "detenido de forma ordenada" in capsys.readouterr().out


def test_cli_health_summarises_service_alerts_ledger_and_events_and_fails_on_corruption(cli, capsys):
    assert S.cli_health() == 0
    out = capsys.readouterr().out
    assert "sin latido" in out and "Alertas activas: ninguna" in out and "Ledger: íntegro" in out and "Registro de eventos: íntegro" in out
    cli.monitor.raise_alert("DATA_LATE", "retraso de prueba")
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1), "RUNNING", cycles=9)
    assert S.cli_health() == 0
    out = capsys.readouterr().out
    assert "DATA_LATE" in out and "latido está viejo" in out and "retraso de prueba" in out
    with open(cli.ledger.root / H.EVENTS_FILE, "a", encoding="utf-8") as fh:
        fh.write("{basura\n")
    assert S.cli_health() == 1 and "PROBLEMAS" in capsys.readouterr().out


def test_cli_watchdog_exit_code_reflects_the_service_state(cli, tmp_path, capsys):
    envf = str(tmp_path / "no.env")
    assert S.cli_watchdog(False, 60.0, 600.0, envf) == 0 and json.loads(capsys.readouterr().out)["status"] == "NEVER_STARTED"
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC"), "RUNNING")
    assert S.cli_watchdog(False, 60.0, 600.0, envf) == 0
    H.Heartbeat(cli.ledger.root / "runtime").write(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2), "RUNNING")
    assert S.cli_watchdog(False, 60.0, 600.0, envf) == 1 and json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "STALLED"


def test_cli_telegram_test_refuses_when_inactive_and_sends_only_a_neutral_test_message_when_active(cli, monkeypatch, capsys):
    assert S.cli_telegram_test(".env") == 2 and "no está activo" in capsys.readouterr().out
    monkeypatch.setattr(S, "build_monitor", lambda *a, **k: cli.monitor)
    assert S.cli_telegram_test(".env") == 0
    assert len(cli.messages) == 1 and "mensaje de prueba" in cli.messages[0] and not H.contains_trade_advice(cli.messages[0])
    assert TOKEN not in capsys.readouterr().out
