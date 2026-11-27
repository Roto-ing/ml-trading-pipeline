# Este archivo: pruebas de las alertas de Telegram.
import json
import logging
import urllib.error

import pandas as pd
import pytest

from ml_trading_pipeline import notifications as notif
from ml_trading_pipeline.artifacts import ModelArtifact
from ml_trading_pipeline.config import SessionConfig
from ml_trading_pipeline.live import LiveTradingSystem, main as live_main
from ml_trading_pipeline.market import MockMarketDataProvider
from ml_trading_pipeline.notifications import (
    TelegramConfig,
    TelegramError,
    TelegramNotifier,
    TelegramSender,
    format_close_message,
    format_open_message,
    redact,
)
from ml_trading_pipeline.runtime import RuntimeStore

TOKEN = "123456:SECRET-TOKEN"
CHAT = "987654321"


def _config(**overrides):
    values = {"token": TOKEN, "chat_id": CHAT, "enabled": True}
    values.update(overrides)
    return TelegramConfig(**values)


POSITION = {
    "trade_id": "abc", "entry_time": "2026-11-06T12:00:00+00:00", "direction": "LONG",
    "entry": 1.10012, "stop": 1.09912, "take_profit": 1.10162, "lots": 0.5,
}


# --- formato ---------------------------------------------------------------
def test_open_message_contains_required_fields_and_no_secrets():
    text = format_open_message(
        POSITION, symbol="EURUSD", probability=0.5123, threshold=0.502,
        spread_pips=0.6, model_version="rf_v001",
    )
    assert text.splitlines()[0].endswith("PAPER TRADE OPENED")
    assert text.startswith("\N{LARGE GREEN CIRCLE}")
    for fragment in (
        "Dirección: LONG", "Hora UTC: 2026-11-06 12:00 UTC", "Entrada: 1.10012",
        "Stop loss: 1.09912", "Take profit: 1.10162", "Lotes: 0.50",
        "Probabilidad / umbral: 0.5123 / 0.5020", "Spread: 0.6 pips", "Modelo: rf_v001",
    ):
        assert fragment in text
    assert TOKEN not in text and CHAT not in text


def test_short_uses_red_icon_and_forced_policy_is_labelled_with_inf_threshold():
    text = format_open_message(
        {**POSITION, "direction": "SHORT"}, symbol="EURUSD", probability=0.2,
        threshold=float("inf"), spread_pips=0.4, model_version="optimized_v2", forced=True,
    )
    assert text.startswith("\N{LARGE RED CIRCLE}")
    assert "0.2000 / +inf" in text
    assert "FORCED PAPER SIGNALS" in text


@pytest.mark.parametrize("pnl,icon", [(12.5, "\N{WHITE HEAVY CHECK MARK}"), (-8.0, "\N{CROSS MARK}")])
def test_close_message_reports_result_pnl_balance_equity(pnl, icon):
    text = format_close_message(
        {"direction": "LONG", "result": "TP" if pnl > 0 else "SL", "pnl": pnl, "balance": 10012.5,
         "equity": 10012.5, "exit_time": pd.Timestamp("2026-11-06T13:00:00Z")},
        symbol="EURUSD",
    )
    assert text.startswith(icon) and "PAPER TRADE CLOSED" in text
    assert f"PnL: {pnl:+,.2f} USD" in text
    assert "Balance: 10,012.50 USD" in text and "Hora UTC: 2026-11-06 13:00 UTC" in text


# --- configuración ---------------------------------------------------------
def test_config_from_env_variants():
    assert not TelegramConfig.from_env({}).configured
    full = TelegramConfig.from_env({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": CHAT})
    assert full.configured and full.enabled
    off = TelegramConfig.from_env({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": CHAT, "TELEGRAM_ENABLED": "false"})
    assert not off.enabled
    assert TOKEN not in repr(full) and CHAT not in repr(full)


def test_missing_credentials_never_crash_and_warn_once(tmp_path, caplog):
    sent = []
    notifier = TelegramNotifier(TelegramConfig(), tmp_path / "n.json", sender=sent.append)
    with caplog.at_level(logging.WARNING, logger="ml_trading_pipeline.notifications"):
        assert notifier.enqueue("OPEN:1", "x") is False
        assert notifier.enqueue("OPEN:2", "y") is False
        assert notifier.flush() == 0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "unconfigured" in warnings[0].getMessage()
    assert sent == []
    document = json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))
    assert document["status"] == "unconfigured" and document["configured"] is False


def test_env_file_loader_only_reads_telegram_keys_without_overriding(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("TELEGRAM_BOT_TOKEN=abc\nTELEGRAM_CHAT_ID=1\nOTHER=zzz\n# c\n", encoding="utf-8")
    environ = {"TELEGRAM_CHAT_ID": "keep"}
    assert notif.load_env_file(env_file, environ) is True
    assert environ == {"TELEGRAM_CHAT_ID": "keep", "TELEGRAM_BOT_TOKEN": "abc"}


# --- duplicados y persistencia -------------------------------------------
def test_event_is_sent_once_even_after_restart(tmp_path):
    sent = []
    path = tmp_path / "n.json"
    first = TelegramNotifier(_config(), path, sender=sent.append)
    assert first.notify("OPEN:t1", "hello") is True
    assert first.notify("OPEN:t1", "hello") is False

    restarted = TelegramNotifier(_config(), path, sender=sent.append)
    assert restarted.notify("OPEN:t1", "hello") is False
    assert restarted.notify("CLOSE:t1", "bye") is True
    assert sent == ["hello", "bye"]

    raw = path.read_text(encoding="utf-8")
    assert TOKEN not in raw and CHAT not in raw
    assert json.loads(raw)["status"] == "active"


# --- fallos HTTP ---------------------------------------------------------
def test_failed_send_stays_pending_is_retried_and_never_raises(tmp_path, caplog):
    calls = {"n": 0}

    def flaky(text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TelegramError(f"HTTP 502 via https://api.telegram.org/bot{TOKEN}/sendMessage")

    notifier = TelegramNotifier(_config(), tmp_path / "n.json", sender=flaky)
    with caplog.at_level(logging.ERROR):
        assert notifier.notify("OPEN:t1", "m") is True
    assert notifier.status()["status"] == "error"
    assert notifier.status()["pending_count"] == 1
    assert TOKEN not in caplog.text and TOKEN not in (tmp_path / "n.json").read_text(encoding="utf-8")

    assert notifier.flush() == 1          # reintento exitoso
    assert notifier.flush() == 0          # sin duplicado
    assert notifier.status()["status"] == "active"
    assert calls["n"] == 2


def test_message_dropped_after_max_attempts(tmp_path):
    def always_fail(text):
        raise RuntimeError("boom")

    notifier = TelegramNotifier(_config(), tmp_path / "n.json", sender=always_fail, max_attempts=2)
    notifier.notify("OPEN:t1", "m")
    notifier.flush()
    assert notifier.status()["pending_count"] == 0
    assert not notifier.was_sent("OPEN:t1")


def test_sender_http_error_is_sanitized(monkeypatch):
    def fake_urlopen(request, timeout):
        assert timeout == notif.DEFAULT_TIMEOUT_SECONDS
        raise urllib.error.URLError(f"cannot reach https://api.telegram.org/bot{TOKEN}/sendMessage")

    monkeypatch.setattr(notif.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(TelegramError) as caught:
        TelegramSender(_config())("hola")
    assert TOKEN not in str(caught.value) and CHAT not in str(caught.value)


def test_redact_removes_known_and_embedded_tokens():
    assert TOKEN not in redact(f"fail https://x/bot{TOKEN}/send", (TOKEN,))
    assert "/bot***" in redact("https://api.telegram.org/botZZZ:other/sendMessage", ())


# --- integración con el ciclo live ----------------------------------------
def _system(artifact_dir, live_candles, tmp_path, notifier, **kwargs):
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(
        provider, ModelArtifact.load(artifact_dir), store,
        session_config=SessionConfig(enabled=False), notifier=notifier, **kwargs,
    )
    return provider, store, system


def test_open_and_close_produce_exactly_one_alert_each_across_restart(artifact_dir, live_candles, tmp_path):
    live_candles = live_candles.copy()
    live_candles.iloc[4900, live_candles.columns.get_loc("High")] = 2.0  # la vela siguiente toca TP
    sent = []
    path = tmp_path / "runtime" / "notifications.json"
    notifier = TelegramNotifier(_config(), path, sender=sent.append)
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, notifier)

    assert system.run_once() is True
    assert sum("PAPER TRADE OPENED" in text for text in sent) == 1
    assert system.run_once() is False
    provider.advance()
    assert system.run_once() is True
    assert sum("PAPER TRADE CLOSED" in text for text in sent) == 1
    # threshold=0.0 vuelve a abrir en la vela siguiente: 2 aperturas distintas + 1 cierre.
    assert sum("PAPER TRADE OPENED" in text for text in sent) == 2
    assert len(sent) == 3

    # Reinicio: mismo estado en disco, nuevo notificador y nuevo sistema.
    resumed_notifier = TelegramNotifier(_config(), path, sender=sent.append)
    resumed = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store,
                                session_config=SessionConfig(enabled=False), notifier=resumed_notifier)
    assert resumed.run_once() is False
    assert len(sent) == 3


def test_reprocessing_after_crash_does_not_duplicate_ledger_or_alert(artifact_dir, live_candles, tmp_path):
    sent = []
    path = tmp_path / "runtime" / "notifications.json"
    notifier = TelegramNotifier(_config(), path, sender=sent.append)
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, notifier)
    assert system.run_once() is True
    assert len(sent) == 1

    # Simula un crash antes de guardar last_processed_candle.
    state = json.loads(store.state_path.read_text(encoding="utf-8"))
    state["last_processed_candle"] = None
    state["open_positions"] = []
    store.save_state(state)
    reprocess_notifier = TelegramNotifier(_config(), path, sender=sent.append)
    resumed = LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store,
                                session_config=SessionConfig(enabled=False), notifier=reprocess_notifier)
    assert resumed.run_once() is True

    trades = pd.read_csv(store.trades_path, dtype=str)
    assert trades.groupby(["trade_id", "status"]).size().max() == 1
    assert len(pd.read_csv(store.signals_path)) == 1
    assert len(sent) == 1


def test_telegram_failure_does_not_revert_paper_cycle(artifact_dir, live_candles, tmp_path):
    def broken(text):
        raise TelegramError("HTTP 500")

    notifier = TelegramNotifier(_config(), tmp_path / "runtime" / "notifications.json", sender=broken)
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, notifier)
    assert system.run_once() is True
    state = json.loads(store.state_path.read_text(encoding="utf-8"))
    assert state["last_processed_candle"] == live_candles.index[4899].isoformat()
    assert state["open_positions"]
    status = json.loads(store.status_path.read_text(encoding="utf-8"))
    assert status["notifications"]["status"] == "error"


def test_system_runs_without_notifier_or_credentials(artifact_dir, live_candles, tmp_path):
    notifier = TelegramNotifier(TelegramConfig(), tmp_path / "runtime" / "notifications.json")
    provider, store, system = _system(artifact_dir, live_candles, tmp_path, notifier)
    assert system.run_once() is True
    _, _, bare = _system(artifact_dir, live_candles, tmp_path / "bare", None)
    assert bare.run_once() is True


# --- política de señal ---------------------------------------------------
def _inf_artifact(artifact_dir):
    artifact = ModelArtifact.load(artifact_dir)
    artifact.threshold = float("inf")
    return artifact


def test_validated_policy_respects_infinite_threshold_and_exposes_it(artifact_dir, live_candles, tmp_path):
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    system = LiveTradingSystem(provider, _inf_artifact(artifact_dir), store, session_config=SessionConfig(enabled=False))
    assert system.run_once() is True
    signal = pd.read_csv(store.signals_path).iloc[0]
    assert signal["signal"] == "NO_TRADE" and signal["reason"] == "abstain_threshold_inf"
    assert not system.paper.open_positions
    status = json.loads(store.status_path.read_text(encoding="utf-8"))
    assert status["threshold"] == "+inf" and status["threshold_is_infinite"] is True
    log = store.log_path.read_text(encoding="utf-8")
    assert "THRESHOLD=+inf" in log and "NO_TRADE reason=abstain_threshold_inf" in log


def test_always_on_requires_confirmation(artifact_dir, live_candles, tmp_path):
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    with pytest.raises(ValueError, match="confirmacion"):
        LiveTradingSystem(provider, ModelArtifact.load(artifact_dir), store, signal_policy="always-on")
    with pytest.raises(SystemExit):
        live_main(["--mock", "--once", "--signal-policy", "always-on",
                   "--artifacts-dir", str(artifact_dir), "--runtime-dir", str(tmp_path / "x")])


def test_always_on_is_diagnostic_only_and_never_opens_positions(artifact_dir, live_candles, tmp_path):
    """always-on ya no fuerza operaciones: produce señales DIAGNÓSTICAS, jamás una posición."""
    sent = []
    notifier = TelegramNotifier(_config(), tmp_path / "runtime" / "notifications.json", sender=sent.append)
    provider = MockMarketDataProvider(live_candles, visible_count=4900)
    store = RuntimeStore(tmp_path / "runtime", 10_000.0)
    artifact = _inf_artifact(artifact_dir)
    system = LiveTradingSystem(
        provider, artifact, store, session_config=SessionConfig(enabled=False),
        signal_policy="always-on", forced_paper_confirmed=True, notifier=notifier,
    )
    for _ in range(12):
        system.run_once()
        provider.advance()
    signals = pd.read_csv(store.signals_path)
    assert (signals["signal"] == "NO_TRADE").all()
    assert (signals["strategy_status"] == "ABSTAIN").all()
    assert signals["diagnostic_signal"].isin(["LONG", "SHORT"]).any()  # hay diagnóstico, no operación
    status = json.loads(store.status_path.read_text(encoding="utf-8"))
    assert status["forced_paper_signals"] is False and status["may_trade"] is False
    assert status["strategy_status"] == "ABSTAIN" and status["diagnostic_only_policy"] is True
    assert artifact.threshold == float("inf")  # el artefacto jamas se modifica
    assert not system.paper.open_positions
    assert not any("OPEN" in message for message in sent)
