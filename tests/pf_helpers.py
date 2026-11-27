# Este archivo: ayudas para las pruebas del paper forward (datos de ejemplo y reloj falso).
"""Utilidades compartidas por los tests del paper forward (fase 2): datos sintéticos, reloj simulado y un módulo MetaTrader5 falso de SOLO lectura.

El módulo falso lanza ``AssertionError`` si alguien llama a una función de órdenes, posiciones o ``symbol_select``: así cualquier intento de escribir en el terminal rompe el test.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from ml_trading_pipeline import forward_engine as FE
from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline.notifications import TelegramConfig, TelegramNotifier
from ml_trading_pipeline.paper_health import HealthMonitor
from ml_trading_pipeline.paper_mt5 import StrictMT5Provider
from ml_trading_pipeline.paper_protocol import market_open_mask, write_addendum
from ml_trading_pipeline.paper_service import ServiceConfig

RULE_H1 = {"id": "H1|MOM16_mom|h16_tp1.5_sl1|F0.9", "kind": "rule", "tf": "H1", "rule": "MOM16_mom", "barrier": {"horizon": 16, "tp": 1.5, "sl": 1.0}, "gate": 0.9, "role": "test",
           "post_hoc": False, "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 300}}
RULE_H4 = {"id": "H4|MOM16_rev|h16_tp99_sl2|F0.9", "kind": "rule", "tf": "H4", "rule": "MOM16_rev", "barrier": {"horizon": 16, "tp": 99.0, "sl": 2.0}, "gate": 0.9, "role": "test",
           "post_hoc": True, "state": "RESEARCH_ONLY", "research_stats": {"conf_n": 100}}
FWD = "2026-11-09 00:00"                 # lunes posterior a FORWARD_AFTER
NOW_FAR = pd.Timestamp("2026-11-23 00:00", tz="UTC")
TOKEN, CHAT = "123456789:AAH-secret-token-xyz", "5550001234"
FORBIDDEN_API = ("order_send", "order_check", "positions_get", "orders_get", "history_orders_get", "history_deals_get", "symbol_select", "TRADE_ACTION", "place_order", "RealBroker")


def random_m15(start: str, days: float, seed: int = 0, drop: list[str] | None = None) -> pd.DataFrame:
    n = int(days * 96)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    c = 1.10 + np.cumsum(rng.normal(0, 4e-4, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0, 2e-4, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 2e-4, n))
    df = pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": rng.integers(100, 1000, n).astype(float)}, index=idx)
    return df.drop(index=pd.DatetimeIndex(drop, tz="UTC")) if drop else df


def fx_m15(start: str = FWD, days: float = 8, seed: int = 3) -> pd.DataFrame:
    """Velas M15 sintéticas SOLO dentro del calendario FX (sin fin de semana), como las entrega un terminal real."""
    df = random_m15(start, days, seed)
    return df[market_open_mask(df.index)]


def make_registry(candidates: list[dict]) -> dict:
    reg = {"schema": PF.SCHEMA, "engine_version": FE.ENGINE_VERSION, "frozen_utc": "2026-11-08T12:00:00+00:00", "forward_after": PF.FORWARD_AFTER.isoformat(), "code": PF.code_hashes(),
           "warmup": {"policy": "forward_only", "bars": {"H1": FE.warmup_bars("H1"), "H4": FE.warmup_bars("H4")}}, "candidates": candidates, "state_policy": PF.STATE_POLICY,
           "evidence_protocol": {"min_trades": PF.MIN_TRADES, "divergence": PF.DIVERGENCE_PROTOCOL}, "global_state": "ABSTAIN"}
    reg["registry_sha256"] = PF.sha256_text(PF.canonical(reg))
    return reg


def loaded_ledger(root: Any, days: float = 14, seed: int = 1, now: pd.Timestamp = NOW_FAR, candidates: list[dict] | None = None) -> tuple[PF.Ledger, dict]:
    led = PF.Ledger(root)
    PF.ingest_candles(led, random_m15(FWD, days, seed), "test", now=now)
    return led, make_registry(candidates or [RULE_H1, RULE_H4])


class Clock:
    """Reloj simulado: ``clock()`` devuelve la hora; ``clock.sleep(s)`` la avanza (se pasa como ``sleep`` del servicio)."""

    def __init__(self, start: str) -> None:
        self.now = pd.Timestamp(start, tz="UTC")

    def __call__(self) -> pd.Timestamp:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now = self.now + pd.Timedelta(seconds=float(seconds))


class FakeMT5:
    """Terminal MetaTrader5 simulado. Solo expone la API de lectura permitida; cualquier otra llamada es un error del test."""

    TIMEFRAME_M15 = 15
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_CONTEST, ACCOUNT_TRADE_MODE_REAL = 0, 1, 2

    def __init__(self, bars: pd.DataFrame, clock: Clock, *, trade_mode: int = 0, server: str = "Fake-Demo01", symbol: str = "EURUSDz", visible: bool = True, digits: int = 5,
                 point: float = 1e-5, spread_pips: float = 0.8, tick_lag_s: float = 1.0, utc_offset_hours: float = 0.0, initialize_ok: bool = True) -> None:
        self.bars, self.clock = bars, clock
        self.trade_mode, self.server, self.symbol, self.visible, self.digits, self.point = trade_mode, server, symbol, visible, digits, point
        self.spread_pips, self.tick_lag_s, self.utc_offset_hours, self.initialize_ok = spread_pips, tick_lag_s, utc_offset_hours, initialize_ok
        self.down: list[tuple[pd.Timestamp, pd.Timestamp]] = []             # ventanas sin conexión [desde, hasta)
        self.feed_stops_at: pd.Timestamp | None = None                       # a partir de aquí no se generan velas ni ticks nuevos (feed congelado)
        self.rates_stop_at: pd.Timestamp | None = None                       # el historial de velas se retrasa pero los ticks siguen llegando (datos tardíos)
        self.calls: list[str] = []
        self.rate_requests: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    # -- control ------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return not any(a <= self.clock.now < b for a, b in self.down)

    def _visible_now(self) -> pd.Timestamp:
        return min(self.clock.now, self.feed_stops_at) if self.feed_stops_at is not None else self.clock.now

    def _log(self, name: str) -> None:
        self.calls.append(name)

    # -- API de lectura -----------------------------------------------------------
    def initialize(self, *a: Any, **k: Any) -> bool:
        self._log("initialize")
        return self.initialize_ok

    def shutdown(self) -> None:
        self._log("shutdown")

    def last_error(self) -> tuple[int, str]:
        return (1, "Success") if self.connected else (-10004, "No IPC connection")

    def version(self) -> tuple[int, int, str]:
        return (500, 5000, "01 Jan 2026")

    def terminal_info(self) -> Any:
        self._log("terminal_info")
        return SimpleNamespace(connected=self.connected, build=5000, company="Fake Broker Ltd", name="Fake MT5", path="C:/Users/SECRETUSER/AppData/MT5", data_path="C:/Users/SECRETUSER/Data")

    def account_info(self) -> Any:
        self._log("account_info")
        return SimpleNamespace(login=12345678, trade_mode=self.trade_mode, server=self.server, company="Fake Broker Ltd", name="SECRET PERSON NAME", balance=98765.43, equity=98700.0, currency="USD")

    def symbol_info(self, name: str) -> Any:
        self._log("symbol_info")
        if name != self.symbol:
            return None
        return SimpleNamespace(name=name, visible=self.visible, digits=self.digits, point=self.point, trade_contract_size=100000.0, spread=int(self.spread_pips * 10))

    def symbols_get(self, group: str = "*") -> list[Any]:
        self._log("symbols_get")
        return [SimpleNamespace(name=self.symbol), SimpleNamespace(name="EURUSDm")]

    def symbol_info_tick(self, name: str) -> Any:
        self._log("symbol_info_tick")
        if name != self.symbol or not self.connected:
            return None
        vis = self._visible_now()
        t = vis - pd.Timedelta(seconds=self.tick_lag_s) + pd.Timedelta(hours=self.utc_offset_hours)
        known = self.bars[self.bars.index <= vis]
        px = float(known["Close"].iloc[-1]) if len(known) else 1.1
        bid = px - self.spread_pips * 1e-4 / 2
        return SimpleNamespace(time=int(t.timestamp()), time_msc=int(t.timestamp() * 1000), bid=bid, ask=bid + self.spread_pips * 1e-4)

    def copy_rates_range(self, name: str, timeframe: int, date_from: Any, date_to: Any) -> Any:
        self._log("copy_rates_range")
        d0, d1 = pd.Timestamp(date_from), pd.Timestamp(date_to)
        d0 = d0.tz_localize("UTC") if d0.tzinfo is None else d0.tz_convert("UTC")
        d1 = d1.tz_localize("UTC") if d1.tzinfo is None else d1.tz_convert("UTC")
        self.rate_requests.append((d0, d1))
        if name != self.symbol or not self.connected:
            return None
        vis = self._visible_now()
        if self.rates_stop_at is not None:
            vis = min(vis, self.rates_stop_at)
        b = self.bars[(self.bars.index >= d0) & (self.bars.index <= d1) & (self.bars.index <= vis)]
        rec = np.zeros(len(b), dtype=[("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"), ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")])
        shift = int(self.utc_offset_hours * 3600)
        rec["time"] = np.asarray([int(t.timestamp()) for t in b.index], dtype="int64") + shift
        rec["open"], rec["high"], rec["low"], rec["close"] = b["Open"].to_numpy(), b["High"].to_numpy(), b["Low"].to_numpy(), b["Close"].to_numpy()
        rec["tick_volume"] = b["Volume"].to_numpy().astype("uint64")
        return rec

    # -- API vetada: llamarla es un fallo del test -------------------------------------
    def _forbidden(self, name: str) -> Any:
        def boom(*a: Any, **k: Any) -> Any:
            raise AssertionError(f"el paper forward intentó llamar a MT5.{name}")
        return boom

    def __getattr__(self, name: str) -> Any:
        if name in FORBIDDEN_API or name.startswith(("order_", "position", "history_", "copy_ticks", "copy_rates_from")) or name in ("symbol_select", "positions_total", "orders_total"):
            return self._forbidden(name)
        raise AttributeError(name)


def trades_table(n: int, mean: float = 0.30, sd: float = 0.5, seed: int = 0, cid: str = "H1|test", klass: str = "VALID_FORWARD", spread: float = 0.9, r: np.ndarray | None = None,
                 start: str = "2026-11-09", step_hours: float = 8.0, slip: float = 0.2, stop_pips: float = 10.0, x15_shift: float = -0.02, x2_shift: float = -0.04) -> pd.DataFrame:
    """Tabla de operaciones sintética con el esquema que consumen ``paper_promotion`` y los informes: cadenas ×1, ×1.5 y ×2 (la ×1 lleva la ejecución observada de la clase pedida).
    Las entradas están a ``step_hours`` de distancia (por defecto 00/08/16 h UTC → sesiones ASIA/LONDON/NEWYORK)."""
    rng = np.random.default_rng(seed)
    base = np.asarray(r, dtype=float) if r is not None else rng.normal(mean, sd, n)
    n = int(base.size)
    t0 = pd.Timestamp(start, tz="UTC")
    rows = []
    for mult, shift in ((1.0, 0.0), (1.5, x15_shift), (2.0, x2_shift)):
        for i in range(n):
            entry = t0 + pd.Timedelta(hours=step_hours * i)
            row = {"trade_id": f"{cid}|x{mult:g}|{i}", "candidate_id": cid, "cost_mult": mult, "signal_bar_open": (entry - pd.Timedelta(hours=1)).isoformat(), "entry_time": entry.isoformat(),
                   "exit_time": (entry + pd.Timedelta(hours=2)).isoformat(), "r_net": float(base[i] + shift), "stop_pips": stop_pips, "r_obs_entry": np.nan, "entry_slip_vs_contract_pips": np.nan,
                   "obs_status": None, "obs_spread_pips": np.nan, "obs_candle_matches_plan": None}
            if mult == 1.0 and klass in ("VALID_FORWARD", "INFORMATIVE_ZERO_SPREAD"):
                row.update(obs_status="FILLED", obs_spread_pips=spread if klass == "VALID_FORWARD" else 0.0, obs_candle_matches_plan=True, r_obs_entry=float(base[i] - slip / stop_pips),
                           entry_slip_vs_contract_pips=slip)
            elif mult == 1.0 and klass == "EXCLUDED_NOT_EXECUTABLE":
                row.update(obs_status="NOT_EXECUTABLE")
            rows.append(row)
    return pd.DataFrame(rows)


def audit_rows(n_orders: int, n_filled: int, cid: str = "H1|test", spread: float = 0.9, mismatch: int = 0, start: str = "2026-11-09", step_hours: float = 8.0, slip: float = 0.2) -> pd.DataFrame:
    """Auditoría de ejecución sintética (EXECUTION + RECONCILED de las órdenes ejecutadas) con las columnas que usan ``execution_monitor`` y los informes."""
    t0 = pd.Timestamp(start, tz="UTC")
    rows = []
    for i in range(n_orders):
        ok = i < n_filled
        entry = t0 + pd.Timedelta(hours=step_hours * i)
        base = {"candidate_id": cid, "order_id": f"ord|{cid}|{i}", "expected_entry_time": entry.isoformat(), "spread_assumed_pips": 0.8}
        rows.append({**base, "stage": "EXECUTION", "status": "FILLED" if ok else "NOT_EXECUTABLE", "reason": "first_valid_quote_of_new_bar" if ok else "late_quote",
                     "spread_observed_pips": spread if ok else np.nan, "candle_matches_plan": (False if i < mismatch else True) if ok else None, "delay_seconds": 2.0 if ok else np.nan,
                     "bid": 1.1 if ok else None, "ask": 1.1 + spread * 1e-4 if ok else None})
        if ok:
            rows.append({**base, "stage": "RECONCILED", "status": "FILLED", "reason": "", "adverse_mid_vs_open_pips": 0.1, "entry_slippage_vs_contract_pips": slip})
    return pd.DataFrame(rows)


def sender_into(box: list[str]):
    def send(text: str) -> None:
        box.append(text)
    return send


def telegram_into(runtime: Any, box: list[str], name: str = "notifications.json", fail: list[bool] | None = None) -> TelegramNotifier:
    """Notificador ACTIVO cuyo «envío» solo añade el texto a ``box`` (jamás sale a la red). ``fail=[True]`` simula una caída de Telegram mientras el valor sea verdadero."""
    def send(text: str) -> None:
        if fail and fail[0]:
            raise RuntimeError(f"HTTP 502 al llamar a https://api.telegram.org/bot{TOKEN}/sendMessage")
        box.append(text)
    return TelegramNotifier(TelegramConfig(token=TOKEN, chat_id=CHAT, enabled=True), Path(runtime) / name, sender=send)


def add_addendum(ledger: PF.Ledger, reg: dict) -> dict:
    return write_addendum(ledger.root, reg["registry_sha256"], PF.DIVERGENCE_PROTOCOL, PF.MIN_TRADES, "2026-11-08T12:00:00+00:00")


def service_env(tmp_path: Path, start: str = "2026-11-09 10:00:30", days: float = 3, seed: int = 3, spread_pips: float = 0.8, telegram: bool = True, with_addendum: bool = True,
                candidates: list[dict] | None = None, n_boot: int = 50, bars: pd.DataFrame | None = None, **fake_kw: Any) -> SimpleNamespace:
    """Todo lo necesario para ejecutar el servicio contra un MT5 simulado: reloj, terminal falso, proveedor estricto, ledger en ``tmp_path``, registro de prueba, monitor con Telegram simulado."""
    clock = Clock(start)
    fake = FakeMT5(bars if bars is not None else random_m15(FWD, days, seed=seed), clock, spread_pips=spread_pips, **fake_kw)
    led = PF.Ledger(tmp_path / "ledger")
    reg = make_registry(candidates or [RULE_H1, RULE_H4])
    if with_addendum:
        add_addendum(led, reg)
    messages: list[str] = []
    notifier = telegram_into(led.root / "runtime", messages) if telegram else None
    monitor = HealthMonitor(led.root, led.root / "runtime", notifier, clock)
    prov = StrictMT5Provider("EURUSDz", module=fake, now_fn=clock, salt_path=led.root / "runtime" / "account_salt.txt")
    cfg = ServiceConfig(n_boot=n_boot, quote_wait_seconds=10.0)
    return SimpleNamespace(clock=clock, fake=fake, ledger=led, reg=reg, monitor=monitor, messages=messages, provider=prov, cfg=cfg, tmp=tmp_path)


def restarted(env: SimpleNamespace, start: str | None = None) -> SimpleNamespace:
    """Simula un reinicio del proceso: monitor, notificador y proveedor nuevos sobre el MISMO ledger, runtime y terminal (el estado vive en disco)."""
    if start is not None:
        env.clock.now = pd.Timestamp(start, tz="UTC")
    notifier = telegram_into(env.ledger.root / "runtime", env.messages) if env.monitor.notifier is not None else None
    monitor = HealthMonitor(env.ledger.root, env.ledger.root / "runtime", notifier, env.clock)
    prov = StrictMT5Provider("EURUSDz", module=env.fake, now_fn=env.clock, salt_path=env.ledger.root / "runtime" / "account_salt.txt")
    return SimpleNamespace(**{**vars(env), "monitor": monitor, "provider": prov})
