# Este archivo: pruebas de la conexion de solo lectura a MetaTrader 5.
"""Adaptador MT5 estricto de solo lectura y preflight: lista blanca de la API, cuenta DEMO, símbolo exacto y visible, solo velas forward, velas cerradas con el reloj más lento, guarda horaria."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest
from pf_helpers import FORBIDDEN_API, FWD, Clock, FakeMT5, random_m15

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_mt5 as M

SRC = Path(M.__file__).parent
NEW_MODULES = ("paper_mt5.py", "paper_health.py", "paper_service.py", "paper_reports.py", "paper_protocol.py", "paper_promotion.py")
OPEN_MONDAY = "2026-11-09 10:00:30"


def make(start: str = OPEN_MONDAY, days: float = 3, **kw):
    clock = Clock(start)
    return clock, FakeMT5(random_m15(FWD, days, seed=3), clock, **kw)


def provider(fake: FakeMT5, clock: Clock, tmp_path: Path | None = None, **kw) -> M.StrictMT5Provider:
    return M.StrictMT5Provider("EURUSDz", module=fake, now_fn=kw.pop("now_fn", clock), salt_path=(tmp_path / "salt.txt") if tmp_path else None)


def code_of(path: Path) -> str:
    """Código sin docstrings ni comentarios (``ast.unparse`` descarta los comentarios)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# ---------------------------------------------------------------------------
# Solo lectura
# ---------------------------------------------------------------------------

def test_proxy_blocks_everything_outside_the_read_only_allowlist():
    clock, fake = make()
    p = M.ReadOnlyMT5(fake)
    for name in ("order_send", "order_check", "positions_get", "orders_get", "symbol_select", "history_deals_get", "copy_ticks_range", "copy_rates_from_pos", "market_book_add"):
        with pytest.raises(PermissionError):
            getattr(p, name)
    with pytest.raises(PermissionError):
        p.initialize = lambda: True                                                       # type: ignore[method-assign]
    assert p.initialize() is True and p.TIMEFRAME_M15 == 15 and p.ACCOUNT_TRADE_MODE_DEMO == 0
    assert fake.calls == ["initialize"]


def test_the_new_modules_never_contain_order_position_or_symbol_selection_code():
    for name in NEW_MODULES:
        code = code_of(SRC / name)
        for bad in FORBIDDEN_API + ("mt5.Buy", "mt5.Sell", 'mode="real"', "mode='real'", "--mode"):
            assert bad not in code, (name, bad)


def test_every_mt5_attribute_used_by_the_adapter_is_in_the_allowlist():
    tree = ast.parse((SRC / "paper_mt5.py").read_text(encoding="utf-8"))
    is_mt5 = lambda n: (isinstance(n, ast.Name) and n.id == "mt5") or (isinstance(n, ast.Attribute) and n.attr == "mt5")          # noqa: E731
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and is_mt5(node.value):
            used.add(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2 and is_mt5(node.args[0]) and isinstance(node.args[1], ast.Constant):
            used.add(node.args[1].value)
    assert {"initialize", "terminal_info", "account_info", "symbol_info", "symbol_info_tick", "copy_rates_range"} <= used
    assert all(u in M.READ_ONLY_API or u.startswith(M.ALLOWED_CONSTANT_PREFIXES) for u in used), sorted(used - set(M.READ_ONLY_API))


def test_a_full_connect_and_capture_calls_only_allowlisted_functions(tmp_path):
    clock, fake = make()
    prov = provider(fake, clock, tmp_path)
    prov.connect()
    prov.get_quote()
    prov.get_closed_candles(200)
    prov.guard()
    prov.close()
    assert set(fake.calls) <= set(M.READ_ONLY_API) and {"copy_rates_range", "symbol_info_tick"} <= set(fake.calls)


# ---------------------------------------------------------------------------
# Cuenta, símbolo, especificación
# ---------------------------------------------------------------------------

def test_connect_returns_only_non_sensitive_facts_and_never_exposes_name_balance_or_paths(tmp_path):
    clock, fake = make()
    facts = provider(fake, clock, tmp_path).connect()
    blob = json.dumps(facts, default=str)
    for secret in ("SECRET PERSON NAME", "98765", "98700", "SECRETUSER", "12345678", "C:/Users"):
        assert secret not in blob
    assert facts["account_type"] == "DEMO" and facts["server"] == "Fake-Demo01" and len(facts["account_fingerprint"]) == 12 and facts["digits"] == 5


@pytest.mark.parametrize("mode", [1, 2])
def test_contest_and_real_accounts_are_refused(mode):
    clock, fake = make(trade_mode=mode)
    with pytest.raises(M.NotDemoAccount, match="DEMO"):
        provider(fake, clock).connect()


def test_symbol_must_match_exactly_be_visible_and_is_never_selected_or_substituted():
    clock, fake = make(symbol="EURUSDm")                                                   # el broker solo tiene EURUSDm: no se sustituye EURUSDz por un parecido
    with pytest.raises(M.SymbolNotReady, match="EURUSDz"):
        provider(fake, clock).connect()
    clock, fake = make(visible=False)
    with pytest.raises(M.SymbolNotReady, match="Observación de mercado"):
        provider(fake, clock).connect()
    assert "symbol_select" not in fake.calls                                                # jamás se activa el símbolo en nombre del usuario


def test_symbol_specification_must_match_the_cost_model():
    clock, fake = make(digits=3, point=1e-3)
    with pytest.raises(M.SymbolNotReady, match="Especificación"):
        provider(fake, clock).connect()


def test_a_terminal_without_server_connection_is_reported_and_data_calls_raise_typed_errors():
    clock, fake = make()
    fake.down = [(pd.Timestamp("2026-11-09 09:00", tz="UTC"), pd.Timestamp("2026-11-09 11:00", tz="UTC"))]
    with pytest.raises(M.MT5Disconnected):
        provider(fake, clock).connect()
    fake.down = []
    prov = provider(fake, clock)
    prov.connect()
    fake.down = [(pd.Timestamp("2026-11-09 09:00", tz="UTC"), pd.Timestamp("2026-11-09 11:00", tz="UTC"))]
    with pytest.raises(M.MT5Disconnected):
        prov.get_quote()
    with pytest.raises(M.MT5Disconnected):
        prov.get_closed_candles(100)
    assert prov.terminal_connected() is False


def test_uninitializable_terminal_is_unavailable():
    clock, fake = make(initialize_ok=False)
    with pytest.raises(M.MT5Unavailable):
        provider(fake, clock).connect()


def test_account_fingerprint_is_salted_stable_and_does_not_contain_the_login(tmp_path):
    a, b = M.account_fingerprint(12345678, "S", "salt1"), M.account_fingerprint(12345678, "S", "salt2")
    assert a == M.account_fingerprint(12345678, "S", "salt1") and a != b and "12345678" not in a and len(a) == 12
    s1 = M.load_or_create_salt(tmp_path / "x" / "salt.txt")
    assert s1 == M.load_or_create_salt(tmp_path / "x" / "salt.txt") and len(s1) == 32


# ---------------------------------------------------------------------------
# Datos: solo forward, solo velas cerradas, quotes
# ---------------------------------------------------------------------------

def test_candle_requests_never_reach_before_the_first_forward_candle():
    clock, fake = make()
    prov = provider(fake, clock)
    prov.connect()
    for since in (None, pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2026-11-06 12:00", tz="UTC")):
        prov.get_closed_candles(5000, since=since)
    floor = PF.FORWARD_AFTER + pd.Timedelta(minutes=15)
    assert len(fake.rate_requests) >= 4 and all(d0 >= floor for d0, _ in fake.rate_requests)        # el holdout y el desarrollo nunca se piden al terminal


def test_bars_are_closed_by_the_slower_of_the_local_clock_and_the_broker_feed():
    clock, fake = make("2026-11-09 10:00:10")                                                  # el feed va por las 10:00:09: la vela de las 10:00 está en formación
    prov = provider(fake, clock)
    prov.connect()
    c = prov.get_closed_candles(200)
    assert c.index.max() == pd.Timestamp("2026-11-09 09:45", tz="UTC") and (c.index > PF.FORWARD_AFTER).all()
    ahead = provider(fake, clock, now_fn=lambda: clock.now + pd.Timedelta(minutes=30))        # reloj local 30 min adelantado: no puede producir velas parciales
    ahead.connect()
    assert ahead.get_closed_candles(200).index.max() == pd.Timestamp("2026-11-09 09:45", tz="UTC")


def test_zero_spread_quotes_are_valid_and_inverted_quotes_are_rejected():
    clock, fake = make(spread_pips=0.0)
    prov = provider(fake, clock)
    prov.connect()
    q = prov.get_quote()
    assert q.ask == q.bid and q.timestamp == pd.Timestamp("2026-11-09 10:00:29", tz="UTC")
    fake.spread_pips = -1.0
    with pytest.raises(M.MT5DataError):
        prov.get_quote()


def test_since_overlaps_two_hours_and_returns_unique_closed_bars():
    clock, fake = make()
    prov = provider(fake, clock)
    prov.connect()
    c1 = prov.get_closed_candles(200)
    c2 = prov.get_closed_candles(200, since=c1.index.max())
    assert c1.index.is_unique and c2.index.is_unique and set(c2.index) <= set(c1.index) and c2.index.min() >= c1.index.max() - pd.Timedelta(hours=2)


# ---------------------------------------------------------------------------
# Guarda horaria y preflight
# ---------------------------------------------------------------------------

def test_time_guard_classifies_clock_skew_timezone_shifts_and_stale_feeds():
    now = pd.Timestamp("2026-11-09 10:00", tz="UTC")
    assert M.time_guard(now - pd.Timedelta(seconds=2), now, True)["status"] == "OK"
    assert M.time_guard(now - pd.Timedelta(minutes=5), now, True)["status"] == "WARN"
    for h in (1, 2, 3, -5):
        g = M.time_guard(now + pd.Timedelta(hours=h, seconds=20), now, True)
        assert g["status"] == "SUSPECT" and g["kind"] == "TIMEZONE_OR_CLOCK" and f"{h:+d} h" in g["detail"]
    stale = M.time_guard(now - pd.Timedelta(minutes=40), now, True)
    assert stale["status"] == "SUSPECT" and stale["kind"] == "STALE_FEED"
    assert M.time_guard(now - pd.Timedelta(days=2), now, False)["status"] == "SKIP"


def test_preflight_ok_with_a_realistic_spread_and_a_utc_server():
    clock, fake = make(spread_pips=0.8)
    rep = M.run_preflight(fake, "EURUSDz", clock)
    ids = {c["id"]: c for c in rep["checks"]}
    assert rep["ok"] and rep["n_fail"] == 0 and ids["account_demo"]["status"] == "PASS" and ids["server_time_utc"]["status"] == "PASS" and ids["spread_realism"]["status"] == "PASS"
    assert ids["bars_m15"]["status"] == "PASS" and rep["facts"]["time_guard"]["status"] == "OK"
    assert "SECRET" not in json.dumps(rep, default=str) and "98765" not in json.dumps(rep, default=str)


def test_preflight_fails_when_the_broker_server_time_is_not_utc():
    clock, fake = make(utc_offset_hours=2.0)
    rep = M.run_preflight(fake, "EURUSDz", clock)
    c = {x["id"]: x for x in rep["checks"]}
    assert not rep["ok"] and c["server_time_utc"]["status"] == "FAIL" and "+2 h" in c["server_time_utc"]["detail"] and "Sincronice el reloj" in c["server_time_utc"]["fix"]


def test_preflight_zero_spread_demo_is_a_warning_not_a_failure():
    clock, fake = make(spread_pips=0.0)
    rep = M.run_preflight(fake, "EURUSDz", clock)
    c = {x["id"]: x for x in rep["checks"]}
    assert rep["ok"] and c["spread_realism"]["status"] == "WARN" and "INFORMATIVE_ZERO_SPREAD" in c["spread_realism"]["detail"]


def test_preflight_with_the_market_closed_skips_time_checks_and_reads_no_tick():
    clock, fake = make("2026-11-14 12:00:00")                                                  # sábado
    rep = M.run_preflight(fake, "EURUSDz", clock)
    c = {x["id"]: x for x in rep["checks"]}
    assert rep["ok"] and c["server_time_utc"]["status"] == "SKIP" and c["quote_valid"]["status"] == "SKIP" and "symbol_info_tick" not in fake.calls     # el último tick es de la semana anterior


@pytest.mark.parametrize("kwargs,failed", [({"trade_mode": 2}, "account_demo"), ({"symbol": "EURUSD"}, "symbol_exact"), ({"visible": False}, "symbol_visible"), ({"digits": 4}, "symbol_spec"),
                                           ({"initialize_ok": False}, "terminal_initialize")])
def test_preflight_names_the_failed_check_and_how_to_fix_it(kwargs, failed):
    clock, fake = make(**kwargs)
    rep = M.run_preflight(fake, "EURUSDz", clock)
    c = [x for x in rep["checks"] if x["status"] == "FAIL"]
    assert not rep["ok"] and c[0]["id"] == failed and c[0]["fix"]


def test_preflight_without_the_package_reports_it_without_crashing():
    rep = M.run_preflight(None, "EURUSDz", lambda: pd.Timestamp("2026-11-09 10:00", tz="UTC"))
    assert not rep["ok"] and rep["checks"][0]["id"] == "mt5_package" and "pip install MetaTrader5" in rep["checks"][0]["fix"]
