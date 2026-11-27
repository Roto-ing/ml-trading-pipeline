# Este archivo: fuentes de datos de mercado: MetaTrader 5 y una de prueba.
"""Proveedores de datos de mercado para MT5 y pruebas deterministas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from .data import OHLCVDataLoader


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    timestamp: pd.Timestamp

    @property
    def spread_price(self) -> float:
        return self.ask - self.bid


class MarketDataProvider(Protocol):
    def get_closed_candles(self, count: int) -> pd.DataFrame: ...
    def get_quote(self) -> Quote: ...
    def close(self) -> None: ...


class MT5MarketDataProvider:
    """Adaptador de lectura para una terminal MT5 ya autenticada manualmente."""

    TIMEFRAMES = {
        "M1": "TIMEFRAME_M1", "M5": "TIMEFRAME_M5", "M15": "TIMEFRAME_M15",
        "M30": "TIMEFRAME_M30", "H1": "TIMEFRAME_H1", "H4": "TIMEFRAME_H4",
        "D1": "TIMEFRAME_D1",
    }

    def __init__(self, symbol: str, timeframe: str):
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise ImportError("Instala MetaTrader5 y abre la terminal antes de ejecutar live.") from exc
        self.mt5 = mt5
        self.symbol = symbol
        self.timeframe = timeframe.upper()
        if self.timeframe not in self.TIMEFRAMES:
            raise ValueError(f"Timeframe MT5 no soportado: {timeframe}")
        if not mt5.initialize():
            raise RuntimeError(f"No se pudo inicializar MT5: {mt5.last_error()}")
        if not mt5.symbol_select(symbol, True):
            # Muchos brokers añaden sufijos (EURUSDz, EURUSD.m, EURUSDm). Si hay una única
            # coincidencia que empieza por el nombre pedido, se usa esa.
            matches = [s.name for s in (mt5.symbols_get(f"{symbol}*") or ())]
            if len(matches) == 1 and mt5.symbol_select(matches[0], True):
                print(f"Símbolo {symbol} no existe en el broker; usando {matches[0]}")
                self.symbol = matches[0]
            else:
                raise RuntimeError(
                    f"MT5 no pudo habilitar el símbolo {symbol}: {mt5.last_error()}. "
                    f"Coincidencias en el broker: {matches or 'ninguna'}. Usa --symbol con el nombre exacto."
                )

    def get_closed_candles(self, count: int) -> pd.DataFrame:
        requested_count = max(500, int(count))
        rates = self.mt5.copy_rates_from_pos(
            self.symbol,
            getattr(self.mt5, self.TIMEFRAMES[self.timeframe]),
            0,
            requested_count + 1,
        )
        if rates is None or len(rates) < 2:
            raise RuntimeError(f"MT5 no devolvió velas suficientes para {self.symbol}: {self.mt5.last_error()}")
        frame = pd.DataFrame(rates)
        frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
        ohlcv = frame.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume"}
        )
        validated = OHLCVDataLoader.validate_ohlcv(ohlcv, source_timezone="UTC")
        closed = OHLCVDataLoader.discard_incomplete_candles(
            validated,
            self.timeframe,
        )
        return closed.tail(requested_count)

    def get_quote(self) -> Quote:
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None or tick.ask <= 0 or tick.bid <= 0:
            raise RuntimeError(f"MT5 no devolvió bid/ask válido para {self.symbol}: {self.mt5.last_error()}")
        # time_msc (milisegundos) cuando el terminal lo entrega: la ventana de ejecución pendiente se mide en segundos.
        msc = getattr(tick, "time_msc", 0)
        stamp = pd.Timestamp(int(msc), unit="ms", tz="UTC") if msc else pd.Timestamp(tick.time, unit="s", tz="UTC")
        return Quote(float(tick.bid), float(tick.ask), stamp)

    def now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")

    def close(self) -> None:
        self.mt5.shutdown()


class MockMarketDataProvider:
    """Proveedor offline: solo expone velas declaradas como cerradas."""

    _BAR_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}

    def __init__(
        self,
        candles: pd.DataFrame,
        bid: float | None = None,
        ask: float | None = None,
        visible_count: int | None = None,
        timeframe: str = "M15",
        quote_delay_seconds: float = 1.0,
    ):
        self.candles = OHLCVDataLoader.validate_ohlcv(candles)
        self.timeframe = timeframe.upper()
        self.visible_count = visible_count if visible_count is not None else len(self.candles)
        if not 1 <= self.visible_count <= len(self.candles):
            raise ValueError("visible_count debe estar dentro del historial disponible.")
        close = float(self.candles.iloc[self.visible_count - 1]["Close"])
        self.bid = close - 0.00005 if bid is None else bid
        self.ask = close + 0.00005 if ask is None else ask
        # Simulación de reloj/feed: el quote llega ``quote_delay_seconds`` después de abrir la vela t+1 (la que sigue
        # a la última cerrada). ``quote_time_override`` fija el timestamp del quote (p. ej. un quote viejo) y
        # ``clock_offset_seconds`` adelanta el reloj del sistema respecto al quote.
        self.quote_delay_seconds = float(quote_delay_seconds)
        self.quote_time_override: pd.Timestamp | None = None
        self.clock_offset_seconds = 0.0
        self.quote_available = True

    def advance(self, candles: int = 1) -> None:
        self.visible_count = min(len(self.candles), self.visible_count + candles)
        close = float(self.candles.iloc[self.visible_count - 1]["Close"])
        self.bid, self.ask = close - 0.00005, close + 0.00005
        self.quote_time_override = None

    def set_quote(self, bid: float, ask: float) -> None:
        self.bid, self.ask = bid, ask

    def _new_bar_open(self) -> pd.Timestamp:
        return self.candles.index[self.visible_count - 1] + pd.Timedelta(seconds=self._BAR_SECONDS.get(self.timeframe, 900))

    def get_closed_candles(self, count: int) -> pd.DataFrame:
        return self.candles.iloc[: self.visible_count].tail(count).copy()

    def get_quote(self) -> Quote:
        if not self.quote_available:
            raise RuntimeError("Feed simulado sin quote disponible.")
        timestamp = self.quote_time_override or (self._new_bar_open() + pd.Timedelta(seconds=self.quote_delay_seconds))
        return Quote(self.bid, self.ask, timestamp)

    def now(self) -> pd.Timestamp:
        return self._new_bar_open() + pd.Timedelta(seconds=self.quote_delay_seconds + self.clock_offset_seconds)

    def close(self) -> None:
        return None
