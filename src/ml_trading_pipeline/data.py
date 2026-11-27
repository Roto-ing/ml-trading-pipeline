# Este archivo: carga y valida las velas OHLCV (tambien puede simular datos).
"""Carga, simulación y validación de velas OHLCV."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig


class OHLCVDataLoader:
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
    INTRADAY_INTERVALS = frozenset(
        {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
    )

    def __init__(self, config: DataConfig):
        self.config = config

    @staticmethod
    def timeframe_delta(interval: str) -> pd.Timedelta:
        """Convierte un timeframe común de trading en duración pandas.

        Args:
            interval: Timeframe como ``M15``, ``15m``, ``H1`` o ``1h``.

        Returns:
            Duración exacta del timeframe.

        Raises:
            ValueError: Si el timeframe no está soportado.
        """
        normalized = interval.strip().lower()
        mapping = {
            "m1": "1min",
            "1m": "1min",
            "m5": "5min",
            "5m": "5min",
            "m15": "15min",
            "15m": "15min",
            "m30": "30min",
            "30m": "30min",
            "h1": "1h",
            "1h": "1h",
            "60m": "1h",
            "h4": "4h",
            "4h": "4h",
            "d1": "1D",
            "1d": "1D",
        }
        if normalized not in mapping:
            raise ValueError(f"Timeframe no soportado: {interval}")
        return pd.Timedelta(mapping[normalized])

    @staticmethod
    def ensure_utc_index(
        index: pd.DatetimeIndex,
        source_timezone: str = "UTC",
    ) -> pd.DatetimeIndex:
        """Normaliza un índice temporal a UTC.

        Args:
            index: Índice temporal de la fuente.
            source_timezone: Zona horaria que debe asumirse cuando la fuente
                llega sin offset explícito.

        Returns:
            Índice timezone-aware convertido a UTC.
        """
        if index.tz is None:
            return index.tz_localize(
                source_timezone,
                ambiguous="infer",
                nonexistent="shift_forward",
            ).tz_convert("UTC")
        return index.tz_convert("UTC")

    @classmethod
    def discard_incomplete_candles(
        cls,
        data: pd.DataFrame,
        interval: str,
        current_utc_time: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Descarta velas que aún pueden estar en formación.

        Una vela es aceptada solo si su timestamp es estrictamente anterior a
        ``current_utc_time - timeframe_delta``.

        Args:
            data: OHLCV con índice UTC timezone-aware.
            interval: Timeframe de las velas.
            current_utc_time: Reloj UTC inyectable para pruebas.

        Returns:
            DataFrame sin velas incompletas o futuras.
        """
        if data.empty:
            return data.copy()
        now = pd.Timestamp.now(tz="UTC") if current_utc_time is None else pd.Timestamp(current_utc_time)
        now = now.tz_localize("UTC") if now.tz is None else now.tz_convert("UTC")
        cutoff = now - cls.timeframe_delta(interval)
        return data.loc[data.index < cutoff].copy()

    @classmethod
    def validate_ohlcv(
        cls,
        data: pd.DataFrame,
        source_timezone: str = "UTC",
    ) -> pd.DataFrame:
        """Valida columnas OHLCV y normaliza timestamps a UTC."""
        df = data.copy()
        # Normalizamos nombres de columnas comunes sin importar mayúsculas/minúsculas
        mapping = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "vol": "Volume",
            "tick_volume": "Volume",
            "tickvol": "Volume",
        }
        rename_dict = {}
        for col in df.columns:
            clean_col = str(col).strip().lower()
            if clean_col in mapping:
                rename_dict[col] = mapping[clean_col]
        if rename_dict:
            df = df.rename(columns=rename_dict)

        missing = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas OHLCV: {missing}")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("El índice debe ser pandas.DatetimeIndex.")

        result = df.loc[:, cls.REQUIRED_COLUMNS].copy()
        result = result.sort_index()
        result = result.loc[~result.index.duplicated(keep="first")]
        result = result.dropna(subset=cls.REQUIRED_COLUMNS)
        result.index = cls.ensure_utc_index(result.index, source_timezone)
        return result

    def _get_mt5_timeframe(self) -> int:
        import MetaTrader5 as mt5
        mapping = {
            "m1": mt5.TIMEFRAME_M1, "1m": mt5.TIMEFRAME_M1,
            "m5": mt5.TIMEFRAME_M5, "5m": mt5.TIMEFRAME_M5,
            "m15": mt5.TIMEFRAME_M15, "15m": mt5.TIMEFRAME_M15,
            "m30": mt5.TIMEFRAME_M30, "30m": mt5.TIMEFRAME_M30,
            "h1": mt5.TIMEFRAME_H1, "1h": mt5.TIMEFRAME_H1, "60m": mt5.TIMEFRAME_H1,
            "h4": mt5.TIMEFRAME_H4, "4h": mt5.TIMEFRAME_H4,
            "d1": mt5.TIMEFRAME_D1, "1d": mt5.TIMEFRAME_D1,
        }
        interval = self.config.interval.lower()
        if interval not in mapping:
            return mt5.TIMEFRAME_M15
        return mapping[interval]

    def _clean_symbol(self) -> str:
        symbol = self.config.symbol
        if symbol.endswith("=X"):
            symbol = symbol[:-2]
        return symbol

    def download(self) -> pd.DataFrame:
        """Descarga datos de MetaTrader 5 (Primary Provider)."""
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise ImportError(
                "Para descargar datos instala el paquete MetaTrader5: pip install MetaTrader5"
            ) from exc

        if not mt5.initialize():
            raise RuntimeError(
                f"No se pudo inicializar MetaTrader 5. Error code: {mt5.last_error()}. "
                "Verifica que la terminal de MetaTrader 5 esté instalada y abierta."
            )

        try:
            symbol = self._clean_symbol()
            timeframe = self._get_mt5_timeframe()
            # Request a slightly larger number of bars to account for possible missing candles
            num_bars = getattr(self.config, "history_bars", getattr(self.config, "minimum_rows", 40000))
            # Add a small buffer (1% + 100 bars) to mitigate provider shortfalls
            num_bars = int(num_bars * 1.01) + 100

            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
            if rates is None or len(rates) == 0:
                raise ValueError(
                    f"MetaTrader 5 no devolvió datos para el símbolo {symbol} "
                    f"con timeframe {self.config.interval}."
                )

            data = pd.DataFrame(rates)
            data["time"] = pd.to_datetime(data["time"], unit="s", utc=True)
            data.set_index("time", inplace=True)

            validated = self.validate_ohlcv(data, source_timezone="UTC")
            validated = self.discard_incomplete_candles(
                validated,
                self.config.interval,
            )
            
            if len(validated) < getattr(self.config, "minimum_rows", 0):
                logger.warning(
                    "Insufficient candles (%d) for minimum required (%d). Proceeding with available data.",
                    len(validated),
                    self.config.minimum_rows,
                )
                # Continue with the available validated data
                
            return validated
            
        finally:
            mt5.shutdown()

    def simulate(self) -> pd.DataFrame:
        """Genera una serie sintética reproducible para smoke tests."""
        rng = np.random.default_rng(self.config.synthetic_seed)
        n = self.config.synthetic_rows
        if n < 100:
            raise ValueError("synthetic_rows debe ser >= 100.")

        index = pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC")
        returns = rng.normal(0.00001, 0.0007, n)
        close = 1.10 * np.exp(np.cumsum(returns))
        volatility = np.abs(rng.normal(0.0004, 0.0002, n))
        open_price = np.r_[close[0], close[:-1]]
        high = np.maximum(open_price, close) + volatility
        low = np.minimum(open_price, close) - volatility
        volume = rng.integers(100, 10_000, n)
        return self.validate_ohlcv(
            pd.DataFrame(
                {"Open": open_price, "High": high, "Low": low,
                 "Close": close, "Volume": volume},
                index=index,
            )
        )

    def load(self, use_synthetic: bool = False) -> pd.DataFrame:
        return self.simulate() if use_synthetic else self.download()

    @classmethod
    def load_mt5_csv(
        cls,
        path: str | Path,
        source_timezone: str = "EET",
        interval: str = "M15",
        current_utc_time: pd.Timestamp | None = None,
        drop_incomplete: bool = True,
    ) -> pd.DataFrame:
        """Importa un export tabulado de MT5 normalizando hora broker a UTC.

        Args:
            path: Ruta del CSV exportado desde MT5.
            source_timezone: Zona del servidor broker si el CSV no trae offset.
            interval: Timeframe de las velas para filtrar incompletas.
            current_utc_time: Reloj UTC inyectable para pruebas.
            drop_incomplete: Si ``True``, elimina velas incompletas/futuras.

        Returns:
            OHLCV validado con índice UTC.
        """
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"No existe el CSV de MT5: {source}")
        raw = pd.read_csv(source, sep="\t")
        required = {"<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>"}
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(f"El CSV MT5 no tiene las columnas requeridas: {sorted(missing)}")
        volume_column = "<TICKVOL>" if "<TICKVOL>" in raw.columns else "<VOL>"
        if volume_column not in raw.columns:
            raise ValueError("El CSV MT5 no contiene <TICKVOL> ni <VOL>.")
        index = pd.to_datetime(
            raw["<DATE>"].astype(str) + " " + raw["<TIME>"].astype(str),
            format="%Y.%m.%d %H:%M:%S",
        )
        validated = cls.validate_ohlcv(
            pd.DataFrame(
                {
                    "Open": raw["<OPEN>"].to_numpy(),
                    "High": raw["<HIGH>"].to_numpy(),
                    "Low": raw["<LOW>"].to_numpy(),
                    "Close": raw["<CLOSE>"].to_numpy(),
                    "Volume": raw[volume_column].to_numpy(),
                },
                index=index,
            )
            ,
            source_timezone=source_timezone,
        )
        if drop_incomplete:
            return cls.discard_incomplete_candles(
                validated,
                interval,
                current_utc_time=current_utc_time,
            )
        return validated
