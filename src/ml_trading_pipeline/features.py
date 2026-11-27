# Este archivo: calcula las variables (features) a partir de las velas, solo con datos del pasado.
"""Feature engineering causal institucional para series OHLCV en EURUSD M15.

Genera un conjunto de características de alta relación señal-ruido (SNR) diseñadas
para capturar régimen de mercado, compresión de volatilidad, microestructura de vela
y momentum multitemporal, sin ningún sesgo de lookahead.

Restricciones técnicas absolutas:
- **Cero lookahead bias**: todas las transformaciones usan exclusivamente información
  presente o pasada (``shift(-N)`` está prohibido dentro de features).
- **Vectorización**: solo operaciones pandas/numpy, sin bucles sobre filas.
- **NaN-safe**: los valores inf/-inf se eliminan al final; las columnas con ventanas
  móviles largas (ej. EMA_200) se calcularán con ``min_periods`` adecuados.

Categorías de features generadas
----------------------------------
1. Régimen de Mercado y Distancia Estructural
   - Z-score de distancia a la media (EMA_200, ventanas 50 y 200).
   - Kaufman Efficiency Ratio (ER) a 10 y 20 periodos.
2. Dinámica y Compresión de Volatilidad
   - Squeeze Indicator: Bollinger Width / Keltner Width.
   - ATR normalizado por precio (``atr_pct``).
   - Ratio de Volatilidad Relativa: ATR_5 / ATR_30.
3. Microestructura de Vela y Price Action
   - Upper/Lower/Body wick ratios (normalizados por ``high-low + ε``).
   - Rango de vela normalizado por ATR_14 (``range_vs_atr``).
4. Codificación Cíclica del Tiempo
   - sin/cos de hora del día y día de la semana (captura sesiones Londón/NY).
5. Momentum e Impulso Multitemporal
   - RSI Slope: RSI_14 - RSI_14.shift(3).
   - Retornos normalizados por volatilidad: Return_N / atr_pct, N ∈ {1, 3, 5, 12}.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold

from .config import FeatureConfig, TradeSpecification


# ---------------------------------------------------------------------------
# Lista dinámica de columnas producidas por FeatureEngineer.transform()
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = []  # Se puebla automáticamente al finalizar transform()


class FeatureEngineer:
    """Calcula indicadores institucionales usando únicamente datos presentes o pasados.

    Attributes:
        config: Instancia de ``FeatureConfig`` con los hiperparámetros de cada indicador.
        selected_features: Lista de columnas seleccionadas tras ``fit_feature_selection``.
    """

    RAW_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}

    def __init__(self, config: FeatureConfig) -> None:
        self.config = config
        self.selected_features: Optional[list[str]] = None

    # ------------------------------------------------------------------
    # Indicadores básicos reutilizables
    # ------------------------------------------------------------------

    @staticmethod
    def rsi(close: pd.Series, period: int) -> pd.Series:
        """RSI de Wilder vía EWM (sin lookahead)."""
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    @staticmethod
    def atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int,
    ) -> pd.Series:
        """Average True Range vía EWM de Wilder."""
        prev = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev).abs(), (low - prev).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    @staticmethod
    def atr_rolling(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int,
    ) -> pd.Series:
        """ATR con rolling simple (para ventanas cortas como 5 y 30)."""
        prev = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev).abs(), (low - prev).abs()],
            axis=1,
        ).max(axis=1)
        return tr.rolling(period, min_periods=period).mean()

    @staticmethod
    def adx(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """Average Directional Index (ADX) — fuerza de tendencia."""
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=high.index,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=high.index,
        )
        prev = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev).abs(), (low - prev).abs()],
            axis=1,
        ).max(axis=1)
        atr_s = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        safe_atr = atr_s.replace(0, np.nan)
        plus_di = 100 * (
            plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
            / safe_atr
        )
        minus_di = 100 * (
            minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
            / safe_atr
        )
        dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
        return dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    # ------------------------------------------------------------------
    # Indicadores institucionales adicionales
    # ------------------------------------------------------------------

    @staticmethod
    def efficiency_ratio(close: pd.Series, period: int) -> pd.Series:
        """Kaufman Efficiency Ratio (ER) — captura régimen tendencial vs ruidoso.

        ER = |Δ_N close| / Σ|Δ_1 close| sobre la ventana de ``period`` velas.

        - ER ≈ 1.0 → tendencia limpia y eficiente.
        - ER ≈ 0.0 → mercado en rango ruidoso sin dirección.

        Args:
            close: Serie de precios de cierre.
            period: Ventana de cálculo (habitualmente 10 o 20).

        Returns:
            Serie [0, 1] estrictamente causal.
        """
        direction = close.diff(period).abs()
        volatility = close.diff().abs().rolling(period, min_periods=period).sum()
        return direction / volatility.replace(0, np.nan)

    @staticmethod
    def get_fractional_weights(d: float, threshold: float = 1e-4) -> np.ndarray:
        """Calcula los pesos de memoria para la diferenciación fraccionada FFD."""
        w = [1.0]
        k = 1
        while True:
            w_k = -w[-1] / k * (d - k + 1)
            if abs(w_k) < threshold or k > 200:
                break
            w.append(w_k)
            k += 1
        return np.array(w)

    @staticmethod
    def frac_diff_ffd(
        series: pd.Series,
        d: float = 0.40,
        threshold: float = 1e-4,
    ) -> pd.Series:
        """Diferenciación fraccionada con ventana fija de memoria (AFML Cap. 5).

        Preserva memoria de largo plazo eliminando raíces unitarias / no-estacionariedad.
        Operación estrictamente causal vía convolución 1D.
        """
        w = FeatureEngineer.get_fractional_weights(d, threshold)
        width = len(w)
        vals = series.values
        n = len(vals)
        if n < width:
            return pd.Series(np.nan, index=series.index)

        conv = np.convolve(vals, w, mode="full")[:n]
        conv[: width - 1] = np.nan
        return pd.Series(conv, index=series.index)

    @staticmethod
    def chaikin_money_flow(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series,
        period: int = 20,
    ) -> pd.Series:
        """Chaikin Money Flow (CMF) para identificar impulsos de volumen institucional."""
        hl_diff = (high - low).replace(0, np.nan)
        mfm = ((close - low) - (high - close)) / hl_diff
        mfm = mfm.fillna(0.0)
        mfv = mfm * volume
        vol_sum = volume.rolling(period, min_periods=period).sum()
        cmf = mfv.rolling(period, min_periods=period).sum() / vol_sum.replace(0, np.nan)
        return cmf.fillna(0.0)

    @staticmethod
    def garman_klass_vol(
        high: pd.Series,
        low: pd.Series,
        open_: pd.Series,
        close: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """Volatilidad de Garman-Klass normalizada."""
        hl = np.log((high / low.replace(0, np.nan)).clip(lower=1e-6))
        co = np.log((close / open_.replace(0, np.nan)).clip(lower=1e-6))
        var = (0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)).clip(lower=0.0)
        return np.sqrt(var.rolling(period, min_periods=period).mean())

    @staticmethod
    def parkinson_vol(
        high: pd.Series,
        low: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """Volatilidad de Parkinson normalizada."""
        hl = np.log((high / low.replace(0, np.nan)).clip(lower=1e-6))
        var = (1.0 / (4.0 * np.log(2.0))) * (hl ** 2)
        return np.sqrt(var.rolling(period, min_periods=period).mean())

    @staticmethod
    def zscore_dist_ema(close: pd.Series, ema: pd.Series, window: int) -> pd.Series:
        """Z-score de la distancia entre precio y una EMA de referencia.

        Z = (close - ema) / rolling_std(close - ema, window)

        Mide cuántas desviaciones estándar se aleja el precio de la media,
        sinalizando extensión (posible reversión) o compresión (régimen lateral).

        Args:
            close: Serie de precios de cierre.
            ema: EMA de referencia (ej. EMA_200).
            window: Ventana rolling para el cálculo de la std.

        Returns:
            Serie normalizada sin lookahead.
        """
        diff = close - ema
        rolling_std = diff.rolling(window, min_periods=window).std()
        return diff / rolling_std.replace(0, np.nan)

    @staticmethod
    def squeeze_ratio(
        bb_width: pd.Series,
        keltner_width: pd.Series,
    ) -> pd.Series:
        """Ratio de compresión Bollinger / Keltner (Squeeze Indicator).

        Cuando BB_width / KC_width < 1.0, las bandas de Bollinger están dentro
        de las de Keltner → compresión extrema de volatilidad, anticipando un
        movimiento explosivo inminente (Squeeze).

        Args:
            bb_width: Ancho de Bollinger Bands (upper - lower).
            keltner_width: Ancho de Keltner Channel (2 × ATR_20 normalizado).

        Returns:
            Serie del ratio de compresión.
        """
        return bb_width / keltner_width.replace(0, np.nan)

    @staticmethod
    def rolling_slope(series: pd.Series, period: int) -> pd.Series:
        """Pendiente causal normalizada de una serie en una ventana fija."""
        return series.diff(period) / period

    @staticmethod
    def required_warmup_bars(feature_names: list[str], timeframe: str) -> int:
        """Devuelve el historial mínimo para features seleccionadas en live."""
        minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe.upper())
        if minutes is None:
            return 800
        names = set(feature_names)
        if timeframe.upper() != "M15":
            # 50 barras macro cerradas + 1 de shift + margen del 10 %, expresadas en barras del timeframe.
            need = 800
            if {"d1_sma_50", "d1_rsi_14"} & names:
                need = max(need, int(np.ceil(1440 / minutes * 51 * 1.1 * 7 / 5)))
            if {"h4_sma_50", "h4_rsi_14"} & names:
                need = max(need, int(np.ceil(240 / minutes * 51 * 1.1 * 7 / 5)))
            return need
        if {"d1_sma_50", "d1_rsi_14"} & names:
            return 5_000
        if {"h4_sma_50", "h4_rsi_14"} & names:
            return 1_000
        return 800

    # ------------------------------------------------------------------
    # Features multi-timeframe (contexto macro)
    # ------------------------------------------------------------------

    def _macro_features(
        self,
        data: pd.DataFrame,
        rule: str,
        prefix: str,
    ) -> pd.DataFrame:
        """Contexto MTF usando exclusivamente periodos macro ya cerrados.

        El ``shift(1)`` en velas macro garantiza que solo se usa la barra
        anterior completamente cerrada, eliminando cualquier filtración de futuro.
        """
        ohlcv = (
            data[["Open", "High", "Low", "Close", "Volume"]]
            .resample(rule, label="right", closed="right")
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
            .dropna()
        )

        macro = pd.DataFrame(index=ohlcv.index)
        macro[f"{prefix}_sma_50"] = ohlcv["Close"].rolling(50, min_periods=50).mean()
        macro[f"{prefix}_rsi_14"] = self.rsi(ohlcv["Close"], 14)
        macro = macro.shift(1)
        return macro.reindex(data.index, method="ffill")

    # ------------------------------------------------------------------
    # Pipeline principal de transformación
    # ------------------------------------------------------------------

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:  # noqa: C901 (complejidad justificada)
        """Genera el set completo de features institucionales sin lookahead bias.

        Args:
            data: DataFrame OHLCV con DatetimeIndex tz-aware (UTC).

        Returns:
            DataFrame enriquecido con todas las columnas de indicadores.
            Los valores inf/-inf son reemplazados por NaN.
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise TypeError("El índice OHLCV debe ser DatetimeIndex.")
        if data.index.tz is None:
            raise ValueError("El índice OHLCV debe incluir timezone UTC.")

        df = data.copy().sort_index()
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        open_ = df["Open"]
        volume = df["Volume"]
        c = self.config

        # ================================================================
        # BLOQUE 0: Datos brutos multi-timeframe (contexto macro)
        # ================================================================
        df = df.join(self._macro_features(df, "4h", "h4"))
        df = df.join(self._macro_features(df, "1D", "d1"))

        df["h4_trend_long_allowed"] = (close >= df["h4_sma_50"]).astype(int)
        df["h4_trend_short_allowed"] = (close <= df["h4_sma_50"]).astype(int)

        # ================================================================
        # BLOQUE 1: ATR (necesario para varios grupos posteriores)
        # ================================================================
        atr_14 = self.atr(high, low, close, c.atr_period)   # ATR principal (EWM)
        # Ventanas fijas adicionales para detectar aceleración de volatilidad
        # en M15 sin depender del nivel nominal del activo.
        atr_14_fast = self.atr_rolling(high, low, close, 14)
        atr_100 = self.atr_rolling(high, low, close, 100)
        atr_5 = self.atr_rolling(high, low, close, 5)       # ATR rápido
        atr_30 = self.atr_rolling(high, low, close, 30)     # ATR lento

        # ``atr`` es el nombre canónico del contrato operativo live.  Aunque
        # internamente el indicador se denomine ``atr_14`` por convención,
        # riesgo/Triple Barrera nunca deben depender de ese nombre interno.
        df["atr"] = atr_14.astype("float64")
        df["atr_pct"] = (atr_14 / close).replace(0, np.nan)   # ATR normalizado ≡ volatilidad comparable
        df["atr_mean_100"] = atr_14.rolling(100, min_periods=100).mean()
        df["atr_volatility_ratio"] = atr_14 / df["atr_mean_100"].replace(0, np.nan)

        # Ratio de Volatilidad Relativa: ATR_5 / ATR_30
        # Valores > 1 señalan aceleración repentina de la velocidad del precio
        df["atr_relative_ratio"] = atr_5 / atr_30.replace(0, np.nan)
        df["atr_ratio"] = atr_14_fast / atr_100.replace(0, np.nan)
        # Features estacionarias de volatilidad relativa (sin precios crudos).
        close_sma14 = close.rolling(14, min_periods=14).mean()
        df["atr_sma14_ratio"] = atr_14 / close_sma14.replace(0, np.nan)
        vol_mean14 = volume.rolling(14, min_periods=14).mean()
        vol_std14 = volume.rolling(14, min_periods=14).std()
        df["volume_zscore_14"] = (volume - vol_mean14) / vol_std14.replace(0, np.nan)
        vol_mean30 = volume.rolling(30, min_periods=30).mean()
        vol_std30 = volume.rolling(30, min_periods=30).std()
        df["volume_zscore"] = (volume - vol_mean30) / vol_std30.replace(0, np.nan)

        # ================================================================
        # BLOQUE 2: Medias móviles y estructura de precio
        # ================================================================
        sma_fast = close.rolling(c.sma_fast).mean()
        sma_slow = close.rolling(c.sma_slow).mean()
        ema_fast = close.ewm(span=c.ema_fast, adjust=False).mean()
        ema_slow = close.ewm(span=c.ema_slow, adjust=False).mean()
        ema_200 = close.ewm(span=200, min_periods=200, adjust=False).mean()
        sma_200 = close.rolling(200, min_periods=200).mean()

        df["sma_fast"] = sma_fast
        df["sma_slow"] = sma_slow
        df["ema_fast"] = ema_fast
        df["ema_slow"] = ema_slow
        df["distance_sma_fast"] = close / sma_fast.replace(0, np.nan) - 1
        df["distance_sma_slow"] = close / sma_slow.replace(0, np.nan) - 1
        df["sma_200"] = sma_200
        df["sma_200_slope"] = self.rolling_slope(sma_200, 10)
        df["price_vs_sma_200"] = close / sma_200.replace(0, np.nan) - 1
        df["ema_200_dist"] = close / ema_200.replace(0, np.nan) - 1
        # Filtro de régimen mayor: el lado primario no puede operar contra la
        # tendencia de 200 barras (se usa también fuera del estimador).
        df["major_trend_long_allowed"] = (close > sma_200).astype("int8")
        df["major_trend_short_allowed"] = (close < sma_200).astype("int8")

        # ================================================================
        # BLOQUE 3: Régimen de Mercado y Distancia Estructural
        # ================================================================
        #
        # 3.1  Z-score de distancia a EMA_200 (ventanas 50 y 200)
        #      Z > 2.0 → precio extendido (señal de reversión)
        #      Z < -2.0 → precio deprimido (soporte estructural)
        df["zscore_ema200_50"] = self.zscore_dist_ema(close, ema_200, window=50)
        df["zscore_ema200_200"] = self.zscore_dist_ema(close, ema_200, window=200)

        # 3.2  Kaufman Efficiency Ratio (ER) a 10 y 20 periodos
        #      ER ≈ 1 → tendencia limpia; ER ≈ 0 → mercado ruidoso/lateral
        df["er_10"] = self.efficiency_ratio(close, period=10)
        df["er_20"] = self.efficiency_ratio(close, period=20)

        # ================================================================
        # BLOQUE 4: Dinámica y Compresión de Volatilidad
        # ================================================================
        #
        # 4.1  Bollinger Bands
        bb_middle = close.rolling(c.bb_period, min_periods=c.bb_period).mean()
        bb_std_roll = close.rolling(c.bb_period, min_periods=c.bb_period).std()
        bb_upper = bb_middle + c.bb_std * bb_std_roll
        bb_lower = bb_middle - c.bb_std * bb_std_roll
        bb_width = bb_upper - bb_lower

        df["bb_middle"] = bb_middle
        df["bb_upper"] = bb_upper
        df["bb_lower"] = bb_lower
        df["bb_width"] = bb_width / bb_middle.replace(0, np.nan)
        df["bb_position"] = (close - bb_lower) / bb_width.replace(0, np.nan)

        # 4.2  Keltner Channel (para el Squeeze)
        kc_period = 20
        kc_middle = close.ewm(span=kc_period, adjust=False).mean()
        atr_kc = self.atr_rolling(high, low, close, kc_period)
        kc_width = 2 * atr_kc  # multiplicador estándar ×2

        # 4.3  Squeeze Indicator: BB_width / KC_width
        #      < 1.0 → compresión (squeeze activo); > 1.0 → expansión
        df["squeeze_ratio"] = self.squeeze_ratio(bb_width, kc_width)
        # Distancias normalizadas a bandas: magnitud y posición son invariantes
        # frente al nivel nominal del activo.
        df["bb_distance_upper"] = (close - bb_upper) / atr_14.replace(0, np.nan)
        df["bb_distance_lower"] = (close - bb_lower) / atr_14.replace(0, np.nan)
        df["keltner_distance"] = (close - kc_middle) / atr_kc.replace(0, np.nan)

        # ================================================================
        # BLOQUE 5: Microestructura de Vela y Price Action
        # ================================================================
        candle_range = (high - low).replace(0, np.nan)
        eps = 1e-8

        # 5.1  Wick/Body ratios (normalizados por high-low + ε)
        body_abs = (close - open_).abs()
        upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
        lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
        candle_range_eps = (high - low + eps)

        df["body_ratio"] = body_abs / candle_range_eps
        df["upper_wick_ratio"] = upper_wick.clip(lower=0) / candle_range_eps
        df["lower_wick_ratio"] = lower_wick.clip(lower=0) / candle_range_eps

        # 5.2  Rango normalizado por ATR_14
        #      > 1.5 → vela explosiva; < 0.5 → vela de compresión
        df["range_vs_atr"] = candle_range / atr_14.replace(0, np.nan)

        # ================================================================
        # BLOQUE 6: Codificación Cíclica del Tiempo (Sesiones de Mercado)
        # ================================================================
        #
        # La codificación sin/cos garantiza que 23:45 y 00:00 sean adyacentes
        # sin introducir discontinuidades artificiales que confundan al modelo.
        # Londres: 07:00 UTC → apertura de alta liquidez
        # Nueva York: 13:00 UTC → overlap máximo de liquidez
        hour = df.index.hour.astype(float)
        dow = df.index.dayofweek.astype(float)

        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        df["day_sin"] = np.sin(2 * np.pi * dow / 5.0)
        df["day_cos"] = np.cos(2 * np.pi * dow / 5.0)

        # ================================================================
        # BLOQUE 7: Momentum e Impulso Multitemporal
        # ================================================================
        rsi_14 = self.rsi(close, c.rsi_period)
        df["rsi"] = rsi_14
        df["rsi_centered"] = (rsi_14 - 50.0) / 50.0
        df["roc_5"] = close.pct_change(5)
        df["roc_20"] = close.pct_change(20)
        # Pendiente OLS causal en 10 barras, normalizada por ATR.
        x = np.arange(10, dtype=float)
        x_centered = x - x.mean()
        denom = float(np.sum(x_centered ** 2))
        def _ols_slope(window: np.ndarray) -> float:
            y = window - np.mean(window)
            return float(np.dot(x_centered, y) / denom)
        price_slope10 = close.rolling(10, min_periods=10).apply(_ols_slope, raw=True)
        df["price_slope_10_atr"] = price_slope10 / atr_14.replace(0, np.nan)

        # 7.1  RSI Slope: captura la aceleración del momentum
        df["rsi_slope"] = rsi_14 - rsi_14.shift(3)

        # 7.2  Retornos crudos a múltiples horizontes
        for n in (1, 3, 5, 10):
            df[f"return_{n}"] = close.pct_change(n)

        df["log_return_3"] = np.log(close / close.shift(3))
        df["log_return_5"] = np.log(close / close.shift(5))

        # 7.3  Retornos normalizados por volatilidad: Return_N / atr_pct
        #      Aisla el alfa del ruido de volatilidad — escalado homogéneo entre épocas
        safe_atr_pct = df["atr_pct"].replace(0, np.nan)
        for n in (1, 3, 5, 12):
            raw_ret = close.pct_change(n)
            df[f"return_vol_norm_{n}"] = raw_ret / safe_atr_pct

        # ================================================================
        # BLOQUE 8: Momentum de mercado macro (MACD)
        # ================================================================
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=c.macd_signal, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        macro_ema_fast = close.ewm(span=48, adjust=False).mean()
        macro_ema_slow = close.ewm(span=104, adjust=False).mean()
        df["macro_macd"] = macro_ema_fast - macro_ema_slow
        df["macro_macd_signal"] = df["macro_macd"].ewm(span=36, adjust=False).mean()
        df["macro_macd_hist"] = df["macro_macd"] - df["macro_macd_signal"]
        df["macro_macd_bullish"] = (df["macro_macd"] > df["macro_macd_signal"]).astype(int)

        # ================================================================
        # BLOQUE 9: ADX y Señales de Cruce
        # ================================================================
        df["adx_14"] = self.adx(high, low, close, 14)
        df["ema_cross"] = (ema_fast > ema_slow).astype(int)
        df["price_above_sma"] = (close > sma_slow).astype(int)

        # ================================================================
        # BLOQUE 10: Volumen y Chaikin Money Flow (CMF)
        # ================================================================
        vol_mean = volume.rolling(c.volume_period, min_periods=1).mean()
        df["volume_ratio"] = volume.div(vol_mean.replace(0, np.nan)).fillna(1.0)
        df["cmf_20"] = self.chaikin_money_flow(high, low, close, volume, period=c.cmf_period)

        # ================================================================
        # BLOQUE 11: Volatilidad Microestructural (Parkinson & Garman-Klass)
        # ================================================================
        df["vol_garman_klass"] = self.garman_klass_vol(high, low, open_, close, 14)
        df["vol_parkinson"] = self.parkinson_vol(high, low, 14)

        # ================================================================
        # BLOQUE 12: Diferenciación Fraccionada (FFD - Memoria Larga Estacionaria)
        # ================================================================
        # Se aplica sobre el log-close para preservar cointegración y memoria
        df["frac_diff_close"] = self.frac_diff_ffd(
            np.log(close),
            d=c.frac_diff_d,
            threshold=c.frac_diff_threshold,
        )

        # ================================================================
        # Saneamiento final
        # ================================================================
        df = df.replace([np.inf, -np.inf], np.nan)

        # Actualizar la lista dinámica de columnas producidas
        global FEATURE_COLUMNS
        FEATURE_COLUMNS = [
            col for col in df.columns if col not in self.RAW_COLUMNS
        ]

        return df

    # ------------------------------------------------------------------
    # Compatibilidad: target legacy
    # ------------------------------------------------------------------

    def create_triple_barrier_target(
        self,
        df: pd.DataFrame,
        tp_atr_mult: float = 1.5,
        sl_atr_mult: float = 1.0,
        max_holding_bars: int = 6,
    ) -> pd.Series:
        """Compatibilidad: delega el etiquetado a ``TargetBuilder``."""
        from .targets import TargetBuilder

        trade = TradeSpecification(
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
            max_holding_bars=max_holding_bars,
        )
        return TargetBuilder(trade_specification=trade).build(df)

    # ------------------------------------------------------------------
    # Selección de features por correlación y poda MDA
    # ------------------------------------------------------------------

    def fit_feature_selection(
        self,
        training_features: pd.DataFrame,
        target: pd.Series | None = None,
    ) -> list[str]:
        """Elimina multicolinealidad y opcionalmente poda por MDA (AFML).

        1. Filtro de correlación: elimina columnas con correlación > correlation_threshold.
        2. Si target se proporciona y mda_pruning es True: rankea las columnas
           remanentes por importancia predictiva sobre Purged K-Fold y retiene
           el subconjunto óptimo de mda_max_features (12-18 variables).

        Args:
            training_features: Matriz de features del periodo de entrenamiento.
            target: Serie opcional de targets para cálculo de importancia.

        Returns:
            Lista de nombres de columnas supervivientes.
        """
        numeric = training_features.drop(columns=self.RAW_COLUMNS, errors="ignore").select_dtypes(
            include=np.number
        )
        correlation = numeric.corr().abs()
        upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
        dropped = [
            col for col in upper.columns
            if (upper[col] > self.config.correlation_threshold).any()
        ]
        candidates = [col for col in numeric.columns if col not in dropped]

        # Filtro supervisado causal: elimina columnas sin información marginal
        # sobre el target. Se ajusta únicamente sobre Train y nunca usa Val/Test.
        if target is not None and len(candidates) >= 2:
            aligned = numeric[candidates].replace([np.inf, -np.inf], np.nan)
            aligned = aligned.fillna(aligned.median()).fillna(0.0)
            y_aligned = pd.Series(target, index=target.index).reindex(aligned.index)
            valid = y_aligned.notna()
            if valid.sum() >= 30 and y_aligned.loc[valid].nunique() > 1:
                mi = mutual_info_classif(
                    aligned.loc[valid], y_aligned.loc[valid].astype(int),
                    random_state=42,
                )
                mi_scores = pd.Series(mi, index=candidates)
                informative = mi_scores[mi_scores > 0.01].sort_values(ascending=False).index.tolist()
                max_mi_features = int(getattr(self.config, "mda_max_features", 16))
                informative = informative[:max_mi_features]
                # Nunca dejar el modelo sin variables por un MI degenerado.
                if informative:
                    candidates = informative

        max_feats = getattr(self.config, "mda_max_features", 16)
        if (
            target is not None
            and getattr(self.config, "mda_pruning", False)
            and len(candidates) > max_feats
        ):
            from .validation import mda_feature_importance

            ranked = mda_feature_importance(
                numeric[candidates],
                target,
                max_features=max_feats,
            )
            self.selected_features = ranked if ranked else candidates[:max_feats]
        else:
            self.selected_features = candidates

        # Cobertura institucional: el modelo debe ver las cuatro familias
        # financieras, incluso si MI/MDA favorece temporalmente una sola.
        # Primero se fuerza una variable por familia y después se completa
        # hasta exactamente ``max_feats`` (8 por configuración).
        flow_tokens = ("volume", "cmf", "money_flow", "obv", "mfi")
        family_tokens = {
            "trend": ("ema_200_dist", "macro_macd_bullish"),
            "volatility": ("bb_width", "atr_ratio"),
            "momentum": ("h4_rsi_14", "d1_rsi_14", "rsi_slope"),
            "flow": ("volume_zscore", "volume_ratio"),
        }
        ranked_pool = list(self.selected_features) + [
            col for col in candidates if col not in self.selected_features
        ]
        eligible_pool = ranked_pool + [
            col for col in numeric.columns if col not in ranked_pool
        ]
        mandatory: list[str] = []
        for tokens in family_tokens.values():
            chosen = next(
                (col for token in tokens for col in eligible_pool
                 if col not in mandatory and col.lower() == token.lower()),
                None,
            )
            if chosen is None:
                chosen = next(
                    (col for col in eligible_pool
                     if col not in mandatory
                     and any(t in col.lower() for t in tokens)),
                    None,
                )
            if chosen is not None:
                mandatory.append(chosen)

        ordered_features = mandatory + [
            col for col in ranked_pool if col not in mandatory
        ] + [
            col for col in eligible_pool
            if col not in mandatory and col not in ranked_pool
        ]
        diversified: list[str] = []
        flow_kept = 0
        for col in ordered_features:
            is_flow = any(token in col.lower() for token in flow_tokens)
            if is_flow and flow_kept >= 2:
                continue
            diversified.append(col)
            flow_kept += int(is_flow)
            if len(diversified) >= max_feats:
                break
        self.selected_features = diversified

        # Contrato compacto para evitar que ruido redundante domine al modelo.
        # El ranking MI/MDA ya ordenó las candidatas; aquí sólo imponemos el
        # límite superior institucional de 12 variables.
        if len(self.selected_features) > max_feats:
            self.selected_features = self.selected_features[:max_feats]

        # Contrato mínimo para no dejar un modelo desprovisto de contexto por
        # un MI/MDA inestable en una muestra corta. Se mantiene el límite
        # superior (12 por configuración) y sólo se reincorporan candidatas
        # ya filtradas por varianza/correlación.
        min_feats = min(8, len(candidates), max_feats)
        if len(self.selected_features) < min_feats:
            flow_kept = sum(
                any(token in col.lower() for token in flow_tokens)
                for col in self.selected_features
            )
            for col in candidates:
                if col not in self.selected_features:
                    is_flow = any(token in col.lower() for token in flow_tokens)
                    if is_flow and flow_kept >= 2:
                        continue
                    self.selected_features.append(col)
                    flow_kept += int(is_flow)
                if len(self.selected_features) >= min_feats:
                    break

        return self.selected_features

    def select(self, features: pd.DataFrame) -> pd.DataFrame:
        """Aplica la selección de columnas ajustada en ``fit_feature_selection``."""
        if self.selected_features is None:
            raise RuntimeError("Ejecuta fit_feature_selection antes de select.")
        return features.loc[:, self.selected_features].copy()

    def audit_feature_matrices(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
        threshold: float = 0.01,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
        """Audita Train/Validation/Test sin contaminar el ajuste.

        El filtro se aprende sólo en Train. Las columnas con varianza nula o con
        más de 50% de NaN en Test se excluyen de las tres matrices. Se imprime
        un resumen compacto para detectar transformaciones constantes.
        """
        common = [c for c in X_train.columns if c in X_val.columns and c in X_test.columns]
        if len(common) != len(X_train.columns) or len(common) != len(X_val.columns) or len(common) != len(X_test.columns):
            raise ValueError("Contrato de columnas roto entre Train/Validation/Test")
        train = X_train.loc[:, common].select_dtypes(include=np.number)
        val = X_val.reindex(columns=train.columns)
        test = X_test.reindex(columns=train.columns)
        train_clean = train.replace([np.inf, -np.inf], np.nan)
        train_filled = train_clean.fillna(train_clean.median()).fillna(0.0)
        vt = VarianceThreshold(threshold=threshold).fit(train_filled)
        keep = list(train_filled.columns[vt.get_support()])
        test_null_rate = test.replace([np.inf, -np.inf], np.nan).isna().mean()
        keep = [c for c in keep if float(test_null_rate.get(c, 0.0)) <= 0.50]
        if not keep:
            raise ValueError("Auditoría eliminó todas las features; revisar transform()")
        train_out = train.loc[:, keep].copy()
        val_out = val.loc[:, keep].copy()
        test_out = test.loc[:, keep].copy()
        dtype_train = train_out.dtypes.astype(str)
        dtype_val = val_out.dtypes.astype(str)
        dtype_test = test_out.dtypes.astype(str)
        if not dtype_val.equals(dtype_train) or not dtype_test.equals(dtype_train):
            raise TypeError("Dtypes de Validation/Test no coinciden con Train")
        summary = train_out.std(ddof=0).describe()
        print(
            f"AUDIT FEATURES: train={train_out.shape} val={val_out.shape} test={test_out.shape} "
            f"std_min={summary['min']:.6g} std_median={summary['50%']:.6g} "
            f"test_null_max={float(test_null_rate.loc[keep].max()):.1%}"
        )
        self.selected_features = keep
        return train_out, val_out, test_out, keep

    def prepare(self, data: pd.DataFrame) -> pd.DataFrame:
        """Alias público de ``transform`` — punto de entrada estándar."""
        return self.transform(data)
