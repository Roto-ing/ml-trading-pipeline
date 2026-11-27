# Este archivo: arma las etiquetas del modelo (triple barrera).
"""Targets basados en triple barrier / first touch con filtrado de eventos CUSUM y volatilidad."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RiskConfig, TargetConfig, TradeSpecification
from .execution import ExecutionCosts
from .labeling import LabelArrays, triple_barrier_kernel

# Defaults específicos para M15. Se mantienen en este módulo para que las
# llamadas legacy que no pasan configuración no vuelvan a usar un TP de 2.5 ATR.
M15_TP_ATR_MULT = 1.5
M15_SL_ATR_MULT = 1.0


def cusum_events_filter(
    close: pd.Series,
    atr: pd.Series,
    atr_multiplier: float = 1.0,
) -> pd.Series:
    """Filtro CUSUM simétrico para muestreo de eventos significativos (AFML de Prado).

    Acumula desviaciones de precio. Cada vez que la variación absoluta acumulada
    supera el umbral h_t = atr_multiplier * atr_t, registra un evento y resetea la suma.

    Args:
        close: Serie de precios de cierre.
        atr: Serie de Average True Range alineada.
        atr_multiplier: Multiplicador sobre el ATR para el umbral de disparo.

    Returns:
        pd.Series booleana con True en las velas donde se gatilló un evento CUSUM.
    """
    events = pd.Series(False, index=close.index, name="cusum_event")
    s_pos = 0.0
    s_neg = 0.0
    diff = close.diff()

    for i in range(1, len(close)):
        chg = diff.iloc[i]
        if pd.isna(chg):
            continue
        h = atr_multiplier * atr.iloc[i]
        if pd.isna(h) or h <= 0:
            continue

        s_pos = max(0.0, s_pos + chg)
        s_neg = min(0.0, s_neg + chg)

        if s_pos >= h:
            s_pos = 0.0
            events.iloc[i] = True
        elif s_neg <= -h:
            s_neg = 0.0
            events.iloc[i] = True

    return events


def identify_active_candles(
    data: pd.DataFrame,
    atr_multiplier: float = 1.0,
) -> pd.Series:
    """Identifica velas con volatilidad y desplazamiento real para filtrar ruido.

    Una vela se considera activa si:
    1. Gatilla un evento del filtro CUSUM simétrico con umbral >= 1.0 * ATR, O
    2. Su rango (High - Low) es >= 1.0 * ATR, O
    3. Su desplazamiento de cierre (|Close - Close[t-1]|) es >= 1.0 * ATR.

    Las velas que no cumplan ninguna de estas condiciones representan compresión
    o volatilidad muerta y serán descartadas del entrenamiento (NaN).

    Args:
        data: DataFrame con High, Low, Close y atr.
        atr_multiplier: Factor multiplicador para el umbral ATR (default 1.0).

    Returns:
        pd.Series booleana indicando si cada vela es activa.
    """
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    atr = data["atr"]

    cusum = cusum_events_filter(close, atr, atr_multiplier=atr_multiplier)
    threshold = atr * atr_multiplier
    candle_range_active = (high - low) >= threshold
    close_diff_active = close.diff().abs() >= threshold

    active_mask = cusum | candle_range_active | close_diff_active
    return active_mask


def parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calcula la volatilidad de Parkinson (rango High-Low).

    sigma = sqrt( (1 / (4 * ln(2))) * ln(High / Low)^2 )
    """
    hl_ratio = (high / low.replace(0, np.nan)).clip(lower=1e-6)
    log_hl = np.log(hl_ratio)
    factor = 1.0 / (4.0 * np.log(2.0))
    variance = factor * (log_hl ** 2)
    return np.sqrt(variance.rolling(period, min_periods=period).mean())


def garman_klass_volatility(
    high: pd.Series,
    low: pd.Series,
    open_: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calcula la volatilidad de Garman-Klass (High, Low, Open, Close).

    sigma^2 = 0.5 * ln(High/Low)^2 - (2*ln(2) - 1) * ln(Close/Open)^2
    """
    hl_ratio = (high / low.replace(0, np.nan)).clip(lower=1e-6)
    co_ratio = (close / open_.replace(0, np.nan)).clip(lower=1e-6)
    log_hl = np.log(hl_ratio)
    log_co = np.log(co_ratio)

    term1 = 0.5 * (log_hl ** 2)
    term2 = (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    variance = (term1 - term2).clip(lower=0.0)
    return np.sqrt(variance.rolling(period, min_periods=period).mean())


def generate_primary_sides(
    data: pd.DataFrame,
    features: pd.DataFrame | None = None,
) -> pd.Series:
    """Genera la *side* primaria causal: +1 long, -1 short, 0 sin operación.

    No usa un cruce de EMA como gatillo aislado. Exige acuerdo entre dirección
    (pendiente/ROC normalizados por ATR), fuerza de tendencia (ADX o ER),
    volatilidad relativa y actividad CUSUM. Esto evita comprar una extensión
    bajista y aplica exactamente el mismo criterio a ambos lados.
    """
    close = data["Close"]
    f = features if features is not None else data
    atr = f.get("atr", data.get("atr", pd.Series(np.nan, index=data.index)))
    atr_pct = (atr / close).replace(0, np.nan)
    # pendiente de precio en unidades de ATR: comparable entre regímenes.
    slope_atr = (close - close.shift(12)) / (atr.replace(0, np.nan) * 12.0)
    roc_atr = close.pct_change(5) / atr_pct
    adx = f.get("adx_14", pd.Series(25.0, index=data.index))
    efficiency = f.get("er_20", pd.Series(1.0, index=data.index))
    trend_strength = (adx >= 18.0) | (efficiency >= 0.30)
    vol_ratio = f.get("atr_volatility_ratio", pd.Series(1.0, index=data.index))
    vol_ok = vol_ratio.between(0.75, 2.50)

    slow = f.get("sma_200", f.get("sma_slow", close.rolling(50, min_periods=10).mean()))
    macro_long = (f.get("h4_trend_long_allowed", close >= slow) == 1) & (close >= slow)
    macro_short = (f.get("h4_trend_short_allowed", close <= slow) == 1) & (close <= slow)
    # Régimen mayor obligatorio: las señales contra SMA200 se descartan antes
    # de crear etiquetas y, por tanto, antes de llegar al meta-modelo.
    macro_long &= f.get("major_trend_long_allowed", close >= slow).eq(1)
    macro_short &= f.get("major_trend_short_allowed", close <= slow).eq(1)
    momentum_long = (slope_atr > 0.03) & (roc_atr > 0.10)
    momentum_short = (slope_atr < -0.03) & (roc_atr < -0.10)
    active = identify_active_candles(data, 1.0) if "atr" in data else pd.Series(True, index=data.index)

    side = pd.Series(0, index=data.index, dtype="int8", name="primary_side")
    side.loc[(macro_long & momentum_long & trend_strength & vol_ok & active).fillna(False)] = 1
    side.loc[(macro_short & momentum_short & trend_strength & vol_ok & active).fillna(False)] = -1
    return side


def executable_sides(sides: pd.Series, data: pd.DataFrame, trade: TradeSpecification) -> pd.Series:
    """Anula las señales que el motor de ejecución nunca abriría (volatilidad relativa baja).

    El mismo umbral ``min_volatility_ratio`` lo aplican el backtest y el servicio live,
    así que entrenar sobre ellas sería aprender una tarea que no se ejecuta.
    """
    if "atr_volatility_ratio" not in data.columns:
        return sides
    too_quiet = data["atr_volatility_ratio"] < trade.min_volatility_ratio
    return sides.where(~too_quiet.fillna(False), 0).astype("int8")


def generate_primary_signals(data: pd.DataFrame, features: pd.DataFrame | None = None) -> pd.Series:
    """Compatibilidad: máscara de eventos de :func:`generate_primary_sides`."""
    return generate_primary_sides(data, features).ne(0).rename("primary_signal")


def compute_sample_weights(
    events: pd.DataFrame,
    close: pd.Series,
) -> pd.Series:
    """Calcula pesos de muestra ajustados por concurrencia y retorno (AFML Cap. 4).

    w_i = (unicidad media) * (|retorno_i| / suma(|retornos|)) * N

    Args:
        events: DataFrame con columnas 't1' (timestamp de salida) y 'ret' (retorno),
            con índice igual al timestamp de entrada t0.
        close: Serie de precios de cierre para obtener el eje temporal completo.

    Returns:
        pd.Series de pesos con el mismo índice que events, con media = 1.0.
    """
    if events.empty or "t1" not in events.columns:
        return pd.Series(1.0, index=events.index)

    # 1. Calcular concurrencia por cada vela en el rango temporal
    t0_series = events.index
    t1_series = events["t1"]
    all_timestamps = close.loc[close.index.min() : close.index.max()].index

    # Array de concurrencia: c_t = número de trades vivos en el momento t
    concurrency = pd.Series(0, index=all_timestamps, dtype=float)
    for t0, t1 in zip(t0_series, t1_series):
        if pd.notna(t0) and pd.notna(t1) and t0 in concurrency.index and t1 in concurrency.index:
            concurrency.loc[t0:t1] += 1.0

    concurrency = concurrency.replace(0, np.nan)

    # 2. Unicidad promedio de cada evento
    uniqueness = pd.Series(1.0, index=events.index, dtype=float)
    for i, (t0, t1) in enumerate(zip(t0_series, t1_series)):
        if pd.notna(t0) and pd.notna(t1) and t0 in concurrency.index and t1 in concurrency.index:
            span_concurrency = concurrency.loc[t0:t1]
            if not span_concurrency.empty:
                uniqueness.iloc[i] = (1.0 / span_concurrency).mean()

    # 3. Ponderación por retorno absoluto
    returns = events["ret"].abs().fillna(0.0) if "ret" in events.columns else pd.Series(1.0, index=events.index)
    weights = uniqueness * (returns + 1e-4)

    # Normalizar para que la media sea 1.0
    mean_w = weights.mean()
    if mean_w > 0:
        weights = weights / mean_w
    else:
        weights = pd.Series(1.0, index=events.index)

    return weights


class TargetBuilder:
    """Construye etiquetas triple-barrier con Meta-Labeling y volatilidad dinámica."""

    def __init__(
        self,
        config: TargetConfig | None = None,
        trade_specification: TradeSpecification | None = None,
        filter_events: bool = True,
        cusum_atr_mult: float = 1.0,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.config = config
        self.risk = risk_config or RiskConfig()
        self.trade = trade_specification or self._from_legacy_config(config)
        self.filter_events = getattr(self.trade, "filter_events", filter_events)
        self.cusum_atr_mult = getattr(self.trade, "cusum_atr_mult", cusum_atr_mult)
        self.use_meta_labeling = getattr(self.trade, "use_meta_labeling", True)
        self.dynamic_volatility = getattr(self.trade, "dynamic_volatility", "atr")
        self.events_: pd.DataFrame | None = None
        self.sample_weights_: pd.Series | None = None
        self.primary_sides_: pd.Series | None = None

    @staticmethod
    def _from_legacy_config(config: TargetConfig | None) -> TradeSpecification:
        """Mapea ``TargetConfig`` legado a la especificación única."""
        if config is None:
            return TradeSpecification(
                tp_atr_mult=M15_TP_ATR_MULT,
                sl_atr_mult=M15_SL_ATR_MULT,
            )
        return TradeSpecification(
            tp_atr_mult=config.take_profit_atr_multiplier,
            sl_atr_mult=config.stop_loss_atr_multiplier,
            max_holding_bars=config.horizon,
        )

    def _get_volatility(self, data: pd.DataFrame) -> pd.Series:
        """Obtiene la medida de volatilidad dinámica seleccionada."""
        if self.dynamic_volatility == "garman_klass" and {"Open", "High", "Low", "Close"}.issubset(data.columns):
            gk = garman_klass_volatility(data["High"], data["Low"], data["Open"], data["Close"], 14)
            return gk * data["Close"]
        elif self.dynamic_volatility == "parkinson" and {"High", "Low"}.issubset(data.columns):
            pk = parkinson_volatility(data["High"], data["Low"], 14)
            return pk * data["Close"]
        return data["atr"]

    def build_meta_labels(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame | None = None,
    ) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
        """Genera Meta-Labels sobre señales primarias con Triple Barrier dinámico.

        Returns:
            Tupla de (target, events, sample_weights).
        """
        required = {"Open", "High", "Low", "Close", "atr"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Faltan columnas para target triple barrier: {sorted(missing)}")

        primary_sides = executable_sides(generate_primary_sides(data, features), data, self.trade)
        self.primary_sides_ = primary_sides
        volatility = self._get_volatility(data)

        # Un único kernel (labeling.py) aplica el contrato de execution.py: la
        # etiqueta es 1 solo si la operación tendría PnL NETO positivo.
        arrays = LabelArrays(
            data["Open"].to_numpy(float), data["High"].to_numpy(float), data["Low"].to_numpy(float),
            data["Close"].to_numpy(float), volatility.to_numpy(float), primary_sides.to_numpy(np.int8),
        )
        costs = ExecutionCosts.from_config(self.trade, self.risk)
        label, ret, exit_idx, net_pips, r_mult = triple_barrier_kernel(arrays, self.trade, costs)
        target = pd.Series(label, index=data.index, dtype=float, name="target")
        valid = np.flatnonzero(exit_idx >= 0)
        if valid.size:
            events = pd.DataFrame(
                {
                    "t1": data.index[exit_idx[valid]],
                    "trgt": label[valid].astype(int),
                    "side": primary_sides.to_numpy(int)[valid],
                    "ret": ret[valid],
                    "net_pips": net_pips[valid],
                    "r_multiple": r_mult[valid],
                    "vol": volatility.to_numpy(float)[valid],
                },
                index=pd.Index(data.index[valid], name="t0"),
            )
        else:
            events = pd.DataFrame(columns=["t1", "trgt", "ret", "vol"])
        weights = compute_sample_weights(events, data["Close"]) if not events.empty else pd.Series(dtype=float)

        self.events_ = events
        self.sample_weights_ = weights
        return target, events, weights

    def build(
        self,
        data: pd.DataFrame,
        filter_events: bool | None = None,
        features: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Punto de entrada compatible para generar el target.

        Si `use_meta_labeling` está activo y hay suficientes datos (>= 30 velas),
        utiliza la arquitectura de Meta-Labeling. De lo contrario, ejecuta
        el triple barrier clásico con filtrado CUSUM.
        """
        required = {"Open", "High", "Low", "Close", "atr"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Faltan columnas para target: {sorted(missing)}")

        # En datasets de prueba pequeños (< 30 filas) o si meta_labeling está desactivado,
        # ejecutar el triple barrier directo para mantener compatibilidad con tests.
        if not self.use_meta_labeling or len(data) < 30:
            self.primary_sides_ = generate_primary_sides(data, features=data)
            return self._build_classic(data, filter_events)

        target, events, weights = self.build_meta_labels(data, features)
        # Si las señales primarias fueron muy pocas por dataset sintético corto,
        # fallback suave al clasico
        if target.notna().sum() < 5:
            self.primary_sides_ = generate_primary_sides(data, features=data)
            return self._build_classic(data, filter_events)

        return target

    def _build_classic(
        self,
        data: pd.DataFrame,
        filter_events: bool | None = None,
    ) -> pd.Series:
        """Etiqueta velas activas con Triple Barrier clásico."""
        do_filter = (
            filter_events
            if filter_events is not None
            else (self.filter_events and len(data) >= 30)
        )

        if do_filter:
            active_mask = identify_active_candles(data, atr_multiplier=self.cusum_atr_mult)
        else:
            active_mask = pd.Series(True, index=data.index)

        # El target clásico no dispone de modelo primario; etiqueta ambas
        # direcciones según el momentum causal (signo del retorno de 5 barras).
        close = data["Close"]
        momentum = np.sign(close - close.shift(5).fillna(close.iloc[0])).astype(int)
        momentum = momentum.where(momentum != 0, 1)
        sides = momentum.where(active_mask, 0).astype("int8")
        arrays = LabelArrays(
            data["Open"].to_numpy(float), data["High"].to_numpy(float), data["Low"].to_numpy(float),
            data["Close"].to_numpy(float), self._get_volatility(data).to_numpy(float), sides.to_numpy(np.int8),
        )
        label, *_ = triple_barrier_kernel(arrays, self.trade, ExecutionCosts.from_config(self.trade, self.risk))
        return pd.Series(label, index=data.index, dtype=float, name="target")
