# Este archivo: parametros del pipeline en un solo lugar.
# config.py
"""Configuración centralizada del pipeline.

Mantener los parámetros en dataclasses hace que cada corrida sea explícita,
serializable y fácil de sustituir por YAML/JSON en una siguiente iteración.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class DataConfig:
    symbol: str = "EURUSD=X"
    start: str = "2024-01-01"
    end: str = "2026-12-31"
    interval: str = "15m"
    minimum_rows: int = 40_000
    synthetic_rows: int = 50_000
    synthetic_seed: int = 42


@dataclass
class FeatureConfig:
    # Ventanas M15 equivalentes a las escalas temporales H1 originales.
    sma_fast: int = 40
    sma_slow: int = 200
    ema_fast: int = 48
    ema_slow: int = 104
    macd_signal: int = 36
    rsi_period: int = 14
    bb_period: int = 80
    bb_std: float = 2.0
    atr_period: int = 56
    volume_period: int = 80
    correlation_threshold: float = 0.90
    # Parámetros institucionales (López de Prado)
    frac_diff_d: float = 0.40
    frac_diff_threshold: float = 1e-4
    cmf_period: int = 20
    mda_pruning: bool = True
    mda_max_features: int = 8


@dataclass
class TargetConfig:
    # Cuatro velas M15: horizonte de una hora que filtra ruido de t+1.
    horizon: int = 2
    use_atr_barriers: bool = True
    # M15: TP más cercano para evitar una clase positiva demasiado rara.
    take_profit_atr_multiplier: float = 1.5
    stop_loss_atr_multiplier: float = 1.0
    # Fallback para datasets donde no sea posible calcular ATR.
    take_profit_pct: float = 0.0010
    stop_loss_pct: float = 0.0008


@dataclass(frozen=True)
class TradeSpecification:
    """Contrato único para target, backtest y ejecución paper/live.

    Attributes:
        tp_atr_mult: Multiplicador ATR para el take-profit.
        sl_atr_mult: Multiplicador ATR para el stop-loss.
        max_holding_bars: Número máximo de velas posteriores a la entrada.
        entry_price: Regla de entrada, ``next_open`` o ``current_close``.
        spread_pips: Spread total usado para simular bid/ask.
        one_way_commission_per_lot: Comisión por lado y lote estándar.
        max_open_trades: Límite duro de posiciones simultáneas.
        use_meta_labeling: Si True, entrena el clasificador secundario sobre señales primarias.
        dynamic_volatility: Tipo de volatilidad dinámica ("atr", "garman_klass", "parkinson").
    """

    # Triple-barrier M15: R:R 1.5:1 (break-even teórico 40%).
    tp_atr_mult: float = 1.5
    sl_atr_mult: float = 1.0
    max_holding_bars: int = 5
    entry_price: Literal["next_open", "current_close"] = "next_open"
    spread_pips: float = 0.8
    one_way_commission_per_lot: float = 3.5
    max_open_trades: int = 1
    filter_events: bool = True
    cusum_atr_mult: float = 1.0
    use_meta_labeling: bool = True
    dynamic_volatility: Literal["atr", "garman_klass", "parkinson"] = "atr"
    # Filtro de volatilidad relativa compartido por labels, backtest y live: una
    # señal con atr_volatility_ratio inferior no se ejecuta ni se etiqueta.
    min_volatility_ratio: float = 0.90

    @property
    def round_trip_commission_per_lot(self) -> float:
        """Devuelve la comisión total por lote para abrir y cerrar."""
        return 2.0 * self.one_way_commission_per_lot


@dataclass
class SplitConfig:
    test_size: float = 0.20
    n_splits: int = 5
    # Debe cubrir el horizonte del target para aislar etiquetas con futuro.
    gap: int = 4
    validation_size: float = 0.20
    train_size: float = 0.60


@dataclass
class ModelConfig:
    """Hiperparámetros del estimador, calibración y política de umbral.

    Attributes:
        n_estimators: Número de árboles en el bosque.
        max_depth: Profundidad máxima por árbol.
        min_samples_leaf: Mínimo de muestras por hoja.
        max_features: Fracción de features consideradas en cada split.
        random_state: Semilla para reproducibilidad.
        class_weight: Estrategia de ponderación de clases.
        default_threshold: Umbral inicial antes de la optimización.
        min_precision: Precisión mínima requerida para candidatos a umbral (>52%).
        min_recall: Recall mínimo requerido.
        min_signal_fraction: Fracción mínima de señales positivas requerida.
        calibrate: Si ``True``, aplica calibración de probabilidades.
        calibration_method: Método de calibración ("isotonic" o "sigmoid").
        use_sample_weights: Ponderar muestras por concurrencia y retorno (AFML cap 4).
        asymmetric_fp_penalty: Penalizador multiplicativo sobre falsos positivos.
    """

    # --- Estimador base (regularización extrema) ---
    n_estimators: int = 500
    max_depth: Optional[int] = 4
    # Con ~2.8k muestras, 35 aplasta las hojas hacia la probabilidad a priori.
    min_samples_leaf: int = 30
    min_samples_split: int = 40
    max_features: str = "sqrt"
    random_state: int = 42
    class_weight: str | dict = field(default_factory=lambda: {0: 1.0, 1: 5.0})
    default_threshold: float = 0.5000
    # Piso de precision para umbral; por debajo de la tasa base no se opera.
    min_precision: float = 0.35
    min_recall: float = 0.15
    min_signal_fraction: float = 0.02

    # --- Calibración y ponderación de muestras ---
    # Desactivada por defecto: isotonic/sigmoid sobre una validación pequeña
    # puede convertir un RF disperso en un único escalón.
    calibrate: bool = True
    calibration_method: Literal["sigmoid", "isotonic"] = "isotonic"
    calibration_cv: int = 3
    use_sample_weights: bool = True
    asymmetric_fp_penalty: float = 1.25

    # --- Política de umbral con restricción de activación ---
    min_activation_rate: float = 0.005
    threshold_grid_start: float = 0.45
    threshold_grid_end: float = 0.70
    threshold_grid_step: float = 0.0050
    min_trades_for_threshold: int = 20
    # Un ciclo sin un PF validado no es operable: se desactiva, nunca se fuerza
    # un umbral por F1/recall.
    target_profit_factor: float = 1.25

    # --- Extensiones v2 (desactivadas por defecto: compatibilidad rf_v001) ---
    # "rf" = Random Forest legado; "ensemble" = RF + ExtraTrees + GBM con
    # pesos convexos OOF (ver ensemble.py).
    model_type: Literal["rf", "ensemble"] = "rf"
    ensemble_members: tuple[str, ...] = ("rf", "et", "hgb")
    tune_hyperparameters: bool = False
    tuning_iterations: int = 6
    inner_splits: int = 3
    inner_gap: int = 5
    # True → MonotoneSplineCalibrator (nudos en cuantiles, CV por Brier,
    # proyección isotónica). False → spline uniforme legado.
    robust_calibration: bool = False
    # True → si VAL no valida edge financiero el ciclo no opera (threshold=+inf).
    abstain_without_edge: bool = False
    # False → el umbral puede validarse aunque el lado primario solo no tenga PF>1.
    require_primary_edge: bool = True
    # -1 = todos los núcleos. Los workers de multiprocessing fijan 1 para
    # evitar sobre-suscripción (procesos x hilos > núcleos).
    n_jobs: int = -1


@dataclass
class RiskConfig:
    initial_capital: float = 10_000.0
    risk_per_trade: float = 0.01
    lot_size_units: int = 100_000
    pip_size: float = 0.0001
    pip_value_per_standard_lot: float = 10.0
    max_lot_size: float = 5.0
    slippage_pips: float = 0.0
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.10


@dataclass
class SessionConfig:
    enabled: bool = True
    start_hour_utc: int = 12
    end_hour_utc: int = 16


def _percentile_grid() -> tuple[float, ...]:
    return tuple(50.0 + 2.5 * i for i in range(20))  # P50 … P97.5


@dataclass
class ActivationConfig:
    """Criterios financieros para pasar de ``RESEARCH_ONLY`` a ``VALIDATED``.

    Todos son configurables y se evalúan **netos de costes**. Ninguno mira
    accuracy: la activación depende de expectativa, profit factor, drawdown y
    consistencia entre folds OOS.
    """

    # --- selección en validation (por fold) ---
    min_val_trades: int = 30
    val_min_profit_factor: float = 1.10
    val_max_drawdown: float = 0.20
    # Nivel de confianza del IC bootstrap usado al *seleccionar* candidatos en validation
    # (más laxo que ``ci_level`` del filtro final OOS: la selección no es la puerta de activación).
    val_ci_level: float = 0.80
    threshold_percentiles: tuple[float, ...] = field(default_factory=_percentile_grid)
    sessions_utc: tuple[tuple[int, int], ...] = ((12, 16), (7, 12), (7, 16), (7, 21))
    # El ensamble solo sustituye a un baseline simple si su score de validation
    # lo supera por este margen relativo.
    ensemble_margin: float = 0.10
    # --- activación sobre el agregado OOS ---
    min_oos_trades: int = 100
    min_profit_factor: float = 1.15
    max_drawdown: float = 0.15
    min_positive_fold_fraction: float = 0.60
    min_folds_with_trades: int = 3
    ci_level: float = 0.90
    n_bootstrap: int = 1000
    bootstrap_seed: int = 7
    min_psr: float = 0.90
    cost_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0)
    # Multiplicador de coste que la expectativa OOS debe tolerar (>0).
    required_cost_multiplier: float = 1.5


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    trade: TradeSpecification = field(default_factory=TradeSpecification)
    session: SessionConfig = field(default_factory=SessionConfig)
    activation: ActivationConfig = field(default_factory=ActivationConfig)
