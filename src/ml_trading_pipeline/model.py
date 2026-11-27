# Este archivo: el clasificador del proyecto (random forest + calibracion).
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import brier_score_loss, f1_score, log_loss, precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
logger = logging.getLogger(__name__)


def fallback_threshold(probabilities: np.ndarray | pd.Series, percentile: float = 85.0,
                        minimum: float = 0.0) -> float:
    """Threshold finito que mantiene activación aun con probabilidades empatadas.

    En un modelo comprimido, el cuantil puede coincidir para todas las muestras.
    Se resta un epsilon relativo para que el fallback genere señales observables
    y se registra una alerta explícita para impedir confundirlo con validación.
    """
    p = np.asarray(probabilities, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        logger.warning("THRESHOLD FALLBACK: probabilidades vacías; usando 0.50")
        return 0.50
    q = float(np.percentile(p, percentile))
    threshold = max(float(minimum), q)
    # Con empates exactos, >= q puede activar 100%; con q-ε al menos activa el
    # bloque superior, y sigue siendo un umbral finito y auditable.
    if np.sum(p >= threshold) == 0 or np.unique(p).size == 1:
        threshold = max(float(minimum), threshold - max(1e-6, abs(threshold) * 1e-6))
    logger.warning(
        "THRESHOLD FALLBACK ACTIVADO: no hubo edge financiero validado; "
        "percentil=%.1f threshold=%.6f activacion=%.2f%%",
        percentile, threshold, 100.0 * float(np.mean(p >= threshold)),
    )
    return threshold


def precision_threshold_fallback(
    probabilities: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    min_precision: float = 0.45,
    base_precision: float = 0.35,
    max_activation: float = 0.15,
) -> tuple[float, dict[str, float | str]]:
    """Busca threshold por precisión y densidad, nunca por percentil ciego.

    Si el modelo no logra siquiera la tasa base, devuelve un threshold finito
    dentro del rango observado (P85 o media + 1.5 sigma) y deja una alerta.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y_true).astype(int)
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if p.size == 0:
        return 0.500001, {"precision": 0.0, "activation": 0.0, "reason": "empty_validation"}
    candidates = []
    # Umbrales en valores observados + epsilon: evita depender de la escala
    # nominal [0,1] cuando las probabilidades están comprimidas.
    pmax = float(np.nanmax(p))
    thresholds = np.unique(p)  # nunca genera valores superiores a Pmax_val
    for threshold in thresholds:
        pred = p >= threshold
        activation = float(pred.mean())
        if not (0.0 < activation <= max_activation):
            continue
        precision = float(y[pred].mean()) if pred.any() else 0.0
        candidates.append((precision, activation, float(threshold)))
    eligible = [c for c in candidates if c[0] >= min_precision]
    if eligible:
        precision, activation, threshold = max(eligible, key=lambda c: (c[0], -c[1], c[2]))
        logger.warning(
            "THRESHOLD FALLBACK POR PRECISION: threshold=%.6f precision=%.3f activacion=%.2f%%",
            threshold, precision, activation * 100,
        )
        return threshold, {"precision": precision, "activation": activation, "reason": "precision_ge_045"}
    # No se permite seleccionar ruido con precisión inferior a la tasa base.
    logger.warning(
        "THRESHOLD RECHAZADO: ningún umbral alcanza precision >= %.2f (base %.2f); "
        "se usa P85 acotado a Pmax para mantener un threshold ejecutable",
        min_precision, base_precision,
    )
    p85 = float(np.percentile(p, 85.0))
    mean_sigma = float(np.mean(p) + 1.5 * np.std(p))
    threshold = min(pmax, max(p85, mean_sigma))
    activation = float(np.mean(p >= threshold))
    return threshold, {"precision": 0.0, "activation": activation, "reason": "precision_below_base_p85"}


@dataclass
class ModelConfig:
    """Configuración e hiperparámetros para TradingClassifier."""
    n_estimators: int = 400
    max_depth: int = 4
    min_samples_leaf: int = 30
    min_samples_split: int = 40
    max_features: str | float = "sqrt"
    class_weight: str | dict | None = field(default_factory=lambda: {0: 1.0, 1: 5.0})
    min_impurity_decrease: float = 0.0
    random_state: int = 42
    default_threshold: float = 0.50
    min_precision: float = 0.35
    min_activation_rate: float = 0.05
    threshold_grid_start: float = 0.32
    threshold_grid_end: float = 0.52
    threshold_grid_step: float = 0.005  
    calibrate: bool = True
    calibration_method: str = "isotonic"
    asymmetric_fp_penalty: float = 1.0
    min_recall: float = 0.50


class ThresholdResult(NamedTuple):
    """Resultado de la optimización de umbral.

    Attributes:
        threshold: Umbral seleccionado para la decisión binaria.
        f1: F1-Score alcanzado en validación con el umbral seleccionado.
        precision: Precisión alcanzada en validación.
        activation_rate: Fracción de muestras predichas como clase 1.
        reason: Etiqueta que describe la rama de selección utilizada.
    """

    threshold: float
    f1: float
    precision: float
    activation_rate: float
    reason: str


class PrefitSplineCalibratorWrapper(BaseEstimator, ClassifierMixin):
    """Calibración B-Spline cúbica sobre un estimador pre-entrenado.

    Modos:
        * ``robust=False`` (legado, compatible con artefactos ``rf_v001``):
          SplineTransformer uniforme de ``n_knots`` + logística ``C=1``.
        * ``robust=True``: :class:`~ml_trading_pipeline.calibration.MonotoneSplineCalibrator`
          (logit + nudos en cuantiles + selección CV de nudos/C por Brier +
          proyección isotónica). Preserva el orden de las señales.
    """

    def __init__(self, base_estimator, n_knots=5, robust=False, calibrator_params=None):
        self.base_estimator = base_estimator
        self.n_knots = n_knots
        self.robust = robust
        self.calibrator_params = calibrator_params
        self.calibrator = make_pipeline(
            SplineTransformer(n_knots=self.n_knots, degree=3),
            LogisticRegression(C=1.0, max_iter=1000),
        )

    # Contrato de features delegado: permite a ModelArtifact persistir
    # exactamente las columnas que espera el estimador base.
    @property
    def feature_names_in_(self):
        return getattr(self.base_estimator, "feature_names_in_")

    @property
    def n_features_in_(self):
        return getattr(self.base_estimator, "n_features_in_")

    def _raw(self, X) -> np.ndarray:
        return self.base_estimator.predict_proba(X)[:, 1]

    def fit(self, X_val, y_val):
        raw_probs = self._raw(X_val)
        y_arr = np.asarray(y_val).astype(int)
        if np.unique(y_arr).size < 2:
            raise ValueError("La muestra de calibración debe contener ambas clases")
        if getattr(self, "robust", False):
            from .calibration import MonotoneSplineCalibrator

            self.robust_calibrator_ = MonotoneSplineCalibrator(**(self.calibrator_params or {}))
            self.robust_calibrator_.fit(raw_probs, y_arr)
        else:
            self.calibrator.fit(raw_probs.reshape(-1, 1), y_arr)
        self.classes_ = np.asarray(self.base_estimator.classes_)
        return self

    def predict_proba(self, X):
        raw_probs = self._raw(X)
        robust = getattr(self, "robust_calibrator_", None)
        if robust is not None:
            p = robust.predict(raw_probs)
            return np.column_stack([1.0 - p, p])
        return self.calibrator.predict_proba(raw_probs.reshape(-1, 1))

    def predict_raw_proba(self, X) -> np.ndarray:
        """P(y=1) del estimador base, antes de calibrar (diagnóstico)."""
        return self._raw(X)

    def describe(self) -> dict:
        robust = getattr(self, "robust_calibrator_", None)
        if robust is not None:
            return robust.describe()
        return {"method": "legacy_uniform_bspline", "n_knots": self.n_knots, "C": 1.0}

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
class TradingClassifier:
    """Clasificador binario calibrado para señales de trading.

    Encapsula un ``RandomForestClassifier`` regularizado de forma moderada con soporte nativo
    para ponderación de muestras (sample weights por concurrencia y retorno),
    penalización asimétrica de falsos positivos y calibración suave mediante
    B-Splines + regresión logística para producir probabilidades continuas.

    Parameters:
        config: Instancia de ``ModelConfig`` con todos los hiperparámetros.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Inicializa RandomForestClassifier con profundidad suficiente y hojas proporcionales."""
        self.config = config
        self._rf_estimator = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            min_samples_split=getattr(config, "min_samples_split", 8),
            min_impurity_decrease=getattr(config, "min_impurity_decrease", 0.0),
            max_features=config.max_features,
            class_weight=config.class_weight,
            random_state=config.random_state,
            n_jobs=getattr(config, "n_jobs", -1),
        )
        self.calibration_report_: dict[str, Any] = {}
        self._base_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", self._rf_estimator),
            ]
        )
        self.model: Any = self._rf_estimator
        self.threshold: float = config.default_threshold
        self.threshold_selection_reason: str = "default"
        self._threshold_result: ThresholdResult | None = None
        self.feature_columns_: list[str] | None = None
        self.feature_fill_values_: pd.Series | None = None
        self.low_variance_probability_: bool = False
        self.class_weight_: dict[int, float] | str = getattr(
            config, "class_weight", "balanced_subsample"
        )
        self.feature_dtypes_: dict[str, str] = {}

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica el contrato de auditoría aprendido exclusivamente en Train."""
        if self.feature_columns_ is None:
            return X
        missing = [c for c in self.feature_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Features faltantes tras auditoría: {missing}")
        return X.loc[:, self.feature_columns_]

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: pd.Series | np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """Entrena el estimador con ponderación de muestras sin distorsionar la distribución."""
        weights = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float).copy()
            # Normalizar pesos para mantener la escala del gradiente
            if weights.sum() > 0:
                weights = weights / weights.mean()

        # Penalizar Falsos Positivos SOLO si no se usó rebalanceo físico por undersampling
        asymmetric_penalty = getattr(self.config, "asymmetric_fp_penalty", 1.0)
        if asymmetric_penalty != 1.0 and sample_weight is None:
            y_arr = np.asarray(y_train).astype(int)
            if weights is None:
                weights = np.ones(len(y_train), dtype=float)
            weights[y_arr == 0] *= float(asymmetric_penalty)

        # Auditoría causal: eliminar constantes y redundantes sólo con Train.
        X_fit = X_train.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        X_fit = X_fit.fillna(X_fit.median()).fillna(0.0)
        vt = VarianceThreshold(threshold=1e-12).fit(X_fit)
        X_fit = X_fit.loc[:, X_fit.columns[vt.get_support()]]
        if X_fit.shape[1] > 1:
            corr = X_fit.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            redundant = [c for c in upper.columns if (upper[c] > 0.95).any()]
            X_fit = X_fit.drop(columns=redundant, errors="ignore")
        if X_fit.shape[1] == 0:
            raise ValueError("Todas las features fueron eliminadas por varianza/correlación")
        self.feature_columns_ = list(X_fit.columns)
        self.feature_fill_values_ = X_fit.median()
        self.feature_dtypes_ = {c: str(X_fit[c].dtype) for c in self.feature_columns_}
        dynamic_leaf = max(30, int(len(X_fit) * 0.02))
        counts = pd.Series(np.asarray(y_train)).value_counts()
        if {0, 1}.issubset(set(counts.index)):
            # Peso por fold: evita que el bosque aprenda la tasa base cuando
            # la prevalencia de la clase rentable cae al 15%.
            positive_weight = max(5.0, float(counts[0] / max(counts[1], 1)))
            self.class_weight_ = {0: 1.0, 1: positive_weight}
        else:
            self.class_weight_ = "balanced_subsample"
        self._rf_estimator.set_params(
            min_samples_leaf=dynamic_leaf,
            min_samples_split=max(2, min(40, dynamic_leaf * 2)),
            min_impurity_decrease=float(getattr(self.config, "min_impurity_decrease", 0.0)),
            class_weight=self.class_weight_,
        )

        model_type = getattr(self.config, "model_type", "rf")
        if model_type == "ensemble":
            # Ensamble RF + ExtraTrees + Gradient Boosting con pesos convexos
            # aprendidos sobre predicciones OOF walk-forward de Train.
            from .ensemble import ProbabilityEnsemble

            self._rf_estimator = ProbabilityEnsemble(
                members=tuple(getattr(self.config, "ensemble_members", ("rf", "et", "hgb"))),
                class_weight=self.class_weight_,
                min_samples_leaf=dynamic_leaf,
                max_depth=getattr(self.config, "max_depth", 4),
                n_estimators=getattr(self.config, "n_estimators", 300),
                tune=bool(getattr(self.config, "tune_hyperparameters", False)),
                n_iter=int(getattr(self.config, "tuning_iterations", 6)),
                inner_splits=int(getattr(self.config, "inner_splits", 3)),
                gap=int(getattr(self.config, "inner_gap", 5)),
                random_state=getattr(self.config, "random_state", 42),
                n_jobs=getattr(self.config, "n_jobs", -1),
            )
            self._rf_estimator.fit(X_fit, y_train, sample_weight=weights)
            self.model = self._rf_estimator
        else:
            # 1. Ajuste del RandomForest base en Train
            self._rf_estimator.fit(X_fit, y_train, sample_weight=weights)

        # Diagnóstico post-fit: una dispersión menor a 8 pp significa que el
        # bosque está devolviendo casi la tasa base. Reajustar profundidad y
        # hojas antes de calibrar evita congelar ese colapso en el calibrador.
        if X_val is not None and model_type != "ensemble":
            X_val_fit = self._prepare_features(X_val).replace([np.inf, -np.inf], np.nan)
            X_val_fit = X_val_fit.fillna(self.feature_fill_values_).fillna(0.0)
            base_val = self._rf_estimator.predict_proba(X_val_fit)
            classes = getattr(self._rf_estimator, "classes_", np.array([0, 1]))
            pidx = int(np.flatnonzero(np.asarray(classes) == 1)[0]) if 1 in classes else 0
            base_probs = base_val[:, pidx]
            p10, p90 = np.nanpercentile(base_probs, [10, 90])
            val_std = float(np.nanstd(base_probs))
            if val_std < 0.02 or (p90 - p10) < 0.08:
                self.low_variance_probability_ = True
                logger.warning(
                    "Low Variance Probability: std=%.4f P90-P10=%.4f; refitting RF with deeper trees",
                    val_std, p90 - p10,
                )
                self._rf_estimator = RandomForestClassifier(
                    n_estimators=max(300, int(getattr(self.config, "n_estimators", 100))),
                    max_depth=min(5, max(4, int(getattr(self.config, "max_depth", 4)) + 1)),
                    min_samples_leaf=dynamic_leaf,
                    min_samples_split=max(2, min(40, dynamic_leaf * 2)),
                    min_impurity_decrease=0.0,
                    max_features=getattr(self.config, "max_features", "sqrt"),
                    class_weight=self.class_weight_,
                    random_state=getattr(self.config, "random_state", 42),
                    n_jobs=getattr(self.config, "n_jobs", -1),
                )
                self._rf_estimator.fit(X_fit, y_train, sample_weight=weights)

        # 2. Calibración causal usando Validation como muestra de calibración.
        # El wrapper manual evita depender de la API/versionado de
        # CalibratedClassifierCV y conserva el RF entrenado exclusivamente en
        # Train.
        if self.config.calibrate and X_val is not None and y_val is not None:
            # Verificar que el modelo base tenga varianza antes de calibrar
            X_val_fit = self._prepare_features(X_val).replace([np.inf, -np.inf], np.nan)
            X_val_fit = X_val_fit.fillna(self.feature_fill_values_).fillna(0.0)
            val_preds_base = self._rf_estimator.predict_proba(X_val_fit)[:, 1]
            if np.std(val_preds_base) > 1e-4:
                calibrator = PrefitSplineCalibratorWrapper(
                    base_estimator=self._rf_estimator,
                    robust=bool(getattr(self.config, "robust_calibration", False)),
                )
                calibrator.fit(X_val_fit, y_val)
                self.model = calibrator
                self._base_pipeline = calibrator

                calibrated_val = calibrator.predict_proba(X_val_fit)[:, 1]
                val_logloss = float(log_loss(y_val, calibrated_val, labels=[0, 1]))
                val_brier = float(brier_score_loss(y_val, calibrated_val))
                self.calibration_report_ = {
                    **calibrator.describe(),
                    "val_brier_raw": float(brier_score_loss(y_val, np.clip(val_preds_base, 0, 1))),
                    "val_brier_calibrated": val_brier,
                    "val_logloss_calibrated": val_logloss,
                }
                logger.info(
                    "Calibración %s: log_loss=%.4f brier=%.4f P50=%.4f",
                    "spline", val_logloss, val_brier,
                    float(np.median(calibrated_val)),
                )
                if val_logloss >= 0.50 or val_brier >= 0.20:
                    logger.warning(
                        "Calibración fuera de objetivo: log_loss=%.4f (objetivo <0.50), "
                        "brier=%.4f (objetivo <0.20)", val_logloss, val_brier,
                    )
                return
            else:
                logger.warning(
                    "Probabilidades del modelo base con varianza nula; omitiendo calibración."
                )

    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Devuelve P(clase=1) para cada muestra.

        Parameters:
            X: Matriz de features.

        Returns:
            Array 1-D con las probabilidades de la clase positiva.
        """
        X_pred = self._prepare_features(X).replace([np.inf, -np.inf], np.nan)
        X_pred = X_pred.fillna(self.feature_fill_values_).fillna(0.0)
        probabilities = self.model.predict_proba(X_pred)
        classes = getattr(self.model, "classes_", None)
        if probabilities.shape[1] == 1:
            return np.ones(len(X_pred)) if classes is not None and int(classes[0]) == 1 else np.zeros(len(X_pred))
        positive_idx = int(np.flatnonzero(np.asarray(classes) == 1)[0]) if classes is not None else 1
        return probabilities[:, positive_idx]

    def assert_probability_variance(self, probabilities: np.ndarray, context: str = "inference") -> None:
        """Impide publicar un modelo cuya salida sea la probabilidad a priori."""
        std = float(np.nanstd(np.asarray(probabilities, dtype=float)))
        if std < 0.01:
            raise ValueError(
                f"El modelo generó probabilidades sin varianza (std ~ 0) en {context}: {std:.6f}"
            )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Genera predicciones binarias.
        
        Parameters:
            X: Matriz de features.

        Returns:
            Array 1-D de enteros {0, 1}.
        """
        return (self.predict_probability(X) >= self.threshold).astype(int)

    def optimize_threshold(
        self,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
        min_precision: float | None = None,
    ) -> float:
        """Optimiza el umbral maximizando F1 con restricción de activación.

        La política de selección opera en tres ramas con fallback progresivo:

        1. **Rama principal**: Busca el umbral que maximiza F1-Score entre todos
           los candidatos que satisfacen *simultáneamente*:
           - ``precision >= min_precision``
           - ``activation_rate >= min_activation_rate``

        2. **Rama relajada**: Si ningún candidato cumple ambas restricciones,
           relaja la precisión mínima y busca el mejor F1 que satisfaga solo
           la restricción de activación.

        3. **Rama cuantil**: Si el modelo está completamente colapsado (ningún
           umbral produce la activación mínima), usa el cuantil de probabilidad
           que fuerza la activación objetivo.

        Parameters:
            X_validation: Features del set de validación.
            y_validation: Etiquetas del set de validación.
            min_precision: Precisión mínima requerida. Si es ``None``, usa el
                valor de ``config.min_precision``.

        Returns:
            El umbral óptimo seleccionado.

        Raises:
            ValueError: Si la validación está vacía o los parámetros son inválidos.
        """
        required_precision = (
            self.config.min_precision if min_precision is None else min_precision
        )
        probabilities = self.predict_probability(X_validation)
        n_samples = len(probabilities)

        if n_samples == 0:
            raise ValueError("La partición de validación no puede estar vacía.")
        if not 0.0 <= required_precision <= 1.0:
            raise ValueError("min_precision debe estar entre 0 y 1.")

        min_activation = self.config.min_activation_rate
        required_positive = max(1, int(np.ceil(n_samples * min_activation)))

        # --- Barrido de umbrales ---
        thresholds = np.arange(
            self.config.threshold_grid_start,
            self.config.threshold_grid_end + 1e-9,
            self.config.threshold_grid_step,
        )

        candidates: list[tuple[float, float, float, float]] = []
        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)
            n_positive = int(predictions.sum())
            if n_positive == 0 or n_positive == n_samples:
                continue
            prec = precision_score(y_validation, predictions, zero_division=0)
            f1 = f1_score(y_validation, predictions, zero_division=0)
            activation = n_positive / n_samples
            candidates.append((float(threshold), f1, prec, activation))

        # --- Rama 1: F1 máximo con precision >= min Y activación >= min ---
        fully_eligible = [
            c for c in candidates
            if c[2] >= required_precision and c[3] >= min_activation
        ]
        if fully_eligible:
            best = max(fully_eligible, key=lambda c: (c[1], -c[0]))
            result = ThresholdResult(
                threshold=best[0],
                f1=best[1],
                precision=best[2],
                activation_rate=best[3],
                reason="f1_precision_activation",
            )
            self._apply_threshold(result)
            return self.threshold

        # --- Rama 2: Relajar precision, mantener activación >= min ---
        activation_eligible = [
            c for c in candidates if c[3] >= min_activation
        ]
        if activation_eligible:
            best = max(activation_eligible, key=lambda c: (c[1], -c[0]))
            result = ThresholdResult(
                threshold=best[0],
                f1=best[1],
                precision=best[2],
                activation_rate=best[3],
                reason="f1_activation_relaxed_precision",
            )
            self._apply_threshold(result)
            return self.threshold

        # --- Rama 3: Cuantil forzado para garantizar activación ---
        # Si ningún umbral del grid alcanza la activación mínima, el modelo
        # está colapsado. Forzamos el cuantil (1 - min_activation) para
        # garantizar al menos min_activation_rate de señales.
        forced_quantile = 1.0 - min_activation
        forced_threshold = fallback_threshold(probabilities, percentile=100.0 * forced_quantile)

        predictions = (probabilities >= forced_threshold).astype(int)
        n_positive = int(predictions.sum())
        if n_positive == 0:
            # Caso extremo: todas las probabilidades son idénticas.
            forced_threshold = float(np.median(probabilities)) - 1e-6
            predictions = (probabilities >= forced_threshold).astype(int)
            n_positive = int(predictions.sum())

        prec = precision_score(y_validation, predictions, zero_division=0)
        f1 = f1_score(y_validation, predictions, zero_division=0)
        activation = n_positive / n_samples if n_samples > 0 else 0.0

        result = ThresholdResult(
            threshold=forced_threshold,
            f1=f1,
            precision=prec,
            activation_rate=activation,
            reason="forced_quantile_activation",
        )
        self._apply_threshold(result)
        return self.threshold

    def _apply_threshold(self, result: ThresholdResult) -> None:
        """Registra el umbral y loguea diagnósticos.

        Parameters:
            result: Resultado de la optimización.
        """
        self.threshold = result.threshold
        self.threshold_selection_reason = result.reason
        self._threshold_result = result
        logger.info(
            "Threshold=%.4f | F1=%.4f | Precision=%.4f | ActivationRate=%.2f%% | Reason=%s",
            result.threshold,
            result.f1,
            result.precision,
            result.activation_rate * 100,
            result.reason,
        )

    @property
    def threshold_diagnostics(self) -> dict[str, float | str] | None:
        """Devuelve métricas de la última optimización de umbral.

        Returns:
            Diccionario con threshold, f1, precision, activation_rate y reason,
            o ``None`` si no se ha optimizado aún.
        """
        if self._threshold_result is None:
            return None
        return self._threshold_result._asdict()

    def optimize_threshold_recall_profit_factor(
        self,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
        returns: np.ndarray | pd.Series | None = None,
        min_recall: float | None = None,
        min_precision: float | None = None,
    ) -> float:
        """Optimiza el umbral maximizando Profit Factor * Expected Value con Recall >= min_recall."""
        probabilities = self.predict_probability(X_validation)
        recall_target = getattr(self.config, "min_recall", 0.35) if min_recall is None else min_recall
        prec_target = self.config.min_precision if min_precision is None else min_precision
        best_metrics = optimize_threshold_profit_factor(
            y_true=y_validation,
            y_probs=probabilities,
            returns=returns,
            min_recall=recall_target,
            min_precision=prec_target,
            threshold_range=(
                self.config.threshold_grid_start,
                self.config.threshold_grid_end,
                self.config.threshold_grid_step,
            ),
            min_profit_factor=getattr(self.config, "target_profit_factor", 1.10),
            min_trades=getattr(self.config, "min_trades_for_threshold", 1),
        )
        self.threshold = float(best_metrics["threshold"])
        self.threshold_selection_reason = (
            "profit_factor_recall_constrained" if best_metrics.get("trade_enabled") else "fallback_percentile_no_financial_edge"
        )
        prec = float(best_metrics["precision"])
        rec = float(best_metrics["recall"])
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        n_samples = len(y_validation)
        activation = float(best_metrics["signals"] / n_samples) if n_samples > 0 else 0.0
        result = ThresholdResult(
            threshold=self.threshold,
            f1=f1,
            precision=prec,
            activation_rate=activation,
            reason=self.threshold_selection_reason,
        )
        self._apply_threshold(result)
        logger.info(
            "Umbral seleccionado=%.4f | Recall=%.4f | Precision=%.4f | PF=%.2f | EV=%.4f | Fallback=%s",
            self.threshold,
            rec,
            prec,
            best_metrics["profit_factor"],
            best_metrics["expected_value"],
            best_metrics.get("fallback", False),
        )
        return self.threshold


def optimize_threshold_profit_factor(
    y_true: np.ndarray | pd.Series,
    y_probs: np.ndarray | pd.Series,
    returns: np.ndarray | pd.Series | None = None,
    min_recall: float = 0.10,
    min_precision: float = 0.52,
    min_profit_factor: float = 1.10,
    min_trades: int = 1,
    threshold_range: tuple[float, float, float] = (0.56, 0.67, 0.005),
) -> dict[str, Any]:
    """Busca un umbral operable; si no hay PF validado, rechaza el ciclo.

    Args:
        y_true: Vector binario de clases reales {0, 1}.
        y_probs: Vector continuo de probabilidades predichas P(y=1).
        returns: Vector de retornos realizados por muestra. Si es None, aproxima
            con el ratio asimétrico TP = +1.5 / SL = -1.0.
        min_recall: Cota inferior suave de Recall requerida para alta frecuencia (default: 0.10).
        min_precision: Precisión mínima obligatoria para superar el spread (default: 0.52).
        threshold_range: Tupla (inicio, fin, paso) del grid de umbrales.

    Returns:
        Diccionario con las métricas del umbral óptimo seleccionado.
    """
    y_t = np.asarray(y_true).astype(int)
    y_p = np.asarray(y_probs).astype(float)
    ret_arr = np.asarray(returns) if returns is not None else None

    start, end, step = threshold_range
    thresholds = np.arange(start, end + step / 2, step)
    candidates: list[dict[str, Any]] = []

    for th in thresholds:
        th_val = float(round(th, 4))
        preds = (y_p >= th_val).astype(int)
        n_signals = int(preds.sum())
        if n_signals == 0:
            continue

        tp = int(((preds == 1) & (y_t == 1)).sum())
        fp = int(((preds == 1) & (y_t == 0)).sum())
        fn = int(((preds == 0) & (y_t == 1)).sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        if ret_arr is not None:
            trade_returns = ret_arr[preds == 1]
            gains = float(trade_returns[trade_returns > 0].sum())
            losses = float(np.abs(trade_returns[trade_returns < 0].sum()))
            profit_factor = (gains / losses) if losses > 0 else (gains if gains > 0 else 0.0)
            expected_value = float(trade_returns.mean()) if n_signals > 0 else 0.0
        else:
            # Retorno asimétrico esperado Triple Barrier (TP=1.5, SL=1.0)
            gains = float(tp * 1.5)
            losses = float(fp * 1.0)
            profit_factor = (gains / losses) if losses > 0 else (gains if gains > 0 else 0.0)
            expected_value = float((gains - losses) / n_signals) if n_signals > 0 else 0.0

        score = float(profit_factor * expected_value) if (profit_factor > 0 and expected_value > 0) else 0.0

        candidates.append(
            {
                "threshold": th_val,
                "precision": float(precision),
                "recall": float(recall),
                "profit_factor": float(profit_factor),
                "expected_value": float(expected_value),
                "score": float(score),
                "signals": int(n_signals),
            }
        )

    # 1. Filtro estricto: Precisión >= min_precision Y Recall >= min_recall
    eligible = [
        c for c in candidates 
        if c["precision"] >= min_precision and c["recall"] >= min_recall
        and c["profit_factor"] >= min_profit_factor and c["expected_value"] > 0
        and c["signals"] >= min_trades
    ]

    if eligible:
        best = max(
            eligible,
            key=lambda c: (c["score"], c["profit_factor"], c["precision"], c["recall"]),
        ).copy()
        best["fallback"] = False
        best["trade_enabled"] = True
        return best

    # 2. Fallback por precisión y densidad, nunca por un percentil ciego.
    fallback, diag = precision_threshold_fallback(y_p, y_t)
    fallback_signals = int((y_p >= fallback).sum())
    return {
        "threshold": fallback,
        "precision": float(diag["precision"]),
        "recall": 0.0,
        "profit_factor": 0.0,
        "expected_value": 0.0,
        "score": 0.0,
        "signals": fallback_signals,
        "fallback": True,
        "trade_enabled": False,
        "fallback_reason": str(diag["reason"]),
    }

    # 3. Contingencia absoluta (sin candidatas con señales)
    return {
        "threshold": fallback_threshold(y_p, percentile=85.0, minimum=0.0),
        "precision": 0.0,
        "recall": 0.0,
        "profit_factor": 0.0,
        "expected_value": 0.0,
        "score": 0.0,
        "signals": 0,
        "fallback": True,
        "trade_enabled": False,
    }
