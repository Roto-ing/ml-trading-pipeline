# Este archivo: guarda y carga el modelo entrenado con sus validaciones.
"""Persistencia y validación estricta de artefactos de inferencia."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import FeatureConfig
from .strategy_state import may_open_positions, resolve_state


class FeatureSchemaError(ValueError):
    """La entrada live no coincide exactamente con el esquema entrenado."""


class ModelArtifact:
    """Modelo congelado, threshold y contrato de features para inferencia."""

    MODEL_FILE = "model.joblib"
    SCALER_FILE = "scaler.joblib"
    SCHEMA_FILE = "feature_schema.json"
    METADATA_FILE = "model_metadata.json"

    def __init__(
        self,
        estimator: Any,
        feature_names: list[str],
        feature_dtypes: dict[str, str],
        feature_config: FeatureConfig,
        threshold: float,
        version: str,
        timeframe: str | None,
        activation: dict[str, Any] | None = None,
    ):
        self.estimator = estimator
        self.feature_names = feature_names
        self.feature_dtypes = feature_dtypes
        self.feature_config = feature_config
        self.threshold = float(threshold)
        self.version = version
        self.timeframe = timeframe.upper() if timeframe else None
        self.activation = activation

    # El estado se deriva siempre del umbral y la metadata actuales (nunca queda obsoleto).
    @property
    def state(self) -> str:
        return resolve_state(self.activation, self.threshold)[0]

    @property
    def state_reason(self) -> str:
        return resolve_state(self.activation, self.threshold)[1]

    @property
    def may_trade(self) -> bool:
        """Solo ``VALIDATED`` con umbral finito puede abrir posiciones paper."""
        return may_open_positions(self.state, self.threshold)

    @property
    def session(self) -> dict[str, Any] | None:
        """Ventana de sesión UTC congelada en validation, si existe."""
        return (self.activation or {}).get("session")

    @classmethod
    def save(
        cls,
        directory: str | Path,
        estimator: Any,
        training_features: pd.DataFrame,
        feature_config: FeatureConfig,
        threshold: float,
        version: str = "rf_v001",
        timeframe: str | None = None,
        activation: dict[str, Any] | None = None,
    ) -> "ModelArtifact":
        """Guarda solo objetos ya entrenados; esta función nunca entrena."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        # El clasificador puede haber eliminado constantes/redundantes durante
        # su auditoría causal. Persistimos exactamente el contrato que espera
        # el estimador, no el DataFrame previo a la auditoría.
        estimator_names = list(getattr(estimator, "feature_names_in_", []))
        names = estimator_names if estimator_names else list(training_features.columns)
        missing_names = [name for name in names if name not in training_features.columns]
        if missing_names:
            raise FeatureSchemaError(f"Features auditadas ausentes al guardar: {missing_names}")
        schema = {
            "feature_names": names,
            "feature_dtypes": {name: str(training_features[name].dtype) for name in names},
            "feature_config": asdict(feature_config),
        }
        metadata = {
            "model_version": version,
            "threshold": float(threshold),
            "timeframe": timeframe.upper() if timeframe else None,
            "model_type": type(estimator).__name__,
            # Estado de activación financiera congelado junto al umbral (ver strategy_state.py).
            "activation": activation,
        }
        joblib.dump(estimator, destination / cls.MODEL_FILE)
        scaler = getattr(estimator, "named_steps", {}).get("scaler")
        if scaler is not None:
            joblib.dump(scaler, destination / cls.SCALER_FILE)
        (destination / cls.SCHEMA_FILE).write_text(json.dumps(schema, indent=2), encoding="utf-8")
        (destination / cls.METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return cls.load(destination)

    @classmethod
    def load(cls, directory: str | Path) -> "ModelArtifact":
        source = Path(directory)
        required = [source / cls.MODEL_FILE, source / cls.SCHEMA_FILE, source / cls.METADATA_FILE]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Faltan artefactos de modelo: {missing}")
        schema = json.loads((source / cls.SCHEMA_FILE).read_text(encoding="utf-8"))
        metadata = json.loads((source / cls.METADATA_FILE).read_text(encoding="utf-8"))
        names = schema.get("feature_names", [])
        dtypes = schema.get("feature_dtypes", {})
        if not names or set(names) != set(dtypes):
            raise FeatureSchemaError("feature_schema.json no contiene un esquema válido.")
        estimator = joblib.load(source / cls.MODEL_FILE)
        expected_count = getattr(estimator, "n_features_in_", len(names))
        if expected_count != len(names):
            raise FeatureSchemaError(
                f"El modelo espera {expected_count} features y el esquema define {len(names)}."
            )
        return cls(
            estimator=estimator,
            feature_names=names,
            feature_dtypes=dtypes,
            feature_config=FeatureConfig(**schema.get("feature_config", {})),
            threshold=metadata["threshold"],
            version=metadata.get("model_version", "unknown"),
            timeframe=metadata.get("timeframe"),
            activation=metadata.get("activation"),
        )

    def validate_features(self, all_features: pd.DataFrame) -> pd.DataFrame:
        """Selecciona y valida columnas, orden, dtype y valores antes del modelo."""
        missing = [name for name in self.feature_names if name not in all_features.columns]
        if missing:
            raise FeatureSchemaError(f"Features faltantes para inferencia: {missing}")
        features = all_features.loc[:, self.feature_names].copy()
        actual_names = list(features.columns)
        if actual_names != self.feature_names:
            raise FeatureSchemaError("El orden de features live no coincide con el modelo entrenado.")
        wrong_dtypes = {
            name: (str(features[name].dtype), expected)
            for name, expected in self.feature_dtypes.items()
            if str(features[name].dtype) != expected
        }
        if wrong_dtypes:
            raise FeatureSchemaError(f"Dtypes incompatibles en live: {wrong_dtypes}")
        if features.isna().any().any():
            invalid = list(features.columns[features.isna().any()])
            raise FeatureSchemaError(f"Features con NaN para la vela cerrada: {invalid}")
        return features

    def predict_probability(self, all_features: pd.DataFrame) -> float:
        features = self.validate_features(all_features)
        probabilities = self.estimator.predict_proba(features)
        classes = getattr(self.estimator, "classes_", None)
        if probabilities.shape[1] == 1:
            # Entrenamiento con una sola clase: no inventar una segunda columna
            # ni lanzar IndexError; devolver la probabilidad de clase 1 correcta.
            return float(probabilities[0, 0]) if classes is not None and int(classes[0]) == 1 else 0.0
        positive_idx = int(np.flatnonzero(np.asarray(classes) == 1)[0]) if classes is not None else 1
        return float(probabilities[0, positive_idx])
