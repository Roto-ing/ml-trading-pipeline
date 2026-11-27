# Este archivo: validacion walk-forward con embargo de tiempo.
"""Validación walk-forward con gap/embargo temporal."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
import logging

from .config import ModelConfig
from .model import TradingClassifier

logger = logging.getLogger(__name__)


class TemporalValidator:
    def __init__(self, n_splits: int = 5, gap: int = 12, correlation_threshold: float = 0.90):
        self.n_splits = n_splits
        self.gap = gap
        self.correlation_threshold = correlation_threshold

    def _select_fold_columns(self, X_train: pd.DataFrame, X_val: pd.DataFrame):
        """Ajusta la selección de correlación dentro de cada fold."""
        correlation = X_train.corr().abs()
        upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
        dropped = [col for col in upper.columns if (upper[col] > self.correlation_threshold).any()]
        selected = [col for col in X_train.columns if col not in dropped]
        return X_train[selected], X_val[selected]

    def split(self, X: pd.DataFrame):
        """Genera folds walk-forward con embargo temporal explícito.

        Args:
            X: Dataset temporal ordenado.

        Yields:
            Pares ``train_idx, validation_idx`` sin solapamiento y con gap
            mínimo entre entrenamiento y validación.
        """
        n_samples = len(X)
        if self.n_splits < 2:
            raise ValueError("n_splits debe ser >= 2.")
        fold_size = n_samples // (self.n_splits + 1)
        if fold_size <= 0:
            raise ValueError("Dataset insuficiente para walk-forward CV.")

        for fold in range(self.n_splits):
            validation_start = fold_size * (fold + 1)
            validation_stop = validation_start + fold_size
            train_stop = validation_start - self.gap
            if train_stop <= 0 or validation_stop > n_samples:
                continue
            yield np.arange(0, train_stop), np.arange(validation_start, validation_stop)

    def evaluate(self, model_config: ModelConfig, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        results = []
        for fold, (train_idx, validation_idx) in enumerate(self.split(X), start=1):
            model = TradingClassifier(model_config)
            X_train, X_val = X.iloc[train_idx], X.iloc[validation_idx]
            X_train, X_val = self._select_fold_columns(X_train, X_val)
            y_train, y_val = y.iloc[train_idx], y.iloc[validation_idx]
            model.fit(X_train, y_train)
            predictions = model.predict(X_val)
            probabilities = model.predict_probability(X_val)
            f1_positive = f1_score(y_val, predictions, pos_label=1, average="binary", zero_division=0)
            results.append(
                {
                    "fold": fold,
                    "accuracy": accuracy_score(y_val, predictions),
                    "precision": precision_score(y_val, predictions, zero_division=0),
                    "recall": recall_score(y_val, predictions, zero_division=0),
                    # Objetivo explícito: calidad de la clase rentable, no
                    # accuracy dominada por la clase 0.
                    "f1": f1_positive,
                    "f1_positive": f1_positive,
                    "average_precision": average_precision_score(y_val, probabilities),
                    "threshold": model_config.default_threshold,
                    "n_validation": len(y_val),
                    "gap": self.gap,
                }
            )
        output = pd.DataFrame(results)
        if not output.empty and float(output["recall"].mean()) < 0.15:
            logger.warning(
                "Recall medio CV < 0.15 (%.4f): reforzando peso de clase 1 para el ajuste posterior",
                float(output["recall"].mean()),
            )
            # El objeto se reutiliza en el entrenamiento final del pipeline.
            model_config.class_weight = {0: 1.0, 1: 5.0}
        return output


class PurgedKFold:
    """K-Fold con Purging de solapamiento temporal y Embargo (López de Prado AFML).

    Previene data leakage garantizando que ninguna etiqueta de entrenamiento
    se solape en el tiempo con el conjunto de evaluación.
    """

    def __init__(self, n_splits: int = 4, pct_embargo: float = 0.01):
        self.n_splits = n_splits
        self.pct_embargo = pct_embargo

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        groups: pd.Series | None = None,
    ):
        n_samples = len(X)
        indices = np.arange(n_samples)
        embargo = int(n_samples * self.pct_embargo)
        fold_size = n_samples // self.n_splits

        for i in range(self.n_splits):
            val_start = i * fold_size
            val_end = val_start + fold_size if i < self.n_splits - 1 else n_samples
            val_indices = indices[val_start:val_end]

            # Purge: eliminar muestras anteriores a val_start con solapamiento y aplicar embargo posterior
            train_before = indices[: max(0, val_start - 1)]
            train_after = indices[min(n_samples, val_end + embargo) :]
            train_indices = np.concatenate([train_before, train_after])

            if len(train_indices) > 0 and len(val_indices) > 0:
                yield train_indices, val_indices


def mda_feature_importance(
    X: pd.DataFrame,
    y: pd.Series,
    max_features: int = 16,
    n_splits: int = 3,
    sample_weight: pd.Series | None = None,
) -> list[str]:
    """Mean Decrease Accuracy (MDA) cruzada con Purged K-Fold (AFML Cap. 8).

    Calcula la pérdida de capacidad predictiva al permutar cada variable sobre
    los folds de validación out-of-sample. Permite podar variables con ruido
    o importancia negativa.

    Args:
        X: Matriz de features numéricas.
        y: Vector de targets binarios.
        max_features: Número máximo de features a retener (típicamente 12-18).
        n_splits: Número de particiones para la validación cruzada.
        sample_weight: Pesos opcionales de muestra.

    Returns:
        Lista ordenada con los nombres de las mejores features seleccionadas.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score

    if len(X) < 60 or X.shape[1] <= max_features:
        return list(X.columns[:max_features])

    cv = PurgedKFold(n_splits=n_splits, pct_embargo=0.01)
    feature_names = list(X.columns)
    mda_scores = {col: [] for col in feature_names}

    import os

    clf = RandomForestClassifier(
        n_estimators=40,
        max_depth=5,
        min_samples_leaf=15,
        max_features="sqrt",
        random_state=42,
        # Los workers de multiprocessing fijan MLTP_N_JOBS=1 (sin sobre-suscripción).
        n_jobs=int(os.environ.get("MLTP_N_JOBS", "-1")),
    )

    for train_idx, val_idx in cv.split(X, y):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        if y_train.nunique() < 2 or y_val.nunique() < 2:
            continue

        sw_train = sample_weight.iloc[train_idx] if sample_weight is not None else None
        clf.fit(X_train, y_train, sample_weight=sw_train)

        # En datasets desbalanceados la exactitud recompensa el clasificador
        # que siempre predice la clase 0. MDA debe medir PR-AUC de la clase
        # positiva para conservar variables con capacidad discriminativa.
        base_prob = clf.predict_proba(X_val)[:, 1]
        base_score = average_precision_score(y_val, base_prob)

        rng = np.random.default_rng(42)
        for col in feature_names:
            X_val_perm = X_val.copy()
            X_val_perm[col] = rng.permutation(X_val_perm[col].values)
            perm_prob = clf.predict_proba(X_val_perm)[:, 1]
            perm_score = average_precision_score(y_val, perm_prob)
            mda_scores[col].append(base_score - perm_score)

    avg_mda = {
        col: float(np.mean(scores)) if scores else 0.0
        for col, scores in mda_scores.items()
    }

    # Ordenar features de mayor a menor impacto positivo
    sorted_features = sorted(avg_mda.keys(), key=lambda k: avg_mda[k], reverse=True)
    selected = sorted_features[:max_features]
    return selected
