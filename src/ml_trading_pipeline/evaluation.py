# Este archivo: metricas de clasificacion del modelo.
"""Métricas de clasificación del modelo."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


class ModelEvaluator:
    @staticmethod
    def evaluate(
        y_true: pd.Series,
        y_pred: np.ndarray,
        probabilities: np.ndarray | None = None,
    ) -> Dict[str, float]:
        """Calcula métricas de clasificación y calibración.

        Args:
            y_true: Etiquetas reales.
            y_pred: Predicciones binarias.
            probabilities: Probabilidades de clase positiva, si existen.

        Returns:
            Diccionario de métricas escalares.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "mcc": matthews_corrcoef(y_true, y_pred),
        }
        if probabilities is not None:
            clipped = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
            metrics["brier_score"] = brier_score_loss(y_true, clipped)
            metrics["log_loss"] = log_loss(y_true, clipped, labels=[0, 1])
            metrics["pr_auc"] = average_precision_score(y_true, clipped)
        return metrics

    @staticmethod
    def confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> np.ndarray:
        return confusion_matrix(y_true, y_pred)

    @classmethod
    def print_report(
        cls,
        y_true: pd.Series,
        y_pred: np.ndarray,
        probabilities: np.ndarray | None = None,
    ) -> None:
        print("=" * 60)
        print("MÉTRICAS DE CLASIFICACIÓN Y CALIBRACIÓN")
        print("=" * 60)
        metrics = cls.evaluate(y_true, y_pred, probabilities)
        for name, value in metrics.items():
            print(f"{name.capitalize():<18}: {value:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, zero_division=0))
        print("Matriz de confusión:")
        print(cls.confusion_matrix(y_true, y_pred))
