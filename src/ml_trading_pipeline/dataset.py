# Este archivo: arma el dataset y lo parte en train, validation y test por tiempo.
"""Construcción de dataset y particiones temporales."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .config import SplitConfig


class TemporalDataset:
    def __init__(self, config: SplitConfig):
        self.config = config

    def build_dataset(self, features: pd.DataFrame, target: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        dataset = features.copy()
        dataset["target"] = target.reindex(dataset.index)
        dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()
        return dataset.drop(columns="target"), dataset["target"].astype(int)

    def train_test_split(self, X: pd.DataFrame, y: pd.Series):
        if not 0 < self.config.test_size < 1:
            raise ValueError("test_size debe estar entre 0 y 1.")
        test_start = int(len(X) * (1 - self.config.test_size))
        train_end = test_start - self.config.gap
        if train_end <= 0 or test_start >= len(X):
            raise ValueError("No hay suficientes observaciones para el split temporal.")
        return X.iloc[:train_end].copy(), X.iloc[test_start:].copy(), y.iloc[:train_end].copy(), y.iloc[test_start:].copy()

    def train_validation_test_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Divide una serie temporal en Train/Validation/Test contiguos.

        El conjunto de test queda bloqueado: no se entrega a selección de
        features, calibración ni selección de threshold.

        Args:
            X: Matriz temporal de features.
            y: Etiquetas alineadas a ``X``.

        Returns:
            Tupla ``X_train, X_val, X_test, y_train, y_val, y_test``.

        Raises:
            ValueError: Si los porcentajes o tamaños no permiten split seguro.
        """
        train_size = self.config.train_size
        validation_size = self.config.validation_size
        test_size = self.config.test_size
        total_fraction = train_size + validation_size + test_size
        if not np.isclose(total_fraction, 1.0):
            raise ValueError("train_size + validation_size + test_size debe ser 1.0.")
        if min(train_size, validation_size, test_size) <= 0:
            raise ValueError("Los tamaños de split deben ser positivos.")

        n = len(X)
        train_stop = int(n * train_size)
        val_start = train_stop + self.config.gap
        val_stop = val_start + int(n * validation_size)
        test_start = val_stop + self.config.gap

        if train_stop <= 0 or val_start >= val_stop or test_start >= n:
            raise ValueError("No hay suficientes observaciones para split train/validation/test.")

        return (
            X.iloc[:train_stop].copy(),
            X.iloc[val_start:val_stop].copy(),
            X.iloc[test_start:].copy(),
            y.iloc[:train_stop].copy(),
            y.iloc[val_start:val_stop].copy(),
            y.iloc[test_start:].copy(),
        )

    def create_tscv(self) -> TimeSeriesSplit:
        return TimeSeriesSplit(n_splits=self.config.n_splits, gap=self.config.gap)
