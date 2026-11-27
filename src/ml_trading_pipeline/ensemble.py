# Este archivo: junta varios modelos (RF, ExtraTrees, HGB, LightGBM) en uno solo.
"""Ensamble probabilístico con pesos convexos aprendidos fuera de muestra.

Miembros disponibles:
    * ``rf``   – RandomForestClassifier (Breiman, 2001)
    * ``et``   – ExtraTreesClassifier (Geurts et al., 2006)
    * ``hgb``  – HistGradientBoostingClassifier (sklearn, sin dependencias)
    * ``lgbm`` – LightGBM (Ke et al., 2017), si está instalado

Protocolo sin fuga de información:
    1. Se generan predicciones OOF con *walk-forward* expansivo dentro de Train
       (``inner_splits`` bloques, ``gap`` barras de embargo = horizonte del target).
    2. Opcionalmente se ajustan hiperparámetros por búsqueda aleatoria con la
       misma partición, optimizando log-loss (regla de puntuación propia).
    3. Los pesos ``w ∈ Δ`` (símplex) minimizan la log-loss de la mezcla OOF.
    4. Cada miembro se reajusta con todo Train. Validation y Test nunca se ven.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import log_loss

logger = logging.getLogger(__name__)

_EPS = 1e-6


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:  # pragma: no cover - depende del entorno
        return False


def _search_space(name: str) -> list[dict[str, Any]]:
    """Espacios pequeños y fuertemente regularizados (pocas miles de muestras)."""
    if name in {"rf", "et"}:
        return [
            {"max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
            for d in (3, 4, 5, 6)
            for leaf in (20, 40, 80)
            for mf in ("sqrt", 0.5)
        ]
    if name == "hgb":
        return [
            {"max_depth": d, "learning_rate": lr, "min_samples_leaf": leaf, "l2_regularization": l2}
            for d in (2, 3, 4)
            for lr in (0.03, 0.06)
            for leaf in (40, 80)
            for l2 in (0.0, 1.0)
        ]
    if name == "lgbm":
        return [
            {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mc, "reg_lambda": rl}
            for nl in (7, 15)
            for lr in (0.03, 0.06)
            for mc in (40, 80)
            for rl in (0.0, 2.0)
        ]
    return [{}]


class ProbabilityEnsemble(BaseEstimator, ClassifierMixin):
    """Soft-voting con pesos OOF; expone ``predict_proba`` de 2 columnas."""

    def __init__(
        self,
        members: tuple[str, ...] = ("rf", "et", "hgb"),
        class_weight: Any = None,
        min_samples_leaf: int = 30,
        max_depth: int | None = 4,
        n_estimators: int = 300,
        tune: bool = False,
        n_iter: int = 6,
        inner_splits: int = 3,
        gap: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.members = members
        self.class_weight = class_weight
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.tune = tune
        self.n_iter = n_iter
        self.inner_splits = inner_splits
        self.gap = gap
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------
    def _build(self, name: str, params: dict[str, Any] | None = None):
        params = dict(params or {})
        rs, nj = self.random_state, self.n_jobs
        if name == "rf":
            base = dict(n_estimators=self.n_estimators, max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf, max_features="sqrt",
                        class_weight=self.class_weight, random_state=rs, n_jobs=nj)
            base.update(params)
            return RandomForestClassifier(**base)
        if name == "et":
            base = dict(n_estimators=self.n_estimators, max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf, max_features="sqrt",
                        class_weight=self.class_weight, random_state=rs + 1, n_jobs=nj)
            base.update(params)
            return ExtraTreesClassifier(**base)
        if name == "hgb":
            base = dict(max_iter=250, learning_rate=0.05, max_depth=3, min_samples_leaf=60,
                        l2_regularization=1.0, early_stopping=False, random_state=rs + 2,
                        class_weight=self.class_weight)
            base.update(params)
            return HistGradientBoostingClassifier(**base)
        if name == "lgbm":
            from lightgbm import LGBMClassifier

            base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=60,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                        class_weight=self.class_weight, random_state=rs + 3,
                        n_jobs=nj if nj and nj > 0 else -1, verbose=-1)
            base.update(params)
            return LGBMClassifier(**base)
        raise ValueError(f"Miembro desconocido: {name}")

    def _inner_folds(self, n: int):
        k = max(2, int(self.inner_splits))
        fold = n // (k + 1)
        for i in range(k):
            val_start = fold * (i + 1)
            train_stop = val_start - self.gap
            val_stop = val_start + fold if i < k - 1 else n
            if train_stop <= 50 or val_start >= n:
                continue
            yield np.arange(0, train_stop), np.arange(val_start, val_stop)

    @staticmethod
    def _fit(model, X, y, w):
        try:
            model.fit(X, y, sample_weight=w)
        except TypeError:
            model.fit(X, y)
        return model

    def _oof(self, name: str, params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None):
        oof = np.full(len(y), np.nan)
        for tr, va in self._inner_folds(len(y)):
            if np.unique(y[tr]).size < 2:
                continue
            model = self._fit(self._build(name, params), X.iloc[tr], y[tr], None if w is None else w[tr])
            oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        return oof

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: Any, sample_weight: Any = None) -> "ProbabilityEnsemble":
        X = pd.DataFrame(X)
        y_arr = np.asarray(y).astype(int)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        names = [m for m in self.members if m != "lgbm" or _lightgbm_available()]
        if not names:
            names = ["rf"]
        rng = np.random.default_rng(self.random_state)

        self.best_params_: dict[str, dict[str, Any]] = {}
        self.tuning_log_: list[dict[str, Any]] = []
        oof_columns: dict[str, np.ndarray] = {}
        for name in names:
            space = _search_space(name)
            if self.tune and len(space) > 1:
                picks = rng.choice(len(space), size=min(self.n_iter, len(space)), replace=False)
                trials = [space[i] for i in picks]
            else:
                trials = [{}]
            best_loss, best_params, best_oof = np.inf, {}, None
            for params in trials:
                oof = self._oof(name, params, X, y_arr, w)
                mask = np.isfinite(oof)
                if mask.sum() < 30 or np.unique(y_arr[mask]).size < 2:
                    continue
                loss = float(log_loss(y_arr[mask], np.clip(oof[mask], _EPS, 1 - _EPS), labels=[0, 1]))
                self.tuning_log_.append({"member": name, **{k: str(v) for k, v in params.items()}, "oof_logloss": loss})
                if loss < best_loss:
                    best_loss, best_params, best_oof = loss, params, oof
            self.best_params_[name] = best_params
            if best_oof is not None:
                oof_columns[name] = best_oof

        # Pesos convexos sobre las filas OOF comunes.
        self.member_names_ = names
        weights = np.full(len(names), 1.0 / len(names))
        if len(oof_columns) == len(names) and len(names) > 1:
            P = np.column_stack([oof_columns[n] for n in names])
            mask = np.all(np.isfinite(P), axis=1)
            if mask.sum() >= 30 and np.unique(y_arr[mask]).size >= 2:
                Pm, ym = P[mask], y_arr[mask]

                def objective(v: np.ndarray) -> float:
                    p = np.clip(Pm @ v, _EPS, 1 - _EPS)
                    return float(log_loss(ym, p, labels=[0, 1]))

                res = minimize(
                    objective, weights, method="SLSQP",
                    bounds=[(0.0, 1.0)] * len(names),
                    constraints=({"type": "eq", "fun": lambda v: np.sum(v) - 1.0},),
                )
                if res.success:
                    weights = np.clip(res.x, 0.0, 1.0)
                    weights = weights / weights.sum()
                self.oof_logloss_ = {n: float(log_loss(ym, np.clip(Pm[:, i], _EPS, 1 - _EPS), labels=[0, 1]))
                                     for i, n in enumerate(names)}
                self.oof_logloss_["ensemble"] = objective(weights)
        self.weights_ = dict(zip(names, map(float, weights)))

        self.estimators_ = {}
        for name in names:
            if self.weights_[name] <= 1e-6:
                continue
            self.estimators_[name] = self._fit(self._build(name, self.best_params_.get(name)), X, y_arr, w)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        logger.info("Ensemble weights=%s", self.weights_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X = pd.DataFrame(X, columns=self.feature_names_in_) if not isinstance(X, pd.DataFrame) else X
        total = sum(self.weights_[n] for n in self.estimators_)
        p = np.zeros(len(X))
        for name, est in self.estimators_.items():
            proba = est.predict_proba(X)
            classes = list(getattr(est, "classes_", [0, 1]))
            col = classes.index(1) if 1 in classes else 0
            p += self.weights_[name] * proba[:, col]
        p = p / total if total > 0 else p
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Importancia impura promedio ponderada (solo miembros de árboles)."""
        acc = np.zeros(self.n_features_in_)
        total = 0.0
        for name, est in self.estimators_.items():
            imp = getattr(est, "feature_importances_", None)
            if imp is None:
                continue
            acc += self.weights_[name] * np.asarray(imp)
            total += self.weights_[name]
        return acc / total if total > 0 else acc
