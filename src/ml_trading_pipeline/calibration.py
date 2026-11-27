# Este archivo: calibra las probabilidades del modelo con splines monotonos.
"""Calibración probabilística robusta con B-Splines cúbicos monótonos.

``MonotoneSplineCalibrator`` aprende ``g: score → P(y=1)`` así:

1. Transformación logit del score bruto (estabiliza colas comprimidas).
2. Base B-Spline cúbica con nudos en cuantiles (``knots="quantile"``), de modo
   que la resolución se concentra donde hay masa de probabilidad.
3. Regresión logística penalizada L2 sobre la base (P-spline discreto,
   Eilers & Marx 1996). ``C`` controla la rugosidad.
4. Selección de ``(n_knots, C)`` por validación cruzada **en bloques contiguos**
   minimizando el Brier Score fuera de bloque. Platt (logística lineal sobre el
   logit) compite como candidato: si el spline no mejora, se elige Platt.
5. Proyección isotónica (PAV) de la curva sobre una rejilla densa: la función
   final es no decreciente, por lo que **no reordena** las señales del modelo
   base (AUC/PR-AUC idénticos) y solo corrige la escala.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _brier(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    err = (p - y) ** 2
    return float(np.average(err, weights=w)) if w is not None else float(err.mean())


@dataclass
class CalibrationCandidate:
    n_knots: int | None  # None = Platt
    C: float
    cv_brier: float


class MonotoneSplineCalibrator(BaseEstimator):
    """Calibrador B-Spline cúbico, auto-ajustado y monótono."""

    def __init__(
        self,
        n_knots_grid: Sequence[int] = (3, 4, 5, 6, 8),
        C_grid: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0),
        knots: str = "quantile",
        monotone: bool = True,
        n_folds: int = 4,
        grid_size: int = 512,
        include_platt: bool = True,
    ) -> None:
        self.n_knots_grid = n_knots_grid
        self.C_grid = C_grid
        self.knots = knots
        self.monotone = monotone
        self.n_folds = n_folds
        self.grid_size = grid_size
        self.include_platt = include_platt

    # ------------------------------------------------------------------
    def _make(self, n_knots: int | None, C: float):
        lr = LogisticRegression(C=C, max_iter=2000)
        if n_knots is None:
            return lr
        return make_pipeline(
            SplineTransformer(n_knots=n_knots, degree=3, knots=self.knots, extrapolation="linear"),
            lr,
        )

    def _blocked_folds(self, n: int):
        k = max(2, int(self.n_folds))
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            val = np.arange(edges[i], edges[i + 1])
            train = np.concatenate([np.arange(0, edges[i]), np.arange(edges[i + 1], n)])
            yield train, val

    def _cv_brier(self, x: np.ndarray, y: np.ndarray, n_knots: int | None, C: float) -> float:
        oof = np.full(y.shape, np.nan)
        for tr, va in self._blocked_folds(len(y)):
            if np.unique(y[tr]).size < 2 or va.size == 0:
                continue
            model = self._make(n_knots, C)
            model.fit(x[tr], y[tr])
            oof[va] = model.predict_proba(x[va])[:, 1]
        mask = np.isfinite(oof)
        if mask.sum() < max(20, 0.5 * len(y)):
            return float("inf")
        return _brier(y[mask], oof[mask])

    # ------------------------------------------------------------------
    def fit(self, scores: Any, y: Any) -> "MonotoneSplineCalibrator":
        s = np.asarray(scores, dtype=float).ravel()
        y_arr = np.asarray(y).astype(int).ravel()
        if np.unique(y_arr).size < 2:
            raise ValueError("La muestra de calibración debe contener ambas clases")
        x = _logit(s).reshape(-1, 1)
        self.base_rate_ = float(y_arr.mean())

        candidates: list[CalibrationCandidate] = []
        options: list[tuple[int | None, float]] = []
        if self.include_platt:
            options += [(None, c) for c in (1.0,)]
        options += [(k, c) for k in self.n_knots_grid for c in self.C_grid]
        n_unique = np.unique(s).size
        for n_knots, C in options:
            if n_knots is not None and n_unique < n_knots + 2:
                continue
            try:
                score = self._cv_brier(x, y_arr, n_knots, C)
            except (ValueError, np.linalg.LinAlgError):
                continue
            candidates.append(CalibrationCandidate(n_knots, C, score))
        if not candidates:
            candidates = [CalibrationCandidate(None, 1.0, float("nan"))]
        finite = [c for c in candidates if np.isfinite(c.cv_brier)]
        # Empates (±0.1% relativo) → modelo más simple (menos nudos, menor C).
        if finite:
            best_score = min(c.cv_brier for c in finite)
            tol = best_score * 1e-3
            near = [c for c in finite if c.cv_brier <= best_score + tol]
            best = sorted(near, key=lambda c: ((c.n_knots or 0), c.C))[0]
        else:
            best = candidates[0]
        self.selected_ = best
        self.cv_table_ = [c.__dict__ for c in candidates]
        self.model_ = self._make(best.n_knots, best.C).fit(x, y_arr)

        lo, hi = float(x.min()), float(x.max())
        span = max(hi - lo, 1e-6)
        grid = np.unique(np.concatenate([
            np.linspace(lo - 0.05 * span, hi + 0.05 * span, self.grid_size),
            np.quantile(x.ravel(), np.linspace(0, 1, 101)),
        ]))
        curve = self.model_.predict_proba(grid.reshape(-1, 1))[:, 1]
        if self.monotone:
            curve = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(grid, curve).predict(grid)
        self.grid_x_ = grid
        self.grid_y_ = np.clip(curve, _EPS, 1.0 - _EPS)
        return self

    def predict(self, scores: Any) -> np.ndarray:
        x = _logit(np.asarray(scores, dtype=float).ravel())
        return np.interp(x, self.grid_x_, self.grid_y_)

    def describe(self) -> dict[str, Any]:
        sel = getattr(self, "selected_", None)
        return {
            "method": "platt" if sel is None or sel.n_knots is None else "cubic_bspline_monotone",
            "n_knots": None if sel is None else sel.n_knots,
            "C": None if sel is None else sel.C,
            "cv_brier": None if sel is None else sel.cv_brier,
            "base_rate": getattr(self, "base_rate_", None),
        }
