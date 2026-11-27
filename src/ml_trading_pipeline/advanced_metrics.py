# Este archivo: metricas extra: Sharpe, CVaR, calibracion y otras para evaluar el modelo.
"""Métricas avanzadas de riesgo, dirección y calibración.

Complementan :mod:`metrics` con medidas usadas en investigación cuantitativa
moderna. Todas operan sobre arreglos 1-D y no dependen del motor de backtest.

Referencias
-----------
* MADL: J. Michańków, P. Sakowski, R. Ślepaczuk, "Mean Absolute Directional
  Loss as a new loss function for machine learning problems in algorithmic
  investment strategies", arXiv:2309.10546, 2023.
* GMADL: J. Michańków, P. Sakowski, R. Ślepaczuk, "Generalized Mean Absolute
  Directional Loss as a solution to overfitting and high transaction costs in
  machine learning models used in high-frequency algorithmic investment
  strategies", arXiv:2412.18405, 2024.
* PSR / DSR: D. H. Bailey, M. López de Prado, J. Risk 15(2), 2012;
  J. Portfolio Management 40(5), 2014.

Convenciones del proyecto
-------------------------
* ``R_i``: retorno realizado del evento i (dirección del mercado, sin signo de la
  posición).
* ``R̂_i``: pronóstico firmado del modelo. Para un meta-modelo con lado primario
  ``s_i ∈ {-1, +1}`` y probabilidad calibrada ``p_i`` se usa
  ``R̂_i = s_i · (p_i − p_be)``, donde ``p_be = SL / (TP + SL)`` es la
  probabilidad de equilibrio de la triple barrera (0.40 para 1.5:1). Así
  ``R̂_i > 0`` solo cuando la esperanza del trade es positiva.
* **GMADL₂** denota GMADL con exponente de magnitud ``b = 2``: penaliza con más
  fuerza los errores direccionales en movimientos grandes (riesgo de cola).
* **WEI** (Weighted Error Index) es la *definición operativa* de este proyecto:
  tasa de error direccional ponderada por ``|R_i|``. 0 = perfecto, ≈0.5 = azar.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def _arr(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a


def _finite_pair(r: Any, r_hat: Any) -> tuple[np.ndarray, np.ndarray]:
    r, r_hat = _arr(r), _arr(r_hat)
    if r.shape != r_hat.shape:
        raise ValueError("R y R̂ deben tener la misma longitud.")
    mask = np.isfinite(r) & np.isfinite(r_hat)
    return r[mask], r_hat[mask]


# ---------------------------------------------------------------------------
# Pérdidas direccionales
# ---------------------------------------------------------------------------

def madl(r: Any, r_hat: Any) -> float:
    """Mean Absolute Directional Loss: ``mean(-sign(R·R̂)·|R|)``.

    Valores negativos indican que el pronóstico captura retorno; positivos,
    que pierde. Es la pérdida que el estimador "pagaría" operando su señal.
    """
    r, r_hat = _finite_pair(r, r_hat)
    if r.size == 0:
        return float("nan")
    return float(np.mean(-np.sign(r * r_hat) * np.abs(r)))


def gmadl(r: Any, r_hat: Any, a: float | None = None, b: float = 1.0) -> float:
    """Generalized MADL: ``mean(-(σ(a·R·R̂) − 0.5)·|R|^b)``.

    Args:
        r: Retornos realizados.
        r_hat: Pronósticos firmados.
        a: Pendiente de la sigmoide. Si es ``None`` se fija de forma adaptativa
            como ``1 / mediana(|R·R̂|)`` para que el argumento sea adimensional.
        b: Exponente de magnitud. ``b=2`` → GMADL₂ (énfasis en colas).
    """
    r, r_hat = _finite_pair(r, r_hat)
    if r.size == 0:
        return float("nan")
    prod = r * r_hat
    if a is None:
        scale = float(np.median(np.abs(prod[prod != 0]))) if np.any(prod != 0) else 1.0
        a = 1.0 / scale if scale > 0 else 1.0
    z = np.clip(a * prod, -50.0, 50.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    return float(np.mean(-(sig - 0.5) * np.abs(r) ** b))


def weighted_error_index(r: Any, r_hat: Any) -> float:
    """WEI: error direccional ponderado por magnitud, sobre pronósticos activos."""
    r, r_hat = _finite_pair(r, r_hat)
    active = r_hat != 0
    r, r_hat = r[active], r_hat[active]
    weight = np.abs(r)
    if weight.sum() == 0:
        return float("nan")
    wrong = np.sign(r) != np.sign(r_hat)
    return float(np.sum(weight * wrong) / np.sum(weight))


def directional_accuracy(r: Any, r_hat: Any) -> float:
    r, r_hat = _finite_pair(r, r_hat)
    active = (r_hat != 0) & (r != 0)
    if not active.any():
        return float("nan")
    return float(np.mean(np.sign(r[active]) == np.sign(r_hat[active])))


# ---------------------------------------------------------------------------
# Riesgo y desempeño
# ---------------------------------------------------------------------------

def sortino_ratio(returns: Any, periods_per_year: int) -> float:
    r = _arr(returns)
    r = r[np.isfinite(r)]
    downside = r[r < 0]
    if r.size < 2 or downside.size == 0:
        return float("nan")
    dd = np.sqrt(np.mean(downside ** 2))
    return float(np.mean(r) / dd * np.sqrt(periods_per_year)) if dd > 0 else float("nan")


def calmar_ratio(equity: pd.Series, periods_per_year: int) -> float:
    if equity.empty or len(equity) < 2:
        return float("nan")
    years = len(equity) / periods_per_year
    total = equity.iloc[-1] / equity.iloc[0]
    if years <= 0 or total <= 0:
        return float("nan")
    cagr = total ** (1.0 / years) - 1.0
    mdd = abs(float((equity / equity.cummax() - 1).min()))
    return float(cagr / mdd) if mdd > 0 else float("nan")


def value_at_risk(returns: Any, alpha: float = 0.05) -> float:
    r = _arr(returns)
    r = r[np.isfinite(r)]
    return float(np.quantile(r, alpha)) if r.size else float("nan")


def conditional_value_at_risk(returns: Any, alpha: float = 0.05) -> float:
    """CVaR / Expected Shortfall histórico al nivel ``alpha`` (cola izquierda)."""
    r = _arr(returns)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    var = np.quantile(r, alpha)
    tail = r[r <= var]
    return float(tail.mean()) if tail.size else float(var)


def omega_ratio(returns: Any, threshold: float = 0.0) -> float:
    r = _arr(returns)
    r = r[np.isfinite(r)] - threshold
    losses = -r[r < 0].sum()
    return float(r[r > 0].sum() / losses) if losses > 0 else float("nan")


def tail_ratio(returns: Any) -> float:
    r = _arr(returns)
    r = r[np.isfinite(r)]
    if r.size < 20:
        return float("nan")
    p5 = abs(np.quantile(r, 0.05))
    return float(np.quantile(r, 0.95) / p5) if p5 > 0 else float("nan")


def probabilistic_sharpe_ratio(returns: Any, sr_benchmark: float = 0.0) -> float:
    """PSR: P(SR verdadero > ``sr_benchmark``) con corrección por asimetría/curtosis.

    Se calcula con el Sharpe *por periodo* (no anualizado), como en Bailey y
    López de Prado (2012).
    """
    r = _arr(returns)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 10 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / denom
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(returns: Any, n_trials: int, trials_sr_std: float) -> float:
    """DSR: PSR contra el Sharpe máximo esperado bajo ``n_trials`` pruebas nulas."""
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(returns, 0.0)
    q1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    q2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    sr_star = trials_sr_std * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2)
    return probabilistic_sharpe_ratio(returns, sr_star)


# ---------------------------------------------------------------------------
# Calibración probabilística
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: Any, proba: Any, n_bins: int = 10) -> float:
    """ECE con bins por cuantiles (robusto a probabilidades comprimidas)."""
    table = reliability_table(y_true, proba, n_bins)
    if table.empty:
        return float("nan")
    w = table["count"] / table["count"].sum()
    return float(np.sum(w * (table["mean_predicted"] - table["fraction_positive"]).abs()))


def reliability_table(y_true: Any, proba: Any, n_bins: int = 10) -> pd.DataFrame:
    y, p = _arr(y_true), _arr(proba)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size == 0:
        return pd.DataFrame(columns=["bin", "mean_predicted", "fraction_positive", "count"])
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([p.min() - 1e-9, p.max() + 1e-9])
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    frame = pd.DataFrame({"bin": bins, "p": p, "y": y})
    out = frame.groupby("bin").agg(mean_predicted=("p", "mean"), fraction_positive=("y", "mean"),
                                    count=("y", "size")).reset_index()
    return out


def brier_score(y_true: Any, proba: Any) -> float:
    y, p = _arr(y_true), _arr(proba)
    return float(np.mean((p - y) ** 2)) if y.size else float("nan")


def brier_skill_score(y_true: Any, proba: Any, reference_rate: float | None = None) -> float:
    """BSS = 1 − Brier / Brier_ref; referencia climatológica = tasa base."""
    y = _arr(y_true)
    if y.size == 0:
        return float("nan")
    rate = float(np.mean(y)) if reference_rate is None else float(reference_rate)
    ref = float(np.mean((rate - y) ** 2))
    return float(1.0 - brier_score(y, proba) / ref) if ref > 0 else float("nan")


# ---------------------------------------------------------------------------
# Reporte consolidado
# ---------------------------------------------------------------------------

def signed_forecast(sides: Any, proba: Any, tp_mult: float = 1.5, sl_mult: float = 1.0) -> np.ndarray:
    """``R̂ = side · (p − p_be)`` con ``p_be = SL/(TP+SL)``."""
    p_be = sl_mult / (tp_mult + sl_mult)
    return _arr(sides) * (_arr(proba) - p_be)


def advanced_report(
    trades: pd.DataFrame,
    equity: pd.Series,
    periods_per_year: int,
    y_true: Any | None = None,
    proba: Any | None = None,
    event_returns: Any | None = None,
    forecasts: Any | None = None,
) -> dict[str, float]:
    """Reúne riesgo de cola, dirección y calibración en un único diccionario."""
    out: dict[str, float] = {}
    bar_returns = equity.pct_change().dropna().to_numpy() if not equity.empty else np.array([])
    out["sortino_ratio"] = sortino_ratio(bar_returns, periods_per_year)
    out["calmar_ratio"] = calmar_ratio(equity, periods_per_year)
    out["psr_vs_0"] = probabilistic_sharpe_ratio(bar_returns, 0.0)
    trade_ret = trades["return_pct"].to_numpy(dtype=float) if (not trades.empty and "return_pct" in trades) else np.array([])
    out["trade_var_95"] = value_at_risk(trade_ret, 0.05) if trade_ret.size else float("nan")
    out["trade_cvar_95"] = conditional_value_at_risk(trade_ret, 0.05) if trade_ret.size else float("nan")
    out["omega_ratio"] = omega_ratio(trade_ret) if trade_ret.size else float("nan")
    out["bar_cvar_99"] = conditional_value_at_risk(bar_returns[bar_returns != 0], 0.01) if np.any(bar_returns != 0) else float("nan")
    if event_returns is not None and forecasts is not None:
        out["madl"] = madl(event_returns, forecasts)
        out["gmadl_1"] = gmadl(event_returns, forecasts, b=1.0)
        out["gmadl_2"] = gmadl(event_returns, forecasts, b=2.0)
        out["wei"] = weighted_error_index(event_returns, forecasts)
        out["directional_accuracy"] = directional_accuracy(event_returns, forecasts)
    if y_true is not None and proba is not None:
        out["brier_score"] = brier_score(y_true, proba)
        out["brier_skill_score"] = brier_skill_score(y_true, proba)
        out["ece"] = expected_calibration_error(y_true, proba)
    return out
