# Este archivo: tests de pruebas multiples: bootstrap, Reality Check de White y SPA de Hansen.
"""Control de multiplicidad sobre la búsqueda: bootstrap estacionario, White Reality Check y Hansen SPA.

Entrada: matriz ``D`` (T días × K estrategias) con el resultado diario (en R) de cada estrategia FUERA DE MUESTRA frente al *benchmark* de
no operar (0). H0: ninguna estrategia tiene expectativa > 0. Las estrategias que nunca operaron (varianza 0) se excluyen del universo
pero cuentan para ``n_trials`` en el DSR (el Reality Check solo puede rechazar con las que sí operaron).
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(T: int, B: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Índices del bootstrap estacionario de Politis-Romano (bloques geométricos de media ``mean_block``)."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    jump = rng.random((B, T)) < p
    fresh = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def reality_check(D: np.ndarray, n_boot: int = 1000, mean_block: float = 10.0, seed: int = 7) -> dict[str, float]:
    """White (2000) Reality Check y Hansen (2005) SPA_c con un único bootstrap estacionario."""
    D = np.asarray(D, dtype=float)
    T, K = D.shape
    keep = np.nanstd(D, axis=0) > 0
    D = D[:, keep]
    if D.shape[1] == 0 or T < 30:
        return {"n_strategies": int(keep.sum()), "T": int(T), "rc_p": float("nan"), "spa_p": float("nan"),
                "best_mean": float("nan"), "best_t": float("nan")}
    K = D.shape[1]
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(T, n_boot, mean_block, rng)
    dbar = D.mean(axis=0)
    boot = np.empty((n_boot, K))
    for b in range(n_boot):
        boot[b] = D[idx[b]].mean(axis=0)
    root_t = np.sqrt(T)
    # --- White Reality Check (estadístico no estudentizado, centrado en dbar) ---------------------------------------
    stat_rc = root_t * dbar.max()
    null_rc = root_t * (boot - dbar).max(axis=1)
    rc_p = float((1 + (null_rc >= stat_rc).sum()) / (1 + n_boot))
    # --- Hansen SPA (estudentizado, recentrado consistente) ------------------------------------------------------------
    omega = root_t * boot.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.nan)
    t_obs = root_t * dbar / omega
    stat_spa = max(float(np.nanmax(t_obs)), 0.0)
    cutoff = -np.sqrt((omega ** 2 / T) * 2.0 * np.log(np.log(max(T, 3))))
    mu_c = np.where(dbar >= cutoff, 0.0, dbar)  # solo se recentran las claramente malas (g_c de Hansen)
    mu_c = np.where(np.isfinite(mu_c), mu_c, 0.0)
    null_spa = np.maximum(np.nanmax(root_t * (boot - dbar + mu_c) / omega, axis=1), 0.0)
    spa_p = float((1 + (null_spa >= stat_spa).sum()) / (1 + n_boot))
    best = int(np.nanargmax(t_obs))
    return {"n_strategies": int(K), "T": int(T), "rc_p": rc_p, "spa_p": spa_p, "best_mean": float(dbar[best]),
            "best_t": float(t_obs[best]), "n_boot": int(n_boot), "mean_block": float(mean_block)}


def block_bootstrap_ci(x: np.ndarray, level: float = 0.95, n_boot: int = 2000, mean_block: float = 10.0, seed: int = 7) -> tuple[float, float]:
    """IC del promedio con bootstrap estacionario (respeta dependencia temporal, p. ej. de resultados diarios)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return float("nan"), float("nan")
    idx = stationary_bootstrap_indices(x.size, n_boot, mean_block, np.random.default_rng(seed))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
