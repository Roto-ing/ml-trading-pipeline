# Este archivo: mide speedup y eficiencia del procesamiento paralelo.
"""Medición de rendimiento paralelo (Requisito R5).

Para ``n`` workers y tiempo de pared ``T_n``:

* Speedup        ``S_n = T_1 / T_n``
* Eficiencia     ``E_n = S_n / n``
* Karp–Flatt     ``e_n = (1/S_n − 1/n) / (1 − 1/n)`` — fracción serial
  experimental; si crece con ``n`` el cuello es overhead (comunicación,
  serialización, desbalance), no código serial.
* Ajuste de Amdahl ``S(n) = 1 / (f + (1 − f)/n)`` por mínimos cuadrados → ``f``
  y speedup asintótico ``1/f``.
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .executor import RunTelemetry, parallel_map


def karp_flatt(speedup: float, n: int) -> float:
    if n <= 1 or speedup <= 0:
        return float("nan")
    return (1.0 / speedup - 1.0 / n) / (1.0 - 1.0 / n)


def amdahl_speedup(n: np.ndarray | float, serial_fraction: float) -> np.ndarray | float:
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / np.asarray(n, dtype=float))


def fit_amdahl(workers: Sequence[int], speedups: Sequence[float]) -> float:
    n = np.asarray(workers, dtype=float)
    s = np.asarray(speedups, dtype=float)
    mask = np.isfinite(s) & (s > 0)
    if mask.sum() < 2:
        return float("nan")

    def loss(f: float) -> float:
        return float(np.sum((amdahl_speedup(n[mask], f) - s[mask]) ** 2))

    return float(minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded").x)


def hardware_info() -> dict[str, Any]:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        import psutil  # type: ignore

        info["physical_cpus"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # pragma: no cover
        pass
    return info


def scaling_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Agrega repeticiones (mediana) y calcula S_n, E_n, Karp–Flatt y Amdahl."""
    frame = pd.DataFrame(rows)
    agg = frame.groupby(["workload", "workers"], as_index=False).agg(
        wall_time_s=("wall_time_s", "median"),
        wall_time_std=("wall_time_s", "std"),
        repeats=("wall_time_s", "size"),
        tasks=("tasks", "first"),
        load_imbalance=("load_imbalance", "median"),
        failures=("failures", "sum"),
    )
    out = []
    for workload, grp in agg.groupby("workload"):
        grp = grp.sort_values("workers").copy()
        t1 = float(grp.loc[grp["workers"] == grp["workers"].min(), "wall_time_s"].iloc[0])
        grp["speedup"] = t1 / grp["wall_time_s"]
        grp["efficiency"] = grp["speedup"] / grp["workers"]
        grp["karp_flatt"] = [karp_flatt(s, int(n)) for s, n in zip(grp["speedup"], grp["workers"])]
        f = fit_amdahl(grp["workers"], grp["speedup"])
        grp["amdahl_serial_fraction"] = f
        grp["amdahl_predicted_speedup"] = amdahl_speedup(grp["workers"].to_numpy(), f) if np.isfinite(f) else np.nan
        grp["throughput_tasks_per_s"] = grp["tasks"] / grp["wall_time_s"]
        out.append(grp)
    return pd.concat(out, ignore_index=True) if out else agg


def benchmark_workload(
    name: str,
    func: Callable[[Any], Any],
    tasks: Iterable[Any],
    worker_counts: Sequence[int],
    repeats: int = 1,
    initializer: Callable | None = None,
    initargs: tuple = (),
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
    """Ejecuta la misma carga con distintos ``n`` y devuelve filas crudas.

    Returns:
        ``(rows, reference, last)`` – ``reference`` = salida de la corrida con
        menos workers (serial) y ``last`` = salida de la última corrida; su
        igualdad verifica que el paralelismo no altera los resultados.
    """
    tasks = list(tasks)
    rows: list[dict[str, Any]] = []
    reference: list[Any] = []
    last: list[Any] = []
    for n in worker_counts:
        for rep in range(repeats):
            tel: list[RunTelemetry] = []
            t0 = time.perf_counter()
            results = parallel_map(func, tasks, n_workers=n, initializer=initializer, initargs=initargs,
                                   telemetry=tel, inprocess_serial=False)
            wall = time.perf_counter() - t0
            last = [r.value for r in results]
            if n == min(worker_counts) and rep == 0:
                reference = last
            t = tel[0]
            rows.append({
                "workload": name, "workers": n, "repeat": rep, "tasks": len(tasks),
                "wall_time_s": wall, "busy_time_s": t.busy_time,
                "load_imbalance": t.load_imbalance, "failures": t.failures, "retries": t.retries,
            })
            if verbose:
                print(f"[bench] {name:<28} n={n:<2} rep={rep} T={wall:8.2f}s busy={t.busy_time:8.2f}s", flush=True)
    return rows, reference, last
