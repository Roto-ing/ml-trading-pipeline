# Este archivo: ejecutor de procesos en paralelo con reintentos si algo falla.
"""Ejecutor de procesos con tolerancia a fallos y telemetría por tarea.

Diseño
------
* ``n_workers == 1`` ejecuta en el proceso actual: es la línea base serial
  ``T_1`` usada para el speedup (sin overhead de pool ni de serialización).
* ``n_workers > 1`` usa ``ProcessPoolExecutor`` con contexto ``spawn``
  (obligatorio en Windows y seguro en Linux/macOS) — paralelismo real sin GIL.
* Cada worker fija ``OMP/MKL/OpenBLAS_NUM_THREADS=1`` para evitar
  sobre-suscripción (procesos × hilos internos > núcleos físicos).
* Tolerancia a fallos: reintentos por tarea (``retries``) y, si el pool se
  rompe (``BrokenProcessPool``: un worker murió), las tareas pendientes se
  re-ejecutan en serie. El resultado preserva el orden de entrada.
* Datos compartidos: ``initializer`` + ``initargs`` cargan una vez por worker
  datos grandes (p. ej. desde un ``.joblib``) en lugar de serializarlos en
  cada tarea.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from multiprocessing import get_context
from typing import Any, Callable, Iterable, Sequence

logger = logging.getLogger(__name__)

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "MLTP_N_JOBS")


@dataclass
class TaskResult:
    index: int
    value: Any = None
    ok: bool = True
    error: str | None = None
    attempts: int = 1
    elapsed: float = 0.0
    worker_pid: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0


@dataclass
class RunTelemetry:
    n_workers: int
    wall_time: float
    results: list[TaskResult] = field(default_factory=list)

    @property
    def busy_time(self) -> float:
        return sum(r.elapsed for r in self.results)

    @property
    def load_imbalance(self) -> float:
        """max(carga por worker) / media(carga por worker); 1.0 = perfecto."""
        per_worker: dict[int, float] = {}
        for r in self.results:
            per_worker[r.worker_pid] = per_worker.get(r.worker_pid, 0.0) + r.elapsed
        if not per_worker:
            return float("nan")
        loads = list(per_worker.values())
        mean = sum(loads) / len(loads)
        return max(loads) / mean if mean > 0 else float("nan")

    @property
    def failures(self) -> int:
        return sum(not r.ok for r in self.results)

    @property
    def retries(self) -> int:
        return sum(r.attempts - 1 for r in self.results)


def _limit_threads() -> None:
    for var in _THREAD_VARS:
        os.environ[var] = "1"


def _worker_init(user_init: Callable | None, user_args: tuple) -> None:
    _limit_threads()
    if user_init is not None:
        user_init(*user_args)


def _timed_call(func: Callable, index: int, payload: Any) -> tuple[int, Any, float, int, float, float]:
    t0 = time.perf_counter()
    started = time.time()
    value = func(payload)
    return index, value, time.perf_counter() - t0, os.getpid(), started, time.time()


def _run_serial(func: Callable, items: Sequence[tuple[int, Any]], retries: int,
                initializer: Callable | None, initargs: tuple) -> list[TaskResult]:
    if initializer is not None:
        initializer(*initargs)
    out = []
    for index, payload in items:
        attempt, last_error = 0, None
        while attempt <= retries:
            attempt += 1
            try:
                i, value, elapsed, pid, s, f = _timed_call(func, index, payload)
                out.append(TaskResult(i, value, True, None, attempt, elapsed, pid, s, f))
                break
            except Exception:  # noqa: BLE001 - registramos y reintentamos
                last_error = traceback.format_exc()
        else:
            out.append(TaskResult(index, None, False, last_error, attempt))
    return out


def parallel_map(
    func: Callable[[Any], Any],
    tasks: Iterable[Any],
    n_workers: int,
    retries: int = 1,
    initializer: Callable | None = None,
    initargs: tuple = (),
    raise_on_error: bool = True,
    telemetry: list | None = None,
    inprocess_serial: bool = True,
) -> list[TaskResult]:
    """``map`` paralelo, ordenado y tolerante a fallos.

    Args:
        func: Función top-level (picklable) que recibe un payload.
        tasks: Payloads.
        n_workers: Procesos. ``1`` → ejecución serial en proceso.
        retries: Reintentos por tarea ante excepción.
        initializer: Carga por worker de datos compartidos.
        raise_on_error: Lanza ``RuntimeError`` si alguna tarea agota reintentos.
        telemetry: Lista opcional donde se añade un :class:`RunTelemetry`.
        inprocess_serial: Con ``n_workers == 1``, ``True`` ejecuta en el proceso
            actual; ``False`` usa un pool de 1 worker. Los benchmarks usan
            ``False`` para que ``T_1`` y ``T_n`` se midan en procesos frescos
            idénticos (el estado acumulado del proceso orquestador —heap, GC,
            pools de hilos— distorsiona la línea base).
    """
    items = list(enumerate(tasks))
    t0 = time.perf_counter()
    if (n_workers <= 1 and inprocess_serial) or len(items) == 0:
        results = _run_serial(func, items, retries, initializer, initargs)
    else:
        results_by_index: dict[int, TaskResult] = {}
        attempts: dict[int, int] = {i: 0 for i, _ in items}
        payloads = dict(items)
        pending = list(payloads)
        try:
            with ProcessPoolExecutor(
                max_workers=max(1, n_workers),
                mp_context=get_context("spawn"),
                initializer=_worker_init,
                initargs=(initializer, initargs),
            ) as pool:
                futures = {}
                for i in pending:
                    attempts[i] += 1
                    futures[pool.submit(_timed_call, func, i, payloads[i])] = i
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for fut in done:
                        i = futures.pop(fut)
                        try:
                            idx, value, elapsed, pid, s, f = fut.result()
                            results_by_index[i] = TaskResult(idx, value, True, None, attempts[i], elapsed, pid, s, f)
                        except BrokenProcessPool:
                            raise
                        except Exception:  # noqa: BLE001
                            if attempts[i] <= retries:
                                attempts[i] += 1
                                logger.warning("Tarea %d falló; reintento %d", i, attempts[i] - 1)
                                futures[pool.submit(_timed_call, func, i, payloads[i])] = i
                            else:
                                results_by_index[i] = TaskResult(i, None, False, traceback.format_exc(), attempts[i])
        except BrokenProcessPool:
            remaining = [(i, payloads[i]) for i in payloads if i not in results_by_index]
            logger.error("Pool roto; re-ejecutando %d tareas en serie (tolerancia a fallos)", len(remaining))
            for res in _run_serial(func, remaining, retries, initializer, initargs):
                results_by_index[res.index] = res
        results = [results_by_index[i] for i in sorted(results_by_index)]

    wall = time.perf_counter() - t0
    if telemetry is not None:
        telemetry.append(RunTelemetry(n_workers=max(1, n_workers), wall_time=wall, results=results))
    failed = [r for r in results if not r.ok]
    if failed and raise_on_error:
        raise RuntimeError(f"{len(failed)} tareas fallaron. Primera:\n{failed[0].error}")
    return results
