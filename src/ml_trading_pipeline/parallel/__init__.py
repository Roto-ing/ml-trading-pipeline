# Este archivo: marca la carpeta de procesamiento paralelo como paquete.
"""Procesamiento paralelo en memoria (multiprocessing) y medición de rendimiento."""

from .executor import RunTelemetry, TaskResult, parallel_map

__all__ = ["parallel_map", "TaskResult", "RunTelemetry"]
