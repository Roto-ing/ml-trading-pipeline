# Este archivo: marca la carpeta como paquete de Python.
"""Pipeline de investigación cuantitativa para EUR/USD."""

from .config import PipelineConfig
from .pipeline import run_pipeline
from .train import train_model

__all__ = ["PipelineConfig", "run_pipeline", "train_model"]
