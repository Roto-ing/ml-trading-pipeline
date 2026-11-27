# Este archivo: une todas las etapas del pipeline de principio a fin.
"""Orquestación end-to-end. Los módulos de dominio no dependen de este archivo."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import logging

import numpy as np
import pandas as pd

from imblearn.under_sampling import RandomUnderSampler

from .backtest import ForexBacktester
from .config import PipelineConfig
from .data import OHLCVDataLoader
from .dataset import TemporalDataset
from .evaluation import ModelEvaluator
from .features import FeatureEngineer
from .metrics import FinancialMetrics
from .model import TradingClassifier
from .strategy_state import ABSTAIN, RESEARCH_ONLY
from .thresholding import select_net_threshold
from .simulation import contiguous_frame, simulate
from .targets import TargetBuilder
from .targets import generate_primary_sides

logger = logging.getLogger(__name__)
from .validation import TemporalValidator


def _class_balance(y: pd.Series) -> str:
    """Resume el conteo y porcentaje de ambas clases."""
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    total = len(y)
    if total == 0:
        return "vacío"
    return (
        f"clase 0: {counts[0]:,} ({counts[0] / total:.1%}) | "
        f"clase 1: {counts[1]:,} ({counts[1] / total:.1%})"
    )

def _select_financial_threshold(
    probabilities: np.ndarray,
    index: pd.DatetimeIndex,
    y_true: pd.Series,
    data: pd.DataFrame,
    features: pd.DataFrame,
    config: PipelineConfig,
    sides: pd.Series | None = None,
) -> tuple[float, pd.DataFrame]:
    """Umbral con expectativa NETA robusta, solo con validation y SIN fallback que opere.

    Delegado en :func:`thresholding.select_net_threshold`. Si ningún candidato (sesion, umbral)
    pasa los criterios financieros el umbral es ``+inf`` (ABSTAIN). ``y_true`` se conserva por
    compatibilidad: la decision jamas depende de accuracy.
    """
    selection = select_net_threshold(
        probabilities, index, data, features,
        sides if sides is not None else pd.Series(1, index=data.index), config,
    )
    table = selection.candidates.copy()
    table["reason"] = np.where(table.get("accepted", False), "validated_net_expectancy_lcb", table.get("discard_reasons", ""))
    table.attrs["selection"] = selection
    return selection.threshold, table


def _buy_and_hold_metrics(data: pd.DataFrame, initial_capital: float) -> dict[str, float]:
    """Evalúa el baseline buy-and-hold sobre el bloque test."""
    if data.empty:
        return FinancialMetrics.report(pd.DataFrame(), pd.Series(dtype=float))
    returns = data["Close"] / data["Close"].iloc[0]
    equity = returns * initial_capital
    trades = pd.DataFrame(
        {
            "pnl": [float(equity.iloc[-1] - initial_capital)],
            "commission": [0.0],
        }
    )
    return FinancialMetrics.report(trades, equity)


def _sma_cross_metrics(
    data: pd.DataFrame,
    features: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, float]:
    """Evalúa baseline SMA 50/200 usando el mismo motor de ejecución."""
    eval_data = data.copy()
    eval_data["atr"] = features["atr"]
    eval_data["atr_volatility_ratio"] = 1.0
    sma_50 = eval_data["Close"].rolling(50, min_periods=50).mean()
    sma_200 = eval_data["Close"].rolling(200, min_periods=200).mean()
    signal = (sma_50 > sma_200).astype(float).fillna(0.0)
    trades, equity = ForexBacktester(config.risk, config.session, config.trade).run(
        eval_data,
        signal.rename("probability"),
        atr_column="atr",
        threshold=1.0,
    )
    return FinancialMetrics.report(trades, equity["equity"])


def _evaluate_baselines(
    data: pd.DataFrame,
    features: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, dict[str, float]]:
    """Calcula baselines obligatorios sobre el mismo bloque de test."""
    return {
        "buy_and_hold": _buy_and_hold_metrics(data, config.risk.initial_capital),
        "sma_50_200": _sma_cross_metrics(data, features, config),
    }


def run_pipeline(
    use_synthetic: bool = False,
    config: PipelineConfig | None = None,
    plot: bool = False,
    verbose: bool = True,
    data: pd.DataFrame | None = None,
    artifact_directory: str | Path | None = None,
    artifact_timeframe: str | None = None,
) -> dict[str, Any]:
    """Ejecuta un pipeline causal Train/Validation/Test sin data snooping."""
    cfg = config or PipelineConfig()
    cfg.split.gap = max(cfg.split.gap, cfg.trade.max_holding_bars)
    loader = OHLCVDataLoader(cfg.data)
    if data is None:
        data = loader.load(use_synthetic=use_synthetic)
    else:
        data = loader.validate_ohlcv(data)
        if len(data) < cfg.data.minimum_rows:
            raise ValueError(
                f"El entrenamiento M15 requiere al menos {cfg.data.minimum_rows:,} velas; "
                f"el dataset entregado contiene {len(data):,}."
            )
    if verbose:
        print(f"Datos cargados: {len(data):,} | {data.index.min()} -> {data.index.max()}")

    # 1. Calcular Features (incluye ATR y ADX)
    feature_engineer = FeatureEngineer(cfg.features)
    features = feature_engineer.prepare(data)

    # 2. Generar target con la misma especificación que el backtest (Meta-Labeling)
    target_builder = TargetBuilder(trade_specification=cfg.trade, risk_config=cfg.risk)
    target = target_builder.build(features)
    primary_sides = target_builder.primary_sides_  # señales ejecutables (mismo filtro que backtest/live)
    # Meta-Labeling discreto: sólo se entrena donde existe una intención
    # primaria (+1 Long / -1 Short). Las velas side=0 no son ejemplos negativos.
    target = target.where(primary_sides.ne(0))
    if verbose:
        print(f"Primary signals retained: {int(primary_sides.ne(0).sum()):,} / {len(primary_sides):,}")

    # 3. Construir Dataset y dividir Train/Validation/Test bloqueado.
    dataset = TemporalDataset(cfg.split)
    X, y = dataset.build_dataset(features, target)
    X_train, X_val, X_test, y_train, y_val, y_test = dataset.train_validation_test_split(X, y)

    selected_features = feature_engineer.fit_feature_selection(X_train, target=y_train)
    X_train = feature_engineer.select(X_train)
    X_val = feature_engineer.select(X_val)
    X_test = feature_engineer.select(X_test)
    X_train, X_val, X_test, selected_features = feature_engineer.audit_feature_matrices(
        X_train, X_val, X_test, threshold=0.01
    )
    if verbose:
        print(f"Train: {len(X_train):,} | Validation: {len(X_val):,} | Test: {len(X_test):,}")
        print(f"Features: {len(selected_features)}")
        print(f"Balance y_train: {_class_balance(y_train)}")
        print(f"Balance y_val:    {_class_balance(y_val)}")
        print(f"Balance y_test:  {_class_balance(y_test)}")

    cv_results = TemporalValidator(
        cfg.split.n_splits,
        cfg.trade.max_holding_bars,
        cfg.features.correlation_threshold,
    ).evaluate(cfg.model, X_train, y_train)
    if verbose and not cv_results.empty:
        print("\nPromedios CV:")
        print(cv_results[["average_precision", "precision", "recall", "f1_positive"]].mean().round(4))

    # Ponderación de muestras por concurrencia y retorno (AFML Cap. 4)
    sample_weights_train = None
    if (
        cfg.model.use_sample_weights
        and target_builder.sample_weights_ is not None
        and not target_builder.sample_weights_.empty
    ):
        sample_weights_train = target_builder.sample_weights_.reindex(X_train.index).fillna(1.0)

    # AFML: Si se usan sample_weights de López de Prado, NO usar RandomUnderSampler
    # ya que altera la unicidad u_i de la serie temporal.
    if cfg.model.use_sample_weights and sample_weights_train is not None:
        X_train_fit = X_train
        y_train_fit = y_train
        sample_weights_fit = sample_weights_train
    elif y_train.nunique() > 1:
        rus = RandomUnderSampler(sampling_strategy=1.0, random_state=cfg.model.random_state)
        X_train_fit, y_train_fit = rus.fit_resample(X_train, y_train)
        sample_weights_fit = None
    else:
        X_train_fit, y_train_fit = X_train, y_train
        sample_weights_fit = None

    if verbose:
        print(f"Balance y_train (utilizado en fit): {_class_balance(y_train_fit)}")

    # Entrenamiento del modelo pasando X_val y y_val para calibración prefit causal
    model = TradingClassifier(cfg.model)
    model.fit(
        X_train_fit,
        y_train_fit,
        sample_weight=sample_weights_fit,
        X_val=X_val,
        y_val=y_val,
    )

    if verbose:
        for name, matrix in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
            std = matrix.std(ddof=0)
            print(f"{name} audit: shape={matrix.shape} std_min={std.min():.6g} std_median={std.median():.6g}")

    if verbose:
        print("PREDICT VAL BEFORE: columns_match=", list(X_val.columns) == list(X_train.columns),
              "dtypes_match=", X_val.dtypes.astype(str).equals(X_train.dtypes.astype(str)))
        print(X_val.head(5).to_string())
    val_probabilities = model.predict_probability(X_val)
    if verbose:
        print("PREDICT VAL AFTER unique=", np.unique(val_probabilities))
    threshold, threshold_search = _select_financial_threshold(
        val_probabilities, X_val.index, y_val, data, features, cfg, primary_sides,
    )
    if verbose:
        print("Threshold candidates evaluated:", threshold_search[
            [c for c in ["threshold", "number_of_trades", "profit_factor", "net_pnl"] if c in threshold_search]
        ].to_dict("records"))
    trading_enabled = bool(np.isfinite(threshold))
    selection = threshold_search.attrs.get("selection")
    # La sesión elegida en validation se congela junto al umbral y se usa en test y live.
    selected_session = selection.session if selection is not None else None
    if selected_session:
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.session.enabled = True
        cfg.session.start_hour_utc = selected_session["start_hour_utc"]
        cfg.session.end_hour_utc = selected_session["end_hour_utc"]
    # Un único split NO basta para declarar edge: el estado máximo es RESEARCH_ONLY. Solo la
    # validación walk-forward (``edge_research``) puede emitir VALIDATED.
    activation = {
        "state": RESEARCH_ONLY if trading_enabled else ABSTAIN,
        "reason": ("umbral validado en un unico split; falta evidencia walk-forward OOS (ejecuta edge_research)"
                   if trading_enabled else (selection.reason if selection is not None else "abstain")),
        "frozen_at": selection.frozen_at if selection is not None else None,
        "session": selected_session,
        "source": "single_split_pipeline",
    }

    # O Opción 2: Si usas la optimización por Profit Factor (descomenta si aplica en tu pipeline):
    # threshold = model.optimize_threshold_recall_profit_factor(
    #     X_validation=X_val, 
    #     y_validation=y_val, 
    #     returns=val_returns
    # )

    artifact = None
    if artifact_directory is not None:
        from .artifacts import ModelArtifact

        artifact = ModelArtifact.save(
            artifact_directory,
            model.model,
            X_train,
            cfg.features,
            threshold,
            timeframe=artifact_timeframe,
            activation=activation,
        )
    if verbose:
        print("PREDICT TEST BEFORE: columns_match=", list(X_test.columns) == list(X_train.columns),
              "dtypes_match=", X_test.dtypes.astype(str).equals(X_train.dtypes.astype(str)))
        print(X_test.head(5).to_string())
    probabilities = model.predict_probability(X_test)
    model.assert_probability_variance(probabilities, context="X_test")
    if verbose:
        print("PREDICT TEST AFTER unique=", np.unique(probabilities))
    predictions = (probabilities >= threshold).astype(int)
    classification_metrics = ModelEvaluator.evaluate(y_test, predictions, probabilities)
    if verbose:
        probability_percentiles = np.percentile(probabilities, [50, 75, 90, 100])
        print(
            "\nProbabilidades test: "
            f"P50={probability_percentiles[0]:.4f} | "
            f"P75={probability_percentiles[1]:.4f} | "
            f"P90={probability_percentiles[2]:.4f} | "
            f"Pmax={probability_percentiles[3]:.4f}"
        )
        print(
            f"Threshold financiero de validación: {threshold:.4f} | "
            f"señales test: {int(predictions.sum()):,}"
        )
        ModelEvaluator.print_report(y_test, predictions, probabilities=probabilities)

    probability_series = pd.Series(probabilities, index=X_test.index, name="probability")
    trades, equity = simulate(data, features, probability_series, primary_sides, cfg, threshold)
    financial_metrics = FinancialMetrics.report(trades, equity["equity"])
    if verbose:
        print(f"Test trades under optimal threshold: {len(trades)}")
    test_window = contiguous_frame(data, features, X_test.index, cfg.trade.max_holding_bars)
    baselines = _evaluate_baselines(data.loc[test_window.index], features.loc[test_window.index], cfg)
    if verbose:
        FinancialMetrics.print_report(financial_metrics)
    if plot:
        from .plotting import plot_equity_curve

        plot_equity_curve(equity["equity"])

    return {
        "data": data,
        "features": features,
        "target": target,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "cv_results": cv_results,
        "model": model,
        "predictions": predictions,
        "probabilities": probabilities,
        "classification_metrics": classification_metrics,
        "trades": trades,
        "equity": equity,
        "financial_metrics": financial_metrics,
        "baselines": baselines,
        "selected_features": selected_features,
        "threshold": threshold,
        "trading_enabled": trading_enabled,
        "activation": activation,
        "primary_sides": primary_sides,
        "threshold_search": threshold_search,
        "artifact": artifact,
    }
