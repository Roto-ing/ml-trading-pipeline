# Este archivo: entrena el modelo.
"""Módulo institucional de entrenamiento para el pipeline de trading.

Implementa:
1. Generación de features causales y target asimétrico filtrado por CUSUM/volatilidad.
2. División temporal causal Train/Validation/Test.
3. Selección de features ajustada estrictamente sobre Train.
4. Rebalanceo físico 50.0% / 50.0% con RandomUnderSampler exclusivamente sobre Train.
5. Preservación intacta de la distribución natural de Validación y Test.
6. Ajuste del clasificador (RandomForest con regularización extrema).
7. Optimización de threshold con restricción estricta de Recall >= 0.35 maximizando PF * EV.
8. Evaluación out-of-sample en Test y persistencia de artefactos.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler

from .artifacts import ModelArtifact
from .backtest import ForexBacktester
from .config import PipelineConfig
from .data import OHLCVDataLoader
from .dataset import TemporalDataset
from .evaluation import ModelEvaluator
from .features import FeatureEngineer
from .metrics import FinancialMetrics
from .model import TradingClassifier, optimize_threshold_profit_factor
from .pipeline import _class_balance, _select_financial_threshold, _evaluate_baselines
from .targets import TargetBuilder, executable_sides, generate_primary_sides
from .validation import TemporalValidator

logger = logging.getLogger(__name__)


def train_model(
    config: PipelineConfig | None = None,
    data: pd.DataFrame | None = None,
    use_synthetic: bool = False,
    artifact_directory: str | Path | None = None,
    artifact_timeframe: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Entrena el modelo de trading con rebalanceo 50-50 y optimización de umbral.

    Args:
        config: Configuración del pipeline. Si es None, usa PipelineConfig por defecto.
        data: Datos OHLCV históricos. Si es None, los descarga o simula según use_synthetic.
        use_synthetic: Si True y data es None, simula una serie sintética reproducible.
        artifact_directory: Directorio donde persistir artefactos (.joblib, metadata).
        artifact_timeframe: Timeframe asociado a los artefactos (ej. 'M15').
        verbose: Si True, imprime diagnósticos y reportes detallados en consola.

    Returns:
        Diccionario con modelo entrenado, particiones, métricas y artefactos.
    """
    cfg = config or PipelineConfig()
    cfg.split.gap = max(cfg.split.gap, cfg.trade.max_holding_bars)

    # 1. Carga de datos
    loader = OHLCVDataLoader(cfg.data)
    if data is None:
        data = loader.load(use_synthetic=use_synthetic)
    else:
        data = loader.validate_ohlcv(data)

    if verbose:
        print(f"\n{'='*60}")
        print(f"DATOS CARGADOS: {len(data):,} velas | {data.index.min()} -> {data.index.max()}")
        print(f"{'='*60}")

    # 2. Features y Target con CUSUM + Volatilidad (asimetría TP=1.5, SL=1.0)
    feature_engineer = FeatureEngineer(cfg.features)
    features = feature_engineer.prepare(data)

    target_builder = TargetBuilder(
        config=cfg.target,
        trade_specification=cfg.trade,
        filter_events=getattr(cfg.trade, "filter_events", True),
        cusum_atr_mult=getattr(cfg.trade, "cusum_atr_mult", 1.0),
        risk_config=cfg.risk,
    )
    target = target_builder.build(features)
    primary_sides = executable_sides(generate_primary_sides(features, features), features, cfg.trade)
    target = target.where(primary_sides.ne(0))
    if verbose:
        print(f"Primary signals retained: {int(primary_sides.ne(0).sum()):,} / {len(primary_sides):,}")

    # 3. Construcción de Dataset y división causal
    dataset = TemporalDataset(cfg.split)
    X, y = dataset.build_dataset(features, target)
    X_train, X_val, X_test, y_train, y_val, y_test = dataset.train_validation_test_split(X, y)

    # 4. Selección de Features ajustada estrictamente sobre Train (con opción MDA)
    selected_features = feature_engineer.fit_feature_selection(X_train, target=y_train)
    X_train = feature_engineer.select(X_train)
    X_val = feature_engineer.select(X_val)
    X_test = feature_engineer.select(X_test)
    X_train, X_val, X_test, selected_features = feature_engineer.audit_feature_matrices(
        X_train, X_val, X_test, threshold=0.01
    )

    if verbose:
        print(f"\nPARTICIONES TEMPORALES:")
        print(f"  Train:      {len(X_train):,} muestras")
        print(f"  Validation: {len(X_val):,} muestras")
        print(f"  Test:       {len(X_test):,} muestras")
        print(f"  Features seleccionadas: {len(selected_features)}")
        print(f"\nDISTRIBUCIÓN ORIGINAL DE CLASES:")
        print(f"  y_train: {_class_balance(y_train)}")
        print(f"  y_val:   {_class_balance(y_val)} (distribución natural)")
        print(f"  y_test:  {_class_balance(y_test)} (distribución natural)")

    # 5. Validación cruzada temporal causal sobre Train original
    cv_results = TemporalValidator(
        cfg.split.n_splits,
        cfg.trade.max_holding_bars,
        cfg.features.correlation_threshold,
    ).evaluate(cfg.model, X_train, y_train)

    if verbose and not cv_results.empty:
        print("\nPROMEDIOS VALIDACIÓN CRUZADA TEMPORAL (Train):")
        print(cv_results[["average_precision", "precision", "recall", "f1_positive"]].mean().round(4))

    # Ponderación de muestras por concurrencia y retorno (AFML Cap. 4)
    sample_weights_train = None
    if (
        cfg.model.use_sample_weights
        and target_builder.sample_weights_ is not None
        and not target_builder.sample_weights_.empty
    ):
        sample_weights_train = target_builder.sample_weights_.reindex(X_train.index).fillna(1.0)

    # 6. REBALANCEO FÍSICO 50 - 50 con RandomUnderSampler únicamente sobre Train
    if y_train.nunique() > 1:
        rus = RandomUnderSampler(sampling_strategy=1.0, random_state=cfg.model.random_state)
        X_train_resampled, y_train_resampled = rus.fit_resample(X_train, y_train)
        sample_weights_resampled = (
            sample_weights_train.iloc[rus.sample_indices_]
            if sample_weights_train is not None
            else None
        )
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
        sample_weights_resampled = sample_weights_train

    if verbose:
        print(f"\nREBALANCEO FÍSICO (RandomUnderSampler):")
        print(f"  y_train pre-resample:         {_class_balance(y_train)}")
        print(f"  y_train post-resample (50/50): {_class_balance(y_train_resampled)}")
        print(f"  y_val (intacto):              {_class_balance(y_val)}")
        print(f"  y_test (intacto):             {_class_balance(y_test)}")

    # 7. Ajuste del modelo sobre el Train rebalanceado con Sample Weights
    model = TradingClassifier(cfg.model)
    model.fit(
        X_train_resampled,
        y_train_resampled,
        sample_weight=sample_weights_resampled,
        X_val=X_val,
        y_val=y_val,
    )
    if verbose:
        for name, matrix in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
            std = matrix.std(ddof=0)
            print(f"{name} audit: shape={matrix.shape} std_min={std.min():.6g} std_median={std.median():.6g}")

    # 8. Optimización de Threshold en Validación enfocado en Precisión
    if verbose:
        print("PREDICT VAL BEFORE: columns_match=", list(X_val.columns) == list(X_train.columns),
              "dtypes_match=", X_val.dtypes.astype(str).equals(X_train.dtypes.astype(str)))
        print(X_val.head(5).to_string())
    val_probabilities = model.predict_probability(X_val)
    if verbose:
        print("PREDICT VAL AFTER unique=", np.unique(val_probabilities))
    threshold, threshold_search = _select_financial_threshold(
        val_probabilities,
        X_val.index,
        y_val,
        data,
        features,
        cfg,
        primary_sides,
    )
    if verbose:
        print("Threshold candidates evaluated:", threshold_search[
            [c for c in ["threshold", "number_of_trades", "profit_factor", "net_pnl"] if c in threshold_search]
        ].to_dict("records"))

    if verbose:
        print(f"\nOPTIMIZACIÓN DE THRESHOLD FINANCIERO (Validación):")
        print(f"  Threshold óptimo seleccionado: {threshold:.4f}")
        print(f"  Rango de búsqueda: [{cfg.model.threshold_grid_start:.2f}, {cfg.model.threshold_grid_end:.2f}]")
        print(f"  Restricción estricta de Precisión: >= {getattr(cfg.model, 'min_precision', 0.52):.2f}")

    # 9. Persistencia de artefactos
    artifact = None
    trading_enabled = bool(np.isfinite(threshold))
    selection = threshold_search.attrs.get("selection")
    selected_session = selection.session if selection is not None else None
    if selected_session:
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.session.enabled = True
        cfg.session.start_hour_utc = selected_session["start_hour_utc"]
        cfg.session.end_hour_utc = selected_session["end_hour_utc"]
    if artifact_directory is not None:
        # Un solo split no demuestra edge: como máximo RESEARCH_ONLY (nunca opera por sí solo).
        artifact = ModelArtifact.save(
            artifact_directory,
            model.model,
            X_train,
            cfg.features,
            threshold,
            timeframe=artifact_timeframe,
            activation={
                "state": "RESEARCH_ONLY" if trading_enabled else "ABSTAIN",
                "reason": "umbral validado en un unico split; falta evidencia walk-forward OOS" if trading_enabled
                else (selection.reason if selection is not None else "abstain"),
                "frozen_at": selection.frozen_at if selection is not None else None,
                "session": selected_session,
                "source": "train_model_single_split",
            },
        )
        if verbose:
            print(f"  Artefactos guardados en: {artifact_directory}")

    # 10. Evaluación Out-Of-Sample en Test
    if verbose:
        print("PREDICT TEST BEFORE: columns_match=", list(X_test.columns) == list(X_train.columns),
              "dtypes_match=", X_test.dtypes.astype(str).equals(X_train.dtypes.astype(str)))
        print(X_test.head(5).to_string())
    test_probabilities = model.predict_probability(X_test)
    model.assert_probability_variance(test_probabilities, context="X_test")
    if verbose:
        print("PREDICT TEST AFTER unique=", np.unique(test_probabilities))
    test_predictions = (test_probabilities >= threshold).astype(int)
    classification_metrics = ModelEvaluator.evaluate(y_test, test_predictions, test_probabilities)

    if verbose:
        print(f"\nEVALUACIÓN TEST (Out-Of-Sample):")
        print(
            f"  Accuracy:  {classification_metrics['accuracy']:.4f} | "
            f"Precision: {classification_metrics['precision']:.4f} | "
            f"Recall:    {classification_metrics['recall']:.4f} | "
            f"F1:        {classification_metrics['f1']:.4f}"
        )
        print(f"  Señales positivas generadas en Test: {int(test_predictions.sum()):,}")
        ModelEvaluator.print_report(y_test, test_predictions, probabilities=test_probabilities)

    # 11. Backtest en Test
    test_backtest_data = data.loc[X_test.index].copy()
    test_backtest_data["atr"] = features.loc[X_test.index, "atr"]
    test_backtest_data["atr_volatility_ratio"] = features.loc[X_test.index, "atr_volatility_ratio"]
    probability_series = pd.Series(test_probabilities, index=X_test.index, name="probability")
    trades, equity = ForexBacktester(cfg.risk, cfg.session, cfg.trade).run(
        test_backtest_data,
        probability_series,
        sides=primary_sides.loc[X_test.index],
        atr_column="atr",
        threshold=threshold,
    )
    financial_metrics = FinancialMetrics.report(trades, equity["equity"])
    if verbose:
        print(f"Test trades under optimal threshold: {len(trades)}")
    baselines = _evaluate_baselines(data.loc[X_test.index], features.loc[X_test.index], cfg)

    if verbose:
        FinancialMetrics.print_report(financial_metrics)

    return {
        "model": model,
        "config": cfg,
        "X_train": X_train,
        "X_train_resampled": X_train_resampled,
        "y_train": y_train,
        "y_train_resampled": y_train_resampled,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "cv_results": cv_results,
        "threshold": threshold,
        "trading_enabled": trading_enabled,
        "primary_sides": primary_sides,
        "threshold_search": threshold_search,
        "classification_metrics": classification_metrics,
        "financial_metrics": financial_metrics,
        "trades": trades,
        "equity": equity,
        "baselines": baselines,
        "selected_features": selected_features,
        "artifact": artifact,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento institucional EURUSD M15 con rebalanceo 50-50")
    parser.add_argument("--synthetic", action="store_true", help="Usa datos sintéticos reproducibles")
    parser.add_argument("--real", action="store_true", help="Descarga datos en vivo de MT5")
    parser.add_argument("--csv", help="Ruta de archivo CSV con datos OHLCV")
    parser.add_argument("--save-artifacts", default="artifacts/model", help="Directorio para guardar artefactos")
    parser.add_argument("--artifact-timeframe", default="M15", help="Timeframe de las velas (ej. M15)")
    args = parser.parse_args(argv)

    use_synthetic = not args.real and not args.csv
    data = OHLCVDataLoader.load_mt5_csv(args.csv) if args.csv else None

    train_model(
        use_synthetic=use_synthetic,
        data=data,
        artifact_directory=args.save_artifacts,
        artifact_timeframe=args.artifact_timeframe,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
