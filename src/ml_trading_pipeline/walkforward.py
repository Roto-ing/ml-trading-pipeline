# Este archivo: walk-forward expansivo en paralelo, sin fuga de informacion.
"""Validación Walk-Forward expansiva, paralela y sin fuga de información.

Protocolo por fold ``k`` (índices sobre eventos primarios ordenados en el tiempo)::

    |------------- TRAIN -------------|gap|---- VAL ----|gap|-- TEST_k --|
    0                              tr_end  va_s       va_e  te_s      te_e

* Selección de features (correlación + MI + MDA), auditoría de varianza,
  hiperparámetros del ensamble y pesos OOF → **solo TRAIN**.
* Calibración B-Spline, **umbral y sesión financieros** (motor de ejecución NETO de costes,
  ``thresholding.select_net_threshold``) y elección del modelo ganador (``build_auto``)
  → **solo VAL**. Si ningún candidato demuestra expectativa neta > 0 el fold se abstiene
  (umbral ``+inf``): no existe fallback que opere.
* TEST_k se usa una única vez para medir. Los folds no comparten TEST.
* ``gap`` ≥ ``max_holding_bars``: ninguna etiqueta de TRAIN/VAL observa
  precios dentro del bloque siguiente (embargo de López de Prado).

Cada fold es independiente → tarea embarazosamente paralela. Los datos
compartidos (features, target, OHLCV) se cargan **una vez por worker** desde un
``.joblib`` (``initializer``) en lugar de serializarse en cada tarea.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .advanced_metrics import advanced_report, brier_score, expected_calibration_error, signed_forecast
from .config import PipelineConfig, SessionConfig
from .dataset import TemporalDataset
from .evaluation import ModelEvaluator
from .features import FeatureEngineer
from .metrics import FinancialMetrics, infer_periods_per_year
from .model import TradingClassifier
from .simulation import contiguous_frame, simulate
from .strategy_validation import funnel_from_diagnostics, trade_stats
from .targets import TargetBuilder
from .thresholding import select_net_threshold

# Orden de simplicidad: un modelo más complejo solo reemplaza al incumbente si su score de
# VALIDATION lo supera por ``ActivationConfig.ensemble_margin`` (navaja de Occam financiera).
COMPLEXITY_ORDER = ("base_rate", "logreg", "baseline", "optimized")

VARIANTS: dict[str, dict[str, Any]] = {
    # Referencias simples: tasa base constante y regresión logística regularizada.
    "base_rate": {},
    "logreg": {},
    # Réplica de rf_v001: RF + spline uniforme legado.
    "baseline": {"model_type": "rf", "robust_calibration": False, "tune_hyperparameters": False},
    # v2: ensamble RF+ET+HGB+LightGBM con tuning OOF + spline monótono robusto.
    "optimized": {
        "model_type": "ensemble",
        "robust_calibration": True,
        "tune_hyperparameters": True,
        "tuning_iterations": 4,
        "n_estimators": 300,
        "ensemble_members": ("rf", "et", "hgb", "lgbm"),
        "abstain_without_edge": True,
        "require_primary_edge": False,
    },
}


@dataclass
class WalkForwardConfig:
    n_folds: int = 6
    test_fraction: float = 0.50
    val_fraction: float = 0.20
    gap_events: int | None = None
    variants: tuple[str, ...] = COMPLEXITY_ORDER


@dataclass
class Fold:
    fold: int
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]


@dataclass
class ResearchDataset:
    data: pd.DataFrame
    features: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    sides: pd.Series
    weights: pd.Series
    events: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Preparación (etapa serial común: fracción serial de Amdahl)
# ---------------------------------------------------------------------------

def prepare_dataset(data: pd.DataFrame, cfg: PipelineConfig, features: pd.DataFrame | None = None) -> ResearchDataset:
    """Features causales + eventos etiquetados con el contrato neto.

    ``features`` permite reutilizar una matriz ya calculada (p. ej. con features cross-asset) para no repetir la
    etapa serial cuando solo cambian horizonte o TP/SL: no depende de la configuración de la operación.
    """
    if features is None:
        features = FeatureEngineer(cfg.features).prepare(data)
    builder = TargetBuilder(trade_specification=cfg.trade, risk_config=cfg.risk)
    target = builder.build(features)  # etiqueta = PnL NETO > 0 (contrato de execution.py)
    sides = builder.primary_sides_  # señales ejecutables: mismas que abrirían backtest y live
    target = target.where(sides.ne(0))
    X, y = TemporalDataset(cfg.split).build_dataset(features, target)
    weights = builder.sample_weights_.reindex(X.index).fillna(1.0) if builder.sample_weights_ is not None else pd.Series(1.0, index=X.index)
    events = builder.events_.reindex(X.index) if builder.events_ is not None else pd.DataFrame(index=X.index)
    return ResearchDataset(
        data=data, features=features, X=X, y=y, sides=sides, weights=weights, events=events,
        meta={"bars": len(data), "events": len(X), "positive_rate": float(y.mean()),
              "periods_per_year": infer_periods_per_year(data.index)},
    )


def make_folds(n: int, wf: WalkForwardConfig, gap: int) -> list[Fold]:
    test_size = int(n * wf.test_fraction / wf.n_folds)
    val_size = int(n * wf.val_fraction)
    folds = []
    for k in range(wf.n_folds):
        te_e = n - (wf.n_folds - 1 - k) * test_size
        te_s = te_e - test_size
        va_e = te_s - gap
        va_s = va_e - val_size
        tr_e = va_s - gap
        if tr_e < 200 or va_s >= va_e or te_s >= te_e:
            continue
        folds.append(Fold(k + 1, (0, tr_e), (va_s, va_e), (te_s, te_e)))
    return folds


# ---------------------------------------------------------------------------
# Estado compartido por worker
# ---------------------------------------------------------------------------

_SHARED: dict[str, Any] = {}


def init_shared(path: str) -> None:
    """``initializer`` del pool: carga dataset y config una vez por proceso."""
    os.environ["MLTP_N_JOBS"] = "1"
    payload = joblib.load(path)
    _SHARED.clear()
    _SHARED.update(payload)


def dump_shared(ds: ResearchDataset, cfg: PipelineConfig, path: str | Path) -> str:
    path = str(path)
    joblib.dump({"ds": ds, "cfg": cfg}, path, compress=0)
    return path


# ---------------------------------------------------------------------------
# Tarea de un fold
# ---------------------------------------------------------------------------

def _variant_config(cfg: PipelineConfig, variant: str) -> PipelineConfig:
    out = copy.deepcopy(cfg)
    for key, value in VARIANTS[variant].items():
        setattr(out.model, key, value)
    out.model.n_jobs = 1
    return out


def _raw_probability(model: TradingClassifier, X: pd.DataFrame) -> np.ndarray:
    est = model.model
    if hasattr(est, "predict_raw_proba"):
        Xp = model._prepare_features(X).replace([np.inf, -np.inf], np.nan).fillna(model.feature_fill_values_).fillna(0.0)
        return est.predict_raw_proba(Xp)
    return model.predict_probability(X)


def _importances(model: TradingClassifier) -> dict[str, float]:
    est = getattr(model.model, "base_estimator", model.model)
    imp = getattr(est, "feature_importances_", None)
    cols = model.feature_columns_ or []
    if imp is None or len(imp) != len(cols):
        return {}
    return {c: float(v) for c, v in zip(cols, imp)}


def _traded_directional(market_ret: np.ndarray, forecast: np.ndarray, traded: np.ndarray) -> dict[str, float]:
    """MADL/WEI restringidos a eventos operados (pronóstico activo R̂ ≠ 0)."""
    from .advanced_metrics import gmadl, madl, weighted_error_index

    active = np.where(traded, forecast, 0.0)
    if not np.any(traded):
        return {"madl_traded": float("nan"), "gmadl_2_traded": float("nan"), "wei_traded": float("nan")}
    return {
        "madl_traded": madl(market_ret[traded], active[traded]),
        "gmadl_2_traded": gmadl(market_ret[traded], active[traded], b=2.0),
        "wei_traded": weighted_error_index(market_ret, active),
    }


FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("multi_timeframe", ("h4_", "d1_", "macro_")),
    ("time", ("hour_", "day_")),
    ("volume", ("volume", "cmf")),
    ("candle", ("body_", "upper_wick", "lower_wick", "range_vs_atr")),
    ("volatility", ("atr", "bb_", "squeeze", "keltner", "vol_")),
    ("momentum", ("rsi", "roc_", "return", "log_return", "frac_diff")),
    ("trend", ("sma", "ema", "distance", "price_", "macd", "adx", "major_", "zscore", "er_")),
)


def feature_family(name: str) -> str:
    for family, prefixes in FAMILY_RULES:
        if name.startswith(prefixes):
            return family
    return "other"


def _fit_logreg(X_tr: pd.DataFrame, y_tr: pd.Series, w_tr: pd.Series | None):
    """Regresión logística fuertemente regularizada (referencia simple, calibrada por construcción)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.05, max_iter=2000)),
    ])
    pipe.fit(X_tr.replace([np.inf, -np.inf], np.nan), y_tr,
             clf__sample_weight=None if w_tr is None else w_tr.to_numpy(float))
    return pipe


def _positive_proba(estimator, X: pd.DataFrame) -> np.ndarray:
    proba = estimator.predict_proba(X.replace([np.inf, -np.inf], np.nan))
    classes = list(getattr(estimator, "classes_", [0, 1]))
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def _ablation_rows(fold: Fold, X_tr, y_tr, w_tr, X_va, y_va, X_te, y_te) -> list[dict[str, Any]]:
    """Ablación por familia con la referencia logística: ΔPR-AUC / ΔBrier al quitar cada familia.

    Es DIAGNÓSTICO de estabilidad (se mide en VAL y TEST); no se usa para seleccionar features.
    """
    from sklearn.metrics import average_precision_score

    def score(cols: list[str]) -> dict[str, float]:
        model = _fit_logreg(X_tr[cols], y_tr, w_tr)
        out = {}
        for tag, X, y in (("val", X_va, y_va), ("test", X_te, y_te)):
            p = _positive_proba(model, X[cols])
            out[f"pr_auc_{tag}"] = float(average_precision_score(y, p)) if y.nunique() > 1 else float("nan")
            out[f"brier_{tag}"] = brier_score(y.to_numpy(), p)
        return out

    columns = list(X_tr.columns)
    full = score(columns)
    rows = [{"fold": fold.fold, "removed_family": "(ninguna)", "n_features": len(columns), **full,
             **{f"delta_{k}": 0.0 for k in full}}]
    for family in sorted({feature_family(c) for c in columns}):
        kept = [c for c in columns if feature_family(c) != family]
        if len(kept) < 2:
            continue
        sc = score(kept)
        rows.append({"fold": fold.fold, "removed_family": family, "n_features": len(kept), **sc,
                     **{f"delta_{k}": sc[k] - full[k] for k in full}})
    return rows


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=["signal_time", "entry_time", "exit_time", "direction", "pnl", "result",
                                 "commission", "cost_cash", "net_pips", "r_multiple", "bars_held", "return_pct"])


def run_fold(task: tuple[Fold, str]) -> dict[str, Any]:
    """Entrena, calibra, fija umbral/sesión NETOS en VAL y mide el fold en TEST (una sola vez)."""
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import average_precision_score
    from threadpoolctl import threadpool_limits

    fold, variant = task
    ds: ResearchDataset = _SHARED["ds"]
    base_cfg: PipelineConfig = _SHARED["cfg"]
    cfg = _variant_config(base_cfg, variant)
    act = cfg.activation
    X, y = ds.X, ds.y
    (a, b), (c, d), (e, f) = fold.train, fold.val, fold.test
    X_tr, X_va, X_te = X.iloc[a:b], X.iloc[c:d], X.iloc[e:f]
    y_tr, y_va, y_te = y.iloc[a:b], y.iloc[c:d], y.iloc[e:f]

    ablation: list[dict[str, Any]] = []
    with threadpool_limits(limits=1), contextlib.redirect_stdout(io.StringIO()):
        fe = FeatureEngineer(cfg.features)
        fe.fit_feature_selection(X_tr, target=y_tr)
        X_tr, X_va, X_te = fe.select(X_tr), fe.select(X_va), fe.select(X_te)
        X_tr, X_va, X_te, selected = fe.audit_feature_matrices(X_tr, X_va, X_te, threshold=0.01)
        w_tr = ds.weights.reindex(X_tr.index).fillna(1.0) if cfg.model.use_sample_weights else None

        model: TradingClassifier | None = None
        if variant == "base_rate":
            estimator = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
            p_va, p_te = _positive_proba(estimator, X_va), _positive_proba(estimator, X_te)
            p_te_raw = p_te
        elif variant == "logreg":
            estimator = _fit_logreg(X_tr, y_tr, w_tr)
            p_va, p_te = _positive_proba(estimator, X_va), _positive_proba(estimator, X_te)
            p_te_raw = p_te
            ablation = _ablation_rows(fold, X_tr, y_tr, w_tr, X_va, y_va, X_te, y_te)
        else:
            model = TradingClassifier(cfg.model)
            model.fit(X_tr, y_tr, sample_weight=w_tr, X_val=X_va, y_val=y_va)
            estimator = model.model
            p_va = model.predict_probability(X_va)
            p_te = model.predict_probability(X_te)
            p_te_raw = _raw_probability(model, X_te)

        # Umbral + sesión con el motor NETO, solo con VAL; congelados antes de mirar TEST.
        selection = select_net_threshold(p_va, X_va.index, ds.data, ds.features, ds.sides, cfg)
    threshold = selection.threshold
    session = SessionConfig(**selection.session) if selection.session else cfg.session

    proba = pd.Series(p_te, index=X_te.index, name="probability")
    window = contiguous_frame(ds.data, ds.features, X_te.index, cfg.trade.max_holding_bars)
    trades, equity, diagnostics = simulate(ds.data, ds.features, proba, ds.sides, cfg, threshold,
                                           session=session, return_diagnostics=True)
    cost_trades: dict[float, pd.DataFrame] = {}
    for m in act.cost_multipliers:
        cost_trades[float(m)] = trades if m == 1.0 else simulate(
            ds.data, ds.features, proba, ds.sides, cfg, threshold, session=session, cost_multiplier=float(m))[0]
    # Referencia sin ML: todas las señales primarias en la misma sesión (no es un candidato de activación).
    primary_trades, primary_equity = simulate(ds.data, ds.features, pd.Series(1.0, index=X_te.index),
                                              ds.sides, cfg, 1.0, session=cfg.session)
    bh_equity = window["Close"] / window["Close"].iloc[0] * cfg.risk.initial_capital

    ppy = infer_periods_per_year(ds.data.index)
    side_te = ds.sides.reindex(X_te.index).to_numpy(float)
    event_net_pips = ds.events["net_pips"].reindex(X_te.index).to_numpy(float) if "net_pips" in ds.events else np.full(len(X_te), np.nan)
    # Retorno neto del evento en pips (signo de la posición ya incluido) → MADL/GMADL sobre pips netos.
    market_ret = event_net_pips * side_te
    forecast = signed_forecast(side_te, p_te, cfg.trade.tp_atr_mult, cfg.trade.sl_atr_mult)
    traded = np.isfinite(threshold) & (p_te >= threshold)

    fin = FinancialMetrics.report(trades, equity["equity"])
    adv = advanced_report(trades, equity["equity"], ppy, y_te.to_numpy(), p_te, market_ret, forecast)
    adv.update(_traded_directional(market_ret, forecast, traded))
    predictions_bin = (p_te >= threshold).astype(int) if np.isfinite(threshold) else np.zeros(len(p_te), dtype=int)
    clf = ModelEvaluator.evaluate(y_te, predictions_bin, p_te)
    train_rate = float(y_tr.mean())
    net_stats = trade_stats(trades, cfg.risk.initial_capital)
    val_trades_n = int(selection.candidates.loc[selection.candidates["selected"], "n_trades"].iloc[0]) if selection.accepted else 0

    predictions = pd.DataFrame({
        "timestamp": X_te.index, "fold": fold.fold, "variant": variant, "y": y_te.to_numpy(),
        "p": p_te, "p_raw": p_te_raw, "side": side_te, "market_ret": market_ret,
        "forecast": forecast, "traded": traded,
    })
    eq = equity.reset_index().rename(columns={"index": "timestamp"})
    eq["fold"], eq["variant"] = fold.fold, variant
    tr = trades.copy() if not trades.empty else _empty_trades()
    if not tr.empty:
        tr["fold"], tr["variant"] = fold.fold, variant
    return {
        "fold": fold.fold,
        "variant": variant,
        "bounds": asdict(fold),
        "period": {
            "train_start": str(X_tr.index.min()), "train_end": str(X_tr.index.max()),
            "val_start": str(X_va.index.min()), "val_end": str(X_va.index.max()),
            "test_start": str(X_te.index.min()), "test_end": str(X_te.index.max()),
        },
        "n": {"train": len(X_tr), "val": len(X_va), "test": len(X_te), "bars_test": len(window)},
        "positive_rate": {"train": train_rate, "val": float(y_va.mean()), "test": float(y_te.mean())},
        "threshold": float(threshold),
        "threshold_accepted": bool(selection.accepted),
        "threshold_reason": selection.reason,
        "session": selection.session,
        "frozen_at": selection.frozen_at,
        "val_score": float(selection.score),
        "val_trades": val_trades_n,
        "n_candidates": int(selection.n_candidates),
        "candidate_trade_sharpe_std": float(selection.candidate_trade_sharpe_std),
        "selection_candidates": selection.candidates,
        "selected_features": list(selected),
        "model_features": list(model.feature_columns_ or []) if model is not None else list(X_tr.columns),
        "importances": _importances(model) if model is not None else {},
        "calibration": model.calibration_report_ if model is not None else None,
        "ensemble_weights": getattr(getattr(model.model, "base_estimator", None), "weights_", None) if model is not None else None,
        "financial": fin,
        "net": net_stats,
        "advanced": adv,
        "classification": clf,
        "pr_auc": float(average_precision_score(y_te, p_te)) if y_te.nunique() > 1 else float("nan"),
        "prevalence_test": float(y_te.mean()),
        "funnel": funnel_from_diagnostics(diagnostics),
        "diagnostics": diagnostics,
        "brier_reference": float(np.mean((train_rate - y_te.to_numpy()) ** 2)),
        "brier_raw": brier_score(y_te.to_numpy(), np.clip(p_te_raw, 0, 1)),
        "ece_raw": expected_calibration_error(y_te.to_numpy(), p_te_raw),
        "primary_only": FinancialMetrics.report(primary_trades, primary_equity["equity"]),
        "primary_net": trade_stats(primary_trades, cfg.risk.initial_capital),
        "primary_trades": primary_trades,
        "buy_and_hold_return": float(bh_equity.iloc[-1] / bh_equity.iloc[0] - 1.0) if len(bh_equity) else 0.0,
        "predictions": predictions,
        "equity": eq,
        "trades": tr,
        "cost_trades": cost_trades,
        "ablation": ablation,
        "buy_and_hold": pd.DataFrame({"timestamp": bh_equity.index, "equity": bh_equity.to_numpy(), "fold": fold.fold}),
        "model": model,
        "estimator": estimator,
        "schema_sample": X_tr.head(5),
        "feature_config": cfg.features,
    }


def build_auto(results: list[dict[str, Any]], cfg: PipelineConfig) -> list[dict[str, Any]]:
    """Estrategia ``auto``: por fold, el modelo ganador según el score de VALIDATION únicamente.

    Un candidato más complejo reemplaza al incumbente solo si su score supera al del incumbente por
    ``ensemble_margin``. Si ningún candidato tiene umbral aceptado, el fold se abstiene.
    No usa ninguna métrica de TEST.
    """
    margin = cfg.activation.ensemble_margin
    out: list[dict[str, Any]] = []
    for fold_id in sorted({r["fold"] for r in results}):
        candidates = {r["variant"]: r for r in results if r["fold"] == fold_id and r["variant"] != "auto"}
        best = None
        for name in COMPLEXITY_ORDER:
            r = candidates.get(name)
            if r is None or not r["threshold_accepted"]:
                continue
            if best is None or r["val_score"] > best["val_score"] + margin * abs(best["val_score"]):
                best = r
        chosen = best or candidates.get("base_rate") or next(iter(candidates.values()))
        picked = dict(chosen)
        picked["variant"] = "auto"
        picked["chosen_variant"] = chosen["variant"]
        picked["auto_reason"] = (
            f"validation_score_{chosen['val_score']:.4f}" if best is not None
            else "abstain: ningun modelo tiene umbral neto aceptado en validation"
        )
        picked["val_scores"] = {n: (candidates[n]["val_score"] if candidates[n]["threshold_accepted"] else None)
                                for n in candidates}
        out.append(picked)
    return out


# ---------------------------------------------------------------------------
# Agregación OOS
# ---------------------------------------------------------------------------

def chain_equity(equity_frames: list[pd.DataFrame], initial: float) -> pd.Series:
    """Encadena las curvas de cada fold por retornos para una única curva OOS."""
    parts = []
    for frame in sorted(equity_frames, key=lambda f: f["timestamp"].min()):
        s = frame.set_index("timestamp")["equity"].astype(float)
        parts.append(s.pct_change().fillna(0.0))
    if not parts:
        return pd.Series(dtype=float)
    returns = pd.concat(parts)
    returns = returns[~returns.index.duplicated(keep="first")].sort_index()
    return initial * (1.0 + returns).cumprod()


def aggregate(results: list[dict[str, Any]], cfg: PipelineConfig, periods_per_year: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in sorted({r["variant"] for r in results}):
        rs = sorted([r for r in results if r["variant"] == variant], key=lambda r: r["fold"])
        equity = chain_equity([r["equity"] for r in rs], cfg.risk.initial_capital)
        trades = pd.concat([r["trades"] for r in rs if not r["trades"].empty], ignore_index=True) if any(
            not r["trades"].empty for r in rs) else pd.DataFrame(columns=["pnl", "return_pct", "commission"])
        preds = pd.concat([r["predictions"] for r in rs], ignore_index=True)
        fin = FinancialMetrics.report(trades, equity)
        fin["sharpe_ratio"] = FinancialMetrics.sharpe_ratio(equity, periods_per_year)
        adv = advanced_report(trades, equity, periods_per_year, preds["y"], preds["p"], preds["market_ret"],
                              preds["forecast"])
        adv.update(_traded_directional(preds["market_ret"].to_numpy(float), preds["forecast"].to_numpy(float),
                                       preds["traded"].to_numpy(bool)))
        ref = float(np.mean([r["brier_reference"] for r in rs]))
        n_trials = max(1, sum(r.get("n_candidates", 0) for r in rs))
        sharpe_folds = np.array([r["financial"]["sharpe_ratio"] for r in rs], dtype=float)
        from .advanced_metrics import deflated_sharpe_ratio

        bar_ret = equity.pct_change().dropna().to_numpy()
        per_period_sr_std = float(np.nanstd(sharpe_folds) / np.sqrt(periods_per_year)) if len(rs) > 1 else 0.0
        adv["dsr"] = deflated_sharpe_ratio(bar_ret, n_trials, per_period_sr_std)
        pooled_ref = float(np.mean([(r["brier_reference"]) for r in rs]))
        adv["brier_skill_vs_train_rate"] = 1.0 - adv["brier_score"] / pooled_ref if pooled_ref > 0 else float("nan")
        adv["brier_raw"] = brier_score(preds["y"], np.clip(preds["p_raw"], 0, 1))
        adv["ece_raw"] = expected_calibration_error(preds["y"], preds["p_raw"])
        clf = ModelEvaluator.evaluate(preds["y"], preds["traded"].astype(int), preds["p"])
        folds_table = pd.DataFrame([{
            "fold": r["fold"], "variant": variant, "test_start": r["period"]["test_start"],
            "test_end": r["period"]["test_end"], "n_train": r["n"]["train"], "n_test": r["n"]["test"],
            "threshold": r["threshold"], "threshold_accepted": r["threshold_accepted"],
            "trades": r["financial"]["number_of_trades"], "return": r["financial"]["cumulative_return"],
            "sharpe": r["financial"]["sharpe_ratio"], "max_drawdown": r["financial"]["maximum_drawdown"],
            "profit_factor": r["financial"]["profit_factor"], "brier": r["advanced"].get("brier_score"),
            "brier_raw": r["brier_raw"], "brier_reference": r["brier_reference"], "ece": r["advanced"].get("ece"),
            "madl": r["advanced"].get("madl"), "gmadl_2": r["advanced"].get("gmadl_2"), "wei": r["advanced"].get("wei"),
            "primary_only_return": r["primary_only"]["cumulative_return"],
            "buy_and_hold_return": r["buy_and_hold_return"],
            "calibration_method": (r["calibration"] or {}).get("method"),
            "calibration_knots": (r["calibration"] or {}).get("n_knots"),
        } for r in rs])
        out[variant] = {
            "financial": fin, "advanced": adv, "classification": clf, "brier_reference": ref,
            "sharpe_fold_mean": float(np.nanmean(sharpe_folds)),
            "sharpe_fold_median": float(np.nanmedian(sharpe_folds)),
            "folds_positive": int(np.sum(folds_table["return"] > 0)),
            "folds": folds_table, "equity": equity, "trades": trades, "predictions": preds,
        }
    return out
