# Este archivo: servicio paper trading: lee velas, calcula la senal y registra operaciones simuladas (sin ordenes reales).
"""Inferencia live segura para MT5, exclusivamente en modo paper."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import time
import uuid

import pandas as pd
import numpy as np

from .artifacts import FeatureSchemaError, ModelArtifact
from .config import DataConfig, RiskConfig, SessionConfig, TradeSpecification
from .data import OHLCVDataLoader
from .features import FeatureEngineer
from .market import MT5MarketDataProvider, MarketDataProvider, MockMarketDataProvider
from .notifications import (
    FORCED_LABEL,
    TelegramNotifier,
    build_notifier,
    format_close_message,
    format_lifecycle_message,
    format_open_message,
    format_threshold,
    load_env_file,
)
from .paper import PaperTradingEngine
from .pending_orders import (
    CANCELLED, FILLED, WAIT, ExecutionTolerance, FillDecision, PendingOrder, evaluate_quote, execution_record, fill_price,
    reconcile_execution,
)
from .risk import RiskManager
from .runtime import RuntimeStore
from .targets import generate_primary_sides

SIGNAL_POLICIES = ("validated", "always-on")
# Reintentos del bucle continuo ante fallos del feed (MT5 caído, red, etc.).
MAX_CONSECUTIVE_FAILURES = 20
MAX_BACKOFF_SECONDS = 60.0
OHLCV_DASHBOARD_BARS = 300
HEARTBEAT_SECONDS = 30.0


TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 5 * 60,
    "M15": 15 * 60,
    "M30": 30 * 60,
    "H1": 60 * 60,
    "H4": 4 * 60 * 60,
    "D1": 24 * 60 * 60,
}
# SMA-200 M15 = 50 horas; el schema puede exigir más para contexto H4/D1.
MIN_WARMUP_BARS = 800
FEATURE_LOG_PRIORITY = (
    "sma_200_slope",
    "price_vs_sma_200",
    "rsi",
    "atr",
    "atr_volatility_ratio",
    "macro_macd",
    "macro_macd_hist",
    "h4_sma_50",
    "h4_rsi_14",
    "d1_sma_50",
)
# Estas columnas no necesariamente son predictores del estimador: se conservan
# para sizing y barreras ATR después de construir la matriz X del modelo.
RISK_FEATURE_COLUMNS = ("atr",)


def _utc_timestamp(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tz is None else timestamp.tz_convert("UTC")


def timeframe_seconds(timeframe: str) -> int:
    normalized = timeframe.upper()
    if normalized not in TIMEFRAME_SECONDS:
        raise ValueError(f"Timeframe no soportado para sincronización: {timeframe}")
    return TIMEFRAME_SECONDS[normalized]


def seconds_until_next_candle(
    timeframe: str,
    now: pd.Timestamp | None = None,
    grace_seconds: float = 3.0,
) -> float:
    """Calcula la próxima revisión justo después del cierre teórico UTC."""
    current = pd.Timestamp.now(tz="UTC") if now is None else now
    current = current.tz_localize("UTC") if current.tz is None else current.tz_convert("UTC")
    interval = timeframe_seconds(timeframe)
    midnight = current.normalize()
    elapsed = (current - midnight).total_seconds()
    next_elapsed = (int(elapsed // interval) + 1) * interval
    next_check = midnight + pd.Timedelta(seconds=next_elapsed + grace_seconds)
    return max((next_check - current).total_seconds(), 0.1)


def _configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger(f"ml_trading_pipeline.live.{path.resolve()}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


class LiveTradingSystem:
    """Procesa cada timestamp cerrado una sola vez; no reentrena ni reoptimiza."""

    def __init__(
        self,
        provider: MarketDataProvider,
        artifact: ModelArtifact,
        runtime_store: RuntimeStore,
        risk_config: RiskConfig | None = None,
        session_config: SessionConfig | None = None,
        trade_specification: TradeSpecification | None = None,
        max_spread_pips: float = 1.5,
        history_bars: int = 5000,
        timeframe: str = "M15",
        symbol: str = "EURUSD",
        feed: str = "MT5",
        signal_policy: str = "validated",
        forced_paper_confirmed: bool = False,
        notifier: TelegramNotifier | None = None,
        notify_no_trade: bool = False,
        notify_lifecycle: bool = False,
        execution_tolerance: ExecutionTolerance | None = None,
    ):
        if signal_policy not in SIGNAL_POLICIES:
            raise ValueError(f"signal_policy debe ser uno de {SIGNAL_POLICIES}")
        if signal_policy == "always-on" and not forced_paper_confirmed:
            raise ValueError(
                "always-on fuerza senales PAPER sin edge validado y exige confirmacion explicita "
                "(--confirm-forced-paper-signals)."
            )
        self.signal_policy = signal_policy
        self.symbol = symbol
        self.feed = feed
        self.notifier = notifier
        self.notify_no_trade = notify_no_trade
        self.notify_lifecycle = notify_lifecycle
        self.started_utc = pd.Timestamp.now(tz="UTC")
        self.last_signal: dict | None = None
        self.service_error: str | None = None
        self.provider = provider
        self.artifact = artifact
        self.runtime = runtime_store
        self.risk_config = risk_config or RiskConfig()
        self.trade = trade_specification or TradeSpecification()
        if session_config is None and self.artifact.session:
            # Ventana de sesión congelada en validation junto al umbral.
            frozen = self.artifact.session
            session_config = SessionConfig(True, int(frozen["start_hour_utc"]), int(frozen["end_hour_utc"]))
        self.session_config = session_config or SessionConfig()
        self.max_spread_pips = max_spread_pips
        self.timeframe = timeframe.upper()
        self.state = self.runtime.load_state()
        self.last_processed_candle = _utc_timestamp(self.state.get("last_processed_candle"))
        self.paper = PaperTradingEngine(self.risk_config, self.state, self.trade)
        # Capa de ejecución pendiente: señal al cierre de t → orden pendiente → primer quote válido de t+1 (ver pending_orders.py).
        self.tolerance = execution_tolerance or ExecutionTolerance()
        self.pending: list[dict] = list(self.state.get("pending_orders", []))
        self.unreconciled: list[dict] = list(self.state.get("unreconciled_fills", []))
        self.risk = RiskManager(
            self.risk_config,
            trade_specification=self.trade,
            max_spread_pips=max_spread_pips,
        )
        self.features = FeatureEngineer(self.artifact.feature_config)
        schema_warmup = self.features.required_warmup_bars(
            self.artifact.feature_names,
            self.timeframe,
        )
        self.history_bars = max(MIN_WARMUP_BARS, schema_warmup, int(history_bars))
        self.logger = _configure_logger(self.runtime.log_path)
        if self.notifier is not None:
            self.notifier.set_logger(self.logger)
            self.notifier.announce_configuration()
        self._log_policy_banner()
        self._write_status()

    # -- política de señal y estado visible ----------------------------------
    @property
    def forced(self) -> bool:
        return self.signal_policy == "always-on"

    @property
    def threshold_is_infinite(self) -> bool:
        return math.isinf(self.artifact.threshold) and self.artifact.threshold > 0

    def _log_policy_banner(self) -> None:
        self.logger.info(
            "STRATEGY STATUS=%s may_trade=%s threshold=%s reason=%s",
            self.artifact.state, self.artifact.may_trade, format_threshold(self.artifact.threshold),
            self.artifact.state_reason,
        )
        if self.forced:
            self.logger.warning(
                "SIGNAL POLICY=always-on: SOLO DIAGNOSTICO. Se registran senales diagnosticas sin "
                "umbral, pero NUNCA se abre una posicion si la estrategia no esta VALIDATED."
            )
        else:
            self.logger.info("SIGNAL POLICY=validated threshold=%s", format_threshold(self.artifact.threshold))
        if not self.artifact.may_trade:
            self.logger.warning(
                "%sNO SE ABRIRAN OPERACIONES: el artefacto %s esta en %s (%s).",
                "THRESHOLD=+inf: " if self.threshold_is_infinite else "",
                self.artifact.version, self.artifact.state, self.artifact.state_reason,
            )

    def _write_status(self, last_candle: pd.Timestamp | None = None) -> None:
        """Heartbeat para el dashboard. Jamas incluye secretos."""
        threshold = self.artifact.threshold
        status = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "mode": "PAPER",
            "feed": self.feed,
            "model_version": self.artifact.version,
            "threshold": "+inf" if self.threshold_is_infinite else (float(threshold) if math.isfinite(threshold) else str(threshold)),
            "threshold_is_infinite": self.threshold_is_infinite,
            "signal_policy": self.signal_policy,
            "forced_paper_signals": False,
            "forced_label": None,
            "diagnostic_only_policy": self.forced,
            "strategy_status": self.artifact.state,
            "strategy_reason": self.artifact.state_reason,
            "may_trade": self.artifact.may_trade,
            "threshold_frozen_at": (self.artifact.activation or {}).get("frozen_at"),
            "max_spread_pips": self.max_spread_pips,
            "pending_orders": len(self.pending),
            "execution_tolerance": {"max_delay_seconds": self.tolerance.max_delay_seconds,
                                    "max_mid_deviation_pips": self.tolerance.max_mid_deviation_pips,
                                    "max_spread_pips": self.tolerance.max_spread_pips},
            "session": {
                "enabled": self.session_config.enabled,
                "start_hour_utc": self.session_config.start_hour_utc,
                "end_hour_utc": self.session_config.end_hour_utc,
            },
            "started_utc": self.started_utc,
            "heartbeat_utc": pd.Timestamp.now(tz="UTC"),
            "last_candle_utc": last_candle if last_candle is not None else self.last_processed_candle,
            "last_signal": self.last_signal,
            "service_error": self.service_error,
            "notifications": self.notifier.status() if self.notifier is not None else {
                "channel": "telegram", "status": "disabled", "enabled": False, "configured": False,
            },
        }
        try:
            self.runtime.save_status(status)
        except OSError as exc:  # el dashboard es accesorio: nunca detiene el trading
            self.logger.warning("No se pudo escribir status.json: %s", exc)

    def _enqueue(self, key: str, text: str) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.enqueue(key, text)
        except Exception as exc:  # noqa: BLE001 - las notificaciones no afectan al ciclo
            self.logger.error("NOTIFICATION ENQUEUE FAILED key=%s error=%s", key, type(exc).__name__)

    def _flush_notifications(self) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.flush()
        except Exception as exc:  # noqa: BLE001
            self.logger.error("NOTIFICATION FLUSH FAILED error=%s", type(exc).__name__)

    def _session_allowed(self, timestamp: pd.Timestamp) -> bool:
        if not self.session_config.enabled:
            return True
        return self.session_config.start_hour_utc <= timestamp.hour < self.session_config.end_hour_utc

    def _snapshot_state(self) -> dict:
        snap = self.paper.snapshot(self.last_processed_candle)
        snap["pending_orders"] = self.pending
        snap["unreconciled_fills"] = self.unreconciled
        return snap

    def _persist(self, timestamp: pd.Timestamp, mark_price: float) -> None:
        self.paper.mark_to_market(mark_price)
        self.runtime.append_equity(
            {"timestamp": timestamp, "balance": self.paper.balance, "equity": self.paper.equity,
             "drawdown": (self.paper.equity - self.paper.high_watermark) / self.paper.high_watermark}
        )
        self.runtime.save_state(self._snapshot_state())

    # -- ejecución pendiente -------------------------------------------------------------------------------------------
    def _now(self) -> pd.Timestamp:
        clock = getattr(self.provider, "now", None)
        return pd.Timestamp(clock()) if callable(clock) else pd.Timestamp.now(tz="UTC")

    def _process_pending(self) -> dict[str, FillDecision]:
        """Intenta ejecutar cada orden pendiente con el quote actual. Devuelve la decisión por ``order_id``."""
        results: dict[str, FillDecision] = {}
        if not self.pending:
            return results
        try:
            quote = self.provider.get_quote()
        except Exception as exc:  # noqa: BLE001 - un feed caído nunca inventa un fill
            self.logger.warning("PENDING: sin quote (%s)", type(exc).__name__)
            quote = None
        now = self._now()
        pip = self.risk_config.pip_size
        assumed = self.trade.spread_pips
        remaining: list[dict] = []
        for raw in self.pending:
            order = PendingOrder.from_dict(raw)
            decision = evaluate_quote(order, quote, self.tolerance, now, pip)
            results[order.order_id] = decision
            if decision.status == WAIT:
                remaining.append(raw)
                continue
            if decision.status == FILLED and len(self.paper.open_positions) >= self.trade.max_open_trades:
                decision = FillDecision(CANCELLED, "position_already_open", **{k: getattr(decision, k) for k in (
                    "raw_entry", "bid", "ask", "spread_pips", "quote_time", "delay_seconds", "deviation_vs_close_pips", "executed_candle")})
                results[order.order_id] = decision
            fill = None
            if decision.status == FILLED:
                costs = self.paper.costs_for(decision.spread_pips)
                fill = fill_price(order, decision, costs)
                risk = self.risk.build(
                    direction=order.direction, entry_price=fill, atr=order.atr, balance=self.paper.balance, equity=self.paper.equity,
                    high_watermark=self.paper.high_watermark, daily_realized_pnl=self.paper.daily_realized_pnl,
                    spread_pips=decision.spread_pips, probability=order.probability,
                )
                if not risk.allowed:
                    decision = FillDecision(CANCELLED, risk.reason, **{k: getattr(decision, k) for k in (
                        "raw_entry", "bid", "ask", "spread_pips", "quote_time", "delay_seconds", "deviation_vs_close_pips", "executed_candle")})
                    results[order.order_id] = decision
                    fill = None
                else:
                    position = self.paper.open_position(
                        order.direction, pd.Timestamp(order.signal_time), fill, risk, decision.spread_pips, trade_id=order.order_id,
                        # La entrada (y con ella la expiración TIME) parte de la vela EFECTIVAMENTE ejecutada; evaluate_quote solo rellena si coincide con t+1.
                        entry_time=pd.Timestamp(decision.executed_candle) if decision.executed_candle else order.expected,
                        execution_time=pd.Timestamp(decision.quote_time), entry_raw=decision.raw_entry,
                        bar_delta=pd.Timedelta(seconds=timeframe_seconds(self.timeframe)),
                    )
                    self.runtime.append_trade({**position, "status": "OPEN", "balance": self.paper.balance, "equity": self.paper.equity,
                                               "signal_policy": self.signal_policy})
                    self.logger.info("RISK Lots=%.2f PAPER TRADE OPENED %s (first quote of new bar, delay=%.1fs)", position["lots"],
                                     position["direction"], decision.delay_seconds or 0.0)
                    self._enqueue(f"OPEN:{position['trade_id']}", format_open_message(
                        position, symbol=self.symbol, probability=order.probability, threshold=self.artifact.threshold,
                        spread_pips=decision.spread_pips, model_version=self.artifact.version))
            record = execution_record(order, decision, "EXECUTION", fill, assumed)
            self.runtime.append_execution(record)
            if decision.status == FILLED:
                self.unreconciled.append({"order_id": order.order_id, "expected_entry_time": order.expected_entry_time,
                                          "direction": order.direction, "assumed_spread_pips": assumed, "record": record})
            else:
                self.logger.warning("ORDER NOT EXECUTABLE %s reason=%s", order.order_id[:8], decision.reason)
        self.pending = remaining
        return results

    def _reconcile_fills(self, candles: pd.DataFrame) -> None:
        """Cuando ``Open[t+1]`` ya es histórico, registra la diferencia open histórico ↔ primer mid ↔ fill."""
        keep: list[dict] = []
        for item in self.unreconciled:
            ts = pd.Timestamp(item["expected_entry_time"])
            if ts in candles.index:
                rec = reconcile_execution(item["record"], float(candles.loc[ts, "Open"]), int(item["direction"]),
                                          float(item["assumed_spread_pips"]), self.risk_config.pip_size)
                self.runtime.append_execution(rec)
            else:
                keep.append(item)
        self.unreconciled = keep

    def _latest_valid_live_features(
        self,
        all_features: pd.DataFrame,
        timestamp: pd.Timestamp,
    ) -> pd.DataFrame:
        """Devuelve la última vela cerrada con modelo y columnas de riesgo.

        El descarte de NaN se aplica antes de inferir, pero nunca permite usar
        una fila histórica como sustituto de la vela recién cerrada.
        """
        required_names = list(dict.fromkeys((*self.artifact.feature_names, *RISK_FEATURE_COLUMNS)))
        missing = [name for name in required_names if name not in all_features.columns]
        if missing:
            self.logger.error(
                "FEATURE SCHEMA FAILURE timestamp=%s missing=%s available_columns=%s",
                timestamp.isoformat(),
                missing,
                list(all_features.columns),
            )
            raise FeatureSchemaError(f"Features faltantes para inferencia: {missing}")

        live_contract = all_features.loc[:, required_names]
        complete_features = live_contract.dropna(axis=0, how="any")
        if timestamp not in complete_features.index:
            warmup_columns = list(live_contract.columns[live_contract.loc[timestamp].isna()])
            self.logger.error(
                "FEATURE SCHEMA FAILURE timestamp=%s incomplete_columns=%s available_columns=%s",
                timestamp.isoformat(),
                warmup_columns,
                list(all_features.columns),
            )
            raise FeatureSchemaError(
                "Warm-up incompleto para la vela cerrada "
                f"{timestamp.isoformat()}; NaN en {warmup_columns}"
            )
        return complete_features.loc[[timestamp]]

    def _feature_dump(self, live_features: pd.DataFrame) -> str:
        """Serializa hasta diez features prioritarias en una línea JSON."""
        row = live_features.iloc[0]
        selected = [name for name in FEATURE_LOG_PRIORITY if name in row.index]
        selected.extend(name for name in row.index if name not in selected)
        snapshot = {
            name: round(float(row[name]), 8)
            for name in selected[:10]
        }
        return json.dumps(snapshot, separators=(",", ":"), sort_keys=True)

    def run_once(self) -> bool:
        """Procesa solo la última vela cerrada disponible y devuelve si era nueva."""
        candles = self.provider.get_closed_candles(self.history_bars)
        if candles.empty:
            raise RuntimeError("El proveedor no entregó velas cerradas.")
        latest_timestamp = candles.index[-1]
        if latest_timestamp.tz is None:
            raise ValueError("Las velas live deben usar timestamps UTC timezone-aware.")
        latest_timestamp = latest_timestamp.tz_convert("UTC")
        # Una orden pendiente de un ciclo anterior se ejecuta (o expira) aunque todavía no haya una vela nueva.
        if self._process_pending():
            self.runtime.save_state(self._snapshot_state())
        if self.last_processed_candle is not None and latest_timestamp <= self.last_processed_candle:
            return False

        candle = candles.loc[latest_timestamp]
        try:
            quote = self.provider.get_quote()
            spread_pips = quote.spread_price / self.risk_config.pip_size
        except Exception as exc:  # noqa: BLE001 - sin quote se siguen gestionando salidas; la entrada queda pendiente/cancelada
            self.logger.warning("NO QUOTE para la vela %s (%s): la gestión de salidas continúa", latest_timestamp.isoformat(), type(exc).__name__)
            quote, spread_pips = None, float("nan")
        self.logger.info(
            "NEW CANDLE timestamp=%s close=%.5f spread_pips=%.2f warmup_bars=%d",
            latest_timestamp.isoformat(),
            candle["Close"],
            spread_pips,
            len(candles),
        )

        for trade in self.paper.close_from_candle(candle, latest_timestamp):
            self.runtime.append_trade(trade)
            self.logger.info("PAPER TRADE CLOSED %s PnL=%.2f", trade["result"], trade["pnl"])
            self._enqueue(
                f"CLOSE:{trade['trade_id']}",
                format_close_message(trade, symbol=self.symbol),
            )
        self._reconcile_fills(candles)

        signal = "NO_TRADE"
        probability: float | None = None
        atr: float | None = None
        reason = ""
        filters = ""
        diagnostic_signal = ""
        try:
            all_features = self.features.prepare(candles)
            live_features = self._latest_valid_live_features(all_features, latest_timestamp)
            # El artefacto valida y recibe exclusivamente X, en el mismo orden
            # del entrenamiento. ``live_features`` retiene ATR para riesgo.
            model_features = live_features.loc[:, self.artifact.feature_names]
            probability = self.artifact.predict_probability(model_features)
            atr = float(live_features.loc[latest_timestamp, "atr"])
            side = int(generate_primary_sides(all_features, all_features).loc[latest_timestamp])
            # Compatibilidad de simulaciones antiguas con threshold=0.0: el artefacto
            # explícitamente acepta toda señal; el filtro primario permanece estricto.
            if side == 0 and self.artifact.threshold <= 0.0:
                side = 1
            elif side == 0 and self.forced:
                # always-on (solo DIAGNÓSTICO): sin régimen primario usa el signo del
                # último retorno cerrado (causal) para etiquetar la dirección diagnóstica.
                previous_close = float(candles["Close"].iloc[-2]) if len(candles) > 1 else float(candle["Close"])
                side = int(np.sign(float(candle["Close"]) - previous_close))
        except (FeatureSchemaError, ValueError, KeyError) as exc:
            reason = f"feature_schema_error: {exc}"
            self.logger.error("INFERENCE BLOCKED %s", reason)
        else:
            self.logger.info(
                "MODEL Probability=%.4f Threshold=%.4f ATR=%.5f", probability, self.artifact.threshold, atr
            )
            self.logger.info("FEATURES %s", self._feature_dump(live_features))
            threshold_gap = self.artifact.threshold - probability
            if 0.0 < threshold_gap <= 0.03:
                self.logger.info(
                    "NEAR MISS probability=%.4f threshold=%.4f gap=%.4f",
                    probability,
                    self.artifact.threshold,
                    threshold_gap,
                )
            # Filtros que fallan (informativo): una fila de signals.csv los lista todos.
            failing: list[str] = []
            if not self._session_allowed(latest_timestamp):
                failing.append("outside_session")
            if spread_pips > self.max_spread_pips:
                failing.append("max_spread")
            if side == 0:
                failing.append("no_bidirectional_primary_regime")
            if (
                "atr_volatility_ratio" in live_features.columns
                and float(live_features.loc[latest_timestamp, "atr_volatility_ratio"]) < self.trade.min_volatility_ratio
            ):
                failing.append("low_volatility")
            filters = "|".join(failing)
            above_threshold = probability >= self.artifact.threshold
            # Señal DIAGNÓSTICA: lo que el modelo señalaría si estuviera validado. Nunca abre posición.
            if side != 0 and (above_threshold or self.forced):
                diagnostic_signal = "LONG" if side == 1 else "SHORT"
            if not self.artifact.may_trade:
                # Política de activación financiera (VALIDATED / RESEARCH_ONLY / ABSTAIN): sin
                # evidencia OOS neta de costes no se abre ninguna operación, jamás.
                reason = "abstain_threshold_inf" if self.threshold_is_infinite else "research_only_no_validated_edge"
            elif not self._session_allowed(latest_timestamp):
                reason = "outside_session"
            elif spread_pips > self.max_spread_pips:
                reason = "max_spread"
            elif not above_threshold:
                reason = "below_threshold"
            elif side == 0:
                reason = "no_bidirectional_primary_regime"
            elif "low_volatility" in failing:
                reason = "low_volatility"
            elif len(self.paper.open_positions) >= self.trade.max_open_trades:
                reason = "position_already_open"
            else:
                # Contrato de ejecución único con ejecución PENDIENTE: la señal se emite al cierre de t, se guarda una
                # orden con la hora exacta esperada de entrada (apertura de t+1) y se ejecuta con el primer quote válido
                # de la nueva vela (ver pending_orders.py). Sin quote válido a tiempo se cancela: nunca se inventa un fill.
                direction_name = "LONG" if side == 1 else "SHORT"
                # Id determinista por vela/dirección: si la vela se reprocesa tras un crash, ledger y notificación se deduplican.
                trade_id = uuid.uuid5(
                    uuid.NAMESPACE_URL, f"{self.symbol}|{self.timeframe}|{latest_timestamp.isoformat()}|{direction_name}",
                ).hex
                already = any(o["order_id"] == trade_id for o in self.pending) or any(
                    p.get("trade_id") == trade_id for p in self.paper.open_positions)
                if already:
                    reason = "order_already_registered"
                else:
                    order = PendingOrder(
                        order_id=trade_id, symbol=self.symbol, timeframe=self.timeframe, signal_time=latest_timestamp.isoformat(),
                        expected_entry_time=(latest_timestamp + pd.Timedelta(seconds=timeframe_seconds(self.timeframe))).isoformat(),
                        direction=side, signal_close=float(candle["Close"]), atr=float(atr), probability=float(probability),
                        model_version=self.artifact.version, created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                    )
                    self.pending.append(order.to_dict())
                    outcome = self._process_pending().get(trade_id)
                    if outcome is None or outcome.status == WAIT:
                        signal, reason = direction_name, "pending_order_waiting_for_quote"
                    elif outcome.status == FILLED:
                        signal, reason = direction_name, "paper_opened"
                    else:
                        reason = f"not_executable:{outcome.reason}"

        if signal == "NO_TRADE":
            self.logger.info(
                "NO_TRADE reason=%s timestamp=%s probability=%s threshold=%s policy=%s",
                reason or "unspecified",
                latest_timestamp.isoformat(),
                "n/a" if probability is None else f"{probability:.4f}",
                format_threshold(self.artifact.threshold),
                self.signal_policy,
            )
            if self.notify_no_trade:
                self._enqueue(
                    f"NOTRADE:{self.symbol}:{self.timeframe}:{latest_timestamp.isoformat()}",
                    format_lifecycle_message(
                        "NO_TRADE (diagnostico)",
                        {"Simbolo": self.symbol, "Vela UTC": latest_timestamp.strftime("%Y-%m-%d %H:%M"),
                         "Motivo": reason or "unspecified"},
                    ),
                )

        self.runtime.append_signal(
            {
                "timestamp": latest_timestamp,
                "price": float(candle["Close"]),
                "probability": probability,
                "threshold": self.artifact.threshold,
                "signal": signal,
                "reason": reason,
                "spread_pips": spread_pips,
                "atr": atr,
                "model_version": self.artifact.version,
                "signal_policy": self.signal_policy,
                "strategy_status": self.artifact.state,
                "diagnostic_signal": diagnostic_signal,
                "filters": filters,
            }
        )
        self.last_signal = {
            "timestamp": latest_timestamp,
            "signal": signal,
            "reason": reason,
            "probability": probability if probability is not None and math.isfinite(probability) else None,
            "forced": False,
            "diagnostic_signal": diagnostic_signal or None,
        }
        self.last_processed_candle = latest_timestamp
        self._persist(latest_timestamp, float(candle["Close"]))
        try:
            self.runtime.save_ohlcv(candles, tail=OHLCV_DASHBOARD_BARS)
        except OSError as exc:
            self.logger.warning("No se pudo escribir ohlcv.csv: %s", exc)
        self._write_status(latest_timestamp)
        # Se envia despues de persistir el estado: un fallo de Telegram nunca
        # revierte ni reprocesa el ciclo de trading.
        self._flush_notifications()
        self._write_status(latest_timestamp)
        return True

    def run_forever(
        self,
        poll_seconds: float = 2.0,
        once: bool = False,
        sync_to_candle: bool = True,
        grace_seconds: float = 5.0,
    ) -> None:
        if self.notify_lifecycle:
            self._enqueue(
                f"START:{self.started_utc.isoformat()}",
                format_lifecycle_message(
                    "PAPER SERVICE STARTED",
                    {
                        "Simbolo": self.symbol,
                        "Timeframe": self.timeframe,
                        "Modelo": self.artifact.version,
                        "Umbral": format_threshold(self.artifact.threshold),
                        "Politica": "always-on (solo diagnostico)" if self.forced else "validated",
                        "Estado": self.artifact.state,
                        "Modo": "PAPER (sin ordenes reales)",
                    },
                ),
            )
            self._flush_notifications()
        failures = 0
        while True:
            try:
                processed_new_candle = self.run_once()
            except Exception as exc:  # noqa: BLE001 - el servicio continuo se recupera del feed
                if once:
                    raise
                failures += 1
                self.service_error = f"{type(exc).__name__}: {exc}"[:300]
                self.logger.error(
                    "CYCLE FAILED (%d/%d) %s", failures, MAX_CONSECUTIVE_FAILURES, self.service_error,
                    exc_info=failures == 1,
                )
                self._write_status()
                if failures == 1 and self.notify_lifecycle:
                    self._enqueue(
                        f"CRITICAL:{self.started_utc.isoformat()}:{pd.Timestamp.now(tz='UTC').isoformat()}",
                        format_lifecycle_message(
                            "PAPER SERVICE ERROR (reintentando)",
                            {"Simbolo": self.symbol, "Error": type(exc).__name__},
                        ),
                    )
                    self._flush_notifications()
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    self.logger.critical("SERVICE STOPPING tras %d fallos consecutivos", failures)
                    if self.notify_lifecycle:
                        self._enqueue(
                            f"STOPPED:{pd.Timestamp.now(tz='UTC').isoformat()}",
                            format_lifecycle_message(
                                "PAPER SERVICE STOPPED (fallo critico)",
                                {"Simbolo": self.symbol, "Error": type(exc).__name__},
                            ),
                        )
                        self._flush_notifications()
                    raise
                time.sleep(min(MAX_BACKOFF_SECONDS, max(poll_seconds, 1.0) * (2 ** (failures - 1))))
                continue
            if failures:
                self.logger.info("CYCLE RECOVERED tras %d fallos", failures)
            failures = 0
            self.service_error = None
            self._write_status()
            if once:
                return
            if sync_to_candle:
                if processed_new_candle and not self.pending:
                    sleep_seconds = seconds_until_next_candle(
                        self.timeframe,
                        grace_seconds=grace_seconds,
                    )
                    self.logger.info(
                        "WAIT %.1f seconds until next %s candle check",
                        sleep_seconds,
                        self.timeframe,
                    )
                else:
                    # Tras el cierre UTC, MT5 puede tardar varios segundos en
                    # publicar la vela. Reintentar evita perderla durante una hora.
                    sleep_seconds = max(poll_seconds, 0.1)
                    self.logger.info(
                        "WAIT %.1f seconds for MT5 to publish next closed %s candle",
                        sleep_seconds,
                        self.timeframe,
                    )
            else:
                sleep_seconds = max(poll_seconds, 0.1)
            self._sleep_with_heartbeat(sleep_seconds)

    def _sleep_with_heartbeat(self, seconds: float, chunk: float = HEARTBEAT_SECONDS) -> None:
        """Duerme en tramos cortos para que el dashboard vea el servicio vivo."""
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(chunk, remaining))
            if deadline - time.monotonic() > 0:
                self._write_status()


def _mock_provider(timeframe: str) -> MockMarketDataProvider:
    candles = OHLCVDataLoader(DataConfig(synthetic_rows=MIN_WARMUP_BARS)).simulate()
    frequency = {"M1": "min", "M5": "5min", "M15": "15min", "M30": "30min", "H1": "h", "H4": "4h", "D1": "D"}.get(timeframe.upper())
    if frequency is None:
        raise ValueError(f"Timeframe mock no soportado: {timeframe}")
    candles.index = pd.date_range("2024-01-01", periods=len(candles), freq=frequency, tz="UTC")
    return MockMarketDataProvider(candles)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live ML Trading System (paper only)")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframe", help="Si se omite, usa el timeframe guardado en el artefacto o M15")
    parser.add_argument("--mode", default="paper", choices=["paper", "real"])
    parser.add_argument("--artifacts-dir", default="artifacts/model")
    parser.add_argument("--runtime-dir", default="runtime")
    parser.add_argument("--max-spread-pips", type=float, default=0.8)
    parser.add_argument("--history-bars", type=int, default=800, help="Historial MT5 M15; mínimo efectivo: 800 velas (o más según schema)")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--grace-seconds", type=float, default=3.0)
    parser.add_argument("--no-sync-candle", action="store_false", dest="sync_candle", help="Usa polling fijo en vez de esperar al siguiente cierre de vela UTC")
    parser.add_argument("--once", action="store_true", help="Procesa una comprobación y termina")
    parser.add_argument("--mock", action="store_true", help="Usa datos offline; no conecta a MT5")
    parser.add_argument(
        "--signal-policy",
        choices=SIGNAL_POLICIES,
        default="validated",
        help="validated (defecto): respeta el umbral del artefacto. always-on: SOLO DIAGNOSTICO; registra "
             "senales diagnosticas sin umbral, pero jamas abre posiciones si la estrategia no esta VALIDATED.",
    )
    parser.add_argument(
        "--confirm-forced-paper-signals",
        action="store_true",
        help="Confirmacion explicita para --signal-policy always-on (solo diagnostico)",
    )
    parser.add_argument("--notify-no-trade", action="store_true", help="Diagnostico: notifica cada NO_TRADE por Telegram")
    parser.add_argument("--notify-lifecycle", action="store_true", help="Notifica inicio y fallos criticos del servicio")
    parser.add_argument("--env-file", default=".env", help="Archivo .env opcional con variables TELEGRAM_* (no se versiona)")
    parser.set_defaults(sync_candle=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode != "paper":
        raise RuntimeError("Real execution is disabled in research mode.")
    if args.signal_policy == "always-on" and not args.confirm_forced_paper_signals:
        parser.error("--signal-policy always-on requiere --confirm-forced-paper-signals (solo PAPER, sin edge validado).")
    load_env_file(args.env_file)
    artifact = ModelArtifact.load(args.artifacts_dir)
    timeframe = (args.timeframe or artifact.timeframe or "M15").upper()
    if artifact.timeframe is not None and artifact.timeframe != timeframe:
        raise ValueError(
            f"El modelo fue entrenado para {artifact.timeframe}; no se permite inferencia en {timeframe}."
        )
    print("=" * 60)
    print("LIVE ML TRADING SYSTEM")
    print("=" * 60)
    print(f"Symbol: {args.symbol}\nTimeframe: {timeframe}\nMode: PAPER\nFeed: {'MOCK' if args.mock else 'MT5'}\nTimezone: UTC")
    print(f"Model: {artifact.version}\nThreshold: {format_threshold(artifact.threshold)}\nRisk/trade: 1.0%\nMax spread: {args.max_spread_pips:.1f} pips")
    policy_text = "always-on (solo diagnostico, no abre posiciones)" if args.signal_policy == "always-on" else "validated"
    print(f"Signal policy: {policy_text}")
    print(f"Strategy status: {artifact.state} ({artifact.state_reason})")
    if not artifact.may_trade:
        print("WARNING: la estrategia NO esta VALIDATED -> solo senales diagnosticas, ninguna operacion paper.")
    print(f"Runtime: {Path(args.runtime_dir).resolve()}")
    print("=" * 60)
    provider: MarketDataProvider = _mock_provider(timeframe) if args.mock else MT5MarketDataProvider(args.symbol, timeframe)
    store = RuntimeStore(args.runtime_dir, RiskConfig().initial_capital)
    system = LiveTradingSystem(
        provider,
        artifact,
        store,
        max_spread_pips=args.max_spread_pips,
        history_bars=args.history_bars,
        timeframe=timeframe,
        symbol=getattr(provider, "symbol", args.symbol),
        feed="MOCK" if args.mock else "MT5",
        signal_policy=args.signal_policy,
        forced_paper_confirmed=args.confirm_forced_paper_signals,
        notifier=build_notifier(store.directory),
        notify_no_trade=args.notify_no_trade,
        notify_lifecycle=args.notify_lifecycle,
    )
    try:
        system.run_forever(
            poll_seconds=args.poll_seconds,
            once=args.once,
            sync_to_candle=args.sync_candle,
            grace_seconds=args.grace_seconds,
        )
    finally:
        provider.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
