# Este archivo: archivos de estado del paper trading (que se guarda y donde).
"""Archivos de estado y ledger para ejecuciones paper reproducibles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class RuntimeStore:
    def __init__(self, directory: str | Path, initial_capital: float):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"
        self.signals_path = self.directory / "signals.csv"
        self.trades_path = self.directory / "trades.csv"
        self.equity_path = self.directory / "equity.csv"
        self.log_path = self.directory / "live.log"
        self.status_path = self.directory / "status.json"
        self.ohlcv_path = self.directory / "ohlcv.csv"
        self.execution_path = self.directory / "execution_audit.csv"   # órdenes pendientes: quote, fill y reconciliación con Open[t+1]
        self.initial_capital = initial_capital
        self._ensure_ledgers()

    def _ensure_ledgers(self) -> None:
        schemas = {
            self.signals_path: ["timestamp", "price", "probability", "threshold", "signal", "reason", "spread_pips", "atr", "model_version", "signal_policy", "strategy_status", "diagnostic_signal", "filters"],
            self.trades_path: ["trade_id", "status", "signal_time", "entry_time", "execution_time", "exit_time", "direction", "entry_raw", "entry", "exit", "lots", "stop", "take_profit", "spread_pips", "slippage_pips", "commission", "bars_held", "max_holding_bars", "expiry_time", "result", "pnl", "net_pips", "r_multiple", "cost_pips", "cost_cash", "balance", "equity", "drawdown"],
            self.equity_path: ["timestamp", "balance", "equity", "drawdown"],
        }
        for path, columns in schemas.items():
            if not path.exists():
                pd.DataFrame(columns=columns).to_csv(path, index=False)

    def load_state(self) -> dict[str, Any]:
        default_state = {
            "balance": self.initial_capital,
            "equity": self.initial_capital,
            "high_watermark": self.initial_capital,
            "daily_date": None,
            "daily_realized_pnl": 0.0,
            "last_processed_candle": None,
            "open_positions": [],
            "pending_orders": [],
            "unreconciled_fills": [],
        }
        if not self.state_path.exists():
            return default_state
        loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        return {**default_state, **loaded}

    def save_state(self, state: dict[str, Any]) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        normalised = self._normalise(state)
        temporary.write_text(json.dumps(normalised, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.state_path)

    @staticmethod
    def _normalise_value(value: Any) -> Any:
        """Serializa timestamps como ISO 8601 con offset UTC explícito."""
        if isinstance(value, pd.Timestamp):
            timestamp = value.tz_localize("UTC") if value.tz is None else value.tz_convert("UTC")
            return timestamp.isoformat()
        if isinstance(value, dict):
            return {key: RuntimeStore._normalise_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [RuntimeStore._normalise_value(item) for item in value]
        return value

    @staticmethod
    def _normalise(record: dict[str, Any]) -> dict[str, Any]:
        return {key: RuntimeStore._normalise_value(value) for key, value in record.items()}

    @staticmethod
    def _already_recorded(path: Path, normalised: dict[str, Any], keys: tuple[str, ...]) -> bool:
        """Detecta una fila ya escrita (p. ej. vela reprocesada tras un crash)."""
        try:
            existing = pd.read_csv(path, usecols=list(keys), dtype=str)
        except (ValueError, OSError, pd.errors.EmptyDataError):
            return False
        mask = pd.Series(True, index=existing.index)
        for key in keys:
            mask &= existing[key].eq(str(normalised.get(key)))
        return bool(mask.any())

    def _append(self, path: Path, record: dict[str, Any], keys: tuple[str, ...] = ()) -> bool:
        normalised = self._normalise(record)
        if keys and path.exists() and self._already_recorded(path, normalised, keys):
            return False
        row = pd.DataFrame([normalised])
        if not path.exists():
            row.to_csv(path, index=False)
            return True
        # Las aperturas y cierres de una operación contienen campos distintos.
        # Se unifica el esquema antes de escribir para que trades.csv siempre
        # sea legible y recuperable tras un reinicio.
        ledger = pd.concat([pd.read_csv(path), row], ignore_index=True, sort=False)
        temporary = path.with_suffix(".tmp")
        ledger.to_csv(temporary, index=False)
        temporary.replace(path)
        return True

    def append_signal(self, record: dict[str, Any]) -> bool:
        """Una fila por vela: reprocesar el mismo timestamp no duplica la señal."""
        return self._append(self.signals_path, record, keys=("timestamp",))

    def append_trade(self, record: dict[str, Any]) -> bool:
        """Una fila por (trade_id, status): OPEN y CLOSED se escriben una sola vez."""
        return self._append(self.trades_path, record, keys=("trade_id", "status"))

    def append_equity(self, record: dict[str, Any]) -> bool:
        return self._append(self.equity_path, record, keys=("timestamp",))

    def append_execution(self, record: dict[str, Any]) -> bool:
        """Una fila por (order_id, stage): ``EXECUTION`` al ejecutar/cancelar y ``RECONCILED`` al conocer Open[t+1]."""
        return self._append(self.execution_path, record, keys=("order_id", "stage"))

    # -- artefactos de solo lectura para el dashboard ----------------------
    def save_status(self, status: dict[str, Any]) -> None:
        """Escribe ``status.json`` (heartbeat y configuración visible, sin secretos)."""
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._normalise(status), indent=2, sort_keys=True, allow_nan=False, default=str),
            encoding="utf-8",
        )
        temporary.replace(self.status_path)

    def save_ohlcv(self, candles: pd.DataFrame, tail: int = 300) -> None:
        frame = candles.tail(tail).copy()
        frame.index.name = "timestamp"
        temporary = self.ohlcv_path.with_suffix(".tmp")
        frame.reset_index().to_csv(temporary, index=False)
        temporary.replace(self.ohlcv_path)
