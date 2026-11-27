# Este archivo: comandos de consola para correr el pipeline.
"""Punto de entrada de consola para reproducir una corrida."""

from __future__ import annotations

import argparse

from .data import OHLCVDataLoader
from .live import main as live_main
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline ML/backtesting EUR/USD")
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--paper", action="store_true", help="Arranca paper trading con feed MT5 o --mock")
    runtime.add_argument("--live", action="store_true", help="Arranca datos live MT5 en modo paper; órdenes reales deshabilitadas")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synthetic", action="store_true", help="Usa datos sintéticos reproducibles")
    source.add_argument("--real", action="store_true", help="Descarga datos desde Yahoo Finance")
    source.add_argument("--csv", help="Export OHLCV tabulado de MetaTrader 5 para entrenamiento offline")
    parser.add_argument("--plot", action="store_true", help="Muestra la curva de equity")
    parser.add_argument("--quiet", action="store_true", help="Oculta reportes de consola")
    parser.add_argument("--save-artifacts", help="Directorio donde guardar artefactos del modelo entrenado")
    parser.add_argument("--artifact-timeframe", help="Timeframe del CSV/modelo, por ejemplo H1 o M15")
    parser.add_argument("--symbol", default="EURUSD", help="Símbolo para paper/live")
    parser.add_argument("--timeframe", help="Timeframe para paper/live; si se omite usa el artefacto")
    parser.add_argument("--artifacts-dir", default="artifacts/model", help="Directorio de artefactos para inferencia")
    parser.add_argument("--runtime-dir", default="runtime", help="Directorio de estado y logs live")
    parser.add_argument("--max-spread-pips", type=float, default=0.8)
    parser.add_argument("--history-bars", type=int, default=800)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--grace-seconds", type=float, default=3.0)
    parser.add_argument("--no-sync-candle", action="store_false", dest="sync_candle")
    parser.add_argument("--once", action="store_true", help="Procesa una sola vela en paper/live")
    parser.add_argument("--mock", action="store_true", help="Usa MockMarketDataProvider en paper/live")
    parser.add_argument("--signal-policy", choices=("validated", "always-on"), default="validated",
                        help="validated respeta el umbral del artefacto; always-on fuerza senales PAPER")
    parser.add_argument("--confirm-forced-paper-signals", action="store_true",
                        help="Confirmacion explicita requerida por --signal-policy always-on")
    parser.add_argument("--notify-no-trade", action="store_true", help="Diagnostico: Telegram por cada NO_TRADE")
    parser.add_argument("--notify-lifecycle", action="store_true", help="Telegram al iniciar y ante fallos criticos")
    parser.set_defaults(sync_candle=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.paper or args.live:
        if args.synthetic or args.real or args.csv or args.plot or args.save_artifacts or args.artifact_timeframe:
            raise ValueError("No mezcles flags de entrenamiento/backtest con --paper o --live.")
        live_argv = [
            "--symbol", args.symbol,
            "--mode", "paper",
            "--artifacts-dir", args.artifacts_dir,
            "--runtime-dir", args.runtime_dir,
            "--max-spread-pips", str(args.max_spread_pips),
            "--history-bars", str(args.history_bars),
            "--poll-seconds", str(args.poll_seconds),
            "--grace-seconds", str(args.grace_seconds),
            "--signal-policy", args.signal_policy,
        ]
        if args.confirm_forced_paper_signals:
            live_argv.append("--confirm-forced-paper-signals")
        if args.notify_no_trade:
            live_argv.append("--notify-no-trade")
        if args.notify_lifecycle:
            live_argv.append("--notify-lifecycle")
        if args.timeframe:
            live_argv.extend(["--timeframe", args.timeframe])
        if args.once:
            live_argv.append("--once")
        if args.mock:
            live_argv.append("--mock")
        if not args.sync_candle:
            live_argv.append("--no-sync-candle")
        return live_main(live_argv)

    use_synthetic = not args.real and not args.csv
    data = OHLCVDataLoader.load_mt5_csv(args.csv) if args.csv else None
    run_pipeline(
        use_synthetic=use_synthetic,
        plot=args.plot,
        verbose=not args.quiet,
        data=data,
        artifact_directory=args.save_artifacts,
        artifact_timeframe=args.artifact_timeframe,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
