# Este archivo: deja el servicio PAPER latiendo con datos SIMULADOS (MOCK) para que el dashboard salga online.
# No usa MT5, no envia ordenes ni mensajes. Escribe solo en runtime\demo_mock. Detener: Ctrl+C.
Set-Location (Split-Path $PSScriptRoot -Parent)
$Host.UI.RawUI.WindowTitle = "DEMO - Servicio PAPER (MOCK)"
$env:TELEGRAM_ENABLED = "false"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

python -m ml_trading_pipeline.live --symbol EURUSD --timeframe H1 --mode paper --mock `
    --artifacts-dir artifacts\model_edge --runtime-dir runtime\demo_mock --poll-seconds 60
