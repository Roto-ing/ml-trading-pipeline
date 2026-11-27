# Este archivo: demostracion de multiprocessing (equivalencia serial/paralelo, fallos y speedup).
# -Benchmark mide en vivo (unos 3 minutos). No modifica los resultados oficiales de reports\.
param([switch]$SinPausas, [switch]$Benchmark)
Set-Location (Split-Path $PSScriptRoot -Parent)
$Host.UI.RawUI.WindowTitle = "DEMO - Multiprocessing"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Show-Paso($titulo) {
    if (-not $SinPausas) { $null = Read-Host "`n[Enter] siguiente: $titulo" }
    Write-Host "`n========== $titulo ==========" -ForegroundColor Cyan
}

function Show-Escalado($carpeta) {
    Import-Csv (Join-Path $carpeta "scaling.csv") | ForEach-Object {
        [pscustomobject]@{
            Carga = $_.workload; Workers = [int]$_.workers
            Segundos = [math]::Round([double]$_.wall_time_s, 2)
            Speedup = [math]::Round([double]$_.speedup, 2)
            Eficiencia = [math]::Round([double]$_.efficiency, 2)
        }
    } | Format-Table -AutoSize
}

Show-Paso "1. Procesadores de este equipo"
Get-CimInstance Win32_Processor | Format-List Name, NumberOfCores, NumberOfLogicalProcessors

Show-Paso "2. Pruebas: serial = paralelo, tolerancia a fallos y Spark = NumPy"
python -m pytest -v tests\test_parallel_equivalence.py tests\test_parallel_real.py

Show-Paso "3. Resultados oficiales del benchmark sobre datos reales"
$oficial = (Get-Content reports\REAL_BENCH_LATEST.json -Raw | ConvertFrom-Json).path
Write-Host "Corrida: $oficial"
Show-Escalado $oficial

if ($Benchmark) {
    Show-Paso "4. Benchmark en vivo: serial vs multiprocessing (sin Spark)"
    $destino = Join-Path $env:TEMP "ml_demo_bench"
    $csvBi = "data\processed\bi\fact_performance_real.csv"
    $respaldo = Join-Path $env:TEMP "ml_demo_fact_performance_real.bak.csv"
    $habia = Test-Path $csvBi
    if ($habia) { Copy-Item $csvBi $respaldo -Force }
    try {
        python -m ml_trading_pipeline.benchmark_real --quick --skip-spark --reports-dir $destino
    } finally {
        if ($habia) { Copy-Item $respaldo $csvBi -Force }
    }
    $vivo = Get-ChildItem (Join-Path $destino "real_benchmarks") -Directory | Sort-Object Name | Select-Object -Last 1
    Show-Escalado $vivo.FullName
}

Write-Host "`nDemo terminada. Medicion en vivo:  .\demo\demo_multiproceso.ps1 -Benchmark" -ForegroundColor Green
