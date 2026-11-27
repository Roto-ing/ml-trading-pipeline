# Este archivo: demostracion de redes (plan VLSM, configuraciones IOS, pruebas y conexiones reales de este PC).
param([switch]$SinPausas)
Set-Location (Split-Path $PSScriptRoot -Parent)
$Host.UI.RawUI.WindowTitle = "DEMO - Redes"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Show-Paso($titulo) {
    if (-not $SinPausas) { $null = Read-Host "`n[Enter] siguiente: $titulo" }
    Write-Host "`n========== $titulo ==========" -ForegroundColor Cyan
}

$salida = Join-Path $env:TEMP "ml_demo_red"

Show-Paso "1. Generar el plan VLSM y las configuraciones Cisco desde codigo"
python -m ml_trading_pipeline.network $salida
Get-Content (Join-Path $salida "addressing_table.md") -Encoding UTF8

Show-Paso "2. Configuracion OSPF del router R1"
Get-Content (Join-Path $salida "configs\R1_ospf.txt") -Encoding UTF8

Show-Paso "3. Pruebas automaticas de la red (VLSM, ACL, DMZ)"
python -m pytest -v tests\test_network_and_leakage.py tests\test_network_dmz.py

Show-Paso "4. Matriz de conectividad ESPERADA de la topologia"
Get-Content (Join-Path $salida "connectivity_tests.md") -Encoding UTF8
Write-Host "Es el diseno: las IP 172.16.x.x pertenecen a la topologia simulada y no responden desde Windows." -ForegroundColor Yellow

Show-Paso "5. Conexion REAL: dashboard por TCP 8501"
$ruta = Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue | Sort-Object RouteMetric | Select-Object -First 1
$ip = $null
if ($ruta) { $ip = (Get-NetIPAddress -InterfaceIndex $ruta.InterfaceIndex -AddressFamily IPv4).IPAddress | Select-Object -First 1 }
Test-NetConnection -ComputerName 127.0.0.1 -Port 8501 | Format-List ComputerName, RemotePort, TcpTestSucceeded
if ($ip) {
    Test-NetConnection -ComputerName $ip -Port 8501 | Format-List ComputerName, RemotePort, TcpTestSucceeded
    Write-Host "Desde otro equipo de la misma red: http://${ip}:8501 (el firewall de Windows puede bloquearlo)."
}

Show-Paso "6. Conexion REAL: puerta de enlace, Internet y DNS"
if ($ruta) { ping.exe -n 3 $ruta.NextHop }
ping.exe -n 3 8.8.8.8
Resolve-DnsName www.google.com -Type A -ErrorAction SilentlyContinue | Select-Object -First 3 Name, IPAddress | Format-Table -AutoSize

Show-Paso "7. Sockets TCP del dashboard"
Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue |
    Select-Object LocalAddress, LocalPort, RemoteAddress, RemotePort, State | Format-Table -AutoSize

Write-Host "`nDemo de redes terminada. Para repetirla:  .\demo\demo_redes.ps1" -ForegroundColor Green
