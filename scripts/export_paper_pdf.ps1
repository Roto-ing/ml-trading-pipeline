# Este archivo: pasa el .docx del paper a PDF usando Word.
# Exporta docs\ieee\paper_{es,en}_v2.docx a PDF con Microsoft Word (automatizacion COM).
# Uso (desde la raiz del repositorio):
#     powershell -ExecutionPolicy Bypass -File scripts\export_paper_pdf.ps1
# Requiere Word instalado. Sin Word: abrir el .docx y usar Archivo > Guardar como > PDF, o compilar el .tex en Overleaf.
#
# Notas de robustez (aprendidas al generar el reporte de avance):
#  * Cada documento se exporta en un trabajo (Start-Job) con limite de tiempo: invocado directamente desde el proceso
#    principal, Word se cuelga indefinidamente dentro de ExportAsFixedFormat/SaveAs2; dentro de un trabajo tarda ~5 s.
#  * El PDF se escribe en una carpeta local no sincronizada ($WorkDir) y despues se copia a docs\ieee (dentro de OneDrive).
param(
    [string[]]$Names = @("paper_es_v2", "paper_en_v2"),
    [string]$WorkDir = (Join-Path $env:TEMP "mltp_paper_pdf"),
    [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = "Stop"
$Names = @($Names | ForEach-Object { $_ -split "," } | Where-Object { $_ })   # con -File, "a,b" llega como un solo texto
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root "docs\ieee"
New-Item -ItemType Directory -Force $WorkDir | Out-Null

$export = {
    param($docx, $pdf)
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    try {
        $doc = $word.Documents.Open($docx, $false, $true)   # ConfirmConversions=false, ReadOnly=true
        try {
            $doc.ExportAsFixedFormat($pdf, 17)               # 17 = wdExportFormatPDF
            $doc.ComputeStatistics(2)                        # paginas
        }
        finally {
            $doc.Close($false)
        }
    }
    finally {
        $word.Quit()
    }
}

foreach ($name in $Names) {
    $docx = Join-Path $dir "$name.docx"
    $pdfTmp = Join-Path $WorkDir "$name.pdf"
    if (-not (Test-Path $docx)) { throw "No existe $docx (ejecuta scripts\build_ieee_paper_v2.py primero)" }
    Remove-Item $pdfTmp -ErrorAction SilentlyContinue
    $before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | ForEach-Object Id)
    $job = Start-Job -ScriptBlock $export -ArgumentList $docx, $pdfTmp
    if (-not (Wait-Job $job -Timeout $TimeoutSeconds)) {
        Stop-Job $job -ErrorAction SilentlyContinue
        Get-Process WINWORD -ErrorAction SilentlyContinue | Where-Object { $before -notcontains $_.Id } | Stop-Process -Force
        throw "Word no respondio en $TimeoutSeconds s exportando $docx"
    }
    $pages = Receive-Job $job
    Remove-Job $job
    if (-not (Test-Path $pdfTmp)) { throw "Word no genero $pdfTmp" }
    Copy-Item $pdfTmp (Join-Path $dir "$name.pdf") -Force
    Write-Host ("{0}.docx -> {0}.pdf ({1} paginas)" -f $name, $pages)
}
