# Sistema de analítica EUR/USD: red Enterprise, procesamiento paralelo/distribuido y dashboards

Proyecto Integrador · IV semestre · Ingeniería de Datos e IA · Universidad Santo Tomás.

Integra las tres asignaturas en un solo sistema reproducible:

| Asignatura | Qué hay en el repositorio |
|---|---|
| **Redes e Infraestructura** | Plan VLSM sobre `172.16.0.0/23`, 4 routers con OSPF área 0 (MD5, respaldo serial, NAT de borde), **DMZ en R4** (proxy HTTPS + SFTP de solo lectura, `ACL_DMZ_IN`/`ACL_BORDE_IN`), VLAN 802.1Q, DHCP, ACL y SSH. Las configuraciones IOS, la tabla segmento→componente del pipeline y las pruebas de conectividad se generan desde código y se validan con tests. → [`docs/network/GUIA_PACKET_TRACER.md`](docs/network/GUIA_PACKET_TRACER.md) |
| **Computación Paralela y Distribuida** | Ejecutor `multiprocessing` tolerante a fallos (features, triple barrera neta por descomposición de dominio con halo, walk-forward) y job **Apache Spark** sobre un **panel de datos reales** de 335 711 registros (22.4 MB, 0 filas sintéticas): tiempo, *speedup*, eficiencia, *throughput*, memoria pico, equivalencia de resultados y tolerancia a fallos. → `python -m ml_trading_pipeline.benchmark_real` |
| **Analítica y Visualización** | 6 figuras EDA reales + 2 de experimentos (Matplotlib/Seaborn), Command Center Streamlit (estado, holdout, experimentos, calidad de datos, infraestructura) y modelo estrella con medidas DAX para Power BI/Tableau. → [`docs/dashboards/POWERBI_TABLEAU.md`](docs/dashboards/POWERBI_TABLEAU.md) |

Arquitectura, mapeo de requisitos R1–R9 y controles contra *data leakage*: [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).

## Entrega final del Proyecto Integrador

**Integrantes:** Jerónimo Avendaño Becerra, Alvaro Javier Avendaño Bernal, Sharon Dayana Castiblanco Achury,
Cristian Camilo Chaparro Suárez, Laura Ximena Rubio Buitrago y Diego Alejandro Soler Soler.

**Qué se entrega** (los nombres siguen el formato pedido: primer nombre + primer apellido de cada integrante):

| Archivo | Qué es |
|---|---|
| `JeronimoAvendano_AlvaroAvendano_SharonCastiblanco_CristianChaparro_LauraRubio_DiegoSoler_informe.pdf` | Reporte final en PDF (formato IEEE, versión en inglés y luego en español, 8 páginas cada una, con la declaración de uso de IA al final) |
| `JeronimoAvendano_AlvaroAvendano_SharonCastiblanco_CristianChaparro_LauraRubio_DiegoSoler_codigo.zip` | Este proyecto: código, datos y este README |

**Qué hay en el zip:** el código (`src/`, `frontend/`, `scripts/`, `tests/`), los datasets (`data/raw/`, 6 CSV de ≈ 35 MB con su
`MANIFEST.json` de hashes, y `data/external/macro/`), los resultados ya calculados (`reports/`), la documentación (`docs/`) y el
informe en LaTeX/Word (`docs/ieee/`). No incluye `venv`, `.env` ni claves. Lo que pesa mucho y se puede volver a generar
(`data/processed/alpha`, `scenarios`, `real_panel`) se dejó fuera; los comandos para regenerarlo están más abajo.

**Cómo correrlo rápido** (PowerShell, desde la carpeta del proyecto; Python 3.10 o más, probado con 3.13):

```powershell
python -m pip install -e ".[all]"                                   # 1. instalar
python -m pytest -q tests\test_smoke.py tests\test_parallel_equivalence.py   # 2. prueba rápida (la suite completa: python -m pytest -q, ≈ 10 min)
python -m streamlit run frontend\app.py                              # 3. dashboard
python -m ml_trading_pipeline.benchmark_real --quick --skip-spark    # 4. serial vs multiprocessing (quitar --skip-spark si hay Java 8/11/17)
python scripts\build_ieee_paper_final.py                             # 5. rehacer el reporte final (.tex y .docx) con los números de reports\
```

Los pasos 1–3 son los que importan para revisar el proyecto. La corrida completa de todo está en la sección «Ejecución» más
abajo. Todo es **paper trading**: no se envían órdenes reales.

**Notas simples sobre los archivos**

* Casi todos los `.py` empiezan con una línea `# Este archivo: ...` que dice en una frase qué hace. Es documentación corta a propósito.
* Siete archivos de `src/ml_trading_pipeline/` **no** tienen esa línea, porque el registro del paper forward guarda su hash y, si
  se les cambia un solo carácter, el servicio avisa «deriva de código» y se detiene. Son estos:

| Archivo | Qué hace (en simple) |
|---|---|
| `forward_engine.py` | arma las barras H1/H4 y las señales del paper forward a partir de velas M15 |
| `htf_research.py` | prueba reglas simples en barras H1/H4 (con el pre-registro bloqueado) |
| `alpha_data.py` | carga los datos, los parte por tiempo y calcula el resultado neto por barra para la búsqueda |
| `alpha_features.py` | variables de la búsqueda de señal (solo usan datos del pasado) |
| `execution.py` | el contrato de ejecución: entrada, SL, TP, costes (lo comparten etiquetas, backtest y paper) |
| `labeling.py` | etiquetas de triple barrera con costes (versión serial y paralela) |
| `pending_orders.py` | órdenes pendientes del paper: entran con la primera cotización de la vela siguiente |

* Los demás archivos que no son código (`.json`, `.csv`, imágenes, `.joblib`) no admiten comentarios; el `MANIFEST.json` de
  `data/raw/` describe los datos.

**Uso de IA.** Se usó Claude (Anthropic) mediante Claude Code para apoyar la redacción, la depuración del código y la
estructura del informe. Está declarado al final del PDF. Detalle de la entrega frente a los lineamientos: [`docs/ENTREGA_FINAL.md`](docs/ENTREGA_FINAL.md).

**Entrega de avance (Computación Paralela y Distribuida).** Matriz de cumplimiento de los lineamientos, evidencia y pasos de
reproducción: [`docs/ENTREGA_AVANCE_COMPUTACION_PARALELA.md`](docs/ENTREGA_AVANCE_COMPUTACION_PARALELA.md). Reporte IEEE en PDF:
`docs/ieee/avance_es.pdf` (español) y `docs/ieee/avance_en.pdf` (inglés), versión corta de 4 páginas. El reporte final (6–10
páginas, con la tabla de cumplimiento de los lineamientos) está en `docs/ieee/final_en.pdf` y `docs/ieee/final_es.pdf`; el informe
largo anterior sigue en `docs/ieee/paper_es_v2.pdf` y `docs/ieee/paper_en_v2.pdf`.

## Estructura

```text
src/ml_trading_pipeline/
├── features.py / targets.py / dataset.py   # features causales, lado primario, triple barrera
├── model.py            # TradingClassifier + PrefitSplineCalibratorWrapper (legado y robusto)
├── calibration.py      # MonotoneSplineCalibrator: B-spline cúbico, nudos en cuantiles, CV por Brier, PAV
├── ensemble.py         # RF + ExtraTrees + HGB + LightGBM, pesos convexos OOF y tuning
├── advanced_metrics.py # MADL, GMADL₂, WEI, PSR/DSR, CVaR, Sortino, Calmar, ECE, BSS
├── simulation.py       # backtest contiguo (todas las barras, costos)
├── walkforward.py      # walk-forward expansivo con embargo, tarea paralela por fold
├── montecarlo.py / scenarios.py   # bootstrap estacional por bloques y Monte Carlo OOS
├── labeling.py         # kernel NumPy de triple barrera + descomposición de dominio con halo
├── parallel/           # executor (ProcessPool, reintentos, LPT) y benchmark (S_n, E_n, Karp–Flatt, Amdahl)
├── distributed/spark_job.py       # ETL + features + etiquetas en Spark (API JVM nativa)
├── network.py          # VLSM + configuraciones Cisco IOS (OSPF/EIGRP)
├── eda.py / bi_export.py          # figuras y modelo estrella
├── data_sources.py     # exportación MT5, MANIFEST.json (SHA-256, rango, licencia, lag) y auditoría UTC/duplicados/gaps
├── exogenous.py        # features cross-asset (DXY/GBPUSD/USDJPY) solo hacia atrás, sin bfill
├── experiments.py      # 24 experimentos pre-registrados + holdout sellado + registro append-only
├── benchmark_real.py   # serial vs multiprocessing vs Spark sobre el panel real, fallos inyectados, equivalencia
├── eda_real.py / bi_validation.py # EDA sobre datos reales y tablas BI de validación (esquema validado)
└── research.py         # orquestador end-to-end atómico (9 etapas)
src/ml_trading_pipeline/live.py · notifications.py · runtime.py   # servicio paper, alertas Telegram, estado
frontend/app.py · ui_theme.py          # terminal de monitoreo live/paper y tema compartido
frontend/pages/1_Analitica_Integrada.py # dashboard analítico
src/ml_trading_pipeline/pending_orders.py · execution_parity_audit.py · cost_audit.py · hypotheses.py
src/ml_trading_pipeline/signal_audit_v2.py · multiplicity_report.py · paper_validation.py   # auditoría de ejecución, costes, señal y puertas PAPER
frontend/pages/5_Auditoria_Ejecucion.py # estado, paridad, coste asumido vs observado, puertas y abstención
src/ml_trading_pipeline/htf_research.py · macro_event_study.py · htf_multiplicity.py · htf_report.py   # H1/H4 + H2 + H3 + macro (FOMC) bajo preregistro bloqueado y multiplicidad acumulada
src/ml_trading_pipeline/forward_engine.py · paper_forward.py   # paper forward SIN órdenes: registro congelado, ledger sellado por fecha, evidencia forward
src/ml_trading_pipeline/paper_protocol.py · paper_promotion.py · paper_mt5.py · paper_health.py · paper_service.py · paper_reports.py · console.py   # servicio PAPER de solo lectura (MT5), salud/Telegram, adendas 1 y 2 (clases de evidencia, puertas P1–P12, cuentas commission-only con atestado encadenado), informes
frontend/pages/6_Paper_Forward.py       # salud del servicio, estado, clases de evidencia, puertas P1–P12, plazos, coste asumido vs observado, integridad del ledger, explorador e informes
docs/  network/ · dashboards/ · ieee/ · ARQUITECTURA.md · SUSTENTACION_SABER_PRO.md
scripts/build_ieee_paper.py            # paper IEEE EN/ES (LaTeX + DOCX) con cifras de la última corrida
```

## Instalación

```powershell
python -m pip install -e ".[all]"
```

Spark necesita Java 8, 11 o 17 (`java -version`). Con Python 3.13, PySpark 3.5 no puede arrancar workers Python en
Windows; el job usa solo la API DataFrame nativa (JVM), así que funciona igual. En Windows no hace falta `winutils`:
los resultados se recogen con `toPandas()`.

## Ejecución

```powershell
# 1. Corrida completa (≈ 20 min con 16 CPUs): EDA, walk-forward, Monte Carlo, escenarios, benchmarks, Spark, BI
python -m ml_trading_pipeline.research --csv data\raw\eurusd.csv --save-model

# Corrida rápida para la demo (benchmarks solo con n=1 y n=max)
python -m ml_trading_pipeline.research --quick --folds 3 --mc-paths 8 --scenario-paths 6

# 2. Dashboard (monitor live + página "Analítica Integrada")
python -m streamlit run frontend\app.py

# 3. Paper IEEE (inglés y español) con las cifras de la última corrida
python scripts\build_ieee_paper.py

# 4. Configuraciones de red regeneradas
python -m ml_trading_pipeline.network docs\network\generated

# 5. Tests (equivalencia serial/paralelo, leakage, VLSM, calibración, métricas, contrato de ejecución, política de activación)
python -m pytest -q

# 6. Validación de edge OOS neta de costes (decide VALIDATED / RESEARCH_ONLY / ABSTAIN; ≈ 5 min con 16 CPUs)
python -m ml_trading_pipeline.edge_research --csv data\raw\eurusd.csv --folds 6

# 7. Datos reales trazables → experimentos pre-registrados → decisión (≈ 16 min con 8 núcleos)
python -m ml_trading_pipeline.data_sources --register-only    # solo hashea/audita data\raw (--only ... re-exporta de MT5)
python -m ml_trading_pipeline.experiments                      # --quick para una prueba de humo

# 8. Rendimiento sobre datos reales: serial vs multiprocessing vs Spark (≈ 10 min por repetición)
python -m ml_trading_pipeline.benchmark_real --repeats 3       # mediana ± σ; --quick (solo n=1 y n=max), --skip-spark
python scripts\build_ieee_paper_v2.py                          # paper EN/ES (.tex/.docx) con la corrida vigente
powershell -ExecutionPolicy Bypass -File scripts\export_paper_pdf.ps1   # → docs\ieee\paper_{es,en}_v2.pdf (requiere Word)

# 9. EDA real y tablas BI (Power BI / Tableau / Streamlit)
python -c "from ml_trading_pipeline.eda_real import run_eda_real as r; import glob; r('docs/figures_real', sorted(glob.glob('reports/experiments/2*'))[-1])"
python -m ml_trading_pipeline.bi_validation

# 10. Command Center (página «Experimentos, datos e infraestructura») y paper v2
python -m streamlit run frontend\app.py
python scripts\build_ieee_paper_v2.py

# 11. Búsqueda de señal: auditoría solo-train → 930 experimentos pre-registrados + Reality Check → reporte/BI/Tableau
python -m ml_trading_pipeline.signal_audit                     # → docs\AUDITORIA_SENAL.md (≈ 1 min)
python -m ml_trading_pipeline.alpha_research --workers 8       # --quick para humo; ≈ 40 min con 8 procesos; abre el holdout solo si algo pasa el desarrollo
python -m ml_trading_pipeline.alpha_report                     # → docs\REPORTE_HIPOTESIS.md, docs\figures_alpha, data\processed\bi\fact_alpha_*.csv
python scripts\build_tableau_workbook.py                       # → docs\dashboards\tableau\EURUSD_Command_Center_Alpha.twb/.twbx

# 12. Auditoría de ejecución y validación PAPER (nunca lee el holdout; cada módulo escribe su docs\AUDITORIA_*.md y su reports\*_LATEST.json)
python -m ml_trading_pipeline.execution_parity_audit           # paridad etiqueta ↔ backtest ↔ paper ↔ motor alpha (≥1000 LONG y ≥1000 SHORT, referencia independiente)
python -m ml_trading_pipeline.cost_audit                       # coste por sesión/volatilidad, modelos fixed/empirical/worst_case, ambigüedad intrabarra (M5)
python -m ml_trading_pipeline.alpha_research --nested-only --keep-sealed --workers 8   # selección de variables anidada por fold (no toca ALPHA_LATEST.json)
python -m ml_trading_pipeline.hypotheses                       # 25 hipótesis económicas pre-registradas (hash antes de ver resultados)
python -m ml_trading_pipeline.signal_audit_v2                  # dirección vs timing vs riesgo, calibración, deciles LONG/SHORT, ablación
python -m ml_trading_pipeline.multiplicity_report              # RC/SPA sobre las 1220 variantes, DSR con nº efectivo de pruebas, sensibilidad de bloque
python -m ml_trading_pipeline.paper_validation                 # puertas VALIDATED PAPER sobre todas las variantes → docs\AUDITORIA_VALIDACION_PAPER.md

# 13. H1/H4 + H2 + macro (FOMC) bajo preregistro bloqueado → multiplicidad acumulada → paper forward (nunca lee el holdout ni envía órdenes)
python -m ml_trading_pipeline.htf_research --run               # 160 variantes H1/H4 + 16 controles + H2 + H3; exige el bloqueo de docs\PREREGISTRO_H1_H4_MACRO.md
python -m ml_trading_pipeline.macro_event_study                # FOMC M1/M2/M3 (calendario en data\external\macro, ver docs\MANIFIESTO_DATOS_MACRO.md)
python -m ml_trading_pipeline.htf_multiplicity                 # RC/SPA acumulados (1 220 + 168), DSR, puertas G1–G11 → docs\RESULTADOS_H1_H4_MACRO.md
python -m ml_trading_pipeline.paper_forward freeze             # (una sola vez, ya hecho) 5 candidatos RESEARCH_ONLY → reports\paper_forward\REGISTRY.json
python -m ml_trading_pipeline.paper_forward amend-protocol     # (una sola vez, antes de recolectar) adenda 1: clases de evidencia y puertas de promoción P1–P12
python -m ml_trading_pipeline.paper_forward amend-protocol --addendum 2 --decided-by "<quién>"   # (una sola vez, ya hecho; decisión humana) adenda 2: cuentas de spread cero con comisión
python -m ml_trading_pipeline.paper_forward attest-costs --recorded-by "<quién>"   # registra COST_ATTESTATION.json en la cadena de hashes (renovar antes de que venza su periodo)
python -m ml_trading_pipeline.paper_forward preflight          # comprobación previa de solo lectura (MT5, cuenta DEMO, EURUSDz, hora/UTC, ledger, protocolo)
python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz   # servicio PAPER (solo lectura de MT5): velas + quotes → ledger sellado por fecha, salud, informes
python -m ml_trading_pipeline.paper_forward health             # latido, alertas activas, integridad del ledger y de los eventos
python -m ml_trading_pipeline.paper_forward report --daily     # informe diario (también --weekly / --final), reproducible desde el ledger
python -m ml_trading_pipeline.paper_forward verify             # registro, deriva de código/protocolo/adenda, convención horaria, sellos y eventos
```

Guía para iniciar, supervisar y detener el PAPER en MetaTrader 5 (alertas, spread cero de la demo, atestado de costes): [`docs/GUIA_OPERATIVA_PAPER_MT5.md`](docs/GUIA_OPERATIVA_PAPER_MT5.md).

La página «Auditoría de ejecución» (`frontend/pages/5_Auditoria_Ejecucion.py`) resume paridad, coste asumido vs observado,
puertas y motivos de abstención. Resultado actual de la validación PAPER: `ABSTAIN` (1 220 variantes, 0 superan las 9 puertas
+ RC/SPA conjunto p = 1,00/0,95 con 36 pruebas efectivas; la paridad de ejecución está aprobada con 0 discrepancias).
El único fallo de implementación hallado fue que el estrés de costes ×1,5/×2 del motor alpha reutilizaba el calendario de
operaciones de ×1 (sesgo ≤ 0,004 R, ya corregido con `exit_by_mult`); no invalida el resultado anterior.

**H1/H4, H2 y macro (FOMC):** resultado `ABSTAIN` (168 pruebas primarias pre-registradas + 16 controles; 0 de 166 filas superan G1–G11; la mejora de H1/H4 frente a M15 es **mecánica**,
el coste en R pesa menos, y no una señal; la volatilidad del FOMC sí es predecible, la dirección no es contestable con ese n). Detalle y cifras en
[`docs/RESULTADOS_H1_H4_MACRO.md`](docs/RESULTADOS_H1_H4_MACRO.md); preregistro en [`docs/PREREGISTRO_H1_H4_MACRO.md`](docs/PREREGISTRO_H1_H4_MACRO.md); auditoría de paridad V2 en
[`docs/AUDITORIA_PARIDAD_V2.md`](docs/AUDITORIA_PARIDAD_V2.md). La evidencia independiente solo puede venir del **paper forward** (velas posteriores al 2026-11-06, candidatos congelados sin
reentrenar, ledger sellado por fecha): [`docs/PAPER_FORWARD_H1_H4.md`](docs/PAPER_FORWARD_H1_H4.md) y la página «Paper Forward» (`frontend/pages/6_Paper_Forward.py`). El holdout sigue sellado y
`--mode real` no se habilita.

La página «Búsqueda de señal» del Command Center (`frontend/pages/4_Busqueda_de_Senal.py`) muestra el resultado de esa corrida:
mientras no haya un experimento `VALIDATED` dice «Sin edge neto validado. El sistema continúa investigando y no abre operaciones.»
y nunca usa verde. Resultado actual: `ABSTAIN` (930 experimentos, 0 superan las puertas del desarrollo, Reality Check p = 0,98).

Cada corrida queda en `reports/runs/<id>/` (`summary.json`, `figures/`, `walkforward/`, `montecarlo/`,
`performance/`, `spark/`, `bi/`). `reports/LATEST.json` apunta a la última corrida completa.

## Hallazgos metodológicos (léelos antes de citar cifras)

1. **`data/raw/eurusd.csv` es H1, no M15** (35 130 velas, 2021-01 → 2026-08). El orquestador lo detecta y anualiza
   el Sharpe con 24 × 252 periodos.
2. **El backtest rf_v001 recorría solo filas-evento** (`data.loc[X_test.index]`). Ahora se simula sobre barras
   contiguas (`simulation.py`).
3. **El Sharpe se anualizaba como M15 sobre datos H1**, lo que lo infla en un factor 2. Ahora la frecuencia se
   infiere del índice (`metrics.infer_periods_per_year`).
4. Con esas correcciones y un walk-forward de 6 folds con embargo, **el edge reportado (Sharpe 3,32) no se
   reproduce**. La calibración B-spline sí lleva el Brier al nivel de la tasa base (≈ 0,20), pero la discriminación
   es débil. La variante optimizada se abstiene cuando la validación no confirma un edge neto de costos.
   Las cifras exactas están en `reports/runs/<id>/summary.json` y en el paper generado.

## Validación de estrategia: efectividad real, no accuracy

`python -m ml_trading_pipeline.edge_research` es la única fuente de verdad para decidir si el sistema puede operar en
paper. Informe completo de causas raíz y cifras: [`docs/DIAGNOSTICO_EFECTIVIDAD.md`](docs/DIAGNOSTICO_EFECTIVIDAD.md).

**Metodología**

1. **Un solo contrato de ejecución** (`execution.py`) para etiquetas, backtest y paper: señal al cierre de *t*, entrada en
   la apertura de *t+1* con `spread/2 + slippage`, SL antes que TP si ambos tocan en la misma barra, salida por tiempo
   (`max_holding_bars`) y comisión round-trip. La etiqueta es positiva ⇔ el PnL **neto** de la operación es > 0.
2. **Walk-forward expansivo con embargo** (≥ `max_holding_bars`). Features, modelo, calibrador, umbral, sesión y
   TP/SL se eligen solo en train/validation; el test no interviene en ninguna elección.
3. **Umbral con el motor neto sobre validation**: percentil × sesión; se acepta solo con trades mínimos, expectativa neta
   > 0, límite inferior bootstrap > 0, PF y DD acotados. Todos los candidatos y su motivo de descarte quedan en
   `threshold_candidates.csv`. Si ninguno cumple el umbral es `+inf` (no hay fallback percentil).
4. **Baselines**: tasa base, logística regularizada, random forest y ensamble; señal primaria sin ML como referencia.
5. **Activación agregada OOS** (`ActivationConfig`): trades mínimos, expectativa neta > 0 con IC bootstrap > 0, PF,
   drawdown, fracción de folds positivos, leave-one-fold-out, expectativa > 0 con costes × 1.5 y PSR. La accuracy no cuenta.

**Estados** (`strategy_state.py`)

| Estado | Efecto |
|---|---|
| `VALIDATED` | Único estado que puede abrir posiciones **paper** (con umbral finito). |
| `RESEARCH_ONLY` | Calcula señales y métricas; no abre posiciones. Es el estado de los artefactos antiguos sin validación. |
| `ABSTAIN` | Umbral `+inf`, sin operaciones, con motivo estructurado visible en `status.json`, logs y dashboard. |

La página **Validación de estrategia** del dashboard muestra estado, motivo exacto, umbral y fecha de congelación,
métricas netas OOS, distribución del PnL, win rate vs equilibrio, costes, desglose por LONG/SHORT/sesión/régimen,
comparación con el baseline y los últimos `NO_TRADE`. No muestra tarjetas verdes salvo en `VALIDATED`.

**Resultado en H1 (corrida `20261108T021303Z`, 6 folds, hora UTC): `ABSTAIN`.** 10 de 1 024 umbrales pasan en validation pero
ninguno se sostiene hasta el último fold; el agregado OOS (61 operaciones) da −0.018 R con IC [−0.27, +0.25], PF 0.96;
ningún modelo supera la tasa base (PR-AUC ≈ prevalencia, Brier skill ≤ 0); la señal primaria sin ML tiene −0.160 R por operación
neta (698 operaciones). La corrida original `20261108T005048Z` (convención de hora `EET`) daba −0.149 R con 0 umbrales
aceptados; ver el diagnóstico.

**Segunda etapa con datos reales M15 y 24 hipótesis pre-registradas (corrida `20261108T015453Z`): decisión B, `ABSTAIN`
con evidencia.** Se evaluaron 15 744 umbrales; ningún experimento supera 0 en el límite inferior de validation (mejor:
−0.106 R); el experimento elegido, evaluado **una vez** en un holdout sellado de 2 216 eventos, se abstiene (umbral `+inf`,
0 operaciones), mientras que la señal primaria sin ML pierde −0.289 R/trade en 606 operaciones (PF 0.61; costes 8 668 USD
sobre un bruto de +345 USD) frente a 0 R de «no operar». Una primera corrida con un error de zona horaria
(`source_timezone="EET"` sobre archivos ya en UTC) quedó marcada como superada; ver la nota en el diagnóstico y use siempre
`data_sources.load_utc()`. Las cifras, hipótesis y limitaciones están en
[`docs/DIAGNOSTICO_EFECTIVIDAD.md`](docs/DIAGNOSTICO_EFECTIVIDAD.md); el valor entregado es la plataforma de validación
reproducible (datos con hash, anti-fuga, registro de experimentos, procesamiento paralelo/Spark medido, dashboards), no una
promesa de rentabilidad.

**Limitaciones**: datos H1 de un solo símbolo (≈ 450 señales por fold de test), spread fijo de 0.8 pips (no hay serie
histórica), análisis por segmento solo exploratorio, y el resultado vale para esta formulación (TP 1.5 ATR, SL 1.0 ATR,
5 barras), no para cualquier estrategia. Un backtest o una corrida no prueban rentabilidad; `--mode real` sigue
bloqueado.

## Live y paper trading (sin órdenes reales)

```powershell
# Servicio continuo: se sincroniza con cada vela cerrada UTC y no termina hasta Ctrl+C
python -m ml_trading_pipeline.live --symbol EURUSD --timeframe H1 --mode paper --artifacts-dir artifacts\model_edge

# Una sola comprobación con datos offline (no necesita MT5)
python -m ml_trading_pipeline.live --symbol EURUSD --timeframe M15 --mode paper --mock --once --runtime-dir runtime\mock_validation
```

La inferencia live solo carga artefactos: no entrena, no optimiza el umbral y valida esquema, orden, dtype y NaN de
las features. `--mode real` lanza `RuntimeError`. El servicio solo abre posiciones paper si el artefacto está en estado
`VALIDATED` con umbral finito. Con umbral `+inf` el estado es `ABSTAIN` (motivo `abstain_threshold_inf`); un artefacto
sin evidencia OOS agregada es `RESEARCH_ONLY` (motivo `research_only_no_validated_edge`). El servicio y el dashboard lo
muestran explícitamente. Las posiciones paper se cierran por SL, TP o **TIME** (`max_holding_bars`), con los mismos
costes que el backtest, y guardan señal, entrada prevista, ejecución y vencimiento.

**Ejecución continua e idempotencia.** Cada vela cerrada se procesa una sola vez: `last_processed_candle` se persiste,
las filas de `signals.csv`/`trades.csv`/`equity.csv` se deduplican por clave y el `trade_id` de apertura es
determinista (símbolo + timeframe + vela + dirección). Si el feed falla, el bucle reintenta con espera exponencial
(máx. 60 s, 20 fallos seguidos antes de abortar). Cada `NO_TRADE` queda en `signals.csv` y en `live.log` con su motivo
(`outside_session`, `max_spread`, `below_threshold`, `abstain_threshold_inf`, `max_drawdown`, `max_daily_loss`, …).

### Política de señal: `validated` frente a `always-on`

| Política | Comportamiento |
|---|---|
| `validated` (por defecto) | Respeta estado y umbral del artefacto. Solo `VALIDATED` con umbral finito abre operaciones. |
| `always-on` | **Solo diagnóstico.** Registra una `diagnostic_signal` (LONG/SHORT) en cada vela pero **nunca abre posiciones**, sea cual sea el estado. Sigue exigiendo `--confirm-forced-paper-signals` por compatibilidad. |

Antes existía un `always-on` que abría operaciones paper forzadas ignorando el umbral; se eliminó porque abrir
operaciones sin edge validado contradice la política de activación (`forced_paper_signals` es siempre `false` en
`status.json`). Los filtros de sesión, spread máximo, volatilidad, drawdown, pérdida diaria y máximo de posiciones siguen
vigentes.

```powershell
python -m ml_trading_pipeline.live --symbol EURUSD --timeframe H1 --mode paper --artifacts-dir artifacts\model_edge `
  --signal-policy always-on --confirm-forced-paper-signals
```

Flags adicionales: `--notify-lifecycle` (alerta al iniciar y ante fallos críticos), `--notify-no-trade` (diagnóstico:
un mensaje por cada `NO_TRADE`, desactivado por defecto) y `--env-file` (por defecto `.env`).

### Alertas por Telegram

Se envía **una alerta al abrir** y **otra al cerrar** cada posición paper (LONG/SHORT, entrada, SL, TP, lotes,
probabilidad/umbral, spread, modelo; resultado, PnL, balance y equity al cierre). No se usan dependencias nuevas:
`notifications.py` habla con la API HTTPS oficial mediante `urllib`.

1. **Crear el bot:** en Telegram abre [@BotFather](https://t.me/BotFather), envía `/newbot`, elige nombre y usuario
   (debe terminar en `bot`) y copia el token que te entrega.
2. **Obtener el chat ID:** envía cualquier mensaje a tu bot (o añádelo a un grupo) y abre en el navegador
   `https://api.telegram.org/bot<TOKEN>/getUpdates`; el valor está en `message.chat.id` (los grupos suelen ser
   negativos). Alternativa: escribe a [@userinfobot](https://t.me/userinfobot). No pegues el token en chats ni issues.
3. **Configurar solo en tu sesión** (PowerShell; nada se guarda en el repositorio):

```powershell
$env:TELEGRAM_BOT_TOKEN="..."
$env:TELEGRAM_CHAT_ID="..."
$env:TELEGRAM_ENABLED="true"
python -m ml_trading_pipeline.live --symbol EURUSD --timeframe H1 --mode paper --artifacts-dir artifacts\model_v2
```

También puedes copiar `.env.example` a `.env` (ignorado por Git) y completar las variables; las variables de entorno
reales tienen prioridad. `TELEGRAM_ENABLED=false` desactiva el canal aunque haya credenciales.

Garantías: sin credenciales el sistema sigue funcionando y registra una advertencia segura una sola vez; un fallo HTTP
nunca detiene ni revierte el ciclo (el mensaje queda pendiente y se reintenta hasta 5 veces); cada evento tiene una
clave determinística (`OPEN:<trade_id>`, `CLOSE:<trade_id>`) guardada en `runtime/notifications.json`, por lo que un
reinicio no repite alertas. El token y el chat ID nunca se escriben en logs, CSV, JSON ni dashboard. El token viaja en
la URL de la API de Telegram, así que redáctalo si compartes capturas de red; si se filtra, revócalo con `/revoke`.

### Dashboard (terminal de monitoreo)

```powershell
python -m streamlit run frontend\app.py
```

Tema *warm charcoal* (`.streamlit/config.toml` + `frontend/ui_theme.py`): esmeralda solo para ganancias/LONG/estado
saludable, coral para pérdidas/SHORT/alertas, ámbar para PAPER y advertencias. Muestra estado LIVE/OFFLINE (latido de
`runtime/status.json`), política de señal, umbral `+inf`, posición abierta, última señal, estado de Telegram (sin
valores sensibles), equity/balance/drawdown, velas con marcadores y tablas. La actualización automática se controla
(y se desactiva) desde la barra lateral. `ML_TRADING_RUNTIME_DIR` permite apuntar a otro directorio runtime.

> Repositorio de investigación. Todo es **paper trading**: no existe ejecución real. No es asesoría de inversión ni
> garantiza rentabilidad.

