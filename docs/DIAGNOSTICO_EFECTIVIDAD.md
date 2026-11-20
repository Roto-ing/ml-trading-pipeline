# Diagnóstico de efectividad — `ml_trading_pipeline` (EUR/USD)

**Decisión: opción B — «ABSTENERSE CON EVIDENCIA» (estado `ABSTAIN`).** No existe evidencia fuera de muestra (OOS), neta de
costes y repetida entre folds que justifique abrir operaciones: ni con los datos H1 originales (secciones 1–6) ni con los
**datos reales M15 + contexto USD** y 24 experimentos pre-registrados (sección 0). Este documento explica por qué, con cifras
reproducibles, y qué se cambió para que el sistema deje de fabricar apariencia de edge.

---

## 00. Tercera etapa: auditoría de señal y búsqueda pre-registrada ampliada (corrida `20261108T040409Z`)

Se agotó el plan de investigación antes de aceptar la abstención (detalle en [`AUDITORIA_SENAL.md`](AUDITORIA_SENAL.md) y
[`REPORTE_HIPOTESIS.md`](REPORTE_HIPOTESIS.md)):

* **Auditoría solo-train** (23,941 velas, 140 variables causales): el mayor |IC| contra la dirección (R_long − R_short) es 0.039
  frente a un nulo p95 de 0.052 (p = 0.46, permutación por bloques del máximo). Los IC altos contra el R neto de un solo lado
  (≈ 0.39) son mecánicos (ATR alto ⇒ coste fijo más pequeño en R), no dirección. Solo la familia `session` sobrevive a la ablación.
  Drift severo (PSI > 0.25) en 17 variables.
* **Búsqueda**: 930 experimentos (30 barreras: horizontes 3–24 velas, TP/SL 1–2 y stops de 2 ATR; 7 objetivos; reglas, logreg, HGB,
  ExtraTrees, ensamble; 3 conjuntos de variables) y 200,880 candidatos umbral×sesión×puerta-de-coste, con folds purgados y
  calibración/umbral solo en validation. Una entrada aleatoria pierde ≈ 0.25 R (SL 1 ATR) o ≈ 0.12 R (SL 2 ATR).
* **Resultado**: 0 `VALIDATED_DEV`; ninguno de los 18 experimentos con ≥ 100 operaciones OOS tiene expectativa > 0 (mejor −0.024 R,
  IC95 [−0.26, 0.22]); White Reality Check p = 0.981, Hansen SPA p = 0.923. **Estado `ABSTAIN`; el holdout sellado no se abrió**.
* **No evaluado**: hipótesis macro (el módulo `macro.py` con unión as-of hacia atrás está probado, pero no hay calendario con consenso
  descargado) y más de ≈ 4 años de M15 (el terminal limita a 100,000 barras).

---

## 0. Segunda etapa: datos reales M15, hipótesis pre-registradas y holdout sellado

Reproducción completa (Windows, PowerShell):

```powershell
python -m ml_trading_pipeline.data_sources --register-only   # manifiesto SHA-256 + auditoría UTC/duplicados/gaps
python -m ml_trading_pipeline.experiments                    # 24 experimentos, holdout sellado, registro append-only
```

Corrida de referencia: `reports/experiments/20261108T015453Z` (≈ 17 min, 8 núcleos). Registro histórico
`reports/experiments/registry.jsonl` (append-only); resumen en `reports/EXPERIMENTS_LATEST.json`.

> **Corrección de zona horaria (importante).** Una primera corrida (`20261108T012306Z`, sigue en el registro como
> *superada*) cargó los archivos de `data/raw` con el valor por defecto `source_timezone="EET"` de
> `OHLCVDataLoader.load_mt5_csv`, que desplazaba todas las velas 2–3 h antes de lo real: esos archivos ya están en UTC (la
> apertura semanal es 22:00 en invierno y 21:00 en verano; con el desplazamiento aparecía a las 20:00 / 18:00). Se detectó al
> revisar el mapa de calor por hora y día del EDA. Ahora todo se carga con `data_sources.load_utc()`, hay una prueba de
> regresión (`test_loaded_manifest_files_keep_true_utc_weekly_open`) y el hash de configuración incluye `load_utc-v2`. Las cifras de este
> documento son las de la corrida corregida; la superada elegía otro experimento y terminaba en `RESEARCH_ONLY`
> (−0.268 R/trade en 35 trades del holdout): la conclusión cualitativa (sin ventaja neta) no cambió.

### 0.1 Datos (todos reales y trazables)
EUR/USD M15 (99 999 velas, 2022-11 → 2026-11), GBP/USD M15, USD/JPY M15, DXY M15 y EUR/USD M5/H1, exportados de MetaTrader 5
con `copy_rates_range` y registrados en `data/raw/MANIFEST.json` (SHA-256, filas, rango, fuente, nota de licencia, semántica
del timestamp, rezago de disponibilidad, auditoría). Panel de procesamiento: 335 711 registros, 22.4 MB, **0 filas
sintéticas**. La auditoría confirma UTC por la hora de apertura semanal (cambia con el horario de verano de Nueva York), sin
duplicados ni OHLC inválidas. El `spread` del export es siempre 0 y no sirve como coste: se mantiene el contrato fijo
(0.8 pip + comisión + slippage).

### 0.2 Hipótesis (fijadas antes de ver resultados)
`H0` el sistema debe abstenerse (no hay edge neto) · `H1` horizonte 3/5/8/12 velas · `H2` TP:SL 1:1, 1.5:1, 2:1 (stops
ATR) · `H3` el contexto USD cruzado (DXY, GBP/USD, USD/JPY; retornos 1/4/16, vol z, corr 96, relativo) mejora la
discriminación. Rejilla completa = 4 × 3 × 2 = **24 experimentos**; modelos: tasa base, logreg regularizada, RF.

### 0.3 Protocolo
Partición temporal: **desarrollo** (primer 80 % de las velas) y **holdout final** (último 20 %, 2026-01-20 → 2026-11-06,
2 216 eventos) separados por un embargo de `max_holding_bars`. Cada experimento ejecuta 4 folds expansivos con embargo
**solo dentro de desarrollo**; modelo, calibrador, umbral y sesión se eligen con *validation* de cada fold. El
experimento se elige con evidencia de *validation* únicamente (nº de folds con umbral aceptado y mejor límite inferior
bootstrap); las métricas de *test* del desarrollo son informativas. El modelo elegido se reentrena de forma determinista
(`reproduced_exactly = True`) y se evalúa **una sola vez** en el holdout con umbral y sesión congelados. `VALIDATED`
exige criterios agregados del desarrollo **y** confirmación en el holdout; un holdout favorable nunca rescata un desarrollo
que se abstuvo.

### 0.4 Resultados

| Medida | Valor |
|---|---|
| Umbrales evaluados (validation, 24 exp.) | **15 744** |
| Experimentos con ≥ 1 fold de 4 con umbral aceptado | 11 de 24 (nunca más de 1 fold por experimento) |
| Mejor límite inferior en validation (R, media de folds) | **−0.106** (`M15_h12_tp1_sl1_base`); ninguno ≥ 0 |
| Estado del desarrollo del elegido | `ABSTAIN` (en el último fold la validación no halló umbral con LCB > 0 → `+inf`) |
| DSR / PSR(0) del desarrollo (656 pruebas de selección) | ≈ 0 / 0.037 |
| Señal primaria sin ML, test de desarrollo (24 experimentos) | **negativa en los 24** (−0.24 a −0.28 R/trade) |

**Holdout sellado (una sola evaluación)** — todo neto de spread, comisión y slippage:

| Población | Trades | Expectativa (R/trade) | IC 90 % | PF | PnL neto (USD) | Costes (USD) |
|---|---|---|---|---|---|---|
| **No operar** | 0 | 0 | — | — | 0 | 0 |
| **Estrategia desplegada** (`base_rate`, umbral `+inf`) | 0 | 0 (se abstiene) | — | — | 0 | 0 |
| Señal primaria sin ML (referencia, no operada) | 606 | **−0.289** | [−0.359, −0.220] | 0.61 | −8 322 | 8 668 |

Calidad probabilística en holdout: PR-AUC 0.434 = prevalencia 0.434 (el modelo desplegado es la tasa base); Brier skill 0.
La señal primaria bruta gana 345 USD en 606 operaciones y los costes suman 8 668 USD: **los costes por sí solos convierten un
resultado bruto ≈ 0 en −0.29 R/trade**. Añadir contexto cruzado (H3) no mejoró la validation (mejor LCB `cross` −0.109 frente a
−0.106 `base`; 7 de 12 experimentos `cross` y 4 de 12 `base` tuvieron un fold con umbral aceptado, sin diferencia
significativa en expectativa). Los cuatro experimentos con expectativa puntual positiva en el test del desarrollo
(p. ej. `h5_tp2_sl1_base`: +0.88 R en 10 trades; `h3_tp2_sl1_cross`: +0.29 R en 2 trades) son muestras diminutas, rechazadas por la compuerta
(mín. de trades y LCB), exactamente el tipo de falso positivo que el protocolo existe para descartar.

**Lectura honesta.** (i) H0 no se rechaza. (ii) Hay cero evidencia de que horizonte, relación TP:SL o contexto USD cree una
ventaja neta. (iii) El problema está en la entrada (señal primaria ≈ 0 bruto) y en el coste fijo, no en el filtro. (iv) El
resultado se repitió con otra frecuencia (M15 frente a H1), otro volumen (≈ 100 k velas frente a ≈ 35 k) y 24 formulaciones: la
conclusión es estable. **Decisión: no operar, ni en paper.** El sistema vale por la plataforma de validación, no por una promesa
de rentabilidad.

### 0.4b Limitaciones específicas de esta etapa
Un solo activo operado (EUR/USD) y ≈ 4 años de M15; spread fijo; **no se incorporaron datos macro/calendario/tasas** (exigirían
descargas externas con licencia que no se hicieron sin aprobación; ver sección 6); con 24 hipótesis y 15 744 umbrales cualquier
positivo aislado sería esperable por azar, no una prueba de edge; la estrategia desplegada no opera en el holdout, así que su
rendimiento neto es exactamente 0 y la evidencia contra la señal primaria (606 operaciones) es la que sustenta la conclusión.
Las secciones 1–6 describen la etapa H1: esa corrida usó la convención histórica `EET` del cargador (ver nota de zona horaria);
se repitió con `--source-timezone UTC` y el estado sigue siendo `ABSTAIN` (ver sección 4.1).

---

## 1. Punto de partida (run `20261106T142221Z`, 3 folds)

| | Baseline RF | Optimizado |
|---|---|---|
| Accuracy | 63.06 % | 71.89 % |
| Balanced accuracy / MCC | 53.16 % / 0.065 | 50 % / 0 |
| Operaciones | 94 | **0** |
| Retorno acumulado / PF / Sharpe | −18.62 % / 0.637 / −1.17 | 0 / 0 / 0 |
| Umbral aceptado | `False` en los 3 folds (fallback usado) | +inf |

La accuracy del optimizado (71.9 %) es la de un clasificador que **siempre dice «no»** con una tasa positiva ≈ 27.9 %:
precision = recall = F1 = 0. No es una mejora; es abstención con accuracy alta.

## 2. Causas raíz (con evidencia)

### 2.1 Las etiquetas no representaban lo que se opera
- Etiquetas: TP-primero, **brutas** (sin spread/comisión/slippage), entrada en el cierre de la barra de señal.
- Backtest: entrada en `next_open`, costes incluidos, salida adicional por `max_holding_bars`.
- Paper live: entrada con la cotización actual, **sin** salida por tiempo.

Tres contratos distintos para la misma operación. Auditoría de etiquetas (5 560 eventos; `summary.json → label_audit`):

| Medida | Valor |
|---|---|
| Tasa positiva etiqueta antigua (TP bruto primero) | 27.8 % |
| Tasa positiva con contrato neto | 39.0 % |
| Eventos cuya etiqueta cambia | **12.3 %** (11.7 % negativo→positivo neto; 0.5 % positivo→negativo neto) |
| Pips medios por evento: bruto → neto | −0.61 → **−2.06** |
| Coste ida y vuelta | 1.5 pips (0.8 spread + 0.7 comisión) |
| Stop mediano | 12.8 pips → coste mediano = **0.117 R** |
| Win rate de equilibrio TP/SL (1.5:1) | 40.0 % bruto → **44.7 % neto** |

Consecuencias: el modelo se entrenaba para predecir un evento (TP bruto) que no es el que se paga; el umbral se
calibraba contra una tasa base inexistente; y ninguna métrica de clasificación decía nada del P&L.

### 2.2 La señal primaria pierde dinero por sí sola, también en neto
La señal primaria (régimen de tendencia, sin ML) con la sesión por defecto 12–16 UTC y el contrato unificado, sobre las
ventanas de test de los 6 folds (`oos_trades_primary_no_ml.csv`, **solo referencia, no se opera**):

| 508 operaciones | Valor |
|---|---|
| Win rate | 39.6 % (equilibrio 44.7 %) |
| Expectativa neta | **−0.149 R / operación** |
| Profit factor | 0.72 |
| PnL neto | −7 214 USD (de los cuales 5 815 son costes) |
| LONG / SHORT | −0.162 R / −0.136 R (ambos negativos) |
| Folds con expectativa neta > 0 | **0 de 6** (−0.23, −0.03, −0.19, −0.19, −0.10, −0.10 R) |

La pérdida es sistemática y simétrica: no es un problema de un lado, una hora ni un fold. Con un win rate 5 puntos por
debajo del equilibrio, un meta-modelo tendría que ganar mucha discriminación solo para llegar a cero.

### 2.3 El meta-modelo no discrimina (calidad probabilística)
Media de los 6 folds de test (`fold_table.csv`):

| Modelo | PR-AUC | Prevalencia | Brier skill vs tasa base | ECE | Log-loss |
|---|---|---|---|---|---|
| base_rate | 0.3840 | 0.3840 | −0.0017 | 0.013 | 0.666 |
| logreg (C=0.05) | 0.3823 | 0.3840 | −0.0089 | 0.067 | 0.670 |
| RF (baseline) | 0.3830 | 0.3840 | −0.0026 | 0.059 | 0.667 |
| Ensamble (optimizado) | 0.3831 | 0.3840 | −0.0031 | 0.020 | 0.667 |

PR-AUC ≈ prevalencia y Brier skill ≤ 0 en **todos** los modelos: ningún modelo supera de forma consistente a predecir la
tasa base. El ablation por familia de features (`ablation_by_family.csv`) tampoco muestra una familia con efecto estable:
los deltas de PR-AUC en test cambian de signo entre folds (p. ej. quitar `volume`: +0.021, −0.016, −0.006…), es decir,
ruido de muestra, no señal. El 83–85 % de las barras no tiene lado primario y solo se ejecutarían ≈ 450 señales por fold.

### 2.4 La selección de umbral no encuentra candidatos creíbles
Sobre validation se evaluaron 1 024 candidatos (`threshold_candidates.csv`): hasta 80 por modelo y fold (20 percentiles × 4
sesiones). Quedan 4 por fold para `base_rate` y casi todos los folds del ensamble porque sus probabilidades calibradas son
prácticamente constantes (los percentiles colapsan en un solo umbral): otra señal de que el modelo no discrimina.

| | |
|---|---|
| Candidatos con ≥ 30 operaciones | 869 |
| …con expectativa neta puntual > 0 | 58 (6.7 %) |
| …con **límite inferior bootstrap (IC 80 %) > 0** | **0** |
| Aceptados | **0** |

Los mejores candidatos por fold (p. ej. RF fold 3: 37 operaciones, win 54 %, +0.16 R, PF 1.45) tienen LCB < 0
(−0.04) y apenas 37 operaciones: son el máximo de cientos de candidatos ruidosos, precisamente lo que el control por
LCB evita aceptar. Con 1 024 pruebas de selección, el DSR no es calculable porque no hay trades OOS que evaluar.

### 2.5 Filtros y embudo (no son la causa, pero explican el volumen)
Sobre las ≈ 450 señales primarias por fold, **67–79 % quedan fuera de 12–16 UTC** y el resto cae bajo el umbral. Los
filtros de spread, volatilidad y riesgo no bloquean casi nada en backtest (spread fijo del contrato; no hay serie
histórica de spread). Los filtros **no se eliminaron**.

### 2.6 Paper live distinto al backtest
`PaperTradingEngine` no tenía salida por tiempo y entraba con la cotización actual. Una posición podía quedar abierta
sin expirar y el resultado no era comparable con el backtest. Además el modo `always-on` abría operaciones forzadas
percentilizadas, sin edge. Ambos puntos se corrigieron (sección 3).

## 3. Qué se cambió

1. **Contrato de ejecución único** (`execution.py`): señal al cierre de t, entrada en la apertura de t+1 con
   `spread/2 + slippage`, SL antes que TP si ambos tocan en la misma barra, salida por tiempo (`max_holding_bars`),
   comisión round-trip en pips. Lo usan etiquetas (Python y Spark), backtest y paper.
2. **Etiquetas netas**: positiva ⇔ `net_pips > 0` con las mismas convenciones de coste; probado para LONG y SHORT.
3. **`PaperTradingEngine`**: guarda `signal_time`, `entry_time` (previsto), `execution_time`, `entry_raw`, vencimiento
   (`expiry_time`), cuenta barras mantenidas y cierra por TP/SL/TIME con los mismos costes; idempotente por `trade_id` y
   por vela. Tests de equivalencia backtest↔paper (misma entrada, salida, resultado, PnL y barras) con 4 semillas, con y
   sin slippage, incluidos los límites de riesgo.
4. **Umbral solo en validation, con el motor neto** (`thresholding.py`): percentil × sesión; acepta solo con trades
   mínimos, expectativa neta > 0, **LCB bootstrap > 0**, PF y DD acotados; guarda todos los candidatos con su motivo de
   descarte; congela en el último timestamp de validation. **Sin fallback percentil**: si nadie cumple → `+inf`.
5. **Política de tres estados** (`strategy_state.py`): `VALIDATED` (única que puede abrir posiciones paper),
   `RESEARCH_ONLY`, `ABSTAIN`. `always-on` pasó a ser *solo diagnóstico*: registra `diagnostic_signal` pero nunca abre
   posiciones.
6. **Activación por evidencia OOS agregada** (`strategy_validation.evaluate_activation`): ≥ 100 trades OOS,
   expectativa > 0 con LCB (IC 90 %) > 0, PF ≥ 1.15, DD ≤ 15 %, ≥ 3 folds con trades, ≥ 60 % de folds positivos, leave-one-fold-out > 0,
   expectativa > 0 con costes × 1.5, PSR(0) ≥ 0.90; reporta también DSR. La accuracy no interviene.
7. **Baselines y ablación** (`walkforward.py`, `edge_research.py`): tasa base, logreg regularizada, RF, ensamble;
   `auto` elige por score de validation con preferencia por el modelo más simple.
8. **Dashboard** nueva página «Validación de estrategia» (estado, motivo exacto, umbral y fecha de congelación,
   métricas netas OOS, PnL por operación, win rate vs equilibrio, costes, desglose por LONG/SHORT/sesión/régimen,
   comparación con baseline, motivos NO_TRADE recientes) sin tarjetas verdes si no hay `VALIDATED`.

## 4. Antes / después (OOS agregado)

| Versión | Folds | Trades | Retorno | PF | Expectativa neta | Estado |
|---|---|---|---|---|---|---|
| ANTES · baseline (RF, fallback p75, etiquetas brutas) | 3 | 94 | **−18.62 %** | 0.64 | −25.99 USD/op | operaba sin edge |
| ANTES · optimizado (abstenía, accuracy 71.9 %) | 3 | 0 | 0 | 0 | 0 | abstención sin diagnóstico |
| DESPUÉS · base_rate / logreg / RF / ensamble / auto | 6 | 0 | 0 % | — | — | **ABSTAIN** (0 umbrales aceptados) |
| *Referencia: señal primaria sin ML (no operada)* | 6 | 508 | −7 214 USD (suma de PnL de ventanas de test) | 0.72 | −0.149 R | descartada |

«Después» no mejora el retorno: lo deja en cero porque **no hay edge que operar**, y lo dice de forma explícita en
vez de seguir perdiendo (−18.6 %) con un umbral de reserva. No se declara mejora de rentabilidad.

Sensibilidad a costes (1×/1.5×/2×): sin operaciones OOS no hay expectativa que estresar; la señal primaria ya es negativa
a 1×, por lo que empeora con 1.5× y 2×. Tampoco se alteraron los costes ni se relajaron los límites de riesgo.

### 4.1 Reejecución H1 con la zona horaria corregida (`reports/edge/20261108T021303Z`)

Las secciones 1–4 describen la corrida `20261108T005048Z`, que cargó `data/raw/eurusd.csv` con la convención histórica `EET`
(desplazaba las velas 2–3 h; ver la nota de la sección 0). Se repitió con
`python -m ml_trading_pipeline.edge_research --csv data\\raw\\eurusd.csv --folds 6 --source-timezone UTC`:

| | EET (corrida original) | UTC (corregida) |
|---|---|---|
| Estado | `ABSTAIN` | `ABSTAIN` |
| Umbrales aceptados en validation | 0 de 1 024 | 10 de 1 024 (ninguno sostenido: el último fold termina en `+inf`) |
| Trades OOS de la estrategia (agregado de folds) | 0 | 61: −0.018 R/trade, IC 90 % [−0.27, +0.25], PF 0.96, PSR(0) 0.45, costes 829 USD |
| Señal primaria sin ML (referencia) | 508 trades, −0.149 R, PF 0.72 | 698 trades, −0.160 R, PF 0.74, win 38.5 % |
| PR-AUC media de los modelos / prevalencia | ≈ prevalencia | 0.386–0.387 / 0.385; Brier skill ≤ 0 |

Con la hora corregida aparece un puñado de umbrales aceptados en validation, pero en test el agregado (61 operaciones) es
indistinguible de cero y falla 8 de las 10 compuertas (trades mínimos, expectativa > 0, LCB > 0, PF ≥ 1.15, folds positivos,
leave-one-fold-out, costes ×1.5, PSR). Es la firma de la selección sobre ruido (con 1 024 pruebas, ≈ 10 aciertos se esperan por azar),
y por eso la política no activa. Las cifras por fold, segmento y modelo de las secciones 2.2–2.5 cambian en el detalle, no en la conclusión.

## 5. Limitaciones

- Datos H1 de un único símbolo y ≈ 5.4 años: ≈ 5.4 mil eventos tras CUSUM; ≈ 450 por fold de test. Potencia limitada para
  detectar edges pequeños (< 0.1 R).
- No hay serie histórica de spread: se usa 0.8 pips fijos (costes realistas para EUR/USD en horas líquidas, pero
  optimistas fuera de ellas; el efecto de un spread peor solo empeora los resultados).
- La búsqueda de umbrales/sesiones es un espacio de hasta 80 candidatos por modelo y fold (1 024 en total); se controla
  con LCB bootstrap y se reporta el número de pruebas, pero el DSR solo es informativo cuando hay operaciones.
- Los análisis por segmento (hora, ATR, régimen, tendencia H4/D1) son **exploratorios**: sirven para formular hipótesis y no
  para elegir parámetros sobre el test. Ningún segmento tiene expectativa neta positiva en la señal primaria
  (el menos malo: ATR/ratio 1.1–1.4, −0.03 R con 132 operaciones — no significativo).
- Un resultado ABSTAIN en esta configuración (TP 1.5 ATR / SL 1.0 ATR / 5 barras / CUSUM) **no prueba** que no exista edge
  en otra formulación; prueba que no hay evidencia para operar esta.

## 6. Qué haría falta para volver a activar (`VALIDATED`)

No cambiar umbrales ni costes. Hay que cambiar la hipótesis y volver a validarla con la misma disciplina: más historia
(otros pares, datos M15/M5 con spread real), una señal primaria con expectativa bruta positiva *antes* de costes
(hoy −0.61 pips/evento), y repetir `edge_research` hasta que el criterio de activación se cumpla de forma repetida entre
folds y con costes × 1.5. Mientras no ocurra, el sistema debe permanecer en `ABSTAIN`.
