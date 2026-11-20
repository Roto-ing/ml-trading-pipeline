# Resultados H1/H4 + H2 + macro (FOMC): validación acumulada y estado

> Generado por `python -m ml_trading_pipeline.htf_multiplicity` (corrida `20261109T011802Z`) a partir de la corrida H1/H4 `20261109T001437Z` y del estudio FOMC `20261109T002638Z`. Preregistro `htf-prereg-v1` (hash de la cuadrícula `482eae2ccd8dd02f`, `docs/PREREGISTRO_H1_H4_MACRO.md`, bloqueado **antes** de calcular ningún resultado). **Holdout sellado: 0 filas leídas** (`HOLDOUT_LOOKS_BEFORE = 1`: ya no es evidencia independiente).

## Decisión: **ABSTAIN**

Ninguna variante nueva supera las 11 puertas; todas las hipótesis autorizadas se ejecutaron y se reportan. No se promueve ninguna variante, no se habilita `--mode real`, no se envían órdenes y no se promete rentabilidad.

### En una página

* **Cobertura.** Se ejecutaron las **168 pruebas primarias** pre-registradas (160 H1/H4 + 4 H2 + 4 macro) y 16 controles aleatorios. De las 160 variantes H1/H4, **128** operaron en la ventana OOS (las 32 `BIAS_*` no operan: ninguna hora/día alcanzó |t| ≥ 2) y **94** tuvieron ≥ 100 operaciones (G1). Las demás se reportan como «sin potencia», no se descartan.
* **Puertas.** **0 de 166** filas superan G1–G9; **0** superan G1–G11. La que más puertas supera (**8 de 11**) es `H4|MOM32_rev|h16_tp99_sl2|F1.1` (n = 77, expectativa 0.259 R) y falla: G1, G9, G10.
* **Único LCB95 > 0 entre las variantes con ≥ 100 operaciones:** `H4|MOM32_rev|h16_tp99_sl2|F0.9`. Con 94 variantes de ≥ 100 operaciones y un IC95 % bilateral se esperan ≈ 2.4 por azar solo (cota si fueran independientes); la cuota de su mejor fold es 0.506 (G6 exige ≤ 0.5) y la sensibilidad al bloque (§5) da LCB ≤ 0 con bloques de 1, 5 operaciones.
* **Multiplicidad.** Con las 1220 variantes previas, la búsqueda acumulada es de **1388** pruebas (402 con operaciones; número efectivo ≈ 52 por ratio de participación, 150 por clústeres). **White RC p = 1.000, Hansen SPA p = 0.957** (solo la familia nueva: 0.999 / 0.778). El mejor DSR con el número efectivo de pruebas es 0.00862 (la puerta exige ≥ 0.90).
* **¿H1/H4 mejora la expectativa neta frente a M15?** Sí en el neto, **no en el bruto**: la mediana de la expectativa neta de las variantes con ≥ 100 operaciones pasa de -0.204 R (reglas M15) a -0.0916 R (H1) y -0.0521 R (H4); el coste en R cae a 0.0788 (H1) y 0.0482 (H4) frente a 0.25 en M15 (SL 1 ATR), mientras que el R bruto (sin costes) mediano es 0.00245 (H1) y -0.00519 (H4): la mejora es **mecánica (el coste pesa menos)**, no una señal.
* **¿La macro aporta señal?** La **volatilidad** programada sí se comporta como se espera (`M2`: rango de la hora del comunicado ×5.1 vs controles, p = 1.5e-08, n = 26 FOMC); la compresión previa (`M1`) es débil (0.95, p = 0.033, IC95 % de la mediana log -0.33 … 0.04: incluye 0 y no sobrevive a 4 pruebas). **Dirección:** `M3` (n = 13 operaciones en confirmación) no muestra expectativa neta > 0 ni en continuación (-0.131 R) ni en reversión (-0.279 R); con 26 eventos y sin consenso la pregunta direccional **no es contestable con potencia**.
* **Paper forward:** 5 candidatos congelados en `RESEARCH_ONLY` el 2026-11-09 01:11 UTC (registro `7e1fe85da15f…`); la evidencia son solo velas de fechas posteriores al 2026-11-06 (apertura > `2026-11-06 23:45 UTC`) y sin reentrenar. Al generar este documento **no hay velas forward en el ledger: 0 operaciones forward** (la evidencia inicial exige ≥ 100 por candidato). Ver `docs/PAPER_FORWARD_H1_H4.md`.

## 1. Qué es y qué no es evidencia

* La **ventana de confirmación** (2024-06-10 → 2026-01-20) fue vista de forma agregada por las búsquedas M15 previas (etapa 3, anidada, hipótesis económicas) y el H1 heredado (`eurusd.csv`) se consultó en las etapas 1–2: sirve para **descartar**, no para validar de forma definitiva. Solo cuentan como evidencia independiente (1) barras posteriores a `2026-11-06` (paper forward) o (2) un bloque temporal completamente nuevo que no se haya consultado en ninguna etapa de diseño.
* Todo el pipeline (barras H1/H4, señales, tablas de sesgo, modelo H2, umbrales) se construye solo con barras de **desarrollo**; las tablas de sesgo y el modelo H2 se ajustan con el descubrimiento; la confirmación se mide una vez.
* El coste del contrato (0.8 pip + 7 USD/lote = 1.5 pip; ×1.5 = 2.25; ×2 = 3.0) **no se ha cambiado** para que ninguna variante pase, y es una suposición (la demo da spread 0 salvo en el rollover): el paper forward registrará el coste observado.

## 2. H1 y H4: 160 variantes pre-registradas

| tf | variantes | con_operaciones | ge100_operaciones | media>0 | LCB95>0 | esperadas_LCB>0_por_azar | x1.5>0 | PF>=1.10 | folds+>=3 | mediana_R_neto | mediana_R_bruto_mid | mediana_coste_R | mejor_R_neto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 80 | 64 | 56 | 2 | 0 | 1.4 | 1 | 0 | 1 | -0.0916 | 0.00245 | 0.0788 | 0.0219 |
| H4 | 80 | 64 | 38 | 9 | 1 | 0.95 | 7 | 2 | 1 | -0.0521 | -0.00519 | 0.0482 | 0.146 |

`esperadas_LCB>0_por_azar` = 0.025 × variantes con ≥ 100 operaciones (cota superior si las pruebas fueran independientes; no lo son, así que el número real de falsos positivos es mayor en varianza pero similar en media). Observado: H1 0 y H4 1: **compatible con el azar**.

**Por regla** (variantes con ≥ 100 operaciones OOS; R neto por operación y R bruto = neto + coste):

| tf | rule | variantes | mediana_R_neto | mejor_R_neto | mediana_R_bruto_mid | mediana_coste_R |
|---|---|---|---|---|---|---|
| H1 | ASIAN_cont | 4 | -0.135 | -0.117 | -0.0449 | 0.0899 |
| H1 | ASIAN_fade | 4 | -0.159 | -0.0578 | -0.0587 | 0.09 |
| H1 | MOM16_mom | 8 | -0.146 | 0.00716 | -0.0443 | 0.0781 |
| H1 | MOM16_rev | 8 | -0.0533 | -0.0295 | 0.0194 | 0.078 |
| H1 | MOM32_mom | 8 | -0.122 | -0.018 | -0.0377 | 0.0787 |
| H1 | MOM32_rev | 8 | -0.066 | -0.00209 | 0.0325 | 0.0776 |
| H1 | RNGEXP1.5_fade | 8 | -0.0554 | 0.0219 | 0.0223 | 0.0782 |
| H1 | RNGEXP2_fade | 8 | -0.0994 | -0.000155 | -0.0206 | 0.0772 |
| H4 | ASIAN_cont | 3 | -0.0467 | 0.0412 | 0.0108 | 0.0576 |
| H4 | ASIAN_fade | 3 | -0.00897 | 0.0732 | 0.0481 | 0.0571 |
| H4 | MOM16_mom | 6 | -0.057 | 0.0253 | -0.0189 | 0.0477 |
| H4 | MOM16_rev | 6 | -0.0379 | 0.0399 | 0.0135 | 0.0477 |
| H4 | MOM32_mom | 6 | -0.00608 | 0.00638 | 0.03 | 0.0479 |
| H4 | MOM32_rev | 6 | -0.0862 | 0.146 | -0.0341 | 0.0478 |
| H4 | RNGEXP1.5_fade | 5 | -0.0913 | -0.063 | -0.0353 | 0.0487 |
| H4 | RNGEXP2_fade | 3 | -0.0932 | -0.0314 | -0.0379 | 0.0553 |

**Las diez variantes con más expectativa neta entre las de ≥ 100 operaciones (informativo; ninguna se promueve):**

| variant | n | mean_r | ci_lo | pf | pos_folds | best_fold_share | mean_r_x1_5 | gross_r_mid | cost_r | mean_r_gap_aware | gates_passed_of_11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 0.0109 | 1.31 | 4 | 0.506 | 0.13 | 0.175 | 0.0289 | 0.145 | 8 |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | -0.118 | 1.15 | 2 | 1.25 | 0.0604 | 0.102 | 0.029 | 0.0607 | 6 |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | -0.103 | 1.09 | 2 | 1.61 | 0.0285 | 0.07 | 0.0288 | 0.0412 | 5 |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | -0.127 | 1.08 | 2 | 1.41 | 0.0129 | 0.0688 | 0.0289 | 0.0313 | 5 |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | -0.224 | 1.05 | 2 | 4.06 | 0.0174 | 0.0583 | 0.0289 | 0.0294 | 5 |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | -0.253 | 1.04 | 2 | 1.49 | 0.0132 | 0.0536 | 0.0283 | 0.0253 | 4 |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | -0.132 | 1.04 | 2 | 2.01 | 0.0102 | 0.0787 | 0.0568 | 0.0215 | 4 |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | -0.224 | 1.03 | 1 | 3.81 | 0.0305 | 0.0679 | 0.0481 | 0.0161 | 4 |
| H1¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 442 | 0.00716 | -0.113 | 1.01 | 3 | 3.17 | -0.0298 | 0.064 | 0.0569 | 0.00348 | 4 |
| H4¦MOM32_mom¦h32_tp2_sl1¦F1.1 | 157 | 0.00638 | -0.187 | 1.01 | 2 | 6.27 | -0.0236 | 0.0545 | 0.0481 | 0.00275 | 4 |

`mean_r_gap_aware` descuenta el *gap-through-stop* (el contrato rellena el SL en el precio del stop aunque la barra abra más allá: optimista; se mide, no se corrige el contrato). La diferencia es pequeña en todas.

## 3. ¿Mejora H1/H4 la expectativa neta frente a M15?

| familia | temporalidad | variantes_ge100 | mediana_R_neto | media>0 | LCB95>0 | x1.5>0 | mejor_R_neto |
|---|---|---|---|---|---|---|---|
| etapa 3 (ML, familias fijas) | M15 | 18 | -0.149 | 0 | 0 | 0 | -0.0235 |
| selección anidada (ML) | M15 | 3 | -0.0502 | 0 | 0 | 0 | -0.0235 |
| hipótesis económicas (reglas) | M15 | 48 | -0.204 | 1 | 0 | 0 | 0.00508 |
| H1 pre-registrado (reglas) | H1 | 56 | -0.0916 | 2 | 0 | 1 | 0.0219 |
| H4 pre-registrado (reglas) | H4 | 38 | -0.0521 | 9 | 1 | 7 | 0.146 |

Coste de ida y vuelta en R con SL = 1 ATR por temporalidad (misma tabla de `AUDITORIA_VALIDACION_PAPER.md`):

| timeframe | bars | median_stop_pips_SL1ATR | cost_r_median | cost_r_p90 | breakeven_win_rate_1to1 |
|---|---|---|---|---|---|
| M15 (ATR 56) | 99999 | 5.95 | 0.252 | 0.364 | 0.626 |
| H1 (ATR 14) | 35130 | 12.6 | 0.119 | 0.173 | 0.56 |
| H4 (ATR 14) | 9080 | 25.6 | 0.0585 | 0.0822 | 0.529 |

* La expectativa neta mediana mejora porque el denominador (el stop en pips) crece: el coste de 1.5 pip pesa 0.25 R en M15 (SL 1 ATR), 0.0788 R en H1 y 0.0482 R en H4 con las barreras de la cuadrícula.
* El **R bruto** mediano (neto + coste) es ≈ 0 en ambas (0.00245 y -0.00519): no hay una señal direccional que sobreviva al coste mejorado; reducir el coste lleva el neto desde claramente negativo a casi cero, no a positivo.
* Variantes con media neta > 0 entre las de ≥ 100 operaciones: M15 reglas 1/48; H1 2/56; H4 9/38. Con LCB95 > 0: 0, 0 y 1. La comparación es **descriptiva** (reglas, barreras y número de variantes distintos), no un experimento pareado.

## 4. Puertas G1–G11 sobre las 166 filas evaluadas (160 H1/H4 + 4 H2 + 2 `M3`)

| gate | variantes_que_la_superan | de |
|---|---|---|
| G1 ≥ 100 operaciones | 96 | 166 |
| G2 expectativa > 0 | 32 | 166 |
| G3 LCB95 > 0 | 4 | 166 |
| G4 PF ≥ 1.10 | 16 | 166 |
| G5 ≥ 3/4 folds + | 17 | 166 |
| G6 ningún fold > 50 % | 1 | 166 |
| G7 ×1.5 > 0 | 27 | 166 |
| G8 DD ≤ 15 % | 39 | 166 |
| G9 PSR ≥ .95 y DSR ≥ .90 | 0 | 166 |
| G10 RC y SPA ≤ 0.10 | 0 | 166 |
| G11 paridad | 166 | 166 |

G10 usa el Reality Check y el SPA **acumulados** (la familia nueva con las 1 220 variantes previas): la puerta más conservadora. G11 es la paridad exacta del contrato de ejecución (auditoría V2 sobre el contrato M15, 0 discrepancias); H1/H4 usan el mismo kernel (`compute_outcomes`) pero no pasaron por esa auditoría de 11.98 M comparaciones (ver §11). Complemento: el motor del paper forward (`forward_engine`, que es el que producirá la evidencia independiente) reproduce **operación por operación** el batch de investigación de 5 candidatos × 3 multiplicadores de coste sobre barras de desarrollo (`tests/test_paper_forward.py::test_forward_engine_equals_the_research_batch_trade_by_trade_on_development_bars`); eso no sustituye a G11 en este documento, solo acota el riesgo de divergencia entre investigación y forward.

**Las diez filas que más puertas superan** (con cualquier número de operaciones; las de < 100 operaciones pueden «superar» varias por pura casualidad de muestras pequeñas, por eso existe G1):

| variant | n | mean_r | ci_lo | pf | pos_folds | best_fold_share | mean_r_x1_5 | psr | dsr_n_eff | gates_passed_of_11 | puertas_que_fallan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H4¦MOM32_rev¦h16_tp99_sl2¦F1.1 | 77 | 0.259 | 0.000817 | 1.58 | 4 | 0.338 | 0.248 | 0.963 | 0.0087 | 8 | G1, G9, G10 |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 0.0109 | 1.31 | 4 | 0.506 | 0.13 | 0.94 | 0.00862 | 8 | G6, G9, G10 |
| H4¦MOM32_rev¦h32_tp99_sl2¦F1.1 | 54 | 0.392 | 0.107 | 1.78 | 4 | 0.577 | 0.381 | 0.97 | 0.00805 | 7 | G1, G6, G9, G10 |
| H4¦MOM16_rev¦h16_tp99_sl2¦F1.1 | 79 | 0.244 | 0.0217 | 1.57 | 3 | 0.708 | 0.233 | 0.963 | 0.00899 | 7 | G1, G6, G9, G10 |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F1.1 | 48 | 0.233 | -0.085 | 1.51 | 3 | 0.717 | 0.222 | 0.896 | 0.00273 | 6 | G1, G3, G6, G9, G10 |
| H4¦MOM16_rev¦h32_tp99_sl2¦F1.1 | 59 | 0.205 | -0.0937 | 1.35 | 3 | 1.01 | 0.194 | 0.833 | 0.00144 | 6 | G1, G3, G6, G9, G10 |
| H4¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 98 | 0.183 | -0.0552 | 1.3 | 3 | 0.789 | 0.171 | 0.859 | 0.00204 | 6 | G1, G3, G6, G9, G10 |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F0.9 | 78 | 0.167 | -0.11 | 1.32 | 3 | 0.568 | 0.154 | 0.852 | 0.00189 | 6 | G1, G3, G6, G9, G10 |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 47 | 0.161 | -0.0624 | 1.32 | 3 | 0.685 | 0.15 | 0.8 | 0.000889 | 6 | G1, G3, G6, G9, G10 |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | 39 | 0.159 | -0.129 | 1.3 | 3 | 0.536 | 0.149 | 0.754 | 0.000498 | 6 | G1, G3, G6, G9, G10 |


## 5. Multiplicidad: Reality Check, SPA, número efectivo de pruebas y DSR

| conjunto | estrategias | días OOS | RC p | SPA p | mejor media diaria (R/día) | t del mejor |
|---|---|---|---|---|---|---|
| familia nueva (H1/H4 + H2 + M3) | 132 | 506 | 0.9985 | 0.7776 | 0.04184 | 1.947 |
| familia nueva, bloque 5 d | 132 | 506 | 0.998 | 0.8951 | 0.04184 | 1.789 |
| familia nueva, bloque 20 d | 132 | 506 | 0.996 | 0.6154 | 0.04184 | 2.131 |
| familia nueva, bloque 40 d | 132 | 506 | 0.994 | 0.3886 | 0.04184 | 2.356 |
| **acumulada (1 220 previas + nueva)** | 402 | 506 | 1 | 0.9565 | 0.04184 | 1.947 |
| acumulada, bloque 5 d | 402 | 506 | 1 | 0.992 | 0.04184 | 1.789 |
| acumulada, bloque 20 d | 402 | 506 | 1 | 0.8302 | 0.04184 | 2.131 |
| acumulada, bloque 40 d | 402 | 506 | 0.998 | 0.6034 | 0.04184 | 2.356 |
| nueva, costes ×1.5 | 130 | 506 | 1 | 0.7892 | 0.04066 | 1.892 |
| acumulada, costes ×1.5 (experimentos + nueva) | 350 | 506 | 1 | 0.9451 | 0.04066 | 1.892 |

* **Número efectivo de pruebas:** la matriz diaria acumulada tiene 1384 columnas (1388 pruebas contadas; 4 no tienen columna porque no generan operaciones: las pruebas de volatilidad `M1`/`M2` no son estrategias y las variantes H2 sin umbral aceptado no operan), 402 con operaciones, **52.0** efectivas por ratio de participación y 150 por clústeres (|ρ| > 0.5); familia nueva 132 con operaciones y 21.3 efectivas. DSR con n bruto = 1388 y con n efectivo (las dos columnas, para que ninguna conclusión dependa de cuál se elija):

| variant | n_trades | oos_days | daily_sharpe | mean_r_per_day | psr_vs_0 | dsr_n=1388 | dsr_n_eff=52 | trials_sr_std |
|---|---|---|---|---|---|---|---|---|
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 506 | 0.0632 | 0.0504 | 0.94 | 1.37e-05 | 0.00862 | 0.0699 |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 506 | 0.0289 | 0.0181 | 0.75 | 8.79e-07 | 0.00111 | 0.0699 |
| H2¦H1¦h32 | 235 | 506 | 0.0274 | 0.0292 | 0.737 | 9.03e-07 | 0.00108 | 0.0699 |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 506 | 0.0188 | 0.0142 | 0.666 | 4.54e-07 | 0.000627 | 0.0699 |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 506 | 0.0173 | 0.00969 | 0.654 | 3.66e-07 | 0.000547 | 0.0699 |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 506 | 0.012 | 0.0151 | 0.607 | 2.51e-07 | 0.000398 | 0.0699 |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 506 | 0.0086 | 0.00686 | 0.578 | 1.37e-07 | 0.000273 | 0.0699 |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 506 | 0.00841 | 0.00544 | 0.576 | 1.45e-07 | 0.00028 | 0.0699 |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 506 | 0.00716 | 0.00606 | 0.564 | 1.65e-07 | 0.000287 | 0.0699 |
| H1¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 442 | 506 | 0.00425 | 0.00625 | 0.538 | 1.15e-07 | 0.000224 | 0.0699 |

**Sensibilidad del IC95 % por bloques** (media de bloque en operaciones; 1 = remuestreo independiente) para las mejores variantes y las elegidas por descubrimiento:

| variant | n_trades | mean_r | mean_block_trades | ci95_lo | ci95_hi | lcb_positive |
|---|---|---|---|---|---|---|
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 1 | -0.0485 | 0.36 | False |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 5 | -0.0148 | 0.322 | False |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 10 | 0.0028 | 0.318 | True |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 20 | 0.0165 | 0.31 | True |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 40 | 0.0259 | 0.294 | True |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | 175 | 0.146 | 80 | 0.0393 | 0.265 | True |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | 1 | -0.139 | 0.303 | False |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | 5 | -0.108 | 0.281 | False |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | 10 | -0.106 | 0.258 | False |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | 20 | -0.0871 | 0.234 | False |
| H4¦ASIAN_fade¦h16_tp99_sl2¦F0.9 | 125 | 0.0732 | 40 | -0.0725 | 0.22 | False |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | 1 | -0.167 | 0.255 | False |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | 5 | -0.123 | 0.218 | False |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | 10 | -0.106 | 0.202 | False |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | 20 | -0.0918 | 0.185 | False |
| H4¦ASIAN_cont¦h16_tp99_sl2¦F0.9 | 119 | 0.0412 | 40 | -0.0698 | 0.164 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 1 | -0.132 | 0.231 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 5 | -0.141 | 0.232 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 10 | -0.123 | 0.218 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 20 | -0.105 | 0.209 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 40 | -0.0939 | 0.187 | False |
| H4¦MOM16_rev¦h16_tp99_sl2¦F0.9 | 180 | 0.0399 | 80 | -0.0779 | 0.167 | False |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | 1 | -0.261 | 0.333 | False |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | 5 | -0.223 | 0.299 | False |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | 10 | -0.221 | 0.293 | False |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | 20 | -0.211 | 0.282 | False |
| H4¦MOM16_rev¦h32_tp99_sl2¦F0.9 | 118 | 0.0294 | 40 | -0.191 | 0.25 | False |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | 1 | -0.244 | 0.299 | False |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | 5 | -0.267 | 0.311 | False |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | 10 | -0.271 | 0.303 | False |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | 20 | -0.238 | 0.273 | False |
| H4¦MOM16_mom¦h32_tp99_sl2¦F0.9 | 109 | 0.0253 | 40 | -0.188 | 0.234 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 1 | -0.133 | 0.184 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 5 | -0.131 | 0.17 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 10 | -0.136 | 0.177 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 20 | -0.133 | 0.168 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 40 | -0.114 | 0.162 | False |
| H1¦RNGEXP1.5_fade¦h32_tp99_sl2¦F0.9 | 349 | 0.0219 | 80 | -0.098 | 0.136 | False |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | 1 | -0.194 | 0.254 | False |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | 5 | -0.233 | 0.269 | False |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | 10 | -0.233 | 0.262 | False |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | 20 | -0.221 | 0.252 | False |
| H4¦MOM16_mom¦h32_tp2_sl1¦F1.1 | 155 | 0.0198 | 40 | -0.199 | 0.234 | False |
| H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 45 | 0.174 | 1 | -0.224 | 0.569 | False |
| H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 45 | 0.174 | 5 | -0.133 | 0.503 | False |
| H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 45 | 0.174 | 10 | -0.0772 | 0.463 | False |
| H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 45 | 0.174 | 20 | -0.0481 | 0.416 | False |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | 39 | 0.159 | 1 | -0.326 | 0.75 | False |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | 39 | 0.159 | 5 | -0.158 | 0.549 | False |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | 39 | 0.159 | 10 | -0.164 | 0.509 | False |

Solo se muestran bloques ≤ n/2 (un bloque del tamaño de la muestra no es interpretable; el CSV `block_size_sensitivity.csv` los conserva). Un resultado que solo es significativo con ciertos tamaños de bloque no es evidencia: depende de un supuesto de dependencia que no se puede verificar con ≈ 100–200 operaciones.

## 6. Controles aleatorios (`RANDOM_p5`, 16)

| variant | n | mean_r | ci_lo | pf | pos_folds | mean_r_x1_5 | gates_passed | passes_G1_to_G8 |
|---|---|---|---|---|---|---|---|---|
| H1¦RANDOM_p5¦h16_tp1.5_sl1¦F0.9 | 281 | -0.0509 | -0.199 | 0.919 | 1 | -0.0958 | 1 | False |
| H1¦RANDOM_p5¦h16_tp1.5_sl1¦F1.1 | 127 | 0.11 | -0.021 | 1.2 | 2 | 0.0648 | 5 | False |
| H1¦RANDOM_p5¦h16_tp99_sl2¦F0.9 | 224 | -0.00819 | -0.175 | 0.982 | 1 | -0.0339 | 1 | False |
| H1¦RANDOM_p5¦h16_tp99_sl2¦F1.1 | 107 | -0.00932 | -0.165 | 0.978 | 3 | -0.0332 | 3 | False |
| H1¦RANDOM_p5¦h32_tp2_sl1¦F0.9 | 275 | -0.0164 | -0.184 | 0.976 | 2 | -0.0612 | 1 | False |
| H1¦RANDOM_p5¦h32_tp2_sl1¦F1.1 | 125 | 0.134 | -0.033 | 1.21 | 3 | 0.0888 | 6 | False |
| H1¦RANDOM_p5¦h32_tp99_sl2¦F0.9 | 190 | 0.0769 | -0.17 | 1.13 | 3 | 0.053 | 5 | False |
| H1¦RANDOM_p5¦h32_tp99_sl2¦F1.1 | 93 | 0.047 | -0.194 | 1.09 | 3 | 0.0254 | 4 | False |
| H4¦RANDOM_p5¦h16_tp1.5_sl1¦F0.9 | 61 | -0.0573 | -0.346 | 0.909 | 2 | -0.0778 | 1 | False |
| H4¦RANDOM_p5¦h16_tp1.5_sl1¦F1.1 | 20 | 0.338 | -0.157 | 1.73 | 4 | 0.32 | 6 | False |
| H4¦RANDOM_p5¦h16_tp99_sl2¦F0.9 | 53 | -0.173 | -0.514 | 0.71 | 1 | -0.185 | 1 | False |
| H4¦RANDOM_p5¦h16_tp99_sl2¦F1.1 | 17 | -0.108 | -0.453 | 0.794 | 2 | -0.119 | 1 | False |
| H4¦RANDOM_p5¦h32_tp2_sl1¦F0.9 | 60 | 0.00886 | -0.296 | 1.01 | 3 | -0.0117 | 3 | False |
| H4¦RANDOM_p5¦h32_tp2_sl1¦F1.1 | 20 | 0.313 | -0.284 | 1.55 | 3 | 0.295 | 6 | False |
| H4¦RANDOM_p5¦h32_tp99_sl2¦F0.9 | 44 | -0.123 | -0.534 | 0.827 | 1 | -0.134 | 1 | False |
| H4¦RANDOM_p5¦h32_tp99_sl2¦F1.1 | 16 | 0.00344 | -0.456 | 1.01 | 2 | -0.00679 | 2 | False |

**0 de 16** controles superan G1–G8 (si alguno pasara, el canal —calendario, filtros, costes— tendría un defecto y el análisis se detendría). Varios controles con pocas operaciones tienen medias positivas grandes (p. ej. n = 17–20): es el ruido esperable de muestras pequeñas y ilustra por qué G1/G3 son necesarias.

## 7. H2 — dirección a 16–32 barras (modelo logístico, umbral elegido solo con validation)

| variante | umbral_congelado | aceptada_en_validation | AUC_diagnóstico | n_conf | R_neto | LCB95 | R_x1_5 | deriva_LONG | deriva_SHORT | lado_aleatorio | p_lado_aleatorio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H2¦H1¦h16 | 0.54 | True | 0.506 | 470 | -0.0465 | -0.144 | -0.073 | -0.0234 | -0.141 | -0.0828 | 0.209 |
| H2¦H1¦h32 | 0.56 | True | 0.505 | 235 | 0.0628 | -0.165 | 0.0343 | 0.0184 | -0.154 | -0.0706 | 0.0555 |
| H2¦H4¦h16 | — | False | 0.511 | — | — | — | — | — | — | — | — |
| H2¦H4¦h32 | — | False | 0.574 | — | — | — | — | — | — | — | — |

Las variantes aceptadas en validation: `H2|H1|h16` (θ = 0.54): R neto -0.046, por debajo de operar siempre LONG (-0.023), LCB95 -0.144, p frente al lado aleatorio 0.21; `H2|H1|h32` (θ = 0.56): R neto +0.063, por encima de operar siempre LONG (+0.018), LCB95 -0.165, p frente al lado aleatorio 0.06. Ninguna tiene LCB95 > 0 ni se distingue con claridad del lado aleatorio (con 2 aceptadas y 168 pruebas primarias, p ≈ 0.05 no es evidencia); el AUC es solo diagnóstico (no decide). Las variantes H4 no tuvieron ningún umbral aceptado en validation (sin operaciones de decisión).

## 8. H3 — el filtro de volatilidad como filtro, no como alfa

| tf | pairs | mean_delta_net_r_per_trade | mean_delta_gross_r_mid | mean_delta_cost_r | pairs_net_improved | mean_trades_F0 | mean_trades_F1 | mean_daily_delta_r | daily_delta_ci95_lo | daily_delta_ci95_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 40 | 0.0176 | 0.00647 | -0.0111 | 19 | 569 | 284 | 0.067 | 0.0431 | 0.0927 |
| H4 | 40 | 0.0182 | 0.0124 | -0.00582 | 18 | 172 | 72.4 | 0.012 | -0.00204 | 0.0251 |

Efecto pareado F1 (ratio ≥ 1.1) − F0 (ratio ≥ 0.9) sobre las mismas reglas × barreras. H1: Δ neto +0.0176 R/operación = +0.0065 bruto +0.0111 por menor coste; mejora el neto en 19/40 pares; F1 opera 284 vs 569 operaciones; Δ diario +0.067 R/día [+0.043, +0.093] | H4: Δ neto +0.0182 R/operación = +0.0124 bruto +0.0058 por menor coste; mejora el neto en 18/40 pares; F1 opera 72 vs 172 operaciones; Δ diario +0.012 R/día [-0.002, +0.025]. El neto por operación mejora solo décimas de centésima de R y **en menos de la mitad de los pares**: sin efecto consistente. La diferencia diaria sumada es positiva sobre todo porque F1 opera la mitad y casi todas las variantes tienen expectativa por operación negativa (menos operaciones perdedoras ⇒ menos pérdida): no es evidencia de alfa. (Es una comparación pareada, no una de las pruebas primarias.)

## 9. Macro — eventos FOMC programados (ruta de eventos programados; la ruta de sorpresa está desactivada)

* Calendario: `data/external/macro/economic_calendar_first_release.csv` (hora oficial del comunicado, 14:00 ET → UTC con cambio horario, `available_at` = `release_time` + 1 min). **26 eventos** de desarrollo (< 30 ⇒ **todo exploratorio**) y 140 controles (miércoles a las 14:00 ET sin evento a ±1 día). Sin consenso ni primera publicación verificada: **no se inventa consenso**.

| prueba | ventana_h | eventos | razón mediana vs controles | IC95% log-mediana | Wilcoxon p (unilateral) | sensibilidad: control local p |
|---|---|---|---|---|---|---|
| M1_compresion_previa | [-4.0, 0.0] | 26 | 0.95 | -0.33 … 0.04 | 0.0334 | 0.0553 |
| M2_expansion_en_el_anuncio | [0.0, 1.0] | 26 | 5.11 | 1.50 … 1.81 | 1.49e-08 | 1.49e-08 |

* **Alineación horaria (diagnóstico A2):** la ventana de 1 h más volátil empieza en el offset 2 barras (tolerancia ±2); el pico por barra está en el offset 2 (≈ 7.4× los controles) = la rueda de prensa de las 14:30 ET; la barra previa al comunicado vale 1.23× y la del comunicado salta a 5.5×: **el calendario está bien alineado** (un error de horario de verano desplazaría ±4 barras). El diagnóstico pasa en el límite de la tolerancia (offset 2), como cabía esperar si la rueda de prensa es la barra más volátil.
* **Placebos preregistrados (±2 h):** `−3 h` razón 0.75 (p = 0.97) → limpio; `+2 h` razón 2.02 (p = 1.2e-05) → **el placebo +2 h NO es limpio** (lo preregistrado era «sin efecto»): la volatilidad posterior al comunicado decae gradualmente (razón por barra: 4.7× a +1 h, 3.8× a +1 h 30, 2.2× a +2 h, 1.6× a +2 h 45) sin un nuevo salto, así que una ventana posterior no es un placebo válido (persistencia de la volatilidad); se informa como incumplimiento de la expectativa preregistrada, no se reinterpreta como éxito. La evidencia de alineación viene del perfil por barra (el salto empieza en la barra 0), no de este placebo.

**`M3`** (decisión en `release_time + 60 min`, lado = signo de `Close_{+60 min} − Close_{0}`, contrato único M15 con barrera h16 / SL 2 ATR sin TP; exploratorio, G1 imposible):

| test | decisions_in_dev | signals_exec_ok | disc_n | disc_mean_r | conf_n | conf_mean_r | conf_ci_lo | conf_ci_hi | conf_mean_r_x1_5 | conf_mean_r_x2 | all_dev_n | all_dev_mean_r | all_dev_ci_lo | all_dev_ci_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3_cont | 26 | 25 | 12 | 0.0673 | 13 | -0.131 | -0.341 | 0.131 | -0.175 | -0.218 | 25 | -0.0361 | -0.293 | 0.217 |
| M3_fade | 26 | 25 | 12 | -0.297 | 13 | -0.279 | -0.696 | 0.13 | -0.32 | -0.362 | 25 | -0.287 | -0.56 | -0.0234 |

Sobre las 25 operaciones de todo el desarrollo: `M3_cont` -0.036 R (IC95 % -0.29 … +0.22) y `M3_fade` -0.287 R (IC95 % -0.56 … -0.02). La diferencia entre ambas (≈ 0.25 R) sugeriría una continuación bruta de ≈ +0.13 R por operación que los costes anulan, pero con n = 25 el IC es amplio: no es una conclusión. **Ninguna** variante es utilizable (n = 13 en confirmación; G1 exige 100).

## 10. Candidatos congelados para paper forward

Ninguna variante supera las puertas, así que ninguna es `VALIDATED`. Para empezar a acumular evidencia **independiente** se congelan (sin reentrenar) candidatos en estado `RESEARCH_ONLY` (no abren operaciones reales): los elegidos por la regla pre-registrada de descubrimiento (uno por temporalidad), la variante con el único LCB95 > 0 de la confirmación (marcada **post hoc**: se eligió tras ver resultados) y los modelos H2 con umbral aceptado. La regla de elección, el registro con hashes y el protocolo diario están en `docs/PAPER_FORWARD_H1_H4.md`; la evidencia forward nunca se mezcla con desarrollo ni holdout.

Elegidas por la regla pre-registrada de descubrimiento (una por temporalidad):

| temporalidad | variante | n_desc | R_desc | n_conf | R_conf | LCB95_conf | R_conf_x1.5 |
|---|---|---|---|---|---|---|---|
| H1 | H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | 39 | 0.141 | 45 | 0.174 | -0.0742 | 0.152 |
| H4 | H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | 32 | 0.287 | 39 | 0.159 | -0.129 | 0.149 |


**Registro congelado** (`reports/paper_forward/REGISTRY.json`, sha256 `7e1fe85da15f3085c0ea5267765b899c093df386899482d3b233247ae6e68a70`; congelado 2026-11-09 01:11:02 UTC con el ledger vacío): estado global `ABSTAIN`; las cifras «conf» son de investigación (ventana de confirmación **no independiente**) y se guardan solo como referencia.

| candidato | rol | post_hoc | estado | n_conf_investigación | R_conf_investigación | LCB95_conf |
|---|---|---|---|---|---|---|
| H1¦ASIAN_cont¦h16_tp99_sl2¦F1.1 | discovery_pick | False | RESEARCH_ONLY | 45 | 0.174 | -0.0742 |
| H4¦ASIAN_cont¦h32_tp99_sl2¦F1.1 | discovery_pick | False | RESEARCH_ONLY | 39 | 0.159 | -0.129 |
| H4¦MOM32_rev¦h16_tp99_sl2¦F0.9 | post_hoc_confirmation_lcb_positive | True | RESEARCH_ONLY | 175 | 0.146 | 0.0109 |
| H2¦H1¦h16 | h2_accepted_in_validation | False | RESEARCH_ONLY | 470 | -0.0465 | — |
| H2¦H1¦h32 | h2_accepted_in_validation | False | RESEARCH_ONLY | 235 | 0.0628 | — |

Con 5 candidatos, el paper forward informa también el LCB al 99 %; cualquier promoción exige decisión humana y un registro nuevo (`docs/PAPER_FORWARD_H1_H4.md` §6).

## 11. Fallos encontrados, resultados invalidados y límites

**Fallos reales encontrados y corregidos en esta tarea** (detalle en `docs/AUDITORIA_PARIDAD_V2.md`): (1) `pending_orders.evaluate_quote`/`live._process_pending` podían registrar como entrada de `t+1` un fill de `t+2` (con ventana de tolerancia ≥ 900 s), moviendo la expiración TIME una vela; ahora se calcula la vela efectivamente ejecutada y se cancela con `quote_in_later_candle`; (2) `ForexBacktester` operaba con ratio de volatilidad NaN mientras el motor alpha lo excluía (afecta solo a las 154 primeras barras; no cambia resultados previos); (3) la hora nominal de expiración difiere de la barra real de salida cuando el horizonte cruza un cierre de mercado (documentado; la salida TIME cuenta velas, igual en todos los motores); (4) el tope `max_lot_size` hace que R ≠ PnL/riesgo planeado con equity alta (cualquier cifra en USD debe salir de `ForexBacktester`).
**Resultados invalidados o debilitados:** (a) cualquier afirmación de «paridad exacta» que se apoyara solo en V1 (no cubría ×1.5/×2 contra la referencia ni secuencias con lotes y equity); (b) la cifra Sharpe 3.32 del artículo inicial sigue invalidada (backtest solo sobre filas de eventos y anualización M15 sobre datos H1): nada de esta etapa la rehabilita; (c) la pista «H2: AUC 0.52–0.53 con exceso del decil LONG sobre la deriva» no se confirma como edge en la prueba pre-registrada H1/H4 (no distinguible del lado aleatorio/deriva); (d) la palanca «subir la temporalidad» de la etapa 4 se confirma como **mecánica** (el coste en R baja) y **no** como fuente de expectativa positiva.
**Límites declarados de antemano:** confirmación no independiente; SL rellenado en el precio del stop aunque haya gap (optimista, medido en `mean_r_gap_aware`); la regla de contigüidad elimina ≈ 0.9 % (H1) y ≈ 3.3 % (H4) de las señales; las barras H4 parciales (≈ 6.8 %) no emiten señal; coste = suposición hasta medirlo en forward; sesiones en UTC constante (el horario de verano mueve ±1 h la apertura de Londres); la paridad exacta se auditó sobre el contrato M15 (11.98 M comparaciones): H1/H4 usan el mismo kernel y se cubren con pruebas unitarias, no con esa auditoría; el sistema live actual opera sobre M15, así que para H1/H4 en forward se usa `paper_forward` con su propio agregador de barras (sin órdenes reales).
**Enmiendas post-bloqueo (todas antes de ver las cifras afectadas, sin tocar reglas ni cuadrícula):** A1 (diagnóstico de tablas de sesgo vacías) y A2 (detalles del estudio de eventos y diagnóstico de alineación). La suite de pruebas ejecutó el estudio macro sobre datos reales dos veces antes de A2 (solo comprobó determinismo y ausencia de holdout).
**Brecha de reproducibilidad (cerrada):** el hash de `htf_research.py` anotado en el bloqueo (`de72cd2057b6…`) no coincide con el del módulo que produjo la corrida (`06c546c34474…`): el módulo se editó después de bloquear (sin cambiar la cuadrícula ni las reglas). Para que la corrida no dependa de la confianza en ese cambio, `tests/test_htf_research.py::test_full_rerun_reproduces_the_stored_research_artifacts_byte_for_byte` repite la corrida completa bajo el preregistro bloqueado y exige **bytes idénticos** en los diez artefactos guardados.

## 12. Qué cambiaría la decisión y qué necesito de ti

* **Evidencia nueva e independiente:** ≥ 100 operaciones forward de una variante congelada, expectativa neta > 0, IC95 % por bloques con límite inferior > 0, positiva con costes ×1.5 y sin divergencia significativa entre investigación, backtest y live. Ritmo de los candidatos (operaciones de confirmación ÷ 1.61 años; solo una referencia): `H1|ASIAN_cont|h16_tp99_sl2|F1.1` ≈ 28/año (≈ 3.6 años por 100); `H4|ASIAN_cont|h32_tp99_sl2|F1.1` ≈ 24/año (≈ 4.1 años por 100); `H4|MOM32_rev|h16_tp99_sl2|F0.9` ≈ 109/año (≈ 0.9 años por 100); `H2|H1|h16` ≈ 291/año (≈ 0.3 años por 100); `H2|H1|h32` ≈ 146/año (≈ 0.7 años por 100); juntar 100 operaciones forward tomaría de ≈ 4 meses a ≈ 4.1 años según el candidato (más el calentamiento), así que se mantiene `ABSTAIN` y la evidencia se acumula pasivamente.
* **Datos que desbloquearían más potencia (requieren tu permiso/clave):** (1) clave de FRED/ALFRED y confirmación de que sus términos permiten uso en ML; (2) una cadena de contacto para BLS o descargas manuales del calendario (NFP/IPC) — no uso tu correo sin permiso; (3) una API licenciada de calendario con consenso y primera publicación; (4) exportar de MT5 un bloque H1/H4 anterior a 2021 que **no** se haya consultado nunca (sería el único «bloque temporal completamente nuevo» disponible sin esperar al forward).
* **No se abre el holdout** (ya tuvo una consulta previa): solo se reutilizaría por decisión explícita tuya y no como evidencia independiente.

## 13. Reproducir

```bash
python -m ml_trading_pipeline.htf_research --run          # H1/H4/H2/H3 bajo el preregistro bloqueado
python -m ml_trading_pipeline.macro_event_study          # FOMC M1/M2/M3
python -m ml_trading_pipeline.htf_multiplicity           # RC/SPA acumulados, DSR, puertas y este documento
python -m ml_trading_pipeline.paper_forward verify       # registro congelado, deriva de código, convención horaria y sellos del ledger forward
python -m pytest tests/test_htf_research.py tests/test_macro_event_study.py tests/test_htf_multiplicity.py tests/test_paper_forward.py -q
```
