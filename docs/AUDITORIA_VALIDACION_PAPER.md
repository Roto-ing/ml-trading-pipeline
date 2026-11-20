# Validación PAPER — puertas aplicadas a todas las variantes

> Generado por `python -m ml_trading_pipeline.paper_validation` (corrida `20261108T062220Z`). Holdout sellado: no se abrió.

## Decisión: **ABSTAIN**

ninguna variante supera todas las puertas OOS del desarrollo; el holdout sigue sellado. Variantes evaluadas: 1220; mejor número de puertas superadas por una variante: 5 de 9 por variante (+ RC/SPA conjunto p = 1.000/0.953, nº efectivo de pruebas 36.2, paridad APROBADA).

## 1. Cuántas variantes superan cada puerta

| gate | variants_passing | of |
|---|---|---|
| G1_trades>=100 | 69 | 1220 |
| G2_expectancy>0 | 58 | 1220 |
| G3_lcb95>0 | 4 | 1220 |
| G4_pf>=1.10 | 46 | 1220 |
| G5_pos_folds>=3of4 | 0 | 1220 |
| G6_no_fold>50% | 0 | 1220 |
| G7_x1.5>0 | 41 | 1220 |
| G8_dd<=15% | 1143 | 1220 |
| G9_psr>=.95&dsr>=.90 | 0 | 1220 |
| G10_rc_spa | 0 | 1220 |
| G11_parity | 1220 | 1220 |


## 2. Las diez variantes con ≥ 100 operaciones que más puertas superan (informativo; ninguna se promueve)

| variant | n | mean_r | ci_lo | pf | pos_folds | mean_r_x1_5 | gates_passed |
|---|---|---|---|---|---|---|---|
| hypotheses:H4_k16_q0.99_conv¦h16_tp2_sl2 | 117 | 0.00508 | -0.183 | 1.01 | 2 | -0.105 | 2 |
| hypotheses:H3_min12_fade¦h16_tp2_sl2 | 182 | -0.00343 | -0.143 | 0.993 | 1 | -0.0806 | 2 |
| hypotheses:H3_min0_fade¦h16_tp2_sl2 | 186 | -0.00646 | -0.13 | 0.986 | 1 | -0.0835 | 2 |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.0502 | -0.222 | 0.897 | 0 | -0.116 | 2 |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.0531 | -0.143 | 0.728 | 0 | -0.116 | 2 |
| etapa3_familias_fijas:h16_tp3_sl2¦clf-et¦core | 113 | -0.109 | -0.267 | 0.735 | 0 | -0.177 | 2 |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.0235 | -0.259 | 0.965 | 0 | -0.103 | 1 |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.0235 | -0.259 | 0.965 | 0 | -0.096 | 1 |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.0494 | -0.152 | 0.903 | 0 | -0.0887 | 1 |
| hypotheses:H2_z3.5_cont¦h16_tp2_sl2 | 476 | -0.0891 | -0.196 | 0.829 | 1 | -0.146 | 1 |


Las variantes con menos de 100 operaciones pueden «superar» hasta 5 puertas por pura casualidad de muestras de 1–4 operaciones (expectativa enorme, IC degenerado, folds = 1). Se muestran solo como advertencia de por qué G1 existe; **no** son candidatas:

| variant | n | mean_r | ci_lo | pf | pos_folds | mean_r_x1_5 | gates_passed |
|---|---|---|---|---|---|---|---|
| etapa3_familias_fijas:h8_tp2_sl2¦clf-hgb¦audit | 4 | 0.907 | 0.88 | — | 1 | 0.866 | 5 |
| etapa3_familias_fijas:h8_tp1.5_sl1¦clf-ens¦cross | 2 | 0.817 | 0.585 | — | 1 | 0.731 | 5 |
| etapa3_familias_fijas:h16_tp1.25_sl1¦clf-logreg¦audit | 2 | 0.767 | 0.408 | — | 1 | 0.689 | 5 |
| seleccion_anidada:h8_tp1.5_sl1¦clf-et¦nested | 2 | 0.613 | 0.598 | — | 1 | 0.526 | 5 |
| seleccion_anidada:h5_tp2_sl1¦clf-hgb¦nested | 1 | 1.49 | — | — | 1 | 1.39 | 4 |


## 3. Palanca estructural: coste por temporalidad

| timeframe | bars | median_stop_pips_SL1ATR | cost_r_median | cost_r_p90 | breakeven_win_rate_1to1 |
|---|---|---|---|---|---|
| M15 (ATR 56) | 99999 | 5.95 | 0.252 | 0.364 | 0.626 |
| H1 (ATR 14) | 35130 | 12.6 | 0.119 | 0.173 | 0.56 |
| H4 (ATR 14) | 9080 | 25.6 | 0.0585 | 0.0822 | 0.529 |


Con el mismo contrato (0.8 pip + 0.7 pip), el coste en R es la mitad o menos al subir de M15 a H1 y mucho menor en H4; esto **no** demuestra que haya edge allí, solo que el obstáculo medible más grande de M15 (stops de ~6 pips) desaparece.

## 4. Hipótesis futuras priorizadas (derivadas de las auditorías, no de la mejor variante)

| prioridad | hipótesis | evidencia de las auditorías | siguiente paso |
|---|---|---|---|
| 1 | Subir la temporalidad (H1/H4): el coste de 1.5 pip pesa ≈0.25 R en M15, ≈0.12 R en H1 y ≈0.06 R en H4 con el mismo contrato | Auditoría de costes §4 + tabla de coste por temporalidad (arriba): es la palanca estructural más grande y medible; los datos H1 ya existen (`eurusd.csv`, mismo corte de holdout) | Pre-registrar reglas H1/H4 (momentum de sesión, ruptura de rango, estacionalidad por hora) y validarlas con costes ×1.5; datos H1 2021–2026 (35 k barras): menos barras ⇒ menos potencia, hay que exigir ≥ 100 operaciones |
| 2 | Modelo de dirección a horizonte largo (h = 16–32, salida por tiempo) con evaluación neutra a la deriva | Señal v2: AUC OOS 0.52–0.53 con IC95 % > 0.5 y 17–20/20 meses > 0.5; exceso del decil LONG sobre la deriva ≈ 1.9 pip brutos a h = 16 (IC del neto incluye 0) | Solo se puede confirmar con datos NO vistos: paper forward (barras posteriores a 2026-11-06) o abrir el holdout sellado UNA vez con una regla congelada (decisión del usuario) |
| 3 | Usar la predicción de volatilidad/actividad como filtro y dimensionado, no como alfa | Señal v2: AUC «movimiento > mediana» 0.66–0.71 y Spearman con el rango futuro ≈ 0.81 (agrupamiento de volatilidad); reduce el coste en R al operar solo con stops grandes | Combinar con (1) o (2): un filtro de volatilidad no crea expectativa por sí solo (control C1 y baselines lo confirman) |
| 4 | Estacionalidad intradía (hora/día de la semana) con salida por tiempo | Ablación: `solo_session` AUC ≈ 0.52 en la ventana OOS; `rule-hour_bias` no supera costes con barreras M15 | Probar en H1 donde el coste relativo es menor; vigilar que no sea deriva del periodo |
| 5 | Eventos macro con hora de publicación real (NFP, IPC, BCE/Fed) y diferenciales de tipos | No ejecutable sin datos: falta calendario con `release_time` UTC, consenso, primera publicación y `available_at` (ver `macro.py`) | Pedir permiso para descargar una fuente con licencia (nombre de archivo, origen y tamaño) y validar el join as-of |
| 6 | Medir el coste real en una cuenta con dinero real (o demo con spread/comisión reales) vía `execution_audit.csv` | La demo Zero da spread 0 salvo en 21–22 UTC; el coste real es el mayor desconocido | Dejar correr la capa de ejecución pendiente en paper y revisar `observed vs assumed cost` en el dashboard tras ≥ 500 operaciones/quotes |


## 5. Qué cambiaría la decisión

Una variante pre-registrada, con ≥ 100 operaciones en datos **no vistos**, expectativa neta > 0 con IC95 % por bloques > 0, positiva a ×1.5, y un Reality Check conjunto que incluya todas las pruebas realizadas hasta entonces. Ni la precisión, ni una sola corrida, ni un fold, ni el mejor de miles, ni un holdout reutilizado cuentan como evidencia.
