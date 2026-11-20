# Multiplicidad completa de la búsqueda

> Generado por `python -m ml_trading_pipeline.multiplicity_report` (corrida `20261108T061844Z`). Une: etapa3_familias_fijas, seleccion_anidada + 50 variantes de hipótesis económicas.

## 1. Decisiones exploradas

| run | experiments | validation_candidates | candidates_with_trades | candidates_eligible_n_ge_min | candidates_accepted | experiments_with_accepted_fold | experiments_with_oos_trades | experiments_ge_100_oos_trades | validated_dev | best_oos_expectancy_r_ge100 |
|---|---|---|---|---|---|---|---|---|---|---|
| etapa3_familias_fijas | 930 | 200880 | 106097 | 70292 | 780 | 318 | 187 | 18 | 0 | -0.02354 |
| seleccion_anidada | 240 | 51840 | 22733 | 15135 | 136 | 68 | 33 | 3 | 0 | -0.02354 |
| TOTAL | 1170 | 252720 | 128830 | 85427 | 916 | 386 | 220 | 21 | 0 | -0.02354 |


*Experimento* = target × modelo × barrera × familia de variables; *candidata* = puerta de stop × sesión × umbral de edge evaluada en validation de cada fold. Solo las candidatas aceptadas en validation generan operaciones OOS.

## 2. Reality Check y SPA sobre todas las variantes comparables

* Variantes: 1220 (con operaciones OOS: 270); ventana OOS común: 506 días.
* **White RC p = 1.000**, **Hansen SPA p = 0.953** (bloque medio 10 días, 2000 réplicas); mejor media diaria 0.0118 R/día, t = 1.73.
* Sensibilidad al bloque: 5 d → RC 1.000 / SPA 0.978; 20 d → RC 1.000 / SPA 0.953; 40 d → RC 1.000 / SPA 0.974.
* Con costes ×1.5 (solo experimentos): RC p = 0.999, SPA p = 0.991.

## 3. Número efectivo de pruebas

Brutas 1220 · con operaciones 270 · **efectivas por ratio de participación 36.2** · clústeres (|ρ| > 0.5) 104 · |ρ| medio 0.065. Las variantes comparten operaciones (mismas barras, familias solapadas), por lo que el nº efectivo es mucho menor que el bruto; se reportan **ambos** DSR para que ninguna conclusión dependa de cuál se elija.

## 4. DSR de las mejores variantes (Sharpe diario OOS)

| variant | n_trades | oos_days | daily_sharpe | mean_r_per_day | psr_vs_0 | dsr_n=1220 | dsr_n_eff=36 | trials_sr_std |
|---|---|---|---|---|---|---|---|---|
| hypotheses:H4_k16_q0.99_conv¦h16_tp2_sl2 | 117 | 506 | 0.00287 | 0.001175 | 0.5257 | 2.5e-08 | 0.0002216 | 0.07425 |
| hypotheses:H3_min12_fade¦h16_tp2_sl2 | 182 | 506 | -0.002136 | -0.001232 | 0.4809 | 1.236e-08 | 0.0001402 | 0.07425 |
| hypotheses:H3_min0_fade¦h16_tp2_sl2 | 186 | 506 | -0.004071 | -0.002376 | 0.4635 | 9.522e-09 | 0.0001178 | 0.07425 |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | 506 | -0.009139 | -0.005769 | 0.4189 | 5.634e-09 | 7.985e-05 | 0.07425 |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | 506 | -0.009139 | -0.005769 | 0.4189 | 5.634e-09 | 7.985e-05 | 0.07425 |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | 506 | -0.02663 | -0.01388 | 0.2692 | 1.529e-10 | 8.563e-06 | 0.07425 |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | 506 | -0.04064 | -0.03613 | 0.1806 | 6.097e-11 | 3.469e-06 | 0.07425 |
| etapa3_familias_fijas:h8_tp3_sl2¦rule-rev_z96¦none | 142 | 506 | -0.04953 | -0.02809 | 0.1165 | 5.652e-13 | 2.417e-07 | 0.07425 |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | 506 | -0.05461 | -0.0105 | 0.1004 | 9.612e-13 | 2.645e-07 | 0.07425 |
| etapa3_familias_fijas:h24_tp3_sl2¦reg-hgb¦cross | 151 | 506 | -0.06059 | -0.04207 | 0.07228 | 7.951e-14 | 5.831e-08 | 0.07425 |


## 5. Sensibilidad del IC bootstrap al tamaño de bloque (por operación)

| variant | n_trades | mean_r | mean_block_trades | ci95_lo | ci95_hi | lcb_positive |
|---|---|---|---|---|---|---|
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 1 | -0.2594 | 0.2205 | False |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 5 | -0.2474 | 0.2083 | False |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 10 | -0.2277 | 0.2019 | False |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 20 | -0.2189 | 0.1855 | False |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 40 | -0.1977 | 0.1566 | False |
| etapa3_familias_fijas:h16_tp2_sl1¦clf-logreg¦audit | 124 | -0.02354 | 80 | -0.1809 | 0.1455 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 1 | -0.2594 | 0.2205 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 5 | -0.2474 | 0.2083 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 10 | -0.2277 | 0.2019 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 20 | -0.2189 | 0.1855 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 40 | -0.1977 | 0.1566 | False |
| seleccion_anidada:h16_tp2_sl1¦clf-logreg¦nested | 124 | -0.02354 | 80 | -0.1809 | 0.1455 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 1 | -0.1547 | 0.05956 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 5 | -0.1532 | 0.04839 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 10 | -0.1457 | 0.05326 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 20 | -0.1441 | 0.04458 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 40 | -0.1271 | 0.03129 | False |
| etapa3_familias_fijas:h8_tp3_sl2¦clf-et¦cross | 370 | -0.04941 | 80 | -0.1138 | 0.02022 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 1 | -0.2198 | 0.119 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 5 | -0.2108 | 0.1069 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 10 | -0.2152 | 0.1049 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 20 | -0.2177 | 0.09559 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 40 | -0.1916 | 0.08657 | False |
| seleccion_anidada:h24_tp3_sl2¦tri-hgb¦nested | 140 | -0.05016 | 80 | -0.1824 | 0.06932 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 1 | -0.1414 | 0.02997 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 5 | -0.1327 | 0.03283 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 10 | -0.1257 | 0.02756 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 20 | -0.118 | 0.02013 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 40 | -0.1062 | 0.006437 | False |
| etapa3_familias_fijas:h8_tp2_sl2¦rule-hour_bias¦none | 100 | -0.05313 | 80 | -0.09877 | -0.004743 | False |


Un resultado que solo es significativo con bloques pequeños no es evidencia: depende de ignorar la autocorrelación.
