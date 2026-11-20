# Reporte comparativo de hipótesis — búsqueda de estrategia EUR/USD M15

> Generado por `python -m ml_trading_pipeline.alpha_report` a partir de la corrida `20261108T040409Z` (`reports/alpha/20261108T040409Z`). Cuadrícula pre-registrada con hash `8def01991111bb59`.

## 1. Resultado

**Estado final: ABSTAIN.** ningún experimento supera todas las puertas OOS del desarrollo (expectativa neta, límite inferior 95 %, PF, folds, costes ×1.5/×2, DSR, Reality Check); el holdout sellado no se abrió.

* Experimentos pre-registrados y ejecutados: **930** (barreras × target × modelo × variables); candidatas umbral×sesión×puerta evaluadas en validation: **200,880**.
* Con al menos un fold aceptado en validation: **318**; con operaciones OOS: **187**; con ≥ 100 operaciones OOS: **18**.
* Experimentos que superan TODAS las puertas del desarrollo (`VALIDATED_DEV`): **0**.
* Control de multiplicidad sobre 187 estrategias con operaciones (506 días OOS): **White Reality Check p = 0.981**, **Hansen SPA p = 0.923** (H0: ninguna tiene expectativa > 0). Mejor media diaria = 0.0118 R/día (t = 1.73).
* Holdout sellado: NO abierto (ningún candidato lo mereció); aperturas totales de este holdout, incluyendo la etapa anterior: **1**.

## 2. Contexto: cuánto cuesta operar sin ventaja

Con el contrato único (spread 0.8 pip + comisión 0.7 pip) una entrada **aleatoria** pierde entre ≈ −0.13 R (SL = 2 ATR) y ≈ −0.26 R (SL = 1 ATR). Cualquier estrategia necesita un edge **bruto** mayor que esa cifra para ser rentable neta; por eso los stops anchos se pre-registraron como hipótesis H1.

| barrier | random_entry_mean_r | median_cost_r | stop_pips_median |
|---|---|---|---|
| h3_tp1_sl1 | -0.249 | 0.234 | 6.397 |
| h3_tp1.25_sl1 | -0.247 | 0.234 | 6.397 |
| h3_tp1.5_sl1 | -0.245 | 0.234 | 6.397 |
| h3_tp2_sl1 | -0.240 | 0.234 | 6.397 |
| h5_tp1_sl1 | -0.251 | 0.234 | 6.397 |
| h5_tp1.25_sl1 | -0.249 | 0.234 | 6.397 |
| h5_tp1.5_sl1 | -0.248 | 0.234 | 6.397 |
| h5_tp2_sl1 | -0.243 | 0.234 | 6.397 |
| h8_tp1_sl1 | -0.252 | 0.234 | 6.397 |
| h8_tp1.25_sl1 | -0.250 | 0.234 | 6.397 |
| h8_tp1.5_sl1 | -0.249 | 0.234 | 6.397 |
| h8_tp2_sl1 | -0.244 | 0.234 | 6.397 |
| h12_tp1_sl1 | -0.253 | 0.234 | 6.397 |
| h12_tp1.25_sl1 | -0.251 | 0.234 | 6.397 |
| h12_tp1.5_sl1 | -0.251 | 0.234 | 6.397 |
| h12_tp2_sl1 | -0.246 | 0.234 | 6.397 |
| h16_tp1_sl1 | -0.253 | 0.234 | 6.397 |
| h16_tp1.25_sl1 | -0.252 | 0.234 | 6.397 |
| h16_tp1.5_sl1 | -0.252 | 0.234 | 6.397 |
| h16_tp2_sl1 | -0.248 | 0.234 | 6.397 |
| h24_tp1_sl1 | -0.252 | 0.234 | 6.397 |
| h24_tp1.25_sl1 | -0.251 | 0.234 | 6.397 |
| h24_tp1.5_sl1 | -0.251 | 0.234 | 6.397 |
| h24_tp2_sl1 | -0.248 | 0.234 | 6.397 |
| h8_tp2_sl2 | -0.125 | 0.117 | 12.793 |
| h8_tp3_sl2 | -0.123 | 0.117 | 12.793 |
| h16_tp2_sl2 | -0.126 | 0.117 | 12.793 |
| h16_tp3_sl2 | -0.125 | 0.117 | 12.793 |
| h24_tp2_sl2 | -0.126 | 0.117 | 12.793 |
| h24_tp3_sl2 | -0.125 | 0.117 | 12.793 |


## 3. Hipótesis pre-registradas y su resultado

**H0.** No existe edge neto de costes con estas variables y este contrato de ejecución.

**H1.** Los stops anchos (SL = 2 ATR) reducen la parte de R consumida por costes y mejoran la expectativa neta frente a SL = 1 ATR.

| sl_atr | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| 1.000 | 744 | 235 | 104 | -0.060 | -0.193 | 0.817 | 31 | 0 |
| 2.000 | 186 | 83 | 83 | -0.047 | -0.134 | 0.907 | 17 | 0 |


**H2.** Los modelos por dirección (clf/clf_m/reg/tri) superan al meta-etiquetado sobre la señal primaria actual.

| target | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| clf | 360 | 126 | 78 | -0.053 | -0.129 | 0.907 | 21 | 0 |
| clf_m | 90 | 28 | 23 | -0.076 | -0.156 | 0.464 | 5 | 0 |
| meta | 90 | 53 | 14 | 0.005 | -0.267 | 0.061 | 2 | 0 |
| reg | 90 | 22 | 15 | -0.065 | -0.016 | 0.511 | 7 | 0 |
| rule | 210 | 53 | 30 | -0.080 | -0.159 | 0.161 | 6 | 0 |
| tri | 90 | 36 | 27 | -0.066 | -0.173 | 0.221 | 7 | 0 |


**H3.** El contexto cross-asset (DXY, GBP/USD, USD/JPY, EUR/GBP) mejora frente a usar solo EUR/USD.

| feature_set | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| audit | 240 | 69 | 43 | -0.055 | -0.137 | 0.907 | 12 | 0 |
| core | 240 | 92 | 54 | -0.058 | -0.165 | 0.495 | 10 | 0 |
| cross | 240 | 104 | 60 | -0.040 | -0.138 | 0.817 | 20 | 0 |
| none | 210 | 53 | 30 | -0.080 | -0.159 | 0.161 | 6 | 0 |


**H4.** Hay estacionalidad direccional intradía explotable (regla por hora UTC / familia de sesión).

| model | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| hour_bias | 30 | 27 | 14 | 0.064 | -0.045 | 0.161 | 6 | 0 |
| mom16 | 30 | 0 | 0 | -0.142 | — | — | 0 | 0 |
| mom16_trend | 30 | 9 | 8 | -0.084 | -0.550 | -0.117 | 0 | 0 |
| mom96 | 30 | 2 | 2 | -0.138 | -0.112 | -0.080 | 0 | 0 |
| primary_all | 30 | 9 | 0 | -0.056 | — | — | 0 | 0 |
| rev_z96 | 30 | 6 | 6 | -0.090 | -0.187 | -0.100 | 0 | 0 |
| rev_z96_range | 30 | 0 | 0 | -0.116 | — | — | 0 | 0 |


**H5.** Modelos más complejos (HGB, ExtraTrees, ensamble) superan a logística regularizada y reglas simples.

| model | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| ens | 90 | 32 | 20 | -0.049 | -0.035 | 0.817 | 9 | 0 |
| et | 90 | 23 | 18 | -0.060 | -0.099 | 0.206 | 3 | 0 |
| hgb | 360 | 124 | 94 | -0.064 | -0.157 | 0.907 | 25 | 0 |
| hour_bias | 30 | 27 | 14 | 0.064 | -0.045 | 0.161 | 6 | 0 |
| logreg | 180 | 86 | 25 | -0.024 | -0.255 | 0.767 | 5 | 0 |
| mom16 | 30 | 0 | 0 | -0.142 | — | — | 0 | 0 |
| mom16_trend | 30 | 9 | 8 | -0.084 | -0.550 | -0.117 | 0 | 0 |
| mom96 | 30 | 2 | 2 | -0.138 | -0.112 | -0.080 | 0 | 0 |
| primary_all | 30 | 9 | 0 | -0.056 | — | — | 0 | 0 |
| rev_z96 | 30 | 6 | 6 | -0.090 | -0.187 | -0.100 | 0 | 0 |
| rev_z96_range | 30 | 0 | 0 | -0.116 | — | — | 0 | 0 |


**H6.** Un horizonte mayor da más margen para que el movimiento supere el coste.

| horizon | experiments | with_accepted_fold | traded_oos | mean_val_rank_lcb_r | median_oos_expectancy_r | best_oos_expectancy_r | positive_oos | validated_dev |
|---|---|---|---|---|---|---|---|---|
| 3 | 124 | 15 | 4 | -0.091 | -0.182 | -0.135 | 0 | 0 |
| 5 | 124 | 26 | 11 | -0.089 | -0.177 | 0.031 | 2 | 0 |
| 8 | 186 | 68 | 43 | -0.055 | -0.071 | 0.907 | 16 | 0 |
| 12 | 124 | 44 | 23 | -0.052 | -0.279 | 0.536 | 6 | 0 |
| 16 | 186 | 76 | 53 | -0.047 | -0.165 | 0.767 | 16 | 0 |
| 24 | 186 | 89 | 53 | -0.039 | -0.156 | 0.464 | 8 | 0 |


**Veredicto por hipótesis** (se rechaza una hipótesis cuando ningún grupo muestra expectativa OOS neta positiva y significativa tras corregir por multiplicidad): ver tablas; ningún grupo contiene experimentos `VALIDATED_DEV`, de modo que H1–H6 quedan **sin evidencia de rentabilidad** y H0 no se rechaza.

## 4. Mejores experimentos

### Por evidencia de VALIDATION (criterio de selección; los resultados OOS son solo informativos)

| validation_rank | experiment_id | val_folds_accepted | val_rank_lcb_r | oos_trades | oos_expectancy_r | oos_profit_factor | decision |
|---|---|---|---|---|---|---|---|
| 1 | h16_tp1.5_sl1|clf-hgb|cross | 2 | 0.145 | 86.000 | 0.006 | 1.010 | REJECTED |
| 2 | h5_tp2_sl1|meta-logreg|cross | 2 | 0.114 | 34.000 | -0.400 | 0.480 | REJECTED |
| 3 | h24_tp2_sl2|tri-hgb|cross | 2 | 0.105 | 71.000 | -0.088 | 0.825 | REJECTED |
| 4 | h24_tp3_sl2|tri-hgb|audit | 2 | 0.091 | 61.000 | -0.133 | 0.783 | ABSTAIN |
| 5 | h24_tp3_sl2|rule-rev_z96|none | 2 | 0.069 | 141.000 | -0.157 | 0.751 | ABSTAIN |
| 6 | h8_tp2_sl1|meta-logreg|core | 2 | 0.060 | 70.000 | -0.411 | 0.504 | REJECTED |
| 7 | h16_tp2_sl1|clf-logreg|audit | 2 | 0.059 | 124.000 | -0.024 | 0.965 | REJECTED |
| 8 | h16_tp2_sl1|clf-ens|audit | 2 | 0.053 | 20.000 | -0.275 | 0.543 | REJECTED |
| 9 | h8_tp3_sl2|rule-rev_z96|none | 2 | 0.051 | 142.000 | -0.100 | 0.813 | ABSTAIN |
| 10 | h24_tp3_sl2|reg-hgb|audit | 2 | 0.041 | 23.000 | -0.116 | 0.793 | ABSTAIN |
| 11 | h24_tp2_sl1|clf-hgb|audit | 2 | 0.021 | 20.000 | -0.397 | 0.532 | REJECTED |
| 12 | h24_tp3_sl2|tri-hgb|cross | 2 | 0.020 | 182.000 | -0.134 | 0.740 | ABSTAIN |
| 13 | h16_tp2_sl2|tri-hgb|audit | 2 | 0.018 | 41.000 | -0.201 | 0.614 | ABSTAIN |
| 14 | h24_tp1.5_sl1|meta-logreg|core | 2 | 0.016 | 10.000 | -0.718 | 0.261 | REJECTED |
| 15 | h8_tp3_sl2|clf-et|cross | 2 | 0.007 | 370.000 | -0.049 | 0.903 | ABSTAIN |


### Por expectativa OOS (≥ 100 operaciones) — *no* se usa para seleccionar; se muestra para dimensionar el sesgo de selección

| experiment_id | oos_trades | oos_expectancy_r | oos_ci_lo | oos_ci_hi | oos_profit_factor | cost_x2_expectancy_r | positive_folds | decision |
|---|---|---|---|---|---|---|---|---|
| h16_tp2_sl1|clf-logreg|audit | 124.000 | -0.024 | -0.259 | 0.219 | 0.965 | -0.158 | 0 | REJECTED |
| h8_tp3_sl2|clf-et|cross | 370.000 | -0.049 | -0.152 | 0.055 | 0.903 | -0.138 | 0 | ABSTAIN |
| h8_tp2_sl2|rule-hour_bias|none | 100.000 | -0.053 | -0.143 | 0.025 | 0.728 | -0.179 | 0 | REJECTED |
| h8_tp3_sl2|rule-rev_z96|none | 142.000 | -0.100 | -0.262 | 0.082 | 0.813 | -0.229 | 1 | ABSTAIN |
| h16_tp3_sl2|clf-et|core | 113.000 | -0.109 | -0.267 | 0.024 | 0.735 | -0.233 | 0 | REJECTED |
| h24_tp3_sl2|tri-hgb|cross | 182.000 | -0.134 | -0.286 | 0.005 | 0.740 | -0.263 | 0 | ABSTAIN |
| h3_tp1.25_sl1|clf_m-hgb|cross | 457.000 | -0.135 | -0.230 | -0.050 | 0.753 | -0.284 | 0 | ABSTAIN |
| h24_tp3_sl2|reg-hgb|cross | 151.000 | -0.141 | -0.309 | 0.033 | 0.779 | -0.272 | 1 | REJECTED |
| h5_tp2_sl1|clf_m-hgb|core | 837.000 | -0.142 | -0.216 | -0.066 | 0.757 | -0.293 | 0 | ABSTAIN |
| h24_tp3_sl2|clf_m-hgb|cross | 118.000 | -0.156 | -0.340 | 0.037 | 0.723 | -0.319 | 0 | REJECTED |


## 5. Puertas de activación: por qué fallan

| criterion | passed | failed |
|---|---|---|
| dsr | 0 | 930 |
| expectancy_lcb_r | 3 | 927 |
| expectancy_net_r | 48 | 882 |
| expectancy_r_cost_x1.5 | 32 | 898 |
| expectancy_r_cost_x2 | 18 | 912 |
| folds_with_trades | 0 | 930 |
| leave_one_fold_out_min_expectancy_r | 0 | 930 |
| max_drawdown | 901 | 29 |
| oos_trades | 18 | 912 |
| positive_fold_fraction | 46 | 884 |
| profit_factor | 31 | 899 |
| psr_vs_0 | 3 | 927 |
| reality_check_p | 0 | 930 |


(`max_drawdown` pasa trivialmente en experimentos sin operaciones; la puerta binding es la expectativa neta y su límite inferior.)

## 6. Decisión

**Sin edge neto validado. El sistema continúa investigando y no abre operaciones.**

No se encontró ninguna combinación pre-registrada que mostrara expectativa neta positiva, intervalo bootstrap 95 % con límite inferior > 0, PF > 1, positividad en varios folds y resistencia a costes ×1.5 y ×2 **a la vez**, ni siquiera sin corregir por multiplicidad cuando la muestra OOS es suficiente (≥ 100 operaciones). Los pocos positivos OOS aislados (ver §4) tienen muy pocas operaciones y son los que se esperan por azar entre cientos de experimentos. Por regla del protocolo, el holdout sellado no se abrió.

## 7. Limitaciones que siguen vigentes

* Un solo instrumento y ≈ 4 años de M15 (el terminal limita el histórico intradía a 100 000 barras); la muestra OOS efectiva es de ≈ 2 años.
* Spread fijo 0.8 pip y comisión 7 USD/lote; spreads reales en noticias o rollover son peores (empeoran, no mejoran, el resultado).
* Sin calendario macro con consenso ni tasas de interés: el módulo `macro.py` está listo y probado pero no hay datos; la hipótesis macro **no se evaluó**.
* El holdout ya se abrió una vez en la etapa anterior (hipótesis distinta); este protocolo lo abre como máximo una vez más y solo con un candidato congelado.
* La cuadrícula, aunque grande, no agota todas las ideas posibles (p. ej. otros marcos temporales, otros instrumentos, microestructura). Ausencia de evidencia no es evidencia de ausencia.

## 8. Reproducir

```bash
python -m ml_trading_pipeline.signal_audit
python -m ml_trading_pipeline.alpha_research --workers 8
python -m ml_trading_pipeline.alpha_report
```
