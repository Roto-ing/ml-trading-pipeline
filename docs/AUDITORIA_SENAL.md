# Auditoría de señal predictiva (Fase 1)

> Generado por `python -m ml_trading_pipeline.signal_audit` (módulo `src/ml_trading_pipeline/signal_audit.py`). Todos los números de este documento salen de `reports/alpha/audit/*.csv` y son reproducibles con los hashes de datos de `audit_summary.json`.

## 0. Alcance y protocolo

* Segmento: **2022-11-02 → 2023-10-17**, 23,941 velas M15 (17,430 ejecutables según el filtro de volatilidad del contrato). Es exclusivamente el *train* del primer fold del desarrollo, con embargo; **no se usó validation, test ni el holdout sellado** (la tabla de drift compara solo distribuciones de variables, sin etiquetas, entre train/validation/test del desarrollo).
* Barrera de referencia `h12_tp1.5_sl1` con el contrato único de ejecución (spread 0.8 pip, comisión 7 USD/lote, entrada en el Open siguiente, SL antes que TP). Mediana de coste = 0.25 R con SL = 1 ATR: un operador **aleatorio** pierde ≈ −0.26 R por operación.
* 140 variables (nuevas por familia + las actuales de `FeatureEngineer` con prefijo `leg_`). Se excluyeron 10 niveles de precio no estacionarios: leg_bb_lower, leg_bb_middle, leg_bb_upper, leg_ema_fast, leg_ema_slow, leg_frac_diff_close, leg_h4_sma_50, leg_sma_200, leg_sma_fast, leg_sma_slow.
* Objetivos: retorno futuro neto (`net_R_long/short`), etiqueta neta, retorno ajustado por dirección (`dir_spread = R_long − R_short`), resultado TP/SL/TIME y movimiento bruto a 4 y 16 velas.
* No hay calendario macroeconómico con consenso en `data/raw` (ver §8): el poder condicional pre/post evento **no se pudo medir**.

## 1. ¿Hay correlación lineal o monótona? (corrección por multiplicidad)

Con 127 variables y etiquetas solapadas, el máximo |Spearman| esperado **por azar** es 0.0378 (mediana) / 0.0522 (percentil 95) frente a `dir_spread`. El máximo observado es **0.0391** (p = 0.456, 400 permutaciones por bloques de 5 días).

Variables cuyo |IC| supera el percentil 95 del nulo del máximo: **0**.

### Top 15 por |Spearman| con `dir_spread`

| feature | family | spearman_dir_spread | ic_mean | ic_t | ic_sign_stability | t_overlap_adj | exceeds_maxT_null95 |
|---|---|---|---|---|---|---|---|
| leg_volume_ratio | legacy | -0.039 | -0.038 | -2.578 | 0.750 | -1.491 | False |
| leg_sma_200_slope | legacy | -0.038 | -0.060 | -3.879 | 0.833 | -1.464 | False |
| tickvol_z96 | vol | -0.038 | -0.038 | -2.877 | 0.750 | -1.448 | False |
| leg_d1_sma_50 | legacy | -0.034 | -0.020 | -0.927 | 0.600 | -1.194 | False |
| x_gbpusd_rv_ratio | cross | 0.033 | 0.027 | 1.479 | 0.667 | 1.250 | False |
| leg_range_vs_atr | legacy | -0.030 | -0.030 | -2.536 | 0.750 | -1.153 | False |
| range_atr | vol | -0.030 | -0.030 | -2.516 | 0.750 | -1.149 | False |
| hour_cos | session | 0.030 | 0.031 | 1.738 | 0.500 | 1.145 | False |
| leg_volume_zscore | legacy | -0.030 | -0.031 | -2.798 | 0.667 | -1.132 | False |
| x_dxy_corr_96 | cross | -0.027 | -0.028 | -1.496 | 0.750 | -1.029 | False |
| leg_macd_signal | legacy | -0.027 | -0.042 | -3.784 | 0.917 | -1.026 | False |
| leg_macro_macd_signal | legacy | -0.027 | -0.042 | -3.784 | 0.917 | -1.026 | False |
| leg_cmf_20 | legacy | 0.027 | 0.019 | 1.681 | 0.667 | 1.016 | False |
| leg_atr_relative_ratio | legacy | -0.027 | -0.026 | -2.446 | 0.750 | -1.014 | False |
| x_gbpusd_ret_16 | cross | 0.026 | 0.020 | 1.461 | 0.500 | 1.007 | False |


Lectura: `ic_mean/ic_t` son el IC mensual medio y su t-stat (n = meses); `ic_sign_stability` es la fracción de meses con el mismo signo; `t_overlap_adj` usa muestra efectiva = n / horizonte. Un |IC| ≈ 0.01–0.02 es económicamente despreciable frente a un coste de 0.25 R.

## 2. Señal no lineal

Variables con información mutua con la etiqueta neta por encima del nulo (percentil 95, permutación por bloques) pese a |Spearman| < 0.02: **15** (ret_2, abs_ret_1, tickvol_chg_4, zscore_96, hour_sin, dist_prev_week_low, x_gbpusd_ret_1, x_dxy_ret_1, x_dxy_ret_4, x_dxy_rv_ratio, x_eur_vs_gbp_4, x_eur_vs_jpy_4).

Importante: una MI significativa sobre la etiqueta `net>0` suele reflejar **cuándo operar** (coste relativo al ATR, sesión), no **hacia dónde**; por eso se mide también contra `dir_spread`, que sí exige acertar la dirección.

| feature | family | mi_label_long | mi_label_long_null95 | spearman_label_long | spearman_dir_spread |
|---|---|---|---|---|---|
| x_dxy_corr_96 | cross | 0.0033 | 0.0014 | -0.0329 | -0.0270 |
| leg_volume_ratio | legacy | 0.0032 | 0.0009 | -0.0613 | -0.0391 |
| tickvol_z96 | vol | 0.0030 | 0.0007 | -0.0576 | -0.0380 |
| leg_macro_macd_signal | legacy | 0.0029 | 0.0022 | -0.0346 | -0.0269 |
| leg_macd_signal | legacy | 0.0029 | 0.0016 | -0.0346 | -0.0269 |
| leg_atr_ratio | legacy | 0.0023 | 0.0012 | -0.0297 | -0.0218 |
| x_dxy_rv_ratio | cross | 0.0022 | 0.0017 | 0.0032 | 0.0100 |
| dist_prev_week_low | levels | 0.0022 | 0.0019 | -0.0005 | 0.0011 |
| leg_atr_relative_ratio | legacy | 0.0021 | 0.0011 | -0.0527 | -0.0266 |
| leg_volume_zscore | legacy | 0.0021 | 0.0010 | -0.0565 | -0.0297 |


## 3. Poder predictivo condicional

4,406 combinaciones variable × condición × lado (sesión UTC, volatilidad baja/media/alta, tendencial/mixto/lateral, día de la semana, LONG/SHORT). Umbral Bonferroni (|t| > 4.39): **154** combinaciones lo superan.

| feature | dimension | value | side | n | ic | t_overlap_adj |
|---|---|---|---|---|---|---|
| atr_pips | volatility | vol_media | LONG | 7929 | 0.435 | 12.408 |
| leg_atr_sma14_ratio | volatility | vol_media | LONG | 7929 | 0.435 | 12.401 |
| leg_atr_pct | volatility | vol_media | LONG | 7929 | 0.435 | 12.400 |
| atr_pips | session | london | LONG | 3445 | 0.585 | 12.191 |
| leg_atr_sma14_ratio | session | london | LONG | 3445 | 0.585 | 12.167 |
| leg_atr_pct | session | london | LONG | 3445 | 0.585 | 12.166 |
| leg_atr_mean_100 | volatility | vol_media | LONG | 7929 | 0.423 | 11.965 |
| leg_atr_sma14_ratio | session | overlap_lon_ny | LONG | 3732 | 0.543 | 11.381 |
| leg_atr_pct | session | overlap_lon_ny | LONG | 3732 | 0.543 | 11.376 |
| atr_pips | session | overlap_lon_ny | LONG | 3732 | 0.543 | 11.353 |
| leg_atr_mean_100 | session | london | LONG | 3445 | 0.535 | 10.686 |
| atr_pips | volatility | vol_media | SHORT | 7929 | 0.383 | 10.639 |
| leg_atr_pct | volatility | vol_media | SHORT | 7929 | 0.381 | 10.570 |
| leg_atr_sma14_ratio | volatility | vol_media | SHORT | 7929 | 0.381 | 10.569 |
| leg_atr_mean_100 | volatility | vol_media | SHORT | 7929 | 0.380 | 10.557 |


**Cómo leer esta tabla.** Los IC más altos suelen ser del *nivel de ATR en pips* contra el R neto de LONG **y** de SHORT por igual: es el efecto mecánico del coste fijo (0.8 pip de spread + 0.7 pip de comisión) dividido por un stop más ancho — con ATR grande el coste en R es menor. No es predicción de dirección (en §1 su IC contra `dir_spread` es ≈ 0). Sí es información útil para *cuándo* operar y se incorpora al diseño como puerta de coste (`min_stop_pips`, pre-registrada).

## 4. Drift train → validation → test (solo variables)

PSI > 0.25 (severo): **17** variables (leg_d1_sma_50, leg_atr_mean_100, leg_atr_sma14_ratio, leg_atr_pct, atr_pips, x_dxy_corr_96, x_usdjpy_rv_ratio, x_usdjpy_corr_96, leg_bb_width, leg_vol_parkinson); 0.10–0.25 (moderado): **28**. Tasas de faltantes y outliers por tramo en `drift_psi.csv`.

| feature | family | psi_val1 | psi_test1 | psi_test_last | drift_flag | missing_test_last | outlier_test_last |
|---|---|---|---|---|---|---|---|
| leg_d1_sma_50 | legacy | 2.139 | 3.845 | 8.255 | severo | 0.000 | 1.000 |
| leg_atr_mean_100 | legacy | 2.279 | 3.004 | 1.940 | severo | 0.000 | 0.000 |
| leg_atr_sma14_ratio | legacy | 1.542 | 2.260 | 2.027 | severo | 0.000 | 0.000 |
| leg_atr_pct | legacy | 1.541 | 2.258 | 2.029 | severo | 0.000 | 0.000 |
| atr_pips | vol | 1.368 | 2.103 | 1.312 | severo | 0.000 | 0.000 |
| x_dxy_corr_96 | cross | 0.142 | 1.687 | 0.035 | severo | 0.010 | 0.016 |
| x_usdjpy_rv_ratio | cross | 0.090 | 1.559 | 0.190 | severo | 0.000 | 0.000 |
| x_usdjpy_corr_96 | cross | 0.079 | 0.720 | 0.657 | severo | 0.000 | 0.000 |
| leg_bb_width | legacy | 0.269 | 0.598 | 0.596 | severo | 0.000 | 0.000 |
| leg_vol_parkinson | legacy | 0.323 | 0.565 | 0.439 | severo | 0.000 | 0.000 |


Estabilidad de importancia (LightGBM, 4 bloques temporales del segmento): correlación de rangos media entre bloques = **0.443** (1 = importancias idénticas en el tiempo).

| feature | gain_mean | gain_std | rank_mean |
|---|---|---|---|
| x_dxy_corr_96 | 0.0318 | 0.0173 | 11.2500 |
| leg_squeeze_ratio | 0.0271 | 0.0314 | 23.5000 |
| x_dxy_rv_ratio | 0.0255 | 0.0212 | 23.2500 |
| dist_prev_day_low | 0.0243 | 0.0298 | 27.0000 |
| leg_bb_width | 0.0240 | 0.0169 | 19.2500 |
| dist_day_open | 0.0233 | 0.0222 | 25.2500 |
| leg_macd_signal | 0.0217 | 0.0116 | 19.7500 |
| x_usdjpy_corr_96 | 0.0207 | 0.0178 | 31.5000 |
| dist_prev_week_low | 0.0205 | 0.0193 | 40.6250 |
| leg_bb_distance_upper | 0.0200 | 0.0172 | 25.0000 |


## 5. Ablación por familias (train fold 1 → validation fold 1)

Regla fijada a priori: una familia **aporta** si quitarla baja el AUC medio de validation ≥ 0.0005 y aislada supera AUC 0.505 en alguna combinación (modelo × lado). Las familias que no la cumplen se eliminan del conjunto `audit` de la cuadrícula; no se conservan por "parecer financieras".

Se separan dos preguntas: **cuándo operar** (AUC de la etiqueta neta de LONG y SHORT; capta sobre todo el coste relativo al ATR y la sesión) y **hacia dónde** (AUC de `R_long > R_short`, independiente del coste).

| family | delta_auc_if_removed | best_only_auc | timing_keep | dir_delta_if_removed | dir_best_only_auc | direction_keep | keep |
|---|---|---|---|---|---|---|---|
| ret | -0.0005 | 0.5169 | False | -0.0022 | 0.5133 | False | False |
| vol | -0.0079 | 0.5070 | False | -0.0083 | 0.5005 | False | False |
| trend | -0.0014 | 0.5174 | False | -0.0060 | 0.5077 | False | False |
| session | 0.0026 | 0.5384 | True | 0.0039 | 0.5424 | True | True |
| levels | -0.0055 | 0.5106 | False | -0.0059 | 0.4994 | False | False |
| cross | 0.0045 | 0.5037 | False | -0.0009 | 0.5002 | False | False |


Familias conservadas: **session**. Eliminadas: ret, vol, trend, levels, cross.

Detalle por conjunto (AUC de validation y R medio del decil superior del score; el R medio de todas las barras es la línea base del coste):

| set | kind | auc_val | top_decile_mean_r | all_mean_r |
|---|---|---|---|---|
| all_new | direccion | 0.4941 | -0.1347 | -0.1287 |
| all_new | timing | 0.5001 | -0.3268 | -0.3102 |
| minus_cross | direccion | 0.4950 | -0.1504 | -0.1274 |
| minus_cross | timing | 0.4957 | -0.3198 | -0.3085 |
| minus_levels | direccion | 0.5001 | -0.1066 | -0.1287 |
| minus_levels | timing | 0.5056 | -0.3186 | -0.3102 |
| minus_ret | direccion | 0.4963 | -0.1233 | -0.1287 |
| minus_ret | timing | 0.5007 | -0.3090 | -0.3102 |
| minus_session | direccion | 0.4903 | -0.1225 | -0.1287 |
| minus_session | timing | 0.4975 | -0.3393 | -0.3102 |
| minus_trend | direccion | 0.5001 | -0.1167 | -0.1287 |
| minus_trend | timing | 0.5015 | -0.3248 | -0.3102 |
| minus_vol | direccion | 0.5024 | -0.0911 | -0.1287 |
| minus_vol | timing | 0.5080 | -0.3145 | -0.3102 |
| only_cross | direccion | 0.4969 | -0.0973 | -0.1287 |
| only_cross | timing | 0.5020 | -0.3050 | -0.3102 |
| only_legacy | direccion | 0.4949 | -0.1049 | -0.1274 |
| only_legacy | timing | 0.4975 | -0.3026 | -0.3085 |
| only_levels | direccion | 0.4849 | -0.1781 | -0.1274 |
| only_levels | timing | 0.4916 | -0.3604 | -0.3085 |
| only_ret | direccion | 0.5020 | -0.1121 | -0.1274 |
| only_ret | timing | 0.5019 | -0.3195 | -0.3085 |
| only_session | direccion | 0.5322 | -0.0696 | -0.1274 |
| only_session | timing | 0.5254 | -0.2157 | -0.3085 |
| only_trend | direccion | 0.4966 | -0.1101 | -0.1274 |
| only_trend | timing | 0.4979 | -0.3291 | -0.3085 |
| only_vol | direccion | 0.4919 | -0.1443 | -0.1274 |
| only_vol | timing | 0.4955 | -0.3038 | -0.3085 |


## 6. Qué se puede concluir y qué no

* La ausencia de correlación de Pearson alta **no** se toma como prueba de ausencia de señal: se midió Spearman, MI, IC mensual, condicional y modelos no lineales (ablación con LightGBM).
* Resultado del contraste de multiplicidad: ver §1 (máximo observado vs nulo) y §3 (Bonferroni). Un IC que no supera el nulo del máximo no es distinguible de ruido con esta muestra.
* Esta auditoría no decide por sí sola: solo fija qué familias entran en la cuadrícula pre-registrada. La decisión de estado la toman validation walk-forward, test OOS del desarrollo y el holdout sellado (`docs/DIAGNOSTICO_EFECTIVIDAD.md`).

## 7. Reproducir

```bash
python -m ml_trading_pipeline.signal_audit --out-dir reports/alpha/audit --docs docs/AUDITORIA_SENAL.md
```

## 8. Limitaciones de datos

* Solo EUR/USD M15 (≈ 4 años; el terminal MT5 limita el histórico intradía a 100 000 barras).
* Spread de exportación = 0 (inutilizable): el contrato usa spread fijo 0.8 pip + comisión 7 USD/lote.
* Sin calendario económico con hora real de publicación ni consenso: `src/ml_trading_pipeline/macro.py` implementa el join *as-of* con test anti-futuro, pero no hay archivo de datos; ninguna variable macro se usó.
