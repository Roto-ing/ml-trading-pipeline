# Auditoría de señal v2 — dirección, timing y riesgo (EUR/USD M15)

> Generado por `python -m ml_trading_pipeline.signal_audit_v2` (corrida `20261108T061425Z`). Train 2022-11-02 02:45:00+00:00 → 2023-12-14 07:15:00+00:00; validación 2023-12-14 14:00:00+00:00 → 2024-06-10 10:00:00+00:00; ventana OOS del desarrollo 2024-06-10 16:45:00+00:00 → 2026-01-20 06:45:00+00:00. Holdout sellado: 0 filas leídas.

## 1. Veredicto (reglas fijadas a priori)

**señal de DIRECCIÓN: no · señal de TIMING/actividad: sí · señal de RIESGO/volatilidad: sí**

* Dirección = AUC del signo del retorno futuro con IC95 % por bloques > 0.5 **en validación y en la ventana OOS**, ≥ 60 % de los meses con AUC > 0.5 y el mejor decil rentable tras 1.5 pip de coste.
* Timing = AUC (IC95 % inferior) > 0.55 para «movimiento mayor que la mediana». Riesgo = Spearman > 0.3 con el rango realizado futuro.
* Cribado univariante (140 variables, nulo max-|IC| por permutación de bloques): ¿alguna variable supera el nulo 95 % para la dirección? **no**.

## 2. Cribado univariante con nulo

| h | target | max_abs_ic | top_feature | null_p95 | null_p99 | p_value | exceeds_null95 | n_rows |
|---|---|---|---|---|---|---|---|---|
| 4 | ret_atr | 0.0224 | ret_2 | 0.02565 | 0.02928 | 0.1443 | False | 39908 |
| 4 | move | 0.3715 | tickvol_z96 | 0.3119 | 0.3322 | 0.004975 | True | 39908 |
| 4 | risk | 0.7319 | tickvol_z96 | 0.6631 | 0.6954 | 0.06965 | True | 39963 |
| 8 | ret_atr | 0.03047 | dist_prev_day_low | 0.03575 | 0.04241 | 0.7065 | False | 39908 |
| 8 | move | 0.3338 | hour_cos | 0.3231 | 0.3367 | 0.02488 | True | 39908 |
| 8 | risk | 0.6609 | hour_cos | 0.6699 | 0.6981 | 0.0796 | False | 39963 |
| 16 | ret_atr | 0.04374 | dist_prev_day_low | 0.04936 | 0.05342 | 0.7015 | False | 39908 |
| 16 | move | 0.2984 | hour_cos | 0.3057 | 0.3284 | 0.09453 | False | 39908 |
| 16 | risk | 0.6021 | hour_cos | 0.6085 | 0.6727 | 0.1194 | False | 39963 |


## 3. Dirección: AUC, PR-AUC, calibración y estabilidad mensual

| h | window | n | base_rate | auc | auc_ci_lo | auc_ci_hi | pr_auc | pr_auc_base | ece_raw | brier_skill_vs_train_rate | months | months_auc_gt_0_5 | month_auc_mean | ic_spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | val | 11861 | 0.5145 | 0.511 | 0.4986 | 0.5255 | 0.5266 | 0.5145 | 0.04692 | -0.01208 | 7 | 0.7143 | 0.5127 | 0.008637 |
| 4 | conf | 39724 | 0.5073 | 0.5226 | 0.5149 | 0.5316 | 0.5281 | 0.5073 | 0.03614 | -0.005998 | 20 | 0.9 | 0.524 | 0.0315 |
| 8 | val | 11922 | 0.5126 | 0.513 | 0.4934 | 0.533 | 0.529 | 0.5126 | 0.05779 | -0.0189 | 7 | 1 | 0.5154 | 0.02152 |
| 8 | conf | 39806 | 0.5102 | 0.5292 | 0.518 | 0.5423 | 0.5411 | 0.5102 | 0.04362 | -0.00652 | 20 | 1 | 0.5326 | 0.03962 |
| 16 | val | 11931 | 0.512 | 0.5195 | 0.4921 | 0.5485 | 0.5435 | 0.512 | 0.07893 | -0.02621 | 7 | 0.7143 | 0.5344 | 0.03752 |
| 16 | conf | 39846 | 0.5101 | 0.5265 | 0.5084 | 0.5425 | 0.5422 | 0.5101 | 0.06946 | -0.02129 | 20 | 0.85 | 0.5298 | 0.03707 |


Un AUC cuyo IC95 % incluye 0.5, una PR-AUC igual a la tasa base y un Brier skill ≤ 0 indican ausencia de señal direccional explotable.

## 4. LONG frente a SHORT (deciles extremos de P(sube))

| long_net_ci_lo | long_net_ci_hi | short_net_ci_lo | short_net_ci_hi | h | window | all_bars_mean_pips | long_excess_vs_all_pips | long_top_decile_mean_pips | short_bottom_decile_mean_pips | long_net_pips_after_1_5 | short_net_pips_after_1_5 | n_top | n_bottom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.89 | -0.7377 | -2.561 | -0.9074 | 4 | val | -0.07114 | 0.2495 | 0.1783 | -0.2259 | -1.322 | -1.726 | 1187 | 1187 |
| -1.712 | -0.8921 | -1.802 | -0.9416 | 4 | conf | 0.1026 | 0.1073 | 0.2099 | 0.1104 | -1.29 | -1.39 | 3973 | 3973 |
| -1.595 | -0.4222 | -1.969 | 0.5354 | 8 | val | -0.1487 | 0.6368 | 0.488 | 0.759 | -1.012 | -0.741 | 1193 | 1193 |
| -1.259 | 0.3691 | -1.856 | -0.2495 | 8 | conf | 0.1936 | 0.8123 | 1.006 | 0.4663 | -0.4941 | -1.034 | 3981 | 3981 |
| -1.43 | 1.513 | -3.153 | 2.991 | 16 | val | -0.3197 | 1.911 | 1.592 | 1.077 | 0.09154 | -0.423 | 1194 | 1194 |
| -0.7895 | 2.775 | -3.465 | -0.4815 | 16 | conf | 0.373 | 1.887 | 2.26 | -0.4868 | 0.7597 | -1.987 | 3985 | 3985 |


Pips netos tras 1.5 pip de coste de ida y vuelta, sin barreras: es el techo de una señal puramente direccional a horizonte fijo.

## 5. Estabilidad por régimen (AUC en la ventana OOS)

| h | regime | n | auc |
|---|---|---|---|
| 4 | vol_baja | 12611 | 0.5255 |
| 4 | vol_media | 11118 | 0.5252 |
| 4 | vol_alta | 15995 | 0.5175 |
| 4 | asia | 11591 | 0.5254 |
| 4 | londres | 8280 | 0.5201 |
| 4 | ny | 6628 | 0.5075 |
| 4 | tarde | 13225 | 0.528 |
| 8 | vol_baja | 12639 | 0.5327 |
| 8 | vol_media | 11136 | 0.525 |
| 8 | vol_alta | 16031 | 0.5287 |
| 8 | asia | 11614 | 0.5318 |
| 8 | londres | 8297 | 0.5263 |
| 8 | ny | 6635 | 0.5032 |
| 8 | tarde | 13260 | 0.5336 |
| 16 | vol_baja | 12660 | 0.5364 |
| 16 | vol_media | 11159 | 0.5222 |
| 16 | vol_alta | 16027 | 0.5193 |
| 16 | asia | 11618 | 0.531 |
| 16 | londres | 8300 | 0.513 |
| 16 | ny | 6646 | 0.51 |
| 16 | tarde | 13282 | 0.5336 |


## 6. Cuándo y riesgo (separados de la dirección)

| h | window | n | auc_big_move | auc_ci_lo | auc_ci_hi |
|---|---|---|---|---|---|
| 4 | val | 11989 | 0.706 | 0.6962 | 0.7183 |
| 4 | conf | 39980 | 0.6786 | 0.6709 | 0.6866 |
| 8 | val | 11989 | 0.7133 | 0.7026 | 0.7282 |
| 8 | conf | 39976 | 0.6703 | 0.6616 | 0.6805 |
| 16 | val | 11989 | 0.7135 | 0.6934 | 0.7338 |
| 16 | conf | 39968 | 0.6578 | 0.6455 | 0.6698 |


| h | window | n | spearman | r2_log |
|---|---|---|---|---|
| 4 | val | 11989 | 0.8507 | 0.6779 |
| 4 | conf | 39979 | 0.8126 | 0.5768 |
| 8 | val | 11989 | 0.8686 | 0.7172 |
| 8 | conf | 39975 | 0.8226 | 0.5948 |
| 16 | val | 11989 | 0.8741 | 0.7471 |
| 16 | conf | 39967 | 0.8128 | 0.5876 |


## 7. Importancia por permutación en bloques (dirección h=8, validación)

| family | auc_drop_mean | auc_drop_sd |
|---|---|---|
| ret | 0.0008593 | 0.001948 |
| vol | -0.0006478 | 0.002071 |
| trend | 0.00614 | 0.003092 |
| session | 0.0003347 | 0.003283 |
| levels | -0.001649 | 0.003302 |
| cross | 0.009181 | 0.00327 |


## 8. TreeSHAP (solo diagnóstico, nunca para seleccionar)

| feature | family | mean_abs_shap |
|---|---|---|
| dist_ema_200 | trend | 0.07862 |
| x_gbpusd_corr_96 | cross | 0.05497 |
| tickvol_z96 | vol | 0.05452 |
| x_usdjpy_rv_ratio | cross | 0.0504 |
| x_dxy_rv_ratio | cross | 0.0406 |
| dist_prev_day_low | levels | 0.03979 |
| x_eur_vs_gbp_16 | cross | 0.03711 |
| rv_96 | vol | 0.03575 |
| x_gbpusd_rv_ratio | cross | 0.03392 |
| ret_2 | ret | 0.03177 |
| x_eur_vs_jpy_96 | cross | 0.03144 |
| x_eur_vs_dxy_96 | cross | 0.03074 |
| hour_cos | session | 0.02913 |
| dist_prev_week_high | levels | 0.02836 |
| dist_prev_week_low | levels | 0.02788 |


## 8b. Ablación por familias (dirección h=8) y alineación temporal de los activos cruzados

| set | n_features | auc_val | auc_conf | auc_conf_ci_lo | auc_conf_ci_hi |
|---|---|---|---|---|---|
| todas | 73 | 0.513 | 0.5292 | 0.5176 | 0.5401 |
| sin_cross | 43 | 0.5109 | 0.5233 | 0.511 | 0.5361 |
| solo_cross | 30 | 0.5053 | 0.5183 | 0.5085 | 0.5298 |
| solo_trend | 9 | 0.5115 | 0.5072 | 0.4966 | 0.5182 |
| solo_ret | 7 | 0.4985 | 0.5127 | 0.5052 | 0.521 |
| solo_session | 8 | 0.5099 | 0.5204 | 0.5114 | 0.5314 |
| solo_vol | 10 | 0.504 | 0.5055 | 0.4938 | 0.5162 |
| solo_levels | 9 | 0.513 | 0.5092 | 0.4952 | 0.5191 |


Correlación del retorno de EUR/USD[t] con el retorno del otro activo[t+k] (el pico debe estar en k = 0; un pico en k ≠ 0 delataría relojes desalineados y fuga de futuro):

| activo | -2 | -1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| dxy | -0.0008188 | 0.01195 | -0.9655 | 0.01116 | -0.001949 |
| gbpusd | 0.001492 | -0.001475 | 0.7746 | -0.006041 | 0.002679 |
| usdjpy | -0.0006293 | 0.001249 | -0.4796 | -0.004412 | -0.005957 |


## 9. Interpretación

**Hallazgo a vigilar (no es una estrategia):** en la ventana OOS el AUC direccional es ≈ 0.52–0.53 con IC95 % por encima de 0.5 y 17–20 de 20 meses por encima de 0.5, pero (i) en validación el IC incluye 0.5, (ii) el Brier skill es negativo (probabilidades mal calibradas), (iii) la ablación muestra que la hora/día de la semana por sí solos ya dan AUC ≈ 0.52 (estacionalidad intradía, la misma que `rule-hour_bias` ya probó sin superar costes), (iv) tras 1.5 pip de coste solo el decil LONG a h = 16 es positivo (exceso sobre la deriva ≈ 1.9 pip brutos; los IC95 % por bloques están en las columnas `long_net_ci_*` y deben leerse junto con que las señales de decil están muy autocorrelacionadas: pocas operaciones independientes). No cumple la regla fijada a priori. Como la ventana OOS ya se ha visto, **cualquier seguimiento debe validarse con datos no vistos** (barras posteriores a 2026-11-06 en paper, o el holdout sellado abierto una sola vez con una regla congelada, decisión del usuario).

La volatilidad futura es predecible (agrupamiento de volatilidad), lo que explica los IC «fuertes» frente al R neto unilateral de la etapa 3: ATR alto ⇒ stop en pips mayor ⇒ coste en R menor. Eso es una señal de **riesgo/cuándo**, no de dirección, y por sí sola no genera expectativa positiva porque el contrato es simétrico en la dirección y el coste siempre resta.
