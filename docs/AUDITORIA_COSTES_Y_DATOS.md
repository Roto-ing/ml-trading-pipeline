# Auditoría de costes y datos (EUR/USD M15)

> Generado por `python -m ml_trading_pipeline.cost_audit` (corrida `20261108T055418Z`). Solo barras de desarrollo; holdout sellado.

## 1. Qué hay y qué no hay

| Dato | Disponible | Evidencia |
|---|---|---|
| Spread por vela (`<SPREAD>` del export M15/M5) | sí, pero **todo 0** | inutilizable |
| Ticks históricos bid/ask (MT5 demo Zero) | sí | 30,877 ticks muestreados; primer tick muestreado 2026-01-07 00:41:01.225000+00:00 |
| Comisión por lote | declarada (7 USD RT) | no verificable en la cuenta demo (el terminal no la expone) |
| Swap | `swap_long/short` en `symbol_info` | irrelevante: retención ≤ 24 barras (6 h) |
| Deslizamiento observado | ninguno (ledger paper vacío) | no medible |
| Zona horaria / símbolo / tipo de cuenta | UTC; `EURUSDz`; demo *Zero* | ver §2 |

### Registro de datos

| file | symbol | tf | rows | first | last | sha256 | gaps_weekend | gaps_intraweek | spread_field_nonzero |
|---|---|---|---|---|---|---|---|---|---|
| eurusd_m15_mt5.csv | EURUSDz | M15 | 99999 | 2022-11-02 02:45:00+00:00 | 2026-11-06 21:30:00+00:00 | c806009ff7948d90 | 207 | 4 | n/d |
| eurusd_m5_mt5.csv | EURUSDz | M5 | 99999 | 2025-07-07 05:00:00+00:00 | 2026-11-06 21:50:00+00:00 | 567ccdffdf9584f2 | 69 | 2 | n/d |
| gbpusd_m15_mt5.csv | GBPUSDz | M15 | 100583 | 2022-10-25 00:00:00+00:00 | 2026-11-06 21:30:00+00:00 | 9cb1e643497e44ba | 208 | 4 | n/d |
| usdjpy_m15_mt5.csv | USDJPYz | M15 | 100393 | 2022-10-27 00:00:00+00:00 | 2026-11-06 21:30:00+00:00 | b915c62f45434f8f | 208 | 4 | n/d |
| dxy_m15_mt5.csv | DXYz | M15 | 100643 | 2022-10-21 00:00:00+00:00 | 2026-11-06 21:30:00+00:00 | 5d872db5035370b5 | 209 | 7 | n/d |
| eurusd.csv | EURUSDz | H1 | 35130 | 2021-01-03 22:00:00+00:00 | 2026-08-21 20:00:00+00:00 | 3590da3558aca454 | 291 | 4 | n/d |


### Metadatos MT5 (sin login ni nombre)

```json
{
 "symbol": "EURUSDz",
 "symbol_info": {
  "digits": 5,
  "point": 1e-05,
  "spread": 6,
  "spread_float": true,
  "trade_contract_size": 100000.0,
  "swap_long": -5.6,
  "swap_short": 0.0,
  "swap_mode": 1,
  "trade_stops_level": 0,
  "trade_freeze_level": 0,
  "trade_calc_mode": 0,
  "trade_exemode": 2,
  "volume_min": 0.01,
  "volume_max": 200.0,
  "volume_step": 0.01,
  "currency_profit": "USD",
  "path": "Zero\\Forex\\EURUSDz"
 },
 "account": {
  "trade_mode": 0,
  "leverage": 2000,
  "currency": "USD",
  "company": "Exness Technologies Ltd",
  "margin_mode": 2,
  "trade_allowed": true,
  "commission_blocked": 0.0
 }
}
```

## 2. Spread observado en ticks (pips)

Muestra: 30,877 ticks en 40 días laborables aleatorios (3 min por hora).

| session | n_ticks | mean | median | p90 | p99 | max | frac_gt_0 |
|---|---|---|---|---|---|---|---|
| asia | 6110 | 0 | 0 | 0 | 0 | 0 | 0 |
| londres | 7172 | 0 | 0 | 0 | 0 | 0 | 0 |
| solape_ny | 9896 | 0 | 0 | 0 | 0 | 0 | 0 |
| tarde | 7699 | 0.06952 | 0 | 0 | 2.1 | 3.2 | 0.03819 |


Por hora UTC:

| hour | n_ticks | mean | median | p90 | p99 | max | frac_gt_0 |
|---|---|---|---|---|---|---|---|
| 0 | 825 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 1148 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 938 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 629 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 590 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 672 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6 | 1308 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7 | 1795 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | 1557 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9 | 1223 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | 1285 | 0 | 0 | 0 | 0 | 0 | 0 |
| 11 | 1312 | 0 | 0 | 0 | 0 | 0 | 0 |
| 12 | 2043 | 0 | 0 | 0 | 0 | 0 | 0 |
| 13 | 2452 | 0 | 0 | 0 | 0 | 0 | 0 |
| 14 | 2993 | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 | 2408 | 0 | 0 | 0 | 0 | 0 | 0 |
| 16 | 1787 | 0 | 0 | 0 | 0 | 0 | 0 |
| 17 | 1340 | 0 | 0 | 0 | 0 | 0 | 0 |
| 18 | 1581 | 0 | 0 | 0 | 0 | 0 | 0 |
| 19 | 1419 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20 | 624 | 0 | 0 | 0 | 0 | 0 | 0 |
| 21 | 337 | 1.106 | 1.2 | 2.1 | 2.3 | 2.3 | 0.632 |
| 22 | 288 | 0.5625 | 0 | 2.7 | 3.1 | 3.2 | 0.2778 |
| 23 | 323 | 0.001548 | 0 | 0 | 0 | 0.5 | 0.003096 |


Por día de la semana (0 = lunes):

| weekday | n_ticks | mean | median | p90 | p99 | max | frac_gt_0 |
|---|---|---|---|---|---|---|---|
| 0 | 5872 | 0.01315 | 0 | 0 | 0 | 2.1 | 0.008174 |
| 1 | 3609 | 0.05658 | 0 | 0 | 2.1 | 2.3 | 0.02799 |
| 2 | 8818 | 0.0175 | 0 | 0 | 0.5 | 3 | 0.01021 |
| 3 | 8702 | 0.01143 | 0 | 0 | 0 | 3.2 | 0.00632 |
| 4 | 3876 | 0 | 0 | 0 | 0 | 0 | 0 |


**Lectura:** mediana 0.00 pip y media 0.017 pip frente a 0.80 pip del contrato; solo el 0.95 % de los ticks tiene spread > 0. Todo el spread observado se concentra en el **rollover (21–22 UTC)**: hora 21: media 1.11, p90 2.10, máx 2.3 pip; hora 22: media 0.56, p90 2.70, máx 3.2 pip. Fuera del rollover el spread medido es **menor** que el contrato (la demo *Zero* es comisión pura): se documenta, pero **no se reduce el coste del contrato** (no hay slippage ni rechazos en una demo, el histórico de ticks es corto y empieza en 2026-01, casi todo posterior al corte de desarrollo).

## 3. Modelos de coste

| modelo | evidencia | spread_por_sesión | por_tercil_vol | rollover | nota |
|---|---|---|---|---|---|
| fixed | contract | {"asia": 0.8, "londres": 0.8, "solape_ny": 0.8, "tarde": 0.8} | — | — | 0.8 pip fijo (contrato primario) |
| empirical_by_session | measured | {"asia": 0.0, "londres": 0.0, "solape_ny": 0.0, "tarde": 0.06951552149629794} | — | 0.8555 | media de spread por tick MT5 (demo Zero) por sesión + media medida en 21–22 UTC; es una SENSIBILIDAD, no sustituye al contrato |
| empirical_by_volatility | measured | — | (0.025629774093938563, 0.00786961437005383, 0.03567383918459529) | — | media de spread por tercil de ATR (ticks MT5, ATR de la última vela cerrada) |
| worst_case | assumption | {"asia": 1.6, "londres": 1.6, "solape_ny": 1.6, "tarde": 2.100000000000435} | — | 3.2 | estrés SUPUESTO: max(2×0.8, p99 medido) por sesión y max(4×0.8, p99 medido) en 21–22 UTC; no es una medición del coste esperado |


Los modelos empíricos **degradan al contrato** cuando no hay muestra suficiente (`evidencia = none`): así no aparece ninguna «mejora» por un coste que no se midió. `worst_case` es un estrés supuesto, no una medición.

## 4. Coste del contrato en unidades de riesgo (R)

Coste de ida y vuelta = 0.8 pip de spread + 0.7 pip de comisión = 1.5 pip. En R = 1.5 / stop_pips. **Esto es lo que determina dónde puede haber edge**: con un stop de ~6 pips (mediana) el coste son ≈0.23 R por operación y el win rate de equilibrio 1:1 sube a ≈ 61 %.

**Por sesión (0–7 asia, 7–12 londres, 12–16 solape NY, 16–24 tarde)**

| session | n | stop_pips_median | cost_r_mean | cost_r_p90 | break_even_win_rate_1to1 |
|---|---|---|---|---|---|
| asia | 11282 | 6.026 | 0.2553 | 0.3598 | 0.6277 |
| londres | 10968 | 5.901 | 0.2584 | 0.3625 | 0.6292 |
| solape_ny | 12442 | 6.566 | 0.233 | 0.3217 | 0.6165 |
| tarde | 24755 | 6.758 | 0.2286 | 0.318 | 0.6143 |


**Por tercil de ATR**

| atr_tercile | n | stop_pips_median | cost_r_mean | cost_r_p90 | break_even_win_rate_1to1 |
|---|---|---|---|---|---|
| alta | 19816 | 8.623 | 0.168 | 0.2016 | 0.584 |
| baja | 19816 | 4.892 | 0.3177 | 0.3824 | 0.6589 |
| media | 19815 | 6.397 | 0.2346 | 0.257 | 0.6173 |


**Por hora UTC**

| hour | n | stop_pips_median | cost_r_mean | cost_r_p90 | break_even_win_rate_1to1 |
|---|---|---|---|---|---|
| 0 | 2398 | 6.061 | 0.2544 | 0.3532 | 0.6272 |
| 1 | 2284 | 6.023 | 0.2564 | 0.3568 | 0.6282 |
| 2 | 2097 | 5.977 | 0.2576 | 0.3601 | 0.6288 |
| 3 | 1672 | 5.923 | 0.2585 | 0.3654 | 0.6292 |
| 4 | 1154 | 6.041 | 0.2547 | 0.366 | 0.6273 |
| 5 | 836 | 6.169 | 0.2488 | 0.3601 | 0.6244 |
| 6 | 841 | 6.099 | 0.2507 | 0.3603 | 0.6253 |
| 7 | 1324 | 5.767 | 0.2611 | 0.371 | 0.6306 |
| 8 | 1982 | 5.793 | 0.2626 | 0.3674 | 0.6313 |
| 9 | 2377 | 5.939 | 0.2588 | 0.3627 | 0.6294 |
| 10 | 2615 | 5.974 | 0.2565 | 0.3605 | 0.6283 |
| 11 | 2670 | 5.963 | 0.2555 | 0.3595 | 0.6277 |
| 12 | 2856 | 6.078 | 0.2502 | 0.3464 | 0.6251 |
| 13 | 3103 | 6.387 | 0.239 | 0.3263 | 0.6195 |
| 14 | 3223 | 6.774 | 0.2263 | 0.3098 | 0.6132 |
| 15 | 3260 | 7.033 | 0.2188 | 0.302 | 0.6094 |
| 16 | 3269 | 7.141 | 0.2165 | 0.2997 | 0.6083 |
| 17 | 3254 | 7.106 | 0.2174 | 0.3007 | 0.6087 |
| 18 | 3235 | 7.025 | 0.2193 | 0.3036 | 0.6097 |
| 19 | 3216 | 6.952 | 0.2227 | 0.3072 | 0.6113 |
| 20 | 3164 | 6.759 | 0.2285 | 0.3161 | 0.6142 |
| 21 | 3052 | 6.527 | 0.2359 | 0.3251 | 0.618 |
| 22 | 2931 | 6.305 | 0.2437 | 0.334 | 0.6219 |
| 23 | 2634 | 6.141 | 0.2508 | 0.3479 | 0.6254 |


**Por día (0 = lunes)**

| weekday | n | stop_pips_median | cost_r_mean | cost_r_p90 | break_even_win_rate_1to1 |
|---|---|---|---|---|---|
| 0 | 11766 | 6.282 | 0.2409 | 0.337 | 0.6205 |
| 1 | 11172 | 6.22 | 0.2474 | 0.3417 | 0.6237 |
| 2 | 12306 | 6.263 | 0.2455 | 0.3426 | 0.6227 |
| 3 | 12492 | 6.648 | 0.2322 | 0.3254 | 0.6161 |
| 4 | 10076 | 6.576 | 0.2344 | 0.3346 | 0.6172 |
| 6 | 1635 | 6.397 | 0.2384 | 0.3275 | 0.6192 |


## 5. Baselines bajo cada modelo de coste (R neto medio por operación, un trade abierto)

Solo desarrollo, sin selección ni ajuste: **referencias**, no estrategias. Cualquier modelo candidato debe superarlas **y** ser positivo.

| barrier | baseline | empirical_by_session | empirical_by_volatility | fixed | worst_case |
|---|---|---|---|---|---|
| h16_tp2_sl2 | aleatorio_50_50 | -0.05825 | -0.05496 | -0.1221 | -0.1919 |
| h16_tp2_sl2 | momentum_16 | -0.08054 | -0.07853 | -0.1391 | -0.2142 |
| h16_tp2_sl2 | primaria_actual | -0.09024 | -0.08972 | -0.1492 | -0.2234 |
| h16_tp2_sl2 | siempre_LONG | -0.04948 | -0.04649 | -0.111 | -0.188 |
| h16_tp2_sl2 | siempre_SHORT | -0.08594 | -0.08331 | -0.1392 | -0.2189 |
| h3_tp1_sl1 | aleatorio_50_50 | -0.146 | -0.1359 | -0.2579 | -0.4228 |
| h3_tp1_sl1 | momentum_16 | -0.151 | -0.1409 | -0.2631 | -0.4294 |
| h3_tp1_sl1 | primaria_actual | -0.1544 | -0.1523 | -0.2793 | -0.4261 |
| h3_tp1_sl1 | siempre_LONG | -0.1352 | -0.1258 | -0.2468 | -0.4127 |
| h3_tp1_sl1 | siempre_SHORT | -0.1447 | -0.1347 | -0.2585 | -0.4254 |
| h8_tp1.5_sl1 | aleatorio_50_50 | -0.1349 | -0.129 | -0.247 | -0.4031 |
| h8_tp1.5_sl1 | momentum_16 | -0.1415 | -0.137 | -0.2548 | -0.4073 |
| h8_tp1.5_sl1 | primaria_actual | -0.1612 | -0.1614 | -0.2845 | -0.4236 |
| h8_tp1.5_sl1 | siempre_LONG | -0.119 | -0.1129 | -0.2343 | -0.3862 |
| h8_tp1.5_sl1 | siempre_SHORT | -0.1429 | -0.1374 | -0.2585 | -0.4154 |


Con costes ×1.5:

| barrier | baseline | empirical_by_session | empirical_by_volatility | fixed | worst_case |
|---|---|---|---|---|---|
| h16_tp2_sl2 | aleatorio_50_50 | -0.0884 | -0.08216 | -0.1766 | -0.2896 |
| h16_tp2_sl2 | momentum_16 | -0.1101 | -0.1086 | -0.2011 | -0.3105 |
| h16_tp2_sl2 | primaria_actual | -0.1194 | -0.1189 | -0.2091 | -0.3203 |
| h16_tp2_sl2 | siempre_LONG | -0.07939 | -0.07536 | -0.1697 | -0.2831 |
| h16_tp2_sl2 | siempre_SHORT | -0.1163 | -0.1121 | -0.2009 | -0.3153 |
| h3_tp1_sl1 | aleatorio_50_50 | -0.2081 | -0.1942 | -0.3772 | -0.628 |
| h3_tp1_sl1 | momentum_16 | -0.2138 | -0.1984 | -0.3822 | -0.6296 |
| h3_tp1_sl1 | primaria_actual | -0.2125 | -0.2097 | -0.3981 | -0.6144 |
| h3_tp1_sl1 | siempre_LONG | -0.1977 | -0.1836 | -0.3656 | -0.619 |
| h3_tp1_sl1 | siempre_SHORT | -0.2074 | -0.1929 | -0.379 | -0.629 |
| h8_tp1.5_sl1 | aleatorio_50_50 | -0.1951 | -0.1881 | -0.368 | -0.6072 |
| h8_tp1.5_sl1 | momentum_16 | -0.202 | -0.1944 | -0.3731 | -0.6123 |
| h8_tp1.5_sl1 | primaria_actual | -0.2195 | -0.2183 | -0.3996 | -0.6115 |
| h8_tp1.5_sl1 | siempre_LONG | -0.1795 | -0.1708 | -0.3524 | -0.5899 |
| h8_tp1.5_sl1 | siempre_SHORT | -0.2037 | -0.1957 | -0.3777 | -0.6147 |


## 6. Contrato (disparo con mid) frente a disparo con bid/ask

El contrato evalúa SL/TP contra el High/Low *mid* y penaliza la salida con spread/2. En un broker real un LONG dispara contra el **bid** (la barrera se toca `spread/2` más tarde para el TP y antes para el SL) y se ejecuta a ese precio. Comprobación de que el vector reproduce el kernel (diferencia máxima, pips): {'max_abs_diff_side1': 0.0, 'max_abs_diff_side-1': 0.0}.

| barrier | spread | side | n | mean_net_pips_contract | mean_net_pips_quote_aware | delta_pips_quote_minus_contract | delta_R | pct_tp_contract | pct_tp_quote | pct_sl_contract | pct_sl_quote |
|---|---|---|---|---|---|---|---|---|---|---|---|
| h8_tp1.5_sl1 | 0.3 | 1 | 59447 | -0.8745 | -0.872 | 0.002427 | 0.0003443 | 25.97 | 25.24 | 46.08 | 47.13 |
| h8_tp1.5_sl1 | 0.3 | -1 | 59447 | -1.222 | -1.223 | -0.0007289 | -0.000252 | 25.5 | 24.75 | 47.2 | 48.3 |
| h8_tp1.5_sl1 | 0.8 | 1 | 59447 | -1.366 | -1.355 | 0.01084 | 0.001898 | 24.79 | 22.98 | 47.82 | 50.57 |
| h8_tp1.5_sl1 | 0.8 | -1 | 59447 | -1.727 | -1.716 | 0.01075 | 0.0007647 | 24.26 | 22.44 | 49.05 | 52.01 |
| h8_tp1.5_sl1 | 1.5 | 1 | 59447 | -2.059 | -2.047 | 0.01182 | 0.002119 | 23.2 | 19.8 | 50.22 | 55.86 |
| h8_tp1.5_sl1 | 1.5 | -1 | 59447 | -2.414 | -2.386 | 0.0286 | 0.004131 | 22.66 | 19.36 | 51.61 | 57.26 |
| h16_tp2_sl2 | 0.3 | 1 | 59447 | -0.6507 | -0.6642 | -0.01343 | -0.0009478 | 32.01 | 31.43 | 32.56 | 33.12 |
| h16_tp2_sl2 | 0.3 | -1 | 59447 | -1.469 | -1.472 | -0.003388 | -0.0005646 | 31 | 30.46 | 33.66 | 34.26 |
| h16_tp2_sl2 | 0.8 | 1 | 59447 | -1.164 | -1.155 | 0.009521 | 0.0004971 | 31.07 | 29.67 | 33.5 | 34.9 |
| h16_tp2_sl2 | 0.8 | -1 | 59447 | -1.969 | -1.972 | -0.003282 | -0.0002365 | 30.13 | 28.74 | 34.61 | 36.13 |
| h16_tp2_sl2 | 1.5 | 1 | 59447 | -1.857 | -1.866 | -0.008287 | -0.0006473 | 29.83 | 27.27 | 34.74 | 37.58 |
| h16_tp2_sl2 | 1.5 | -1 | 59447 | -2.673 | -2.667 | 0.006682 | 0.0007606 | 28.91 | 26.56 | 35.95 | 38.92 |
| h3_tp1_sl1 | 0.3 | 1 | 59447 | -0.9903 | -0.9895 | 0.0007985 | -0.0001044 | 26.89 | 25.92 | 29.74 | 30.76 |
| h3_tp1_sl1 | 0.3 | -1 | 59447 | -1.131 | -1.133 | -0.001375 | -0.000129 | 26.79 | 25.81 | 29.71 | 30.74 |
| h3_tp1_sl1 | 0.8 | 1 | 59447 | -1.489 | -1.485 | 0.003963 | 0.0005639 | 25.26 | 22.88 | 31.44 | 34.37 |
| h3_tp1_sl1 | 0.8 | -1 | 59447 | -1.634 | -1.633 | 0.0006085 | -0.0001372 | 25.2 | 22.85 | 31.48 | 34.5 |
| h3_tp1_sl1 | 1.5 | 1 | 59447 | -2.187 | -2.165 | 0.02233 | 0.002992 | 23.17 | 19.09 | 33.98 | 39.86 |
| h3_tp1_sl1 | 1.5 | -1 | 59447 | -2.33 | -2.299 | 0.03164 | 0.004359 | 23.15 | 19.32 | 34.07 | 40.04 |


## 7. Ambigüedad intrabar TP/SL resuelta con M5

* `h8_tp1.5_sl1` lado 1: 50 empates TP/SL en la misma vela M15 de 10464 señales (0.48 %); M5 resuelve 28 → TP primero 46.4 %; sin resolver 22; efecto medio sobre todas las señales si se usara el orden M5: +0.0194 pips.
* `h8_tp1.5_sl1` lado -1: 58 empates TP/SL en la misma vela M15 de 10464 señales (0.55 %); M5 resuelve 29 → TP primero 20.7 %; sin resolver 29; efecto medio sobre todas las señales si se usara el orden M5: +0.0089 pips.
* `h16_tp2_sl2` lado 1: 45 empates TP/SL en la misma vela M15 de 10464 señales (0.43 %); M5 resuelve 14 → TP primero 78.6 %; sin resolver 31; efecto medio sobre todas las señales si se usara el orden M5: +0.0232 pips.
* `h16_tp2_sl2` lado -1: 46 empates TP/SL en la misma vela M15 de 10464 señales (0.44 %); M5 resuelve 16 → TP primero 25.0 %; sin resolver 30; efecto medio sobre todas las señales si se usara el orden M5: +0.0093 pips.
* `h3_tp1_sl1` lado 1: 72 empates TP/SL en la misma vela M15 de 10464 señales (0.69 %); M5 resuelve 53 → TP primero 49.1 %; sin resolver 19; efecto medio sobre todas las señales si se usara el orden M5: +0.0316 pips.
* `h3_tp1_sl1` lado -1: 80 empates TP/SL en la misma vela M15 de 10464 señales (0.76 %); M5 resuelve 61 → TP primero 45.9 %; sin resolver 19; efecto medio sobre todas las señales si se usara el orden M5: +0.0327 pips.

El contrato (SL primero) es conservador cuando M5 dice «TP primero» y exacto cuando dice «SL primero». La dependencia del resultado respecto a esta convención es el efecto medio de arriba (la ventana M5 empieza 2025-07-07: solo ~6.5 meses de desarrollo).

## 8. Qué NO se puede concluir

* El spread real de una cuenta con dinero real, el deslizamiento y los rechazos no están medidos. Con costes de 0.8 pip + 0.7 pip el coste del contrato es ≈0.23 R (mediana); si la cuenta real tuviera un spread efectivo cercano a 0.1 pip + 0.7 pip de comisión sería ≈0.13 R: mejor, pero **no se puede apoyar un resultado en esa suposición**.
* Para convertir esta auditoría en evidencia empírica hace falta registrar, durante el paper trading, cada quote y fill (la capa de ejecución pendiente ya lo hace en `execution_audit.csv`).
