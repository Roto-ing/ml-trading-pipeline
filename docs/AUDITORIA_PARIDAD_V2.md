# Auditoría de paridad V2 (secuencias, costes ×1/×1.5/×2, tamaño real de posición, órdenes pendientes, selección anidada)

> Generado por `python -m ml_trading_pipeline.execution_parity_v2` (corrida `20261108T134333Z`, semilla 11). Solo lee barras de **desarrollo**; el holdout sellado no se abre (0 filas leídas). Complementa `docs/AUDITORIA_PARIDAD_EJECUCION.md` (V1).

## 1. Veredicto

* **Por operación (×1, ×1.5, ×2):** 7,200 liquidaciones reales × 4 implementaciones (etiqueta, motor alpha, backtester, paper) contra la referencia independiente: 432,000 comparaciones de campo, **0 discrepancias** (por multiplicador: ×1 0, ×1.5 0, ×2 0).
* **Por secuencia:** 74 casos (1,135,050 señales, 464,120 operaciones) — **74/74 aprobados**; 11,547,095 comparaciones de campo y 0 discrepancias; diferencia máxima de la curva de equity 7.17e-10 USD.
* **Órdenes pendientes:** invariantes de la vela efectiva **se cumplen** en 2,000 órdenes simuladas sobre señales reales (violaciones: {'filled_in_other_candle': 0, 'filled_but_not_executed_candle': 0, 'expiry_mismatch_vs_backtest_time_exit': 0, 'filled_after_900s': 0, 'filled_with_wrong_expiry_anchor': 0}).
* **Selección anidada:** prueba empírica de ausencia de fuga **superada**.
* **Resultado global:** **APROBADA**.

### Qué cambió en el código por esta auditoría

1. `pending_orders.evaluate_quote` calcula la vela **efectivamente ejecutada** (`executed_candle`) y cancela (`quote_in_later_candle`) cualquier fill que no caiga en `t+1`, aunque la ventana de tolerancia fuera mayor que una vela. `live._process_pending` fija `entry_time` y, con él, `expiry_time` desde esa vela, no desde la prevista. Antes, con una ventana ≥ 900 s, un fill de la vela `t+2` se habría registrado como entrada de `t+1` y la expiración TIME habría salido una vela antes de lo debido.
2. `execution_audit.csv` guarda `executed_candle` y `candle_matches_plan`; `execution_monitor` agrega la comparación diaria Open[t+1] histórico vs fill observado, el spread por hora y el coste observado vs asumido.
3. `ForexBacktester` dejaba operar barras con ratio de volatilidad **NaN** (`NaN < 0.90` es falso) mientras que el motor alpha (`exec_ok`) y la referencia las excluyen; ahora un ratio desconocido bloquea la entrada (`not ratio >= mínimo`). Solo afecta a las 154 primeras barras (calentamiento: 99 con ATR válido) y no cambia ningún resultado anterior, pero era una inconsistencia real entre motores; el caso «datos faltantes» lo verifica.
4. Se añaden las pruebas `tests/test_pending_effective_candle.py` y `tests/test_parity_v2.py`.

## 2. Qué añade V2 respecto a V1

| aspecto | V1 | V2 |
|---|---|---|
| costes | ×1 contra la referencia; ×1.5/×2 solo motor ↔ backtester en R | ×1/×1.5/×2 contra la referencia independiente, en R, pips y USD |
| unidad | operación aislada y secuencias en R | además lotes, USD, comisión, riesgo planeado/efectivo, curva de equity y drawdown |
| secuencias | motor ↔ backtester (mismas operaciones y R) | referencia secuencial independiente que decide también la posición única y reentradas; sesión, puerta de stop, estratos de ATR, LONG/SHORT |
| ejecución live | capa pendiente con tolerancias | vela efectivamente ejecutada, expiración desde ella y comparación diaria |
| selección anidada | solo documentada | prueba de perturbación del futuro + estabilidad por fold |

## 3. Paridad por operación a ×1, ×1.5 y ×2

Muestra estratificada (barrera × lado × tercil de ATR × sesión × causa de salida, con empates TP/SL en la misma barra) y spreads 0.3/0.8/1.5/3.0 pips asignados cíclicamente; cada operación se liquida a los tres multiplicadores (que escalan spread, slippage y comisión).

| impl | field | n_compared | n_mismatch | max_abs_diff | tolerance |
|---|---|---|---|---|---|
| alpha | bars_held | 7200 | 0 | 0 | 0 |
| alpha | cost_pips | 7200 | 0 | 8.882e-16 | 1e-09 |
| alpha | entry_time | 7200 | 0 | 0 | 0 |
| alpha | exit_time | 7200 | 0 | 0 | 0 |
| alpha | net_pips | 7200 | 0 | 0 | 1e-09 |
| alpha | r_multiple | 7200 | 0 | 0 | 1e-09 |
| alpha | signal_time | 7200 | 0 | 0 | 0 |
| alpha | win | 7200 | 0 | 0 | 0 |
| backtest | bars_held | 7200 | 0 | 0 | 0 |
| backtest | commission | 7200 | 0 | 1.375e-11 | 1e-06 |
| backtest | cost_cash | 7200 | 0 | 6.341e-11 | 1e-06 |
| backtest | cost_pips | 7200 | 0 | 0 | 1e-09 |
| backtest | direction | 7200 | 0 | 0 | 0 |
| backtest | effective_risk | 7200 | 0 | 3.155e-11 | 1e-06 |
| backtest | entry | 7200 | 0 | 0 | 1e-12 |
| backtest | entry_raw | 7200 | 0 | 0 | 1e-12 |
| backtest | entry_time | 7200 | 0 | 0 | 0 |
| backtest | exit | 7200 | 0 | 0 | 1e-12 |
| backtest | exit_raw | 7200 | 0 | 0 | 1e-12 |
| backtest | exit_time | 7200 | 0 | 0 | 0 |
| backtest | lots | 7200 | 0 | 9.819e-13 | 1e-09 |
| backtest | net_pips | 7200 | 0 | 0 | 1e-09 |
| backtest | planned_risk | 7200 | 0 | 0 | 1e-06 |
| backtest | pnl | 7200 | 0 | 6.656e-11 | 1e-06 |
| backtest | r_multiple | 7200 | 0 | 0 | 1e-09 |
| backtest | reason | 7200 | 0 | 0 | 0 |
| backtest | signal_time | 7200 | 0 | 0 | 0 |
| backtest | stop | 7200 | 0 | 0 | 1e-12 |
| backtest | take_profit | 7200 | 0 | 0 | 1e-12 |
| backtest | win | 7200 | 0 | 0 | 0 |
| label | bars_held | 7200 | 0 | 0 | 0 |
| label | cost_pips | 7200 | 0 | 0 | 1e-09 |
| label | entry_time | 7200 | 0 | 0 | 0 |
| label | exit_time | 7200 | 0 | 0 | 0 |
| label | net_pips | 7200 | 0 | 0 | 1e-09 |
| label | r_multiple | 7200 | 0 | 0 | 1e-09 |
| label | signal_time | 7200 | 0 | 0 | 0 |
| label | win | 7200 | 0 | 0 | 0 |
| paper | bars_held | 7200 | 0 | 0 | 0 |
| paper | commission | 7200 | 0 | 1.375e-11 | 1e-06 |
| paper | cost_cash | 7200 | 0 | 6.341e-11 | 1e-06 |
| paper | cost_pips | 7200 | 0 | 0 | 1e-09 |
| paper | direction | 7200 | 0 | 0 | 0 |
| paper | effective_risk | 7200 | 0 | 3.155e-11 | 1e-06 |
| paper | entry | 7200 | 0 | 0 | 1e-12 |
| paper | entry_raw | 7200 | 0 | 0 | 1e-12 |
| paper | entry_time | 7200 | 0 | 0 | 0 |
| paper | exit | 7200 | 0 | 0 | 1e-12 |
| paper | exit_raw | 7200 | 0 | 0 | 1e-12 |
| paper | exit_time | 7200 | 0 | 0 | 0 |
| paper | lots | 7200 | 0 | 9.819e-13 | 1e-09 |
| paper | net_pips | 7200 | 0 | 0 | 1e-09 |
| paper | planned_risk | 7200 | 0 | 0 | 1e-06 |
| paper | pnl | 7200 | 0 | 6.656e-11 | 1e-06 |
| paper | r_multiple | 7200 | 0 | 0 | 1e-09 |
| paper | reason | 7200 | 0 | 0 | 0 |
| paper | signal_time | 7200 | 0 | 0 | 0 |
| paper | stop | 7200 | 0 | 0 | 1e-12 |
| paper | take_profit | 7200 | 0 | 0 | 1e-12 |
| paper | win | 7200 | 0 | 0 | 0 |


## 4. Paridad por secuencia (un solo trade abierto)

Cada caso genera una secuencia de señales sobre barras reales de desarrollo; se compara el motor alpha (`_select` + `_trade_arrays`, solo R) y `ForexBacktester` con una referencia **secuencial** escrita aparte (decide la posición única y la reentrada en la barra de salida, dimensiona lotes con la equity del momento y lleva la curva de equity).

| group | casos | señales | operaciones_bt | aprobados | max_dif_equity_usd | max_dif_r_alpha |
|---|---|---|---|---|---|---|
| consecutivas | 4 | 235344 | 71022 | 4 | 1.783e-10 | 0 |
| estrato ATR | 9 | 26780 | 19085 | 9 | 2.674e-10 | 0 |
| filtro de volatilidad | 2 | 35705 | 18635 | 2 | 2.383e-10 | — |
| lado | 4 | 47465 | 30348 | 4 | 1.214e-10 | 0 |
| núcleo | 36 | 556674 | 260641 | 36 | 2.165e-10 | 0 |
| puerta de stop | 6 | 13731 | 7649 | 6 | 1.392e-10 | 0 |
| sesión | 7 | 165640 | 19559 | 7 | 1.946e-10 | 0 |
| tamaño | 6 | 53711 | 37181 | 6 | 7.167e-10 | 0 |


Campos comparados (agregados sobre todos los casos):

| impl | field | n_compared | n_mismatch | max_abs_diff | tolerance |
|---|---|---|---|---|---|
| alpha | bars_held | 445485 | 0 | 0 | 0 |
| alpha | cost_pips | 445485 | 0 | 1.035e-12 | 1e-09 |
| alpha | r_multiple | 445485 | 0 | 0 | 1e-09 |
| backtest | bars_held | 464120 | 0 | 0 | 0 |
| backtest | commission | 464120 | 0 | 1.002e-11 | 1e-06 |
| backtest | cost_cash | 464120 | 0 | 2.147e-11 | 1e-06 |
| backtest | cost_pips | 464120 | 0 | 0 | 1e-09 |
| backtest | direction | 464120 | 0 | 0 | 0 |
| backtest | effective_risk | 464120 | 0 | 5.821e-11 | 1e-06 |
| backtest | entry | 464120 | 0 | 0 | 1e-12 |
| backtest | entry_raw | 464120 | 0 | 0 | 1e-12 |
| backtest | entry_time | 464120 | 0 | 0 | 0 |
| backtest | exit | 464120 | 0 | 0 | 1e-12 |
| backtest | exit_raw | 464120 | 0 | 0 | 1e-12 |
| backtest | exit_time | 464120 | 0 | 0 | 0 |
| backtest | lot_capped | 464120 | 0 | 0 | 0 |
| backtest | lots | 464120 | 0 | 1.432e-12 | 1e-09 |
| backtest | net_pips | 464120 | 0 | 0 | 1e-09 |
| backtest | planned_risk | 464120 | 0 | 7.162e-12 | 1e-06 |
| backtest | pnl | 464120 | 0 | 7.441e-11 | 1e-06 |
| backtest | r_multiple | 464120 | 0 | 0 | 1e-09 |
| backtest | reason | 464120 | 0 | 0 | 0 |
| backtest | signal_time | 464120 | 0 | 0 | 0 |
| backtest | stop | 464120 | 0 | 0 | 1e-12 |
| backtest | take_profit | 464120 | 0 | 0 | 1e-12 |


Sin discrepancias en: marcas de tiempo de señal/entrada/salida, dirección, entrada y salida (cruda y rellenada), SL/TP, motivo de salida, barras sostenidas, coste en pips y en USD, comisión, R, PnL, lotes, riesgo planeado y efectivo; la curva de equity y el drawdown máximo del backtester coinciden con la referencia.

### Casos

| group | case | cost_mult | session | signals | trades_ref | trades_bt | trades_alpha | reentries_on_exit_bar | equity_max_abs_diff | alpha_r_max_abs_diff | passed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| núcleo | h3_tp1_sl1 ×1 dens 3% | 1 | 24h | 1773 | 1711 | 1711 | 1711 | 55 | 1.301e-10 | 0 | True |
| núcleo | h3_tp1_sl1 ×1 dens 15% | 1 | 24h | 8927 | 7549 | 7549 | 7549 | 1087 | 8.959e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×1 dens 60% | 1 | 24h | 35839 | 21154 | 21154 | 21154 | 12375 | 6.639e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×1.5 dens 3% | 1.5 | 24h | 1758 | 1681 | 1681 | 1681 | 58 | 1.273e-10 | 0 | True |
| núcleo | h3_tp1_sl1 ×1.5 dens 15% | 1.5 | 24h | 9027 | 7627 | 7627 | 7627 | 1154 | 7.913e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×1.5 dens 60% | 1.5 | 24h | 35713 | 21125 | 21125 | 21125 | 12178 | 7.503e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×2 dens 3% | 2 | 24h | 1840 | 1761 | 1761 | 1761 | 51 | 3.638e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×2 dens 15% | 2 | 24h | 8957 | 7586 | 7586 | 7586 | 1080 | 7.003e-11 | 0 | True |
| núcleo | h3_tp1_sl1 ×2 dens 60% | 2 | 24h | 35803 | 21153 | 21153 | 21153 | 12382 | 5.912e-11 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1 dens 3% | 1 | 24h | 1732 | 1584 | 1584 | 1584 | 30 | 2.065e-10 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1 dens 15% | 1 | 24h | 8829 | 6139 | 6139 | 6139 | 820 | 1.546e-10 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1 dens 60% | 1 | 24h | 35778 | 14094 | 14094 | 14094 | 8018 | 8.549e-11 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1.5 dens 3% | 1.5 | 24h | 1771 | 1601 | 1601 | 1601 | 46 | 2.165e-10 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1.5 dens 15% | 1.5 | 24h | 8886 | 6195 | 6195 | 6195 | 861 | 1.492e-10 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×1.5 dens 60% | 1.5 | 24h | 35578 | 14193 | 14193 | 14193 | 8134 | 9.14e-11 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×2 dens 3% | 2 | 24h | 1735 | 1603 | 1603 | 1603 | 45 | 5.093e-11 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×2 dens 15% | 2 | 24h | 8975 | 6245 | 6245 | 6245 | 857 | 1.455e-10 | 0 | True |
| núcleo | h8_tp1.5_sl1 ×2 dens 60% | 2 | 24h | 35612 | 14299 | 14299 | 14299 | 8098 | 1.132e-10 | 0 | True |
| núcleo | h16_tp2_sl2 ×1 dens 3% | 1 | 24h | 1795 | 1448 | 1448 | 1448 | 38 | 5.457e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×1 dens 15% | 1 | 24h | 8917 | 4331 | 4331 | 4331 | 639 | 5.184e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×1 dens 60% | 1 | 24h | 35505 | 7436 | 7436 | 7436 | 3982 | 5.275e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×1.5 dens 3% | 1.5 | 24h | 1776 | 1457 | 1457 | 1457 | 40 | 1.205e-10 | 0 | True |
| núcleo | h16_tp2_sl2 ×1.5 dens 15% | 1.5 | 24h | 8844 | 4286 | 4286 | 4286 | 531 | 6.548e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×1.5 dens 60% | 1.5 | 24h | 35520 | 7436 | 7436 | 7436 | 4061 | 4.047e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×2 dens 3% | 2 | 24h | 1778 | 1428 | 1428 | 1428 | 28 | 4.366e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×2 dens 15% | 2 | 24h | 8944 | 4364 | 4364 | 4364 | 623 | 8.731e-11 | 0 | True |
| núcleo | h16_tp2_sl2 ×2 dens 60% | 2 | 24h | 35708 | 7423 | 7423 | 7423 | 4080 | 6.639e-11 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1 dens 3% | 1 | 24h | 1802 | 1598 | 1598 | 1598 | 43 | 1.974e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1 dens 15% | 1 | 24h | 8867 | 5854 | 5854 | 5854 | 806 | 1.646e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1 dens 60% | 1 | 24h | 35624 | 13548 | 13548 | 13548 | 7684 | 1.642e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1.5 dens 3% | 1.5 | 24h | 1788 | 1612 | 1612 | 1612 | 34 | 1.046e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1.5 dens 15% | 1.5 | 24h | 9021 | 5927 | 5927 | 5927 | 877 | 7.503e-11 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×1.5 dens 60% | 1.5 | 24h | 35698 | 13782 | 13782 | 13782 | 7812 | 1.173e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×2 dens 3% | 2 | 24h | 1858 | 1657 | 1657 | 1657 | 35 | 1e-10 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×2 dens 15% | 2 | 24h | 8969 | 5832 | 5832 | 5832 | 812 | 6.185e-11 | 0 | True |
| núcleo | h24_tp1.25_sl1 ×2 dens 60% | 2 | 24h | 35727 | 13922 | 13922 | 13922 | 7971 | 6.73e-11 | 0 | True |
| consecutivas | h3_tp1_sl1 reentradas inmediatas (99 % de barras) | 1 | 24h | 58844 | 27999 | 27999 | 27999 | 26946 | 7.276e-11 | 0 | True |
| consecutivas | h8_tp1.5_sl1 reentradas inmediatas (99 % de barras) | 1 | 24h | 58809 | 17419 | 17419 | 17419 | 16519 | 1.783e-10 | 0 | True |
| consecutivas | h16_tp2_sl2 reentradas inmediatas (99 % de barras) | 1 | 24h | 58857 | 8411 | 8411 | 8411 | 7669 | 7.003e-11 | 0 | True |
| consecutivas | h24_tp1.25_sl1 reentradas inmediatas (99 % de barras) | 1 | 24h | 58834 | 17193 | 17193 | 17193 | 16303 | 9.641e-11 | 0 | True |
| estrato ATR | ATR bajo ×1 | 1 | 24h | 2363 | 1726 | 1726 | 1726 | 232 | 2.165e-10 | 0 | True |
| estrato ATR | ATR bajo ×1.5 | 1.5 | 24h | 2425 | 1725 | 1725 | 1725 | 240 | 1.337e-10 | 0 | True |
| estrato ATR | ATR bajo ×2 | 2 | 24h | 2352 | 1701 | 1701 | 1701 | 211 | 2.674e-10 | 0 | True |
| estrato ATR | ATR medio ×1 | 1 | 24h | 3138 | 2203 | 2203 | 2203 | 261 | 1.51e-10 | 0 | True |
| estrato ATR | ATR medio ×1.5 | 1.5 | 24h | 3176 | 2278 | 2278 | 2278 | 300 | 1.31e-10 | 0 | True |
| estrato ATR | ATR medio ×2 | 2 | 24h | 3078 | 2246 | 2246 | 2246 | 285 | 7.003e-11 | 0 | True |
| estrato ATR | ATR alto ×1 | 1 | 24h | 3393 | 2379 | 2379 | 2379 | 299 | 1.05e-10 | 0 | True |
| estrato ATR | ATR alto ×1.5 | 1.5 | 24h | 3521 | 2448 | 2448 | 2448 | 324 | 1.128e-10 | 0 | True |
| estrato ATR | ATR alto ×2 | 2 | 24h | 3334 | 2379 | 2379 | 2379 | 316 | 8.185e-11 | 0 | True |
| sesión | sesión 0–7 h | 1 | 0-7 | 23600 | 1986 | 1986 | 1986 | 557 | 1.51e-10 | 0 | True |
| sesión | sesión 7–12 h | 1 | 7-12 | 23573 | 2662 | 2662 | 2662 | 852 | 1.546e-10 | 0 | True |
| sesión | sesión 12–16 h | 1 | 12-16 | 23551 | 3515 | 3515 | 3515 | 1184 | 1.105e-10 | 0 | True |
| sesión | sesión 16–24 h | 1 | 16-24 | 23729 | 3841 | 3841 | 3841 | 1280 | 1.255e-10 | 0 | True |
| sesión | sesión 7–16 h | 1 | 7-16 | 23749 | 6041 | 6041 | 6041 | 2164 | 1.628e-10 | 0 | True |
| sesión | sesión 12–13 h | 1 | 12-13 | 23674 | 889 | 889 | 889 | 182 | 1.41e-10 | 0 | True |
| sesión | sesión 23–24 h | 1 | 23-24 | 23764 | 625 | 625 | 625 | 29 | 1.946e-10 | 0 | True |
| filtro de volatilidad | ratio de volatilidad NaN en el 5 % de las barras | 1 | 24h | 17750 | 9474 | 9474 | 9766 | 2583 | 2.383e-10 | — | True |
| filtro de volatilidad | ratio de volatilidad 0.5 (< 0.90) en el 10 % de las barras | 1 | 24h | 17955 | 9161 | 9161 | 9757 | 2358 | 1.201e-10 | — | True |
| puerta de stop | puerta stop ≥ 8 pips ×1 | 1 | 24h | 3972 | 2211 | 2211 | 2211 | 608 | 1.392e-10 | 0 | True |
| puerta de stop | puerta stop ≥ 8 pips ×1.5 | 1.5 | 24h | 4011 | 2208 | 2208 | 2208 | 599 | 7.822e-11 | 0 | True |
| puerta de stop | puerta stop ≥ 8 pips ×2 | 2 | 24h | 4057 | 2259 | 2259 | 2259 | 602 | 1.11e-10 | 0 | True |
| puerta de stop | puerta stop ≥ 12 pips ×1 | 1 | 24h | 563 | 312 | 312 | 312 | 79 | 7.003e-11 | 0 | True |
| puerta de stop | puerta stop ≥ 12 pips ×1.5 | 1.5 | 24h | 552 | 329 | 329 | 329 | 88 | 4.002e-11 | 0 | True |
| puerta de stop | puerta stop ≥ 12 pips ×2 | 2 | 24h | 576 | 330 | 330 | 330 | 87 | 7.64e-11 | 0 | True |
| lado | solo LONG ×1 | 1 | 24h | 11883 | 7566 | 7566 | 7566 | 1413 | 1.214e-10 | 0 | True |
| lado | solo LONG ×1.5 | 1.5 | 24h | 11854 | 7623 | 7623 | 7623 | 1421 | 1.137e-10 | 0 | True |
| lado | solo SHORT ×1 | 1 | 24h | 11970 | 7621 | 7621 | 7621 | 1427 | 6.73e-11 | 0 | True |
| lado | solo SHORT ×1.5 | 1.5 | 24h | 11758 | 7538 | 7538 | 7538 | 1458 | 7.003e-11 | 0 | True |
| tamaño | capital 10,000 USD | 1 | 24h | 9023 | 6273 | 6273 | 6273 | 886 | 5.639e-11 | 0 | True |
| tamaño | capital 25,000 USD | 1 | 24h | 8906 | 6191 | 6191 | 6191 | 873 | 2.037e-10 | 0 | True |
| tamaño | capital 50,000 USD | 1 | 24h | 8944 | 6171 | 6171 | 6171 | 829 | 7.167e-10 | 0 | True |
| tamaño | capital 100,000 USD | 1 | 24h | 9136 | 6274 | 6274 | 6274 | 862 | 3.183e-10 | 0 | True |
| tamaño | capital 250,000 USD | 1 | 24h | 8858 | 6113 | 6113 | 6113 | 849 | 3.693e-10 | 0 | True |
| tamaño | capital 1,000,000 USD | 1 | 24h | 8844 | 6159 | 6159 | 6159 | 801 | 0 | 0 | True |


## 5. Drawdown: puerta del motor alpha vs curva compuesta del backtester

El motor alpha mide el drawdown con `max_drawdown_from_pnl(R × 100 USD, 10 000)` (riesgo fijo por operación, sin interés compuesto); el backtester dimensiona con la equity del momento. Ambos coinciden en el drawdown **en R acumulado** (`cum_r_dd_*`); en % de equity son medidas distintas y se reportan las dos. Una estrategia con expectativa negativa reduce el riesgo en USD al perder, así que el drawdown compuesto es menor que el de riesgo fijo; con expectativa positiva ocurre lo contrario.

| case | cost_mult | maxdd_usd_ref | maxdd_usd_bt | maxdd_pct_ref | maxdd_pct_bt | cum_r_dd_alpha | cum_r_dd_ref | dd_fixed_risk_pct_alpha_gate | dd_compounded_pct_bt |
|---|---|---|---|---|---|---|---|---|---|
| h3_tp1_sl1 ×1 dens 3% | 1 | -1.009e+04 | -1.009e+04 | -0.9856 | -0.9856 | -418 | -418 | -407.8 | -98.56 |
| h3_tp1_sl1 ×1 dens 15% | 1 | -1.042e+04 | -1.042e+04 | -1 | -1 | -1857 | -1857 | -1778 | -100 |
| h3_tp1_sl1 ×1 dens 60% | 1 | -1.023e+04 | -1.023e+04 | -1 | -1 | -5292 | -5292 | -5172 | -100 |
| h3_tp1_sl1 ×1.5 dens 3% | 1.5 | -1.023e+04 | -1.023e+04 | -0.9971 | -0.9971 | -576.4 | -576.4 | -561.9 | -99.71 |
| h3_tp1_sl1 ×1.5 dens 15% | 1.5 | -1e+04 | -1e+04 | -1 | -1 | -2863 | -2863 | -2863 | -100 |
| h3_tp1_sl1 ×1.5 dens 60% | 1.5 | -1.008e+04 | -1.008e+04 | -1 | -1 | -7885 | -7885 | -7819 | -100 |
| h3_tp1_sl1 ×2 dens 3% | 2 | -9999 | -9999 | -0.9999 | -0.9999 | -893.8 | -893.8 | -893.8 | -99.99 |
| h3_tp1_sl1 ×2 dens 15% | 2 | -1.005e+04 | -1.005e+04 | -1 | -1 | -3635 | -3635 | -3616 | -100 |
| h3_tp1_sl1 ×2 dens 60% | 2 | -1.003e+04 | -1.003e+04 | -1 | -1 | -1.043e+04 | -1.043e+04 | -1.04e+04 | -100 |
| h8_tp1.5_sl1 ×1 dens 3% | 1 | -1.133e+04 | -1.133e+04 | -0.9856 | -0.9856 | -415.4 | -415.4 | -362.6 | -98.56 |
| h8_tp1.5_sl1 ×1 dens 15% | 1 | -1.004e+04 | -1.004e+04 | -1 | -1 | -1453 | -1453 | -1447 | -100 |
| h8_tp1.5_sl1 ×1 dens 60% | 1 | -1e+04 | -1e+04 | -1 | -1 | -3656 | -3656 | -3656 | -100 |
| h8_tp1.5_sl1 ×1.5 dens 3% | 1.5 | -1.135e+04 | -1.135e+04 | -0.9976 | -0.9976 | -593.4 | -593.4 | -522.7 | -99.76 |
| h8_tp1.5_sl1 ×1.5 dens 15% | 1.5 | -1.015e+04 | -1.015e+04 | -1 | -1 | -2301 | -2301 | -2267 | -100 |


## 6. Riesgo teórico vs efectivo (`max_lot_size`)

`lots = min(equity · 1 % / (stop_pips · 10), 5)`. Cuando el tope actúa, el riesgo **efectivo** es menor que el **planeado** y `r_multiple = net_pips / stop_pips` ya no equivale a `PnL / riesgo planeado` (sí a `PnL / riesgo efectivo`). Misma secuencia de señales (barrera h8 TP1.5/SL1, densidad 15 %, ×1) con distinto capital:

| capital_usd | trades | lot_capped_trades | capped_pct | mean_diff_effective_vs_planned_pct | worst_diff_pct | mean_r_multiple | mean_r_planned | pnl_usd | pnl_if_R_equalled_planned_risk | pnl_gap_pct | max_lots |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e+04 | 6273 | 0 | 0 | -6.599e-14 | -3.343e-11 | -0.2261 | -0.2261 | -1e+04 | -1e+04 | 7.276e-13 | 1.129 |
| 2.5e+04 | 6191 | 0 | 0 | -3.459e-13 | -3.038e-11 | -0.2509 | -0.2509 | -2.5e+04 | -2.5e+04 | -1.135e-12 | 2.753 |
| 5e+04 | 6171 | 31 | 0.5023 | -0.03939 | -22.87 | -0.2693 | -0.2692 | -5e+04 | -5.031e+04 | 0.6144 | 5 |
| 1e+05 | 6274 | 1153 | 18.38 | -6.738 | -74.14 | -0.2412 | -0.2319 | -1e+05 | -1.416e+05 | 29.4 | 5 |
| 2.5e+05 | 6113 | 2838 | 46.43 | -31.73 | -88.84 | -0.2473 | -0.1716 | -2.5e+05 | -8.666e+05 | 71.15 | 5 |
| 1e+06 | 6159 | 6159 | 100 | -95.2 | -97.95 | -0.253 | -0.01092 | -4.902e+05 | -1.162e+07 | 95.78 | 5 |


Por tamaño del stop (qué operaciones recorta el tope):

| capital_usd | stop_pips | trades | capped_pct | mean_risk_ratio | mean_diff_effective_vs_planned_pct |
|---|---|---|---|---|---|
| 1e+04 | [3, 4) | 241 | 0 | 1 | -1.99e-12 |
| 1e+04 | [4, 5) | 920 | 0 | 1 | 5.282e-13 |
| 1e+04 | [5, 6) | 1390 | 0 | 1 | 1.599e-13 |
| 1e+04 | [6, 8) | 2297 | 0 | 1 | -2.228e-13 |
| 1e+04 | [8, 12) | 1235 | 0 | 1 | -1.024e-13 |
| 1e+04 | [12, inf) | 190 | 0 | 1 | -2.282e-14 |
| 2.5e+04 | [3, 4) | 229 | 0 | 1 | -1.809e-12 |
| 2.5e+04 | [4, 5) | 926 | 0 | 1 | -5.1e-13 |
| 2.5e+04 | [5, 6) | 1386 | 0 | 1 | -3.888e-13 |
| 2.5e+04 | [6, 8) | 2228 | 0 | 1 | -2.908e-13 |
| 2.5e+04 | [8, 12) | 1204 | 0 | 1 | -1.028e-13 |
| 2.5e+04 | [12, inf) | 218 | 0 | 1 | 2.544e-13 |
| 5e+04 | [3, 4) | 245 | 0 | 1 | -1.076e-12 |
| 5e+04 | [4, 5) | 904 | 0.1106 | 0.9997 | -0.0253 |
| 5e+04 | [5, 6) | 1353 | 0.5913 | 0.9994 | -0.05505 |
| 5e+04 | [6, 8) | 2282 | 0.1315 | 0.9998 | -0.01569 |
| 5e+04 | [8, 12) | 1183 | 1.606 | 0.9991 | -0.0929 |
| 5e+04 | [12, inf) | 204 | 0 | 1 | 3.075e-13 |
| 1e+05 | [3, 4) | 264 | 0 | 1 | -2.382e-13 |
| 1e+05 | [4, 5) | 922 | 3.579 | 0.986 | -1.397 |
| 1e+05 | [5, 6) | 1391 | 10.42 | 0.9684 | -3.162 |
| 1e+05 | [6, 8) | 2251 | 19.77 | 0.9241 | -7.592 |
| 1e+05 | [8, 12) | 1230 | 36.67 | 0.8599 | -14.01 |
| 1e+05 | [12, inf) | 216 | 36.57 | 0.8953 | -10.47 |
| 2.5e+05 | [3, 4) | 255 | 49.02 | 0.7848 | -21.52 |
| 2.5e+05 | [4, 5) | 891 | 34.46 | 0.7917 | -20.83 |
| 2.5e+05 | [5, 6) | 1360 | 50.51 | 0.6524 | -34.76 |
| 2.5e+05 | [6, 8) | 2233 | 51.14 | 0.6407 | -35.93 |
| 2.5e+05 | [8, 12) | 1163 | 42.73 | 0.6835 | -31.65 |
| 2.5e+05 | [12, inf) | 211 | 37.91 | 0.7339 | -26.61 |
| 1e+06 | [3, 4) | 233 | 100 | 0.02536 | -97.46 |
| 1e+06 | [4, 5) | 891 | 100 | 0.03281 | -96.72 |
| 1e+06 | [5, 6) | 1359 | 100 | 0.03954 | -96.05 |
| 1e+06 | [6, 8) | 2240 | 100 | 0.04768 | -95.23 |
| 1e+06 | [8, 12) | 1234 | 100 | 0.06381 | -93.62 |
| 1e+06 | [12, inf) | 202 | 100 | 0.106 | -89.4 |


Lectura: con 10 000 USD el tope no actúa (el stop mínimo observado es ≈ 3 pips y el tope exige stops < 2 pips); a medida que crece la equity el tope recorta primero los stops cortos y el riesgo efectivo medio queda por debajo del 1 %. **Una expectativa en R no es una expectativa en USD con equity alta**: el PnL real queda por debajo de `R × riesgo planeado` en la columna `pnl_gap_pct` (con expectativa negativa, el tope reduce la pérdida; con positiva, reduciría la ganancia). Las puertas del motor alpha miden R y drawdown con riesgo fijo; cualquier cifra en USD de una estrategia candidata debe calcularse con `ForexBacktester` y la equity real de la cuenta.

## 7. Órdenes pendientes (backtest ↔ live)

| requisito | evidencia | estado |
|---|---|---|
| La señal nace al cierre de `t`; la referencia es el primer quote válido de `t+1` con bid/ask/mid/spread | `PendingOrder` + `evaluate_quote` → `FillDecision(raw_entry=mid, bid, ask, spread_pips, quote_time, delay)` | ✅ |
| La expiración se calcula desde la vela efectivamente ejecutada | `executed_candle` → `entry_time` → `expiry_time = entry + (horizonte − 1) · vela`; coincide con la barra de salida TIME del backtest en todas las órdenes simuladas | ✅ (nuevo) |
| Nunca registrar como `t+1` una entrada ejecutada antes o después | quote anterior a `t+1` → WAIT/`stale_quote_no_new_bar_quote`; quote de una vela posterior → `quote_in_later_candle` | ✅ (nuevo) |
| Cancelar si no hay quote válido | `no_valid_quote_in_window` | ✅ (V1) |
| Comparación diaria Open[t+1] histórico vs fill observado, en pips | `reconcile_execution` por orden + `execution_monitor.daily_open_vs_fill` | ✅ herramienta; **0 fills observados** |
| Spread observado por hora y coste observado vs asumido | `execution_monitor.spread_by_hour` / `observed_vs_assumed` | ✅ herramienta; sin datos |

Simulación sobre señales reales (feed **simulado**: Open[t+1] histórico + deriva N(0, 0.4 pip), spread ∈ {0.4, 0.8, 1.2, 2.0, 3.5} y retardo del primer quote entre 0.2 y 1 500 s):

| tolerance | status | reason | n |
|---|---|---|---|
| ventana 30 s (producción) | FILLED | first_valid_quote_of_new_bar | 1146 |
| ventana 30 s (producción) | NOT_EXECUTABLE | late_quote | 462 |
| ventana 30 s (producción) | NOT_EXECUTABLE | mid_deviation_exceeds_tolerance | 4 |
| ventana 30 s (producción) | NOT_EXECUTABLE | quote_in_later_candle | 98 |
| ventana 30 s (producción) | NOT_EXECUTABLE | spread_exceeds_tolerance | 290 |
| ventana 5000 s (aísla la regla de la vela) | FILLED | first_valid_quote_of_new_bar | 1902 |
| ventana 5000 s (aísla la regla de la vela) | NOT_EXECUTABLE | quote_in_later_candle | 98 |


Invariantes: {'filled_in_other_candle': 0, 'filled_but_not_executed_candle': 0, 'expiry_mismatch_vs_backtest_time_exit': 0, 'filled_after_900s': 0, 'filled_with_wrong_expiry_anchor': 0} (todas deben ser 0). Órdenes ejecutadas con la ventana de producción (30 s): 1,146; con la ventana de 5 000 s: 1,902, y 98 canceladas por `quote_in_later_candle` (con la regla antigua se habrían registrado como `t+1`).

Informativo: {'nominal_expiry_earlier_than_bar_count_expiry_across_market_closure': 63}. La salida TIME se decide **contando velas cerradas** (backtest y motor paper idénticos); `expiry_time` es la hora **nominal** de calendario (`vela de entrada + (horizonte − 1) · vela`). Solo difieren cuando el horizonte atraviesa un cierre de mercado (fin de semana): la hora nominal cae antes que la vela real de salida. No altera ningún resultado, pero `expiry_time` no debe leerse como hora de cierre garantizada.

**Datos observados:** no existe ningún `execution_audit.csv` (el sistema live no ha ejecutado órdenes pendientes en una cuenta demo). Las tablas diarias y por hora siguen vacías hasta que haya fills reales; los valores de abajo proceden del feed simulado y **solo demuestran la herramienta**, no el mercado.

Comparación diaria Open[t+1] histórico vs fill (feed simulado; 10 primeros días):

| date | orders | filled | cancelled | fill_rate | cancel_reasons | reconciled | mean_dev_pips | median_abs_dev_pips | p95_abs_dev_pips | max_abs_dev_pips | mean_entry_slippage_vs_contract_pips | mean_spread_observed | spread_assumed | mean_delay_s | max_delay_s | candle_mismatches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022-11-04 | 1 | 0 | 1 | 0 | late_quote=1 | 0 | — | — | — | — | — | — | — | — | — | 0 |
| 2022-11-07 | 4 | 3 | 1 | 0.75 | spread_exceeds_tolerance=1 | 3 | -0.04163 | 0.4834 | 0.4961 | 0.4975 | -0.1083 | 0.6667 | 0.8 | 14.63 | 15.44 | 0 |
| 2022-11-09 | 5 | 3 | 2 | 0.6 | late_quote=1; spread_exceeds_tolerance=1 | 3 | -0.03313 | 0.278 | 0.5 | 0.5246 | 0.5669 | 2 | 0.8 | 10.45 | 16.39 | 0 |
| 2022-11-10 | 4 | 2 | 2 | 0.5 | late_quote=2 | 2 | 0.1814 | 0.2088 | 0.372 | 0.3902 | 0.4814 | 1.4 | 0.8 | 15.03 | 19.9 | 0 |
| 2022-11-11 | 1 | 1 | 0 | 1 | — | 1 | -0.08679 | 0.08679 | 0.08679 | 0.08679 | 0.1132 | 1.2 | 0.8 | 18.44 | 18.44 | 0 |
| 2022-11-14 | 5 | 1 | 4 | 0.2 | late_quote=2; quote_in_later_candle=1; spread_exceeds_tolerance=1 | 1 | -0.2569 | 0.2569 | 0.2569 | 0.2569 | -0.4569 | 0.4 | 0.8 | 7.753 | 7.753 | 0 |
| 2022-11-15 | 4 | 1 | 3 | 0.25 | late_quote=1; quote_in_later_candle=1; spread_exceeds_tolerance=1 | 1 | -0.1177 | 0.1177 | 0.1177 | 0.1177 | 0.08231 | 1.2 | 0.8 | 19.39 | 19.39 | 0 |
| 2022-11-16 | 3 | 1 | 2 | 0.3333 | spread_exceeds_tolerance=2 | 1 | -0.82 | 0.82 | 0.82 | 0.82 | -1.02 | 0.4 | 0.8 | 18.83 | 18.83 | 0 |
| 2022-11-17 | 2 | 1 | 1 | 0.5 | late_quote=1 | 1 | 0.06654 | 0.06654 | 0.06654 | 0.06654 | -0.1335 | 0.4 | 0.8 | 5.718 | 5.718 | 0 |
| 2022-11-18 | 2 | 1 | 1 | 0.5 | quote_in_later_candle=1 | 1 | -0.4172 | 0.4172 | 0.4172 | 0.4172 | 0.1828 | 2 | 0.8 | 17.58 | 17.58 | 0 |


Spread por hora UTC de la vela de entrada (feed simulado):

| hour_utc | n | mean_spread | median_spread | p95_spread | max_spread | spread_assumed | mean_excess_vs_assumed |
|---|---|---|---|---|---|---|---|
| 0 | 115 | 1.684 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8843 |
| 1 | 83 | 1.533 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7325 |
| 2 | 92 | 1.551 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7511 |
| 3 | 72 | 1.526 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7264 |
| 4 | 39 | 1.621 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8205 |
| 5 | 32 | 1.406 | 1 | 3.5 | 3.5 | 0.8 | 0.6062 |
| 6 | 37 | 1.462 | 0.8 | 3.5 | 3.5 | 0.8 | 0.6622 |
| 7 | 48 | 1.321 | 0.8 | 3.5 | 3.5 | 0.8 | 0.5208 |
| 8 | 75 | 1.516 | 1.2 | 3.5 | 3.5 | 0.8 | 0.716 |
| 9 | 96 | 1.507 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7073 |
| 10 | 128 | 1.637 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8367 |
| 11 | 114 | 1.711 | 1.2 | 3.5 | 3.5 | 0.8 | 0.9105 |
| 12 | 132 | 1.483 | 1.2 | 3.5 | 3.5 | 0.8 | 0.6826 |
| 13 | 138 | 1.423 | 1.2 | 3.5 | 3.5 | 0.8 | 0.6232 |
| 14 | 135 | 1.696 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8956 |
| 15 | 160 | 1.601 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8012 |
| 16 | 91 | 1.665 | 1.2 | 3.5 | 3.5 | 0.8 | 0.8648 |
| 17 | 63 | 1.311 | 1.2 | 3.5 | 3.5 | 0.8 | 0.5111 |
| 18 | 70 | 1.69 | 1.2 | 3.5 | 3.5 | 0.8 | 0.89 |
| 19 | 62 | 1.489 | 1.2 | 3.5 | 3.5 | 0.8 | 0.6887 |
| 20 | 52 | 1.887 | 2 | 3.5 | 3.5 | 0.8 | 1.087 |
| 21 | 57 | 1.539 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7386 |
| 22 | 53 | 1.557 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7566 |
| 23 | 56 | 1.559 | 1.2 | 3.5 | 3.5 | 0.8 | 0.7589 |


## 8. Selección anidada

| componente | cómo | datos que usa | dónde | evidencia |
|---|---|---|---|---|
| Familias de variables (selección) | ablación en [0, 70 % del train) → [70 % + purga, fin del train − embargo) | solo train del fold | nested_family_selection | perturbación posterior al train: idéntica |
| Universo y exclusión de niveles de precio | build_universe(m, slice(0, train_end − embargo)) | solo train del fold | nested_family_selection | idem |
| Normalización (StandardScaler) | make_pipeline(StandardScaler(), …).fit(Xtr) | solo train | fit_predictor | media/escala idénticas al perturbar val+test |
| Escala de las reglas / tabla horaria | np.nanstd(señal en train) · t-stat por hora con train | solo train | fit_predictor | escala idéntica al perturbar val+test |
| Imputación | no hay: ``_eligible_rows`` descarta filas con cualquier valor no finito (sin estadísticos entre filas) | no aplica (cero fuga por construcción) | _eligible_rows | — |
| Filtro de deriva (PSI) | no se usa para elegir: ``signal_audit.drift_table`` es un diagnóstico de variables SIN etiquetas | no interviene en la selección | signal_audit | ver test de contrato de código |
| Calibración (Platt) y tasa base | Platt(p_val, y_val) | solo validation | fit_predictor | — |
| Elección de umbral/sesión/puerta | choose_candidate sobre validation | solo validation | choose_candidate | candidata idéntica al perturbar solo test |
| Medición en test | rows_te solo si hay candidata; una vez por (experimento, fold) | test, una vez | run_fold | ×1.5/×2 re-ejecutan el calendario de la MISMA candidata, sin reelegir |
| Holdout | no se lee: ``--keep-sealed`` | nunca | alpha_research.run | 0 filas leídas |


**Prueba de perturbación** (30,000 barras, 2 folds, 13.7 s): se sustituyen por ruido todos los precios y variables posteriores al train del fold 1 (barra 8,948). Familias elegidas en el fold 1: ['vol', 'trend', 'session'].

* Selección de familias del fold 1 idéntica: **True** (control positivo: la de los folds posteriores cambia → True).

* logreg: media y escala del StandardScaler idénticas al perturbar validación+test: **True**
* logreg: coeficientes entrenados idénticos al perturbar validación+test: **True**
* logreg: candidata y estadísticos de validación idénticos al perturbar solo test: **True**
* mom16: escala (desviación típica de train) idéntica al perturbar validación+test: **True**
* mom16: candidata y estadísticos de validación idénticos al perturbar solo test: **True**

**Estabilidad por fold** (selección de la corrida `20261108T055947Z`, familias elegidas solo con el train de cada fold):

| family | kept_fold1 | kept_fold2 | kept_fold3 | kept_fold4 | kept_in_folds | of_folds | timing_keep_folds | direction_keep_folds | mean_delta_auc_if_removed | sd_delta_auc_if_removed |
|---|---|---|---|---|---|---|---|---|---|---|
| cross | False | True | False | False | 1 | 4 | 1 | 1 | -0.002611 | 0.005365 |
| levels | False | False | False | False | 0 | 4 | 0 | 0 | -0.002638 | 0.003756 |
| ret | False | True | False | True | 2 | 4 | 1 | 1 | 0.0009949 | 0.001209 |
| session | False | True | True | True | 3 | 4 | 3 | 3 | 0.005204 | 0.004272 |
| trend | True | False | False | False | 1 | 4 | 1 | 0 | 0.0001386 | 0.002828 |
| vol | False | False | False | False | 0 | 4 | 0 | 0 | -0.004201 | 0.002219 |


| fold_a | fold_b | kept_a | kept_b | jaccard |
|---|---|---|---|---|
| 1 | 2 | trend | cross,ret,session | 0 |
| 2 | 3 | cross,ret,session | session | 0.3333 |
| 3 | 4 | session | ret,session | 0.5 |


Nunca elegidas: ['levels', 'vol']; siempre elegidas: —; Jaccard medio entre folds consecutivos: 0.28; alguna familia con ganancia direccional (`direction_keep`): True. Una selección que cambia casi por completo de un fold a otro indica que las familias no tienen un efecto estable: es coherente con el resultado ABSTAIN de la etapa 3 y avisa de que elegir variables con todo el desarrollo habría sobreajustado.

## 9. Limitaciones

* Sin ticks no se puede comprobar la evaluación intrabarra de la vela de entrada (el fill ocurre segundos después de su apertura y la vela se evalúa entera).
* La puerta de stop mínimo (`Cand.gate`) solo existe en el motor alpha; si alguna candidata la usara habría que añadirla al `RiskManager` antes de operar en paper.
* `ForexBacktester(enforce_risk_limits=False)` por defecto: las pérdidas diarias/drawdown máximo de `RiskManager` solo actúan en live; esta auditoría las deja fuera a propósito.
* El alpha admite sesiones con horas fraccionarias; el backtester solo horas enteras (todas las sesiones pre-registradas son enteras).
* Los multiplicadores de coste escalan spread, slippage y comisión por igual; no modelan un spread que cambie con la hora (eso lo mide `execution_monitor` cuando haya fills).

## 10. Reproducir

```bash
python -m ml_trading_pipeline.execution_parity_v2
python -m pytest tests/test_parity_v2.py tests/test_pending_effective_candle.py -q
```
