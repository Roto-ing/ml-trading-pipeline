# Auditoría de paridad de ejecución (etiquetas ↔ backtest ↔ paper ↔ motor alpha ↔ live)

> Generado por `python -m ml_trading_pipeline.execution_parity_audit` (corrida `20261108T054246Z`, semilla 11). Solo lee barras de **desarrollo**; el holdout sellado no se abre (0 filas leídas).

## 1. Veredicto

* **Comparaciones campo a campo:** 153,000 sobre 3,000 operaciones reales de EUR/USD M15 (1,500 LONG, 1,500 SHORT; 139 con TP y SL tocados en la misma barra). **Discrepancias: 0** (tolerancia 0 en enteros/textos/timestamps y 1e-12 en precios).
* **Motor alpha (`_select`/`_trade_arrays`) ↔ `ForexBacktester`:** todos los casos coinciden.
* **Resultado global de paridad:** **APROBADA**.

Cada operación se liquida con una **referencia independiente escrita desde el contrato** (sin importar `execution.py`) y con las implementaciones del repositorio, para detectar también errores compartidos.

## 2. Muestra

Estratificada por barrera (4: H3 TP1/SL1, H8 TP1.5/SL1, H16 TP2/SL2, H24 TP1.25/SL1) × lado × tercil de ATR × sesión × causa de salida; causas: {'SL': 1293, 'TP': 971, 'TIME': 736}; sesiones: {'solape_ny': 798, 'tarde': 791, 'asia': 720, 'londres': 691}; spreads probados (pips): {'0.3': 752, '0.8': 752, '1.5': 752, '3.0': 744}. El campo spread exportado es 0, por lo que el contrato se prueba con spreads 0.3/0.8/1.5/3.0 asignados cíclicamente.

## 3. Diferencias por implementación y campo (A)

| impl | field | n_compared | n_mismatch | max_abs_diff | tolerance |
|---|---|---|---|---|---|
| alpha | bars_held | 3000 | 0 | 0 | 0 |
| alpha | entry_time | 3000 | 0 | 0 | 0 |
| alpha | exit_time | 3000 | 0 | 0 | 0 |
| alpha | net_pips | 3000 | 0 | 0 | 1e-09 |
| alpha | r_multiple | 3000 | 0 | 0 | 1e-09 |
| alpha | reason | 3000 | 0 | 0 | 0 |
| alpha | signal_time | 3000 | 0 | 0 | 0 |
| alpha | win | 3000 | 0 | 0 | 0 |
| backtest | bars_held | 3000 | 0 | 0 | 0 |
| backtest | commission | 3000 | 0 | 6.75e-12 | 1e-09 |
| backtest | cost_pips | 3000 | 0 | 0 | 1e-09 |
| backtest | effective_risk | 3000 | 0 | 3.092e-11 | 1e-09 |
| backtest | entry | 3000 | 0 | 0 | 1e-12 |
| backtest | entry_raw | 3000 | 0 | 0 | 1e-12 |
| backtest | entry_time | 3000 | 0 | 0 | 0 |
| backtest | exit_time | 3000 | 0 | 0 | 0 |
| backtest | lots | 3000 | 0 | 9.641e-13 | 1e-12 |
| backtest | net_pips | 3000 | 0 | 0 | 1e-09 |
| backtest | planned_risk | 3000 | 0 | 0 | 1e-09 |
| backtest | pnl | 3000 | 0 | 4.385e-11 | 1e-06 |
| backtest | r_multiple | 3000 | 0 | 0 | 1e-09 |
| backtest | reason | 3000 | 0 | 0 | 0 |
| backtest | signal_time | 3000 | 0 | 0 | 0 |
| backtest | stop | 3000 | 0 | 0 | 1e-12 |
| backtest | take_profit | 3000 | 0 | 0 | 1e-12 |
| backtest | win | 3000 | 0 | 0 | 0 |
| label | bars_held | 3000 | 0 | 0 | 0 |
| label | entry_time | 3000 | 0 | 0 | 0 |
| label | exit_time | 3000 | 0 | 0 | 0 |
| label | net_pips | 3000 | 0 | 0 | 1e-09 |
| label | r_multiple | 3000 | 0 | 0 | 1e-09 |
| label | signal_time | 3000 | 0 | 0 | 0 |
| label | win | 3000 | 0 | 0 | 0 |
| paper | bars_held | 3000 | 0 | 0 | 0 |
| paper | commission | 3000 | 0 | 6.75e-12 | 1e-09 |
| paper | cost_pips | 3000 | 0 | 0 | 1e-09 |
| paper | effective_risk | 3000 | 0 | 3.092e-11 | 1e-09 |
| paper | entry | 3000 | 0 | 0 | 1e-12 |
| paper | entry_raw | 3000 | 0 | 0 | 1e-12 |
| paper | entry_time | 3000 | 0 | 0 | 0 |
| paper | exit_time | 3000 | 0 | 0 | 0 |
| paper | lots | 3000 | 0 | 9.641e-13 | 1e-12 |
| paper | net_pips | 3000 | 0 | 0 | 1e-09 |
| paper | planned_risk | 3000 | 0 | 0 | 1e-09 |
| paper | pnl | 3000 | 0 | 4.385e-11 | 1e-06 |
| paper | r_multiple | 3000 | 0 | 0 | 1e-09 |
| paper | reason | 3000 | 0 | 0 | 0 |
| paper | signal_time | 3000 | 0 | 0 | 0 |
| paper | stop | 3000 | 0 | 0 | 1e-12 |
| paper | take_profit | 3000 | 0 | 0 | 1e-12 |
| paper | win | 3000 | 0 | 0 | 0 |

Operaciones que una implementación no generó: {'backtest': 0, 'paper': 0}.

## 4. Motor alpha ↔ backtester en datos reales (B)

`_select` + `_trade_arrays` frente a `ForexBacktester` (misma secuencia de señales): mismas operaciones, mismo R, mismas barras de tenencia, un solo trade abierto, reentrada en la barra de salida, cola de datos, costes ×1/×1.5/×2, ATR diminuto (tope de lote) y ATR = 0.

| case | density | signals | engine_trades | x1_same_trades | x1_max_abs_r_diff | x1.5_max_abs_r_diff | x2_max_abs_r_diff | max_one_open_position | reentries_on_exit_bar | tail_ok | passed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| densidad 3 % | 0.03 | 1773 | 1619 | True | 0 | 0 | 0 | True | 48 | True | True |
| densidad 15 % | 0.15 | 8923 | 6254 | True | 0 | 0 | 0 | True | 871 | True | True |
| densidad 60 % (reentradas inmediatas) | 0.6 | 35565 | 14021 | True | 0 | 0 | 0 | True | 7968 | True | True |
| H24 TP1.25 (salida por tiempo frecuente) | 0.15 | 8927 | 5856 | True | 0 | 0 | 0 | True | 785 | True | True |
| ATR diminuto 0.15 pip en 1.5 % de las barras (tope de lote) | 0.15 | 8783 | 6143 | True | 0 | 0 | 0 | True | 867 | True | True |
| ATR = 0 en 0.5 % de las barras | 0.15 | 8751 | 6129 | True | 0 | 0 | 0 | True | 882 | True | True |


### Hallazgo: el calendario ×1.5/×2 del motor alpha reutilizaba el de ×1

Con un coste mayor el relleno de entrada cambia, las barreras (calculadas desde el precio rellenado) se desplazan y la salida puede caer en otra barra; el calendario de «un solo trade abierto» cambia con él. El motor alpha recalculaba solo el R de las mismas operaciones de ×1 (`paired`), mientras que `ForexBacktester(cost_multiplier=…)` re-ejecuta el calendario. Diferencia medida (R medio por operación; máximo 0.0058 R en estos casos, y hasta 1.9 % de diferencia en el número de operaciones):

| case | x1.5_old_paired_trades | x1.5_backtest_trades | x1.5_old_paired_mean_r | x1.5_exact_mean_r | x2_old_paired_trades | x2_backtest_trades | x2_old_paired_mean_r | x2_exact_mean_r |
|---|---|---|---|---|---|---|---|---|
| densidad 3 % | 1619 | 1619 | -0.3722 | -0.3722 | 1619 | 1622 | -0.4935 | -0.4918 |
| densidad 15 % | 6254 | 6284 | -0.3743 | -0.3722 | 6254 | 6315 | -0.4965 | -0.4944 |
| densidad 60 % (reentradas inmediatas) | 14021 | 14146 | -0.3732 | -0.3717 | 14021 | 14285 | -0.491 | -0.493 |
| H24 TP1.25 (salida por tiempo frecuente) | 5856 | 5878 | -0.382 | -0.3813 | 5856 | 5909 | -0.5028 | -0.499 |
| ATR diminuto 0.15 pip en 1.5 % de las barras (tope de lote) | 6143 | 6165 | -0.5335 | -0.5352 | 6143 | 6196 | -0.7055 | -0.7112 |
| ATR = 0 en 0.5 % de las barras | 6129 | 6146 | -0.3943 | -0.3925 | 6129 | 6172 | -0.5141 | -0.5139 |


Corrección: `Outcomes.exit_by_mult` + `_select(..., mult)` + `_trade_arrays(..., mult)`; `run_fold` guarda `trades_by_mult` y `trades_frame` usa el calendario exacto para las puertas ×1.5/×2. Tras la corrección el motor coincide con el backtester en todos los multiplicadores (columnas `x1.5/x2_max_abs_r_diff`).

### Riesgo planeado, riesgo efectivo y PnL (tope de lote)

`r_multiple = net_pips / stop_pips` equivale a `PnL / riesgo efectivo`, **no** a `PnL / riesgo planeado` cuando `max_lot_size` recorta la posición. El backtester y el paper exponen ahora `planned_risk`, `effective_risk`, `risk_ratio`, `lot_capped` y `r_planned`.

| case | lot_capped_trades | max_lots | min_risk_ratio | identity_pnl_eq_r_x_effective_risk | mean_r_multiple | mean_r_planned | pnl_usd_total | pnl_if_r_were_pnl_usd |
|---|---|---|---|---|---|---|---|---|
| densidad 3 % | 0 | 1.644 | 1 | True | -0.2456 | -0.2456 | -9829 | -9829 |
| densidad 15 % | 0 | 1.896 | 1 | True | -0.2497 | -0.2497 | -1e+04 | -1e+04 |
| densidad 60 % (reentradas inmediatas) | 0 | 1.118 | 1 | True | -0.2528 | -0.2528 | -1e+04 | -1e+04 |
| H24 TP1.25 (salida por tiempo frecuente) | 0 | 1.346 | 1 | True | -0.2542 | -0.2542 | -1e+04 | -1e+04 |
| ATR diminuto 0.15 pip en 1.5 % de las barras (tope de lote) | 16 | 5 | 0.0965 | True | -0.3629 | -0.3465 | -1e+04 | -1.482e+04 |
| ATR = 0 en 0.5 % de las barras | 0 | 1.12 | 1 | True | -0.2762 | -0.2762 | -1e+04 | -1e+04 |


Perfil de datos reales (desarrollo):

| sl_atr | n_bars | stop_pips_min | stop_pips_p01 | stop_pips_median | capped_bars | capped_pct | min_risk_ratio | stop_pips_threshold_for_cap |
|---|---|---|---|---|---|---|---|---|
| 1 | 59447 | 3.064 | 3.596 | 6.397 | 0 | 0 | 1 | 2 |
| 2 | 59447 | 6.129 | 7.192 | 12.79 | 0 | 0 | 1 | 2 |


## 5. Backtest ↔ live: ejecución pendiente (C)

Hallazgo: `live.py` formaba el precio de entrada con un quote posterior al cierre de `t` (no con el Open de `t+1`), con el spread del momento y sin ninguna comprobación de antigüedad. Ahora la señal crea una **orden pendiente** (`pending_orders.py`) con la hora exacta esperada de entrada, se ejecuta con el primer quote válido de `t+1` dentro de una ventana (30 s) y de tolerancias (spread ≤ 3 pips, |mid − Close[t]| ≤ 1.5 pips) y, si no hay quote válido, se **cancela** (`NOT_EXECUTABLE`). Al cerrar `t+1` se reconcilia con el Open histórico. Efecto medido con 400 operaciones reales:

| scenario | filled | cancelled | mean_delta_net_pips_vs_backtest | max_abs_delta_net_pips | same_exit_reason_pct | mean_net_pips_live | mean_net_pips_backtest |
|---|---|---|---|---|---|---|---|
| contrato (deriva 0, spread 0.8, retardo 2 s) | 399 | 1 | 0 | 0 | 100 | -1.615 | -1.622 |
| deriva adversa 0.5 pip | 397 | 3 | -0.5241 | 15.72 | 92.7 | -2.141 | -1.622 |
| deriva adversa 1 pip | 395 | 5 | -0.9444 | 15.72 | 87.34 | -2.555 | -1.622 |
| deriva adversa 2 pips (excede tolerancia 1.5) | 2 | 398 | 0 | 0 | 100 | -9.322 | -1.622 |
| spread observado 0.0 (Zero), deriva 0 | 399 | 1 | 0.9244 | 17.55 | 92.98 | -0.6911 | -1.622 |
| spread 2.0 + deriva 1 pip | 395 | 5 | -2.253 | 17.77 | 78.48 | -3.864 | -1.622 |
| quote tardío 45 s | 0 | 400 | — | — | — | — | -1.622 |


Lectura: el escenario *contrato* reproduce el backtest operación por operación (Δ = 0) en todas las órdenes ejecutadas; las canceladas son huecos entre Close[t] y Open[t+1] mayores que la tolerancia (0.25 % de las barras de desarrollo superan 1.5 pips; máximo 115.9 pips), que el backtest rellena sin objeción y live no. Una deriva adversa de *d* pips resta ≈ *d* pips por operación **en media** (las barreras se recalculan desde el precio rellenado, así que una salida por SL pierde lo mismo con cualquier fill; el coste de la deriva aparece al cambiar qué barrera se toca y en las salidas TIME, de ahí el Δ máximo de ~16 pips en una operación concreta). Un spread observado distinto de 0.8 cambia el coste en (observado − 0.8) pips por operación (mitad por lado).

## 6. Tabla de diferencias alpha / backtest / paper / live

| aspecto | alpha | backtest | paper | live | estado |
|---|---|---|---|---|---|
| Precio de entrada | Open[t+1] | Open[t+1] | Open[t+1] simulado o primer quote | Primer mid válido de t+1 (capa pendiente; antes: quote posterior al cierre de t) | CORREGIDO en live: orden pendiente con ventana, tolerancias y cancelación |
| Relleno | mid ± (spread/2 + slip) | idem | idem con spread de la posición | idem con spread OBSERVADO del quote | Idéntico; el spread live es observado, el histórico es fijo 0.8 |
| Spread | fijo 0.8 pip (o ×1.5/×2) | fijo 0.8 pip | el de la posición | observado (Quote.ask−bid) | Diferente por diseño: se mide como coste observado vs asumido |
| Comisión | 7 USD/lote RT | 7 USD/lote RT | 7 USD/lote RT | 7 USD/lote RT | Idéntico (no verificable en la cuenta demo: ver auditoría de costes) |
| Salida SL/TP/TIME | kernel del contrato | check_exit | check_exit | check_exit (paper) | Idéntico bit a bit (esta auditoría) |
| Empate TP/SL en la barra | SL primero | SL primero | SL primero | SL primero | Idéntico; ambigüedad intrabar cuantificada en AUDITORIA_COSTES_Y_DATOS |
| Dimensionado / tope de lote | no modela lotes (R = net_pips/stop) | RiskManager: min(riesgo/stop, 5 lotes) | idem | idem | DIFERENTE: con tope de lote activo, riesgo efectivo < 1R y PnL ≠ R × riesgo planeado (ahora se expone) |
| Filtro de volatilidad relativa | exec_ok (ratio ≥ 0.90) | vol_ratio ≥ 0.90 | — | filtro en run_once | Idéntico |
| Sesión | ventana horaria del candidato | SessionConfig | — | SessionConfig / sesión del artefacto | Idéntico si se congela la misma ventana |
| Filtro de spread máximo | no | no (max_spread=inf) | no | sí (--max-spread-pips, defecto 0.8) | DIFERENTE: live puede rechazar entradas que backtest ejecutaría; ahora se registra como NOT_EXECUTABLE |
| Evaluación de la vela de entrada | toda la vela t+1 | toda la vela t+1 | toda la vela t+1 | toda la vela t+1 aunque el fill ocurra segundos después de su apertura | Diferencia residual ≤ ventana de retardo (30 s de 900 s); sin ticks no se puede eliminar |
| Posiciones abiertas | 1 (non_overlap, reentrada en la barra de salida) | 1 | max_open_trades=1 | 1 | Idéntico (verificado en datos reales) |
| Predictor / features | alpha_research.Predictor + alpha_features | probabilidades externas | — | ModelArtifact + FeatureEngineer (legacy) | DIFERENTE: no hay adaptador alpha→live; no se mezclan resultados (ver snapshot, rutas) |
| Lado primario | m.primary (legacy causal) solo en target meta | sides externos | — | generate_primary_sides (legacy) | Misma función; el motor alpha no la usa salvo en meta |


## 7. Hallazgos que podían invalidar resultados anteriores

1. **Los resultados de investigación (etiquetas, motor alpha, backtest, paper) son equivalentes entre sí** operación por operación en datos reales con costes ×1. Única discrepancia de motor: el calendario ×1.5/×2 (arriba), ya corregido; afecta a la sensibilidad de costes, no al coste ×1 ni a las decisiones `ABSTAIN` (ningún candidato superó las puertas previas a la de ×1.5).
2. **Live difería** (precio de entrada y spread tomados de un quote posterior al cierre, sin ventana ni cancelación): corregido con la capa pendiente.
3. **R ≠ PnL con tope de lote**: la expectativa en R es por riesgo efectivo; con `max_lot_size` activo el PnL en USD es menor que `R × riesgo planeado`. No cambia el signo de ningún resultado (el tope solo actúa con stops < 2 pips) pero ahora está medido.
4. **Filtro de spread máximo solo en live** y **evaluación de la vela de entrada completa** son diferencias residuales documentadas, no corregibles sin ticks.

## 8. Reproducir

```bash
python -m ml_trading_pipeline.execution_parity_audit
```
