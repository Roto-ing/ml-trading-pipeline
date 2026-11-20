# Validación forward PAPER: informe de estado (fase 2)

> Informe generado desde el ledger con todos los datos forward disponibles. No es un informe de resultados definitivos.
>
> **Decisión vigente: ABSTAIN.** Los 5 candidatos son RESEARCH_ONLY (uno es post hoc y está marcado ⚠). No se abren operaciones reales, no existe modo de operación real y no hay compra/venta automática. Este informe no promueve ningún candidato ni promete rentabilidad: el holdout histórico sigue sellado y la única evidencia independiente es la forward posterior al congelado.

## 0. Qué se está validando y qué no

Se mide, con velas y quotes **posteriores al congelado del registro** y con costes netos, si alguno de los cinco candidatos congelados (reglas H1/H4 y modelos H2 de la investigación) conserva una expectativa positiva neta fuera de muestra. **No se reentrena ni se cambia ninguna regla, hiperparámetro, coste, variable, calendario ni umbral**; el candidato post hoc sigue marcado. El holdout histórico no se ha leído.

Qué NO se hace: no se envían órdenes (el adaptador MT5 solo puede invocar funciones de lectura de una lista blanca que verifican los tests), no existe modo de operación real, no hay compra/venta automática y no se promete rentabilidad.

## 1. Resumen

- Velas forward acumuladas: **80**; señales tomadas en el periodo: **0**; operaciones de contrato cerradas (acumulado): **0** (VALID_FORWARD: **0**).
- Puertas de promoción: el mejor candidato cumple **2/12**; ninguno es elegible para revisión.
- Desconexiones de MT5 en el periodo: **1**; incidentes que invalidan la evidencia (acumulados): **0**.
- Con n < 30 operaciones por candidato no se publican estimaciones: **ningún resultado de rentabilidad se declara en esta etapa**.

## 2. Cobertura y calidad de datos

|  | Periodo | Acumulado |
| --- | --- | --- |
| Velas M15 esperadas (calendario FX) | 80 | 80 |
| Velas recibidas | 80 | 80 |
| Cobertura | 100.0% | 100.0% |
| Días con datos / días esperados | 2 | 2 / 2 |
| Capturadas en vivo / recuperadas del historial | 20 / 60 | 20 / 60 |
| Primera / última apertura | 2026-11-08 22:00 | 2026-11-08 22:00 / 2026-11-09 17:45 |

**Huecos del periodo:** ninguno.

**Quotes del periodo:** 17 · spread observado media 0.00 / mediana 0.00 / p95 0.00 / máx 0.00 pip · spread ≈ 0 en 100% · latencia de captura mediana 1.0 s (p95 20.1 s)

**Convención horaria:** aún no evaluable — aún no se ha observado ninguna apertura semanal posterior a un cierre completo de fin de semana

## 3. Señales y operaciones por candidato

Operaciones de CONTRATO: las que el motor cierra con el contrato único (entrada Open[t+1], coste 1.5 pip). Las que no tienen ejecución observada no cuentan para promoción (ver §4).

| Candidato | Barras (periodo) | Señales ≠ 0 | Tomadas | Cerradas | Barras (acum.) | Señales ≠ 0 | Tomadas | Cerradas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | 20 | 1 | 0 | 0 | 20 | 1 | 0 | 0 |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | 5 | 1 | 0 | 0 | 5 | 1 | 0 | 0 |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` ⚠ post hoc | 5 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| `H2\|H1\|h16` | 20 | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| `H2\|H1\|h32` | 20 | 0 | 0 | 0 | 20 | 0 | 0 | 0 |

**Calentamiento forward-only** (las variables solo usan velas forward; sin señales hasta completarlo): H1: 20/113 barras (calentando) · H4: 5/113 barras (calentando)

## 4. Evidencia forward: tres clases separadas

Ninguna estimación se publica con menos de 30 operaciones. Las clases (adenda 1):

- **VALID_FORWARD** — entrada observada (quote de la vela nueva, dentro de tolerancias, spread no artificial) y conciliada con Open[t+1]: única clase que cuenta para promoción
- **INFORMATIVE_NO_OBSERVED_QUOTE** — operación de contrato (velas) sin quote observado en la entrada: informa el ritmo y el resultado de contrato, no sirve para promoción
- **INFORMATIVE_ZERO_SPREAD** — el quote observado tiene spread ≈ 0 (típico de una demo): el coste pre-registrado se usa solo como referencia; no sirve para promoción
- **EXCLUDED_NOT_EXECUTABLE** — orden cancelada, tardía o no ejecutable según las tolerancias de ejecución: no cuenta como evidencia válida

> **Adenda 2 — cuenta commission-only atestada** (`zero_spread_commission_only`, periodo 2026-11-09 a 2026-12-31): spread medio 0 pip + comisión 10 USD/lote = **1.00 pip** de coste total atestado (≤ 1.5 pip del contrato). Las entradas observadas con spread ≈ 0 cuya fecha cae en ese periodo cuentan como VALID_FORWARD *por atestado*; fuera del periodo siguen siendo informativas. El ledger conserva la clase observada (`INFORMATIVE_ZERO_SPREAD`) y **todas las puertas se siguen calculando con el coste del contrato**, nunca con el atestado. Ni la comisión ni el spread de la cuenta real se observan en PAPER: la veracidad del atestado es responsabilidad de quien lo firma.

### Recuento por clase de evidencia (4A válida · 4B informativa no apta para promoción · 4C excluida: cancelada, tardía o no ejecutable)

| Candidato | 4A VALID_FORWARD | de ellas, por atestado (adenda 2) | 4B sin quote observado | 4B spread ≈ 0 | 4C no ejecutable | Estado (contrato) |
| --- | --- | --- | --- | --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | 0 | 0 | 0 | 0 | 0 | INSUFFICIENT_DATA |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | 0 | 0 | 0 | 0 | 0 | INSUFFICIENT_DATA |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | 0 | 0 | 0 | 0 | 0 | INSUFFICIENT_DATA |
| `H2\|H1\|h16` | 0 | 0 | 0 | 0 | 0 | INSUFFICIENT_DATA |
| `H2\|H1\|h32` | 0 | 0 | 0 | 0 | 0 | INSUFFICIENT_DATA |

### 4A. Resultados netos de la evidencia válida (R por operación, coste 1.5 pip, bootstrap por bloques de ~10 operaciones)

| Candidato | n | R medio | IC95 % | PF | Aciertos | Drawdown | Muestra |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | 0 | muestra insuficiente (n < 30): sin estimaciones |  |  |  |  |  |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | 0 | muestra insuficiente (n < 30): sin estimaciones |  |  |  |  |  |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | 0 | muestra insuficiente (n < 30): sin estimaciones |  |  |  |  |  |
| `H2\|H1\|h16` | 0 | muestra insuficiente (n < 30): sin estimaciones |  |  |  |  |  |
| `H2\|H1\|h32` | 0 | muestra insuficiente (n < 30): sin estimaciones |  |  |  |  |  |

### 4B. Datos informativos NO aptos para promoción (resultado de contrato con velas; el coste observado no es válido o no existe)

| Candidato | n informativas | R medio de contrato |
| --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | 0 | sin estimaciones (n < 30) |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | 0 | sin estimaciones (n < 30) |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | 0 | sin estimaciones (n < 30) |
| `H2\|H1\|h16` | 0 | sin estimaciones (n < 30) |
| `H2\|H1\|h32` | 0 | sin estimaciones (n < 30) |

### 4C. Órdenes canceladas, tardías o no ejecutables (según las tolerancias de ejecución del registro)

Sin órdenes canceladas, tardías ni no ejecutables en el periodo.

## 5. Discrepancia entre el backtest (contrato) y la ejecución PAPER

Solo la ENTRADA se observa (quote real de la vela nueva); la salida se supone simétrica. «Slippage vs contrato» = coste de entrada observado − coste del contrato (positivo = peor).

Sin quotes registrados: no hay ejecución observada que comparar (solo contrato).

## 6. Costes observados frente a los asumidos

Asumido (contrato pre-registrado): spread 0.8 pip + comisión 7 USD/lote ida y vuelta (= 0.7 pip) = 1.5 pip; ×1.5 = 2.25 pip, ×2 = 3.0 pip. **La comisión no es observable en PAPER** (no se envían órdenes): se usa solo como referencia y nunca como sustituto de la ejecución real.

| Coste (pip, ida y vuelta) | Spread | Comisión | Total |
| --- | --- | --- | --- |
| Contrato pre-registrado (el que usan las puertas) | 0.80 | 0.70 | 1.50 |
| Atestado commission-only (10 USD/lote; no observado) | 0.00 | 1.00 | 1.00 |

El coste atestado es 0.50 pip inferior al del contrato: usar el contrato en las puertas es la opción conservadora. La comisión atestada supera en 0.30 pip a la asumida (0.7 pip); por eso P12 se evalúa por coste total (adenda 2) y la divergencia descuenta ese exceso.

Sin ejecución observada todavía: no hay spread real que comparar.

## 7. Resultados por sesión (solo evidencia VALID_FORWARD con n ≥ 30)

Ningún candidato alcanza n = 30 operaciones válidas: no se publican resultados por sesión ni por bloque (las celdas de menos de 10 operaciones nunca llevan estadísticos).

## 8. Puertas de promoción RESEARCH_ONLY → VALIDATED (adendas 1 y 2; nunca automáticas)

Todas deben cumplirse a la vez con datos forward válidos; cualquier fallo mantiene ABSTAIN. No se bajan umbrales ni se eliminan candidatos perdedores. «—» = no aplicable o no evaluable.

| Candidato | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | P11 | P12 | Cumple | Elegible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/12 | no |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/12 | no |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` ⚠ | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/12 | no |
| `H2\|H1\|h16` | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/12 | no |
| `H2\|H1\|h32` | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/12 | no |

Leyenda: **P1** ≥ 100 operaciones VALID_FORWARD · **P2** expectativa neta > 0 · **P3** LCB95 por bloques > 0 · **P4** PF ≥ 1.10 · **P5** ≥ 3 de 4 bloques positivos y ninguno > 50 % del R · **P6** positiva sin la mejor sesión · **P7** ×1.5 positiva (≥ 100 operaciones) · **P8** drawdown ≤ 15 % · **P9** PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0 · **P10** paridad: divergencia live aceptada + ledger íntegro · **P11** sin incidentes que invaliden · **P12** costes reales atestados (spread y comisión)

**Bloqueos por candidato:**

- `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1`: P1: n_valid=0<100; P2: expectativa neta > 0; P3: LCB95 por bloques > 0; P4: PF ≥ 1.10; P5: ≥ 3 de 4 bloques positivos y ninguno > 50 % del R; P7: ×1.5 positiva (≥ 100 operaciones); P8: drawdown ≤ 15 %; P9: PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0; P10: sin quotes registrados: coste observado no evaluado (solo contrato)
- `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1`: P1: n_valid=0<100; P2: expectativa neta > 0; P3: LCB95 por bloques > 0; P4: PF ≥ 1.10; P5: ≥ 3 de 4 bloques positivos y ninguno > 50 % del R; P7: ×1.5 positiva (≥ 100 operaciones); P8: drawdown ≤ 15 %; P9: PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0; P10: sin quotes registrados: coste observado no evaluado (solo contrato)
- `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9`: P1: n_valid=0<100; P2: expectativa neta > 0; P3: LCB95 por bloques > 0; P4: PF ≥ 1.10; P5: ≥ 3 de 4 bloques positivos y ninguno > 50 % del R; P7: ×1.5 positiva (≥ 100 operaciones); P8: drawdown ≤ 15 %; P9: PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0; P10: sin quotes registrados: coste observado no evaluado (solo contrato) · POST HOC: elegida tras ver la confirmación de investigación; mantener marcada y exigir revisión humana
- `H2\|H1\|h16`: P1: n_valid=0<100; P2: expectativa neta > 0; P3: LCB95 por bloques > 0; P4: PF ≥ 1.10; P5: ≥ 3 de 4 bloques positivos y ninguno > 50 % del R; P7: ×1.5 positiva (≥ 100 operaciones); P8: drawdown ≤ 15 %; P9: PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0; P10: sin quotes registrados: coste observado no evaluado (solo contrato)
- `H2\|H1\|h32`: P1: n_valid=0<100; P2: expectativa neta > 0; P3: LCB95 por bloques > 0; P4: PF ≥ 1.10; P5: ≥ 3 de 4 bloques positivos y ninguno > 50 % del R; P7: ×1.5 positiva (≥ 100 operaciones); P8: drawdown ≤ 15 %; P9: PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0; P10: sin quotes registrados: coste observado no evaluado (solo contrato)

**P12 (costes reales atestados):** atestado válido (zero_spread_commission_only, 2026-11-09 → 2026-12-31; spread 0 pip + comisión 10 USD/lote = 1.00 pip ≤ 1.5 pip del contrato)

## 9. Plazo para alcanzar 100 operaciones por candidato

Ritmo de investigación = operaciones de la ventana de confirmación (589 días). Con ≥ 30 días tras el calentamiento y ≥ 10 operaciones se pasa al ritmo observado (intervalo de Poisson del 80 %); mientras tanto el plazo usa el de investigación y se etiqueta.

| Candidato | Base | n | Ritmo usado | Operaciones/año | Plazo | Fecha estimada |
| --- | --- | --- | --- | --- | --- | --- |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | contrato | 0 | research | 28 | 43.2 meses | 2030-06-16 |
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | VALID_FORWARD | 0 | research | 28 | 43.2 meses | 2030-06-16 |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | contrato | 0 | research | 24 | 50.4 meses | 2031-01-23 |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | VALID_FORWARD | 0 | research | 24 | 50.4 meses | 2031-01-23 |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | contrato | 0 | research | 109 | 11.9 meses | 2027-11-06 |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | VALID_FORWARD | 0 | research | 109 | 11.9 meses | 2027-11-06 |
| `H2\|H1\|h16` | contrato | 0 | research | 291 | 4.3 meses | 2027-03-20 |
| `H2\|H1\|h16` | VALID_FORWARD | 0 | research | 291 | 4.3 meses | 2027-03-20 |
| `H2\|H1\|h32` | contrato | 0 | research | 146 | 8.4 meses | 2027-07-23 |
| `H2\|H1\|h32` | VALID_FORWARD | 0 | research | 146 | 8.4 meses | 2027-07-23 |

**¿Cambia el ritmo real la estimación?**

- `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1`: ritmo observado aún no concluyente (< 30 días tras el calentamiento o < 10 operaciones): el plazo usa el ritmo de investigación (28 operaciones/año)
- `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1`: ritmo observado aún no concluyente (< 30 días tras el calentamiento o < 10 operaciones): el plazo usa el ritmo de investigación (24 operaciones/año)
- `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9`: ritmo observado aún no concluyente (< 30 días tras el calentamiento o < 10 operaciones): el plazo usa el ritmo de investigación (109 operaciones/año)
- `H2\|H1\|h16`: ritmo observado aún no concluyente (< 30 días tras el calentamiento o < 10 operaciones): el plazo usa el ritmo de investigación (291 operaciones/año)
- `H2\|H1\|h32`: ritmo observado aún no concluyente (< 30 días tras el calentamiento o < 10 operaciones): el plazo usa el ritmo de investigación (146 operaciones/año)

«VALID_FORWARD» avanza con las entradas de spread ≈ 0 cubiertas por el atestado commission-only (adenda 2) **solo dentro de su periodo (2026-11-09 a 2026-12-31)**: las entradas posteriores vuelven a ser informativas hasta que el titular registre un atestado que cubra el periodo nuevo (`paper_forward attest-costs`).

## 10. Incidentes del periodo (conexión, huecos, spreads, reconexiones, integridad)

| Tipo | n |
| --- | --- |
| ADDENDUM_WRITTEN | 1 |
| MT5_DISCONNECTED | 1 |
| MT5_DISCONNECTED_RECOVERED | 1 |
| SERVICE_STARTED | 1 |
| SPREAD_ZERO_DEMO | 1 |

| UTC | Severidad | Evento | Detalle |
| --- | --- | --- | --- |
| 2026-11-09 17:45 | CRITICAL | MT5_DISCONNECTED | el terminal MT5 no está conectado al servidor del broker |
| 2026-11-09 17:45 | INFO | MT5_DISCONNECTED_RECOVERED | conexión con MT5 recuperada; los huecos se rellenan con velas del historial del terminal |

**Incidentes que invalidan la evidencia (acumulados):** 0

**Integridad:** ledger íntegro · 0 particiones selladas · registro de eventos íntegro (7 eventos)

## 11. Limitaciones conocidas

- **Cuenta commission-only atestada (adenda 2):** las entradas de spread ≈ 0 del periodo atestado cuentan como válidas porque el titular declara que ese es el coste real de la cuenta (1.00 pip en comisión). Es una relajación de la adenda 1 decidida por una persona, no una observación: el PAPER no mide la comisión ni puede detectar que la cuenta real amplíe el spread (noticias, rollover) aunque la demo muestre 0.00. Si el coste real supera 1.5 pip en esos momentos, el contrato sería optimista para esas operaciones.
- **Quote observado = último tick al consultar** (≈ 2 s tras la apertura de la vela), no necesariamente el primero; mide la ejecución alcanzable por este sistema, no la del mejor tick.
- **Multiplicidad:** son 5 candidatos (uno post hoc) sobre una familia de 1,388 pruebas de investigación (RC p = 1.000, SPA p = 0.957): la corrección DSR/LCB99 es obligatoria.
- **Calendario FX estándar:** los festivos del broker aparecen como huecos; los datos macro (calendario FRED/consenso) no están integrados en las decisiones congeladas.
- **Disponibilidad:** el servicio depende de que el PC, MT5 y la conexión estén activos; un corte reduce la cobertura de quotes (las velas se recuperan del historial del terminal, los quotes no).

## 12. Decisión

**ABSTAIN se mantiene.** Pasar un candidato a VALIDATED exige cumplir TODAS las puertas P1–P12 con datos forward válidos, una decisión humana explícita y un registro nuevo. No se bajan umbrales, no se retiran candidatos perdedores y no se buscan variantes nuevas con los resultados forward actuales.

## 13. Reproducibilidad

- Registro congelado: `7e1fe85da15f3085c0ea5267765b899c093df386899482d3b233247ae6e68a70` (congelado 2026-11-09T01:11:02 UTC; `FORWARD_AFTER` 2026-11-06T23:45:00+00:00)
- Adenda 1: `0bdfaf0cdb3f5d242e60ee4b41fdfd8defd5ca0f04b1165dd3cf0487afb54e42`
- Adenda 2 (commission-only, decisión humana de 2026-11-12; encadenada a la adenda 1): `089167d7283fdf63d51201d43b2ddee9e6bb40c3c78ddc6b66fcd8db4dda96f7`
- Atestado de costes registrado en la cadena (`COST_ATTESTATION_LOG.jsonl`): `9b82149359a8190dffd0eb92e26e2d9517dbb7dc556138b27c446fd3c18e3f27`
- Código de decisión congelado (hash del conjunto): `c36de9f191aa54e25994c78001a9fc75b5f91c4a4ffc053f1f92747742f93c83`
- Cabeza de la cadena de sellos: `GENESIS` · hash de las particiones sin sellar: `e26345e38374961cf0fd9db8333127802396a7af86145fb740dc960992125554`
- Datos hasta (reloj de datos): 2026-11-09 18:00 UTC
- Regenerar: `python -m ml_trading_pipeline.paper_forward report --final`
