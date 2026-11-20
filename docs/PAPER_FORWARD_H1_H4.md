# Paper forward H1/H4 (sin órdenes reales)

> **Estado: `ABSTAIN`.** Ninguna variante supera las puertas G1–G11 (`docs/RESULTADOS_H1_H4_MACRO.md`), así que ninguna es `VALIDATED`. Esta etapa solo **acumula evidencia independiente**:
> los candidatos se congelaron en estado `RESEARCH_ONLY` (señales y operaciones *hipotéticas*) el **2026-11-09 01:11 UTC**, con el ledger todavía vacío (no se había leído ni ingerido
> ninguna vela forward; el mercado había reabierto a las 22:00 UTC del domingo). Hash del registro: `7e1fe85da15f3085c0ea5267765b899c093df386899482d3b233247ae6e68a70`.
> No se habilita `--mode real`, no se envía ninguna orden y no se promete rentabilidad.
>
> **Fase 2 (servicio PAPER, salud y promoción).** El servicio `run`, el vigilante, las alertas de salud, la adenda 1 del protocolo (clases de evidencia y puertas de promoción P1–P12), los informes
> diarios/semanales y el panel se describen en la guía operativa [`GUIA_OPERATIVA_PAPER_MT5.md`](GUIA_OPERATIVA_PAPER_MT5.md) y en las secciones 2, 4, 6 y 7. Nada de eso cambia el registro
> congelado, los candidatos, los costes ni los umbrales de la sección 3.

## 1. Qué es y qué no es

* **Es** una réplica determinista del contrato de ejecución de la investigación (señal al cierre de `t`, entrada en el Open de `t+1` ± spread/2, SL antes que TP, salida TIME por conteo de barras,
  0.8 pip de spread + 7 USD/lote = 1.5 pip; ×1.5 y ×2 como estrés) alimentada con velas M15 **posteriores al 2026-11-06** (apertura > `2026-11-06 23:45 UTC`, lectura literal de «barras
  posteriores a 2026-11-06»; la primera vela real será la del domingo 2026-11-08 22:00 UTC).
* **No** lee desarrollo ni holdout (ni siquiera para calentar variables: el calentamiento usa solo velas forward), **no** reentrena, **no** llama a ningún bróker, **no** abre posiciones y **no**
  cambia el coste. El holdout (`HOLDOUT_LOOKS_BEFORE = 1`) sigue sellado y no se presenta como evidencia independiente.
* Los resultados de investigación de los candidatos (confirmación 2024-06 → 2026-01) **no** son evidencia independiente; se guardan en el registro solo como referencia.

## 2. Cómo se usa

Requisito para capturar en vivo: terminal MT5 abierta y **autenticada manualmente** por el usuario, con una cuenta **DEMO** y `EURUSDz` visible en Observación de mercado (el proveedor solo *lee*
velas y quotes; no usa ninguna función de trading y una lista blanca de la API lo verifica en las pruebas). Cómo iniciar, supervisar y detener el servicio, qué significa cada alerta y qué hacer:
[`GUIA_OPERATIVA_PAPER_MT5.md`](GUIA_OPERATIVA_PAPER_MT5.md).

```bash
python -m ml_trading_pipeline.paper_forward amend-protocol           # (una sola vez, antes de recolectar) adenda 1: clases de evidencia y puertas P1–P12; solo endurece criterios
python -m ml_trading_pipeline.paper_forward amend-protocol --addendum 2 --decided-by "<quién decide>"   # (una sola vez; decisión humana) adenda 2: cuentas de spread cero con comisión
python -m ml_trading_pipeline.paper_forward attest-costs --recorded-by "<quién>"   # valida COST_ATTESTATION.json y lo registra en la cadena de hashes (repetir si se edita o se renueva)
python -m ml_trading_pipeline.paper_forward preflight --symbol EURUSDz   # comprobación previa de solo lectura: MT5, cuenta DEMO, símbolo, M15, hora/UTC, ledger, protocolo, Telegram
python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz     # servicio: espera al cierre de cada vela M15, graba el primer quote visible de la vela nueva (≈ 2 s tras la apertura) y las velas cerradas, reprocesa, informa y late
python -m ml_trading_pipeline.paper_forward run --once --symbol EURUSDz   # una sola captura de recuperación y fin (útil desde el Programador de tareas)
python -m ml_trading_pipeline.paper_forward ingest-csv ruta/export_m15.csv   # rellena velas perdidas desde un export de MT5 (sin quotes; capture_mode = backfill)
python -m ml_trading_pipeline.paper_forward process                  # re-calcula derivados, sella y escribe STATUS_LATEST.json / EVIDENCE_LATEST.csv / PROMOTION_LATEST.csv / ETA_LATEST.csv
python -m ml_trading_pipeline.paper_forward verify                   # registro íntegro, deriva de código/protocolo/adenda, convención horaria, sellos y cadena de eventos
python -m ml_trading_pipeline.paper_forward status                   # imprime STATUS_LATEST.json
python -m ml_trading_pipeline.paper_forward health                   # latido, alertas activas, últimos eventos, integridad del ledger y de los eventos
python -m ml_trading_pipeline.paper_forward watchdog --loop          # vigilante en otro proceso: avisa si el servicio deja de latir o el ledger se corrompe
python -m ml_trading_pipeline.paper_forward stop --wait 60           # parada ordenada (runtime/STOP)
python -m ml_trading_pipeline.paper_forward report --daily           # informe diario (también --weekly y --final) reproducible desde el ledger → reports/paper_forward/reports/
python -m ml_trading_pipeline.paper_forward telegram-test            # UN mensaje neutro de prueba (solo si usted lo ejecuta)
```

* La página **Paper Forward** del dashboard (`python -m streamlit run frontend/app.py` → «Paper Forward»; archivo `frontend/pages/6_Paper_Forward.py`, solo lectura) muestra la salud del
  servicio (latido, alertas activas, estado de Telegram), el estado global y por candidato (`ABSTAIN` / `RESEARCH_ONLY` / `VALIDATED`, nunca verde sin `VALIDATED`), el recuento por clase de
  evidencia, la matriz de puertas P1–P12, el plazo hasta 100 operaciones, la versión congelada (hash del registro y deriva de código), el R acumulado, el coste asumido vs observado, la
  integridad del ledger y de la cadena de eventos, un explorador del ledger y los informes. Se puede apuntar a otro directorio con `ML_TRADING_PAPER_FORWARD_DIR`.
* Los quotes **no se pueden reconstruir a posteriori**: si el servicio se interrumpe, las velas se recuperan solas del historial de MT5 al reanudar (o con `ingest-csv` desde un export), pero las
  órdenes de ese tramo quedan sin ejecución observada (baja la *cobertura*, que el protocolo de divergencia exige ≥ 80 %).
* Un export manual de MT5 usa la hora del servidor: solo vale si el servidor está en UTC (la apertura semanal debe caer a las 22:00 UTC en invierno y a las 21:00 UTC en verano; el guardia de la
  sección 6 lo vigila).
* **Nunca** edite a mano nada dentro de `reports/paper_forward/`: las fechas selladas están en solo lectura y `verify` detecta cualquier cambio.

## 3. Qué está congelado (`reports/paper_forward/REGISTRY.json`, escrito una sola vez)

| id | rol | `post hoc` | n confirmación | R neto conf. | LCB95 conf. | ritmo estimado | 100 operaciones forward en |
|---|---|---|---|---|---|---|---|
| `H1\|ASIAN_cont\|h16_tp99_sl2\|F1.1` | elegida por la regla de descubrimiento (H1) | no | 45 | +0.174 | −0.074 | ≈ 28/año | ≈ 3.6 años |
| `H4\|ASIAN_cont\|h32_tp99_sl2\|F1.1` | elegida por la regla de descubrimiento (H4) | no | 39 | +0.159 | −0.129 | ≈ 24/año | ≈ 4.1 años |
| `H4\|MOM32_rev\|h16_tp99_sl2\|F0.9` | único LCB95 > 0 de la confirmación con ≥ 100 operaciones | **sí** | 175 | +0.146 | +0.011 | ≈ 109/año | ≈ 11 meses |
| `H2\|H1\|h16` (θ = 0.54) | H2 aceptada solo con *validation* | no | 470 | −0.046 | < 0 | ≈ 292/año | ≈ 4 meses |
| `H2\|H1\|h32` (θ = 0.56) | H2 aceptada solo con *validation* | no | 235 | +0.063 | < 0 | ≈ 146/año | ≈ 8 meses |

El ritmo es el de la ventana de confirmación (1.61 años) y solo es una referencia; a eso hay que sumar el calentamiento (≈ 1 semana en H1 y ≈ 4 semanas en H4). **La evidencia inicial puede
tardar de meses a años según el candidato.**

* **Regla de elección (escrita antes de ver resultados forward):** el máximo de expectativa neta en descubrimiento por temporalidad (≥ 30 operaciones), los modelos H2 con umbral aceptado en
  validation y —marcada **post hoc** porque se eligió tras ver la confirmación— la única variante con LCB95 > 0 y ≥ 100 operaciones. Son **5 candidatos**: con varios candidatos se reporta
  también el LCB al 99 % (`multiplicity_lcb99_gt_0`) y ningún resultado activa nada de forma automática.
* **Coste:** 0.8 pip de spread + 7 USD/lote ida y vuelta, deslizamiento 0; estrés ×1.5 y ×2. No se ha cambiado para que ninguna variante pase.
* **Tolerancia de ejecución (la misma capa que el live, `pending_orders`):** ventana de 30 s, desviación de mid ≤ 1.5 pip, spread ≤ 3 pip.
* **Modelos H2:** parámetros del escalador y de la regresión logística (ajustados con el 70 % inicial del descubrimiento) guardados en el registro; `freeze` exigió reproducir los resultados
  guardados (`max_abs_diff_vs_sklearn = 0`). **No se reajustan nunca.**
* **Código de decisión:** SHA-256 de `forward_engine.py`, `htf_research.py`, `alpha_data.py`, `alpha_features.py`, `execution.py`, `labeling.py`, `pending_orders.py` y de las funciones ATR.
  Si cambia cualquiera, `process` se niega (`code_drift`); lo mismo si el protocolo de evidencia del módulo ya no coincide con el del registro (`protocol_drift`).
  `htf_research.py` tiene un hash distinto del anotado en el bloqueo del preregistro (se tocó tras bloquear, sin cambiar reglas ni cuadrícula): se verificó que una re-ejecución completa
  reproduce **byte a byte** los artefactos guardados (`tests/test_htf_research.py`), y el registro fija el hash actual.

## 4. Qué se guarda y dónde (`reports/paper_forward/<fecha UTC>/`)

| archivo | contenido | tipo |
|---|---|---|
| `bars_m15.csv` | velas M15 cerradas (OHLCV, fuente, `capture_mode` live/backfill, hora de ingestión) | crudo, append-only |
| `quotes.csv` | bid/ask del primer quote de la vela nueva (hora, fuente) | crudo, append-only |
| `htf_bars.csv` | barras H1/H4 finalizadas con sus variables (`atr`, `atr_volatility_ratio`, `ret_*`, `dist_sma50`, `tr_ratio`, `body_sign`), `complete` y `warm` | derivado |
| `signals.csv` | por candidato y barra: señal, `p_up` (H2), ¿se tomó?, razón (`warmup`, `incomplete_bar`, `volatility_gate`, `open_trade`, `next_bar_not_contiguous`…) y hash del registro | derivado |
| `execution_audit.csv` | por orden: quote observado (bid/ask/mid/**spread**/retraso), decisión (`FILLED`/`NOT_EXECUTABLE` y motivo), fill hipotético, vela efectivamente ejecutada y la fila `RECONCILED` (**Open[t+1] vs fill**, deslizamiento de entrada en pips) | derivado |
| `trades.csv` | operación hipotética cerrada por multiplicador de coste (×1, ×1.5, ×2): entrada/salida, motivo, `r_net`, coste en R y, si hubo quote, `r_obs_entry` y `entry_slip_vs_contract_pips` (**diferencia con el contrato histórico**) | derivado |

Cada evento va a la partición de **su propia hora de evento** (un trade cerrado el miércoles vive en la carpeta del miércoles aunque se abriera el lunes). Los derivados son una **función pura** de
los crudos y del registro: `process` los re-calcula desde cero y obtiene exactamente los mismos bytes (probado). Además: `SEALS.jsonl` (sellos encadenados), `ANOMALIES.jsonl` (conflictos de
velas, datos tardíos rechazados, convención horaria sospechosa), `STATUS_LATEST.json` y `EVIDENCE_LATEST.csv` (punteros a lo último, no inmutables).

**Inmutabilidad por fecha.** Cuando `fecha + 2 días ≤ día del reloj de datos` la partición se sella: SHA-256 de cada archivo + hash del sello anterior; los archivos quedan en solo lectura. `verify`
detecta cualquier archivo modificado, añadido o eliminado, una cadena de sellos rota, y que un derivado sellado ya no coincida con su re-cálculo. Las velas o quotes tardíos de una fecha
sellada se **rechazan y se registran como anomalía** (no se reescribe el pasado). Una vela ya almacenada nunca se sobrescribe: si el proveedor envía otra distinta, se conserva la original y se
anota `bar_conflict`.

**Archivos añadidos por la Fase 2 (`reports/paper_forward/`).** `PROTOCOL_ADDENDUM_1.json` (adenda 1, de solo lectura y con hash), `EVENTS.jsonl` (registro de eventos de salud con hash encadenado),
`runtime/` (latido, estado de alertas y de Telegram, bandera `STOP`; no es evidencia), `PROMOTION_LATEST.csv` y `ETA_LATEST.csv` (puertas P1–P12 y plazos; se reescriben en cada `process`),
`PROTOCOL_ADDENDUM_2.json` (adenda 2, commission-only: solo lectura, con hash y encadenada a la adenda 1), `COST_ATTESTATION.json` (atestado humano de costes reales) con su registro encadenado
`COST_ATTESTATION_LOG.jsonl` (quién lo registró, cuándo, su contenido y el estado del ledger en ese momento) y `reports/` (`daily/`, `weekly/` y `FINAL_STATUS.md`, regenerables desde el ledger). En `trades.csv`
cada operación lleva su **clase de evidencia** (`evidence_class`; las filas de estrés ×1.5 y ×2 son `CONTRACT_STRESS_X`).

## 5. Reglas de causalidad y de ejecución

1. Una barra H1/H4 se **finaliza** cuando está completa o cuando ya existe una barra posterior; solo las barras *completas* con ratio de volatilidad ≥ max(puerta, 0.9) y ATR válido emiten
   señal. La barra parcial nunca señala.
2. La señal nace al **cierre** de `t`; la entrada es el Open de `t+1` solo si esa barra es la contigua (`t + TF`). Si no (cierre de mercado, hueco), la orden se cancela
   (`next_bar_not_contiguous`), se anota y no bloquea nada.
3. Un trade abierto por candidato y multiplicador de coste; cada multiplicador tiene su propio calendario (como en la investigación). Un trade aún abierto bloquea las señales siguientes.
4. **Calentamiento solo forward:** 113 barras HTF contiguas (ATR(14) + ventana de 100 ATR para el ratio de volatilidad) ≈ 5 días de mercado en H1 (≈ 1 semana natural) y ≈ 19 días de mercado en
   H4 (≈ 4 semanas). Hasta entonces los candidatos solo registran `warmup`. Un calentamiento más rápido con barras del periodo holdout exigiría una decisión explícita del usuario (no se hace).
5. **Ejecución observada:** el primer quote de la vela nueva (≥ apertura y dentro de 30 s) decide si el fill es válido con la misma capa que el live (`evaluate_quote`): retraso, spread, desviación
   del mid, vela efectiva. Sin quote registrado **no se inventa nada** (solo cobertura baja). Solo se observa la **entrada**; la salida se supone en el contrato.

## 6. Evidencia, estados y protocolo de divergencia

* Estados de candidato: `RESEARCH_ONLY` (todos) y estado global `ABSTAIN`. **Nada se promueve solo**: pasar a `VALIDATED` exige una decisión humana explícita, un registro nuevo y revisar la
  multiplicidad. Solo `VALIDATED` puede abrir posiciones (`strategy_state.may_open_positions`), y aun así en paper.
* **Evidencia inicial** (por candidato, sobre el R neto a **coste de contrato**; el coste observado solo puede *vetar*, nunca mejorar el resultado):

  | criterio | condición |
  |---|---|
  | F1 | ≥ 100 operaciones forward cerradas |
  | F2 | expectativa neta > 0 |
  | F3 | límite inferior del IC95 % por bloques (bootstrap por bloques de 10 operaciones, semilla 7) > 0 |
  | F4 | expectativa positiva con costes ×1.5 |
  | F5 | sin divergencia significativa entre contrato y ejecución observada (cobertura ≥ 80 %, tasa de fills ≥ 90 %, LCB95 de ΔR > −0.05 R, 0 desajustes de vela, ≥ 20 órdenes observadas) |

* Estados de evidencia: `INSUFFICIENT_DATA` (< 100 operaciones), `NOT_SUPPORTED` (F2–F4 no se cumplen), `PENDING_LIVE_COSTS` (F1–F4 sí, pero sin órdenes observadas suficientes para F5),
  `DIVERGENT` (F5 falla), `INITIAL_EVIDENCE_MET` (todo se cumple) y `DATA_QUALITY_SUSPECT` (convención horaria dudosa). **`INITIAL_EVIDENCE_MET` no es validación**: con 5 candidatos se
  informa además el LCB99.
* **Guardia horaria:** la primera vela de cada semana FX debe abrir el domingo a las 17:00 de Nueva York (22:00 UTC en invierno, 21:00 UTC en verano). Si menos del 75 % de las aperturas
  semanales observadas cuadran (± 30 min), el estado pasa a `DATA_QUALITY_SUSPECT` y se anota una anomalía: la evidencia no es interpretable hasta corregir la zona horaria del proveedor. No es
  evaluable hasta que el ledger contenga un cierre completo de fin de semana (la primera comprobación llega con la apertura del domingo 2026-11-15).
* **Demo con spread 0:** una demo con spread ≈ 0 da una ejecución *mejor* que el contrato; eso no valida el coste. Con la adenda 1 esas observaciones (spread < 0.05 pip) se clasifican
  `INFORMATIVE_ZERO_SPREAD`: se registran y se informan, pero **no cuentan** para las puertas de promoción (P1 solo cuenta `VALID_FORWARD`), y si ≥ 50 % de los fills de un candidato son de spread
  cero su observación de coste es `NOT_PROMOTABLE_ZERO_SPREAD`. La comisión no es observable en PAPER (no se envían órdenes). Para validar costes hace falta una cuenta con spread y comisión
  reales y el atestado humano de la puerta P12.

### Adenda 1 del protocolo (`PROTOCOL_ADDENDUM_1.json`): clases de evidencia y puertas de promoción

La adenda se escribe **una sola vez** (`amend-protocol`), antes de recolectar, con hash y en solo lectura; solo endurece criterios y `verify`/`process` detectan cualquier cambio
(`ADDENDUM_DRIFT`). No cambia el registro, los candidatos, los costes ni los umbrales de la sección 3.

| clase de evidencia | cuándo | ¿cuenta para promoción? |
|---|---|---|
| `VALID_FORWARD` | entrada observada (quote de la vela nueva dentro de tolerancias), conciliada con Open[t+1] y con spread ≥ 0.05 pip | **sí** (única clase) |
| `INFORMATIVE_NO_OBSERVED_QUOTE` | operación de contrato sin quote observado en la entrada | no (informa ritmo y resultado de contrato) |
| `INFORMATIVE_ZERO_SPREAD` | quote observado con spread < 0.05 pip (típico de una demo) | no |
| `EXCLUDED_NOT_EXECUTABLE` | orden cancelada, tardía, con spread excesivo o con vela efectiva distinta de la planificada | no |

Las filas de estrés de coste (×1.5 y ×2) llevan `CONTRACT_STRESS_X` y solo alimentan la puerta P7.

**Puertas de promoción** (`RESEARCH_ONLY` → *elegible para revisión*): **todas a la vez** y solo con datos forward posteriores al congelado; la expectativa se calcula sobre el R neto a coste de
contrato de las operaciones `VALID_FORWARD`.

| puerta | condición |
|---|---|
| P1 | ≥ 100 operaciones `VALID_FORWARD` |
| P2 | expectativa neta > 0 |
| P3 | límite inferior del IC95 % (bootstrap por bloques) > 0 |
| P4 | factor de beneficio ≥ 1.10 |
| P5 | ≥ 3 de 4 bloques cronológicos positivos y ningún bloque aporta > 50 % del R total |
| P6 | sin la mejor sesión (ASIA 0–7, LONDON 7–13, NEWYORK 13–21, LATE 21–24 UTC; solo sesiones con ≥ 20 operaciones) la expectativa sigue siendo > 0 |
| P7 | con costes ×1.5, expectativa > 0 con ≥ 100 operaciones |
| P8 | drawdown de la curva de R (1 % de riesgo por operación) ≤ 15 % |
| P9 | PSR ≥ 0.95, DSR ≥ 0.90 (5 candidatos) y LCB99 > 0 |
| P10 | divergencia entre contrato y ejecución observada evaluada y aceptada (F5) + ledger íntegro + 0 discrepancias de re-cálculo |
| P11 | 0 incidentes que invalidan la evidencia (`time_convention_suspect`, `bar_conflict`, `late_bars_rejected`, `replay_mismatch_sealed`, `LEDGER_CORRUPT`, `CODE_DRIFT`, `PROTOCOL_DRIFT`, `ADDENDUM_DRIFT`) |
| P12 | atestado humano de costes reales (`COST_ATTESTATION.json`): spread medio > 0 y ≤ 0.8 pip, comisión ≤ 7 USD/lote |

Cumplirlas **no promueve nada**: solo marca al candidato como `eligible_for_review`; `VALIDATED` exige una decisión humana explícita, un registro nuevo y revisar la multiplicidad. Si una puerta
falla se mantiene `ABSTAIN`: no se bajan umbrales, no se retiran los candidatos que pierden y no se buscan variantes nuevas con los resultados forward. Con menos de 30 operaciones los informes
y el panel publican solo recuentos (ninguna media, IC ni factor de beneficio). El plazo hasta 100 operaciones usa el ritmo de la ventana de investigación y solo pasa al ritmo observado tras ≥ 30 días
posteriores al calentamiento y ≥ 10 operaciones (intervalo de Poisson del 80 %), diciendo si el ritmo real lo cambia.

### Adenda 2 del protocolo (`PROTOCOL_ADDENDUM_2.json`, 2026-11-12): cuentas de spread cero con comisión

Decisión humana explícita del titular: su cuenta operativa es una Exness Zero Spread (`EURUSDz`) cuyo coste es comisión (10 USD/lote ida y vuelta = 1.0 pip) y no spread. La adenda 2 se escribió una
sola vez, en solo lectura, **encadenada al hash de la adenda 1** (`prev_addendum_sha256`), con quién la decidió y con el estado del ledger en ese momento (**0 operaciones cerradas y 0 órdenes
observadas**: se fijó antes de que existiera ningún resultado). **No se limita a endurecer**; relaja, solo para `account_type = zero_spread_commission_only` con un atestado registrado:

1. **Clasificación:** una entrada observada con spread < 0.05 pip cuenta como `VALID_FORWARD` *por atestado* si su fecha cae en el periodo atestado; fuera de él sigue siendo `INFORMATIVE_ZERO_SPREAD`.
   El ledger no se reescribe (`trades.csv` conserva la clase observada y las particiones selladas siguen reproduciéndose byte a byte): la clase efectiva la aplica la capa de promoción.
2. **Cuota de spread cero:** los fills cubiertos por el atestado no cuentan para el 50 % que anulaba la divergencia.
3. **P12:** el límite por componente (spread ≤ 0.8 pip **y** comisión ≤ 7 USD/lote) se sustituye por **coste total** (spread + comisión/10) ≤ 1.5 pip, con spread medio < 0.05 pip y comisión > 0.
   La comisión de 10 USD/lote excede el componente de 7, pero el total atestado (1.0 pip) es inferior al del contrato (1.5 pip).

Salvaguardas: el atestado debe estar registrado en `COST_ATTESTATION_LOG.jsonl` (cadena de hashes; `paper_forward attest-costs`) y deja de valer si el archivo se edita sin registrarlo; solo cubre
su periodo (el vigente termina el **2026-12-31**); la divergencia (P10) resta a ΔR el exceso de la comisión atestada sobre la asumida (0.3 pip por operación); un informe con fecha de corte usa el atestado
y la adenda que existían en esa fecha. **No cambian** el registro, los candidatos, el coste del contrato (todas las puertas se calculan con 1.5 pip), los umbrales P1–P11, las constantes de la adenda 1
(su deriva se sigue comprobando) ni la regla de que nada se promueve solo. `verify` informa de ambas adendas, del encadenado, del registro de atestados y de cualquier manipulación (código de salida 1).

## 7. Qué lo prueba (`tests/test_paper_forward.py`, 43 pruebas del núcleo; Fase 2: 27 + 59 + 35 + 41 + 35 + 28 + 8; adenda 2 y consola: 40 + 4)

| garantía | prueba |
|---|---|
| mismo contrato que la investigación | `test_forward_engine_equals_the_research_batch_trade_by_trade_on_development_bars` (5 candidatos × 3 costes, operación por operación sobre barras de desarrollo) y operaciones calculadas a mano (TP, SL, empate SL-primero, TIME, ×1.5) |
| causalidad | `test_signals_are_causal_when_future_bars_are_appended_or_perturbed`, `test_closed_trades_are_a_prefix_when_more_real_bars_arrive`, `test_last_bar_is_final_only_when_complete_and_partial_bars_never_signal` |
| forward-only / sin holdout | `test_process_never_reads_development_or_holdout_data`, `test_forward_starts_with_the_first_candle_of_a_date_after_2026_11_06`, `test_ingest_is_forward_only_idempotent_and_never_overwrites` |
| sin reentrenar | `test_process_never_retrains_and_the_frozen_model_is_applied_as_is` |
| sin órdenes ni modo real | `test_modules_contain_no_order_sending_or_real_mode_code`, `test_all_candidates_are_research_only_and_never_open_positions` |
| registro y código congelados | `test_registry_hash_detects_tampering_and_code_drift_is_reported`, `test_freeze_never_overwrites_an_existing_registry`, `test_process_is_deterministic_idempotent_and_refuses_drifted_code`, `test_process_refuses_when_the_frozen_evidence_protocol_no_longer_matches_the_module`, `test_the_frozen_registry_on_disk_is_intact_and_the_decision_code_has_not_drifted` |
| inmutabilidad por fecha | `test_process_partitions_by_event_date_seals_old_days_and_verifies`, `test_seals_only_dates_older_than_the_lag_and_chain_hashes`, `test_sealed_partitions_are_read_only_on_disk`, `test_tampering_with_sealed_partitions_is_detected`, `test_late_data_for_a_sealed_partition_is_rejected_and_logged` |
| ejecución observada | `test_observed_fill_reconciles_with_open_and_measures_entry_slippage_in_pips`, `test_late_stale_wide_or_missing_quotes_cancel_without_inventing_a_fill`, `test_order_inside_the_execution_window_is_not_cancelled_before_its_deadline`, `test_observed_entry_adjusts_r_in_the_trade_table_without_changing_the_contract_series` |
| zona horaria | `test_weekly_open_check_accepts_utc_and_flags_shifted_conventions`, `test_process_flags_a_shifted_time_convention_and_logs_it_once` |
| evidencia y divergencia | `test_evidence_status_without_observed_costs`, `test_evidence_requires_positive_edge_at_cost_x1_5_and_a_lower_bound_above_zero`, `test_divergence_protocol_decides_between_met_divergent_and_not_evaluated`, `test_multiplicity_flag_uses_the_99_percent_bound` |
| MT5 de solo lectura (`tests/test_paper_mt5.py`, 27) | `test_proxy_blocks_everything_outside_the_read_only_allowlist`, `test_the_new_modules_never_contain_order_position_or_symbol_selection_code`, `test_contest_and_real_accounts_are_refused`, `test_symbol_must_match_exactly_be_visible_and_is_never_selected_or_substituted`, `test_candle_requests_never_reach_before_the_first_forward_candle`, `test_time_guard_classifies_clock_skew_timezone_shifts_and_stale_feeds`, `test_preflight_zero_spread_demo_is_a_warning_not_a_failure` |
| salud, alertas y Telegram (`tests/test_paper_health.py`, 59) | cadena de eventos con hash y detección de manipulación, escritores concurrentes, latido y bandera `STOP`, `test_every_alert_template_is_neutral_and_carries_the_state_footer`, `test_a_logged_signal_never_names_a_side_a_price_a_target_or_a_stop`, alertas una vez / recordatorio / recuperación, caída de Telegram sin romper el monitor, ninguna credencial en eventos ni mensajes, vigilante (`test_watchdog_does_not_mistake_a_clean_stop_or_a_sleeping_weekend_service_for_a_failure`) |
| servicio, reinicios y fallos (`tests/test_paper_service.py`, 35) | desconexión → reintento → relleno de velas del historial del terminal, datos tardíos, feed congelado y otra zona horaria (ingestión bloqueada), mercado cerrado, spread cero y spread anómalo, `test_a_restart_never_duplicates_candles_quotes_or_alerts_and_continues_where_it_stopped`, cuenta que deja de ser DEMO, `CODE_DRIFT`/`ADDENDUM_DRIFT` (captura cruda viva, procesado detenido), `preflight`, `run` sin adenda y segunda instancia |
| protocolo y adenda (`tests/test_paper_protocol.py`, 41) | calendario FX (invierno/verano y cambio de hora), sesiones UTC, adenda escrita una vez / solo lectura / hash / deriva, `process` sin adenda nunca habilita candidatos, atestado de costes (completo, ajeno u optimista = rechazado), registro congelado íntegro con 5 candidatos y 1 post hoc marcado |
| promoción (`tests/test_paper_promotion.py`, 35) | clases de evidencia (límites 0.049 / 0.05 pip), caso positivo de control con las 12 puertas y un fallo por puerta (n = 99/100, bordes), demo de spread cero ⇒ ninguna operación `VALID_FORWARD` ni elegibilidad, retención con n < 30, plazo hasta 100 operaciones |
| informes (`tests/test_paper_reports.py`, 28) | funciones puras del ledger y reproducibles, corte *as-of* (el informe de un día no cambia al añadir días posteriores), separación válida/informativa/excluida, sin lenguaje direccional ni promesas, muestra pequeña = solo recuentos |
| panel (`tests/test_frontend_paper_forward.py`, 8) | solo lectura, nunca verde sin `VALIDATED`, latido caducado y alertas críticas en rojo, demo de spread cero y adenda ausente explicados, cuenta commission-only atestada (aviso ámbar, nunca verde), explorador del ledger e informes |
| adenda 2 commission-only (`tests/test_paper_commission_only.py`, 40) | sin adenda 2 nada cambia; escritura única encadenada a la adenda 1, hash, deriva; la adenda 1 y sus constantes intactas; atestado válido solo si está registrado, rechazos (spread medio ≥ 0.05, comisión 0, total > 1.5 pip, total declarado incoherente, periodo invertido), cadena de atestados (idempotente, edición = sin efecto, manipulación detectada, vigencia por fecha); clasificador dentro/fuera del periodo; caso de control con las 12 puertas y los **mismos umbrales** (n = 99/100, expectativa, LCB, ×1.5); exceso de comisión en la divergencia; `process` no reescribe el ledger y las particiones selladas siguen reproduciéndose; `process`/`verify` detectan deriva y manipulación; CLI, preflight, servicio e informes |
| consola de Windows (`tests/test_console.py`, 4) | regresión del `UnicodeEncodeError` de `health` en cp1252: los símbolos no representables se sustituyen por su equivalente ASCII y los comandos no se rompen |

## 8. Límites

* Un solo símbolo (EURUSD) y quotes tomados como una instantánea al inicio de cada vela (no tick a tick): el spread de noticias o de rollover entre velas no se observa.
* Solo se observa la entrada; la salida (SL/TP/TIME) se supone al precio del contrato. No se modelan swaps.
* Las barras H4 parciales (≈ 7 %) no emiten señal y la regla de contigüidad cancela ≈ 1 % (H1) y ≈ 3 % (H4) de las señales: es el mismo comportamiento que en la investigación.
* Con ≈ 24–292 operaciones al año por candidato, el resultado forward tiene poca potencia durante meses; si no se alcanza el mínimo, el estado sigue siendo `ABSTAIN` y se informa como tal.
* **La evidencia válida descansa en un atestado, no en una observación.** La cuenta muestra spread 0.00 pip casi todo el día; bajo la adenda 1 esas observaciones eran solo informativas. Desde la
  adenda 2 cuentan porque el titular declara que el coste real es la comisión (1.0 pip). El PAPER no envía órdenes: **la comisión no se observa** y una demo puede no reproducir el spread de la cuenta real.
* **El spread no es cero todo el día:** el 2026-11-12 a las 22:32 UTC (rollover diario) se midió **1.00 pip** en la misma demo. Una entrada así se clasifica por su spread observado y cuesta de verdad
  spread + comisión (2.0 pip en ese ejemplo, más que los 1.5 del contrato); la divergencia (P10) lo descuenta y el informe compara el spread observado medio con el atestado.
* **El atestado vence el 2026-12-31:** las entradas posteriores vuelven a ser informativas hasta que el titular registre un atestado que cubra el periodo nuevo.
* La captura depende de que el PC, MT5 y la conexión estén activos (lunes a viernes). Un corte no invalida la evidencia (las velas se recuperan del historial del terminal) pero los quotes de ese
  tramo se pierden y baja la cobertura. El servicio no se instala como tarea programada por sí solo.
* Los informes y el panel son de solo lectura sobre el ledger: no generan señales, no recomiendan operar y no sustituyen la decisión humana de promoción.

## 9. Decisiones abiertas para el usuario

1. Arrancar la captura en vivo (`run`, guía operativa) en una ventana propia y mantener el PC y MT5 encendidos (lunes a viernes). Las adendas 1 y 2 ya están escritas.
2. **Renovar el atestado de costes antes del 2026-12-31** (ampliar `period_end` con datos verificados y ejecutar `attest-costs`), y corregirlo si el spread observado medio deja de ser ≈ 0
   (los informes lo avisan). Una comisión o un spread distintos de los atestados exigen un atestado nuevo; un coste total > 1.5 pip lo invalida.
3. Credenciales de Telegram en `.env` (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_ENABLED=true`) si desea las alertas de salud en el móvil (opcional; nunca recomendaciones de compra/venta).
4. Si se autoriza exportar de MT5 un bloque H1/H4 anterior a 2021 que nunca se haya consultado (único «bloque temporal completamente nuevo» disponible sin esperar al forward).
5. El holdout **no** se abre salvo decisión explícita; incluso entonces no se presentaría como evidencia independiente.
