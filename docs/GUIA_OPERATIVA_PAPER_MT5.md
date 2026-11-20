# Guía operativa: iniciar, supervisar y detener el PAPER forward en MetaTrader 5

> **Estado: `ABSTAIN`.** Los cinco candidatos siguen en `RESEARCH_ONLY`. Este servicio **solo lee** velas y quotes de una cuenta **DEMO**; no envía órdenes, no existe ningún modo de operación real
> y no hay compra/venta automática. El registro congelado (`reports/paper_forward/REGISTRY.json`) y el holdout histórico no se tocan. Nada de lo que sigue promete rentabilidad.

## 1. Qué hace el servicio y qué no

| Hace | No hace |
|---|---|
| Cada vela M15: graba el **primer quote visible** de la vela nueva (bid/ask/hora; se consulta ≈ 2 s tras la apertura, así que no es necesariamente el primer tick) y las velas cerradas, solo posteriores al congelado (`2026-11-06 23:45 UTC`) | Enviar, modificar o cerrar órdenes; llamar a `order_*`, `positions_*`, `history_*` ni `symbol_select` (la lista blanca de solo lectura la verifican los tests) |
| Recalcula señales y operaciones hipotéticas con el motor congelado, sella las fechas antiguas y escribe `STATUS_LATEST.json` | Reentrenar, cambiar reglas, hiperparámetros, costes, variables, calendario o umbrales |
| Escribe el latido, el registro de eventos con hash encadenado y los informes diario/semanal | Leer el holdout ni historial anterior a la primera vela forward |
| Avisa por Telegram **solo de salud** (servicio detenido, MT5 desconectado, datos tardíos, ledger corrupto, spread anómalo, «señal registrada» sin dirección) | Recomendar «comprar»/«vender» (el texto lo prohíbe una expresión regular verificada por tests) hasta que un candidato sea `VALIDATED` |

## 2. Requisitos

1. **MetaTrader 5 abierto y autenticado por usted** en una **cuenta DEMO** (el servicio se niega a arrancar si la cuenta es real o de concurso y se detiene si cambia a una real durante la ejecución).
2. El símbolo **`EURUSDz` visible en «Observación de mercado»** (el servicio no lo añade solo: no usa `symbol_select`).
3. Hora del servidor de MT5 **en UTC**. El sistema no convierte zonas horarias y lo comprueba de dos formas: (a) en cada ciclo compara la hora del último tick con el reloj UTC de Windows
   (correcto hasta 2 min; con ≥ 25 min de diferencia la ingestión se bloquea y salta `DATA_BLOCKED_TIME_GUARD`); (b) con las velas del propio ledger: tras el primer fin de semana completo, la primera vela
   de cada semana debe abrir el domingo a las 17:00 de Nueva York (22:00 UTC en invierno, 21:00 UTC en verano, ± 30 min) en ≥ 75 % de las semanas; si no, salta `TIME_CONVENTION_SUSPECT` y la evidencia deja de ser interpretable.
4. Reloj de Windows sincronizado (Configuración → Hora e idioma → Sincronizar ahora).
5. Python con el paquete `MetaTrader5` (`pip install MetaTrader5`) y, desde la raíz del proyecto, `PYTHONPATH=src`.
6. El PC **encendido, sin suspensión ni hibernación** y con MT5 abierto mientras dure la recolección (lunes a viernes). Un corte no invalida la evidencia, pero se pierden los quotes de ese tramo (las velas se recuperan del historial de MT5; los quotes no) y baja la cobertura.

Preparar la ventana de PowerShell (una por proceso):

```powershell
cd C:\Users\USUARIO\OneDrive\Desktop\ml_trading_pipeline
$env:PYTHONPATH = "src"; $env:PYTHONUTF8 = "1"
```

## 3. Preparación única

```powershell
python -m ml_trading_pipeline.paper_forward verify          # registro íntegro, sin deriva de código/protocolo, sellos y cadena de eventos
python -m ml_trading_pipeline.paper_forward amend-protocol  # escribe UNA vez la adenda 1 (solo endurece criterios); ya existente = no la sobrescribe
```

* La **adenda 1** (`reports/paper_forward/PROTOCOL_ADDENDUM_1.json`, solo lectura, con hash) fija antes de recibir datos las clases de evidencia, las puertas de promoción P1–P12 y los umbrales de
  presentación. **Después de escribirla no se cambia ninguna constante de `paper_protocol.py` ni de `paper_promotion.py`**: `verify` y `process` detectarían la deriva y se negarían a continuar.
* **Telegram (opcional, solo salud).** Cree un bot con `@BotFather`, escriba un mensaje al bot y obtenga su `chat_id`. Guárdelos en `.env` (está en `.gitignore`; nunca en el código, los logs ni los informes):

  ```
  TELEGRAM_BOT_TOKEN=<token del bot>
  TELEGRAM_CHAT_ID=<id numérico del chat>
  TELEGRAM_ENABLED=true
  ```

  Pruébelo con `python -m ml_trading_pipeline.paper_forward telegram-test` (envía **un** mensaje neutro; solo si usted lo ejecuta). Sin credenciales el servicio funciona igual: los eventos quedan en
  `EVENTS.jsonl` y en el panel.

## 4. Antes de cada arranque: `preflight`

```powershell
python -m ml_trading_pipeline.paper_forward preflight --symbol EURUSDz
```

Es de **solo lectura** y no escribe en el ledger. Resultado esperado: `Resultado: LISTO para iniciar el servicio`. Cada punto `[FALLA]` trae su remedio; los `[AVISO]` no bloquean.

| Punto | Si falla |
|---|---|
| Terminal MT5 abierto e inicializable / conectado al servidor del broker | Abra MT5, inicie sesión (usted escribe la contraseña) y compruebe la conexión (barra inferior) |
| **Cuenta DEMO (PAPER)** | Es una cuenta real o de concurso: **no se arranca**. Abra una demo |
| Símbolo `EURUSDz` con ese nombre exacto, visible en Observación de mercado, 5 decimales | Clic derecho en Observación de mercado → «Mostrar símbolo» |
| Quote válido y reciente · **spread realista** | Con el mercado cerrado el quote puede faltar (se omite). Un spread ≈ 0 es el aviso de demo de spread cero (ver §8) |
| **Guarda horaria** (hora del servidor frente a UTC y reloj de Windows) | Sincronice el reloj; use un servidor MT5 en UTC. Mientras no cuadre, el servicio **no ingiere nada** |
| Velas M15 en rejilla y recientes | Abra un gráfico EURUSDz M15 para que MT5 descargue el historial reciente |
| Registro íntegro · sin deriva de código/protocolo · **adenda 1 escrita e íntegra** · ledger íntegro | Ejecute `amend-protocol` (solo la primera vez) o restaure los archivos modificados; no se debe editar nada de `reports/paper_forward/` |
| `runtime` escribible · espacio en disco (≥ 1 GB; `[FALLA]` por debajo de 0,1 GB) | Libere espacio o revise los permisos de `reports/paper_forward/runtime/` |
| **Un único servicio** (`[AVISO]` si hay un latido de hace < 3 min; `run` lo trata como bloqueo) | No arranque un segundo servicio; si el anterior se cayó, espere 3 min, o use `run --force` solo si está seguro de que no hay otro |
| **Holdout sellado** | Informativo: el adaptador solo pide velas posteriores al congelado; no se lee historial anterior |
| Telegram configurado | Aviso si falta (§3) |

## 5. Arrancar

```powershell
python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz
```

Imprime `Conectado a MT5 · cuenta demo … Solo lectura: no se envían órdenes.` y queda en bucle. **Deje esa ventana abierta** (o minimizada). Cada ciclo:

1. espera al cierre de la vela M15, consulta el quote ≈ 2 s tras la apertura (y cada 1 s, hasta 45 s) y guarda el primero con hora ≥ apertura (la ventana de ejecución del contrato es de 30 s), más las velas cerradas nuevas;
2. reprocesa (`process`): señales, operaciones hipotéticas, auditoría de ejecución, sellos y `STATUS_LATEST.json`;
3. una vez por hora escribe los informes (`reports/paper_forward/reports/`);
4. refresca el latido (`runtime/heartbeat.json`) también mientras espera o con el mercado cerrado.

Si MT5 se desconecta, el servicio reintenta con espera creciente (5, 15, 30, 60 y 120 s) y, al volver, **recupera las velas perdidas** del historial sin huecos y sin inventar quotes. Si la hora del servidor deja de cuadrar o el feed
se congela, **bloquea la ingestión** y avisa. Si el código o el protocolo cambian, sigue capturando datos crudos pero **deja de procesar**.

Opciones: `--once` (una captura de recuperación y fin), `--no-telegram`, `--env-file RUTA`, `--force` (ver §4).

**Mantenerlo en marcha entre reinicios.** El servicio no se instala como tarea programada por sí solo. Si quiere que arranque con Windows, cree usted una tarea del Programador de tareas que ejecute
`python -m ml_trading_pipeline.paper_forward run --symbol EURUSDz` con «Iniciar en» la raíz del proyecto y `PYTHONPATH=src`, y otra para el vigilante (§6). Un reinicio no duplica datos: el ledger es
idempotente y el servicio recupera las velas perdidas.

## 6. Supervisar

| Cómo | Qué muestra |
|---|---|
| `python -m ml_trading_pipeline.paper_forward health` | Hora, estado del latido, alertas activas, integridad del ledger y de la cadena de eventos, últimos 12 eventos y el estado por candidato. Código de salida 0 = todo íntegro |
| Panel: `python -m streamlit run frontend/app.py` → **Paper Forward** | Salud del servicio, estado de Telegram, evidencia por clase (4A válida / 4B informativa / 4C excluida), matriz P1–P12, plazo hacia 100 operaciones, R acumulado, costes observados vs asumidos, explorador del ledger (CSV) e informes. Solo lectura |
| **Vigilante** (otra ventana): `python -m ml_trading_pipeline.paper_forward watchdog --loop --interval 300` | Proceso aparte que avisa (`SERVICE_STALLED`) si el latido lleva > 10 min parado sin una parada ordenada, y si el ledger se corrompe. El servicio late al menos una vez por minuto, también con el mercado cerrado (estado `IDLE_MARKET_CLOSED`), así que el fin de semana no se confunde con una caída |
| Telegram (si lo configuró) | `HEALTH` solamente: servicio iniciado/detenido/sin latido, MT5 desconectado/recuperado, datos tardíos, guarda horaria, ledger corrupto, spread anómalo o ≈ 0, «señal registrada» (sin lado, precio, TP ni SL) |

Informes (funciones puras del ledger; el mismo ledger da exactamente el mismo texto):

```powershell
python -m ml_trading_pipeline.paper_forward report --daily            # último día con datos (o --date AAAA-MM-DD)
python -m ml_trading_pipeline.paper_forward report --weekly --date 2026-11-12
python -m ml_trading_pipeline.paper_forward report --final            # reports/paper_forward/reports/FINAL_STATUS.md
```

## 7. Detener

* Normal: `python -m ml_trading_pipeline.paper_forward stop --wait 60` desde otra ventana (crea `runtime/STOP`; el servicio termina el paso en curso y escribe `STOPPED_CLEAN`), o `Ctrl+C` en su ventana.
* Para reanudar basta con `preflight` y `run`: se recuperan las velas del tramo detenido; los quotes de ese tramo no se pueden recuperar.
* No borre `reports/paper_forward/runtime/` ni edite nada dentro de `reports/paper_forward/`: las fechas selladas están en solo lectura y `verify` detecta cualquier cambio.

## 8. Alertas y qué hacer

| Alerta | Causa probable | Acción |
|---|---|---|
| `SERVICE_STALLED` | El latido lleva > 10 min sin actualizarse y no hubo parada ordenada (lo emite el vigilante) | Mire la ventana del servicio; ejecute `health`; reinicie con `preflight` + `run` |
| `SERVICE_ERROR` | 5 ciclos seguidos con un error de cálculo (no de conexión); el servicio sigue capturando quotes | `health` y las últimas líneas de `EVENTS.jsonl`; no edite el ledger |
| `SERVICE_STOPPED` | Parada ordenada (`stop`, `Ctrl+C`) o cambio a una cuenta no DEMO | Informativa si usted la pidió; si no, `health` indica el motivo |
| `MT5_DISCONNECTED` | MT5 cerrado o sin conexión | Abra MT5 y compruebe la conexión; el servicio se recupera solo y recupera las velas |
| `DATA_LATE` | El historial de velas del terminal va con retraso | Espere; si persiste, abra un gráfico M15 de EURUSDz |
| `DATA_BLOCKED_TIME_GUARD` / `TIME_CONVENTION_SUSPECT` | La hora del servidor no cuadra con UTC | Sincronice el reloj; use un servidor MT5 en UTC. **Incidente que invalida la evidencia** |
| `NOT_DEMO_ACCOUNT` | La cuenta conectada no es DEMO | El PAPER se detiene. Abra una cuenta demo y ejecute `preflight` |
| `LEDGER_CORRUPT`, `BAR_CONFLICT` | Un archivo del ledger cambió o llegó una vela distinta de la almacenada | No lo edite: ejecute `verify` y guarde el resultado; **incidente que invalida la evidencia** |
| `CODE_DRIFT`, `PROTOCOL_DRIFT`, `ADDENDUM_DRIFT` | Cambió código de decisión, protocolo o adenda tras el congelado | Restaure los archivos; el servicio sigue capturando crudos pero no procesa. **Invalida la evidencia** |
| `SPREAD_ANOMALY` | Spread observado por encima de la tolerancia (3 pip) en dos ciclos | Informativo: las órdenes pendientes se cancelarían |
| `SPREAD_ZERO_DEMO` | La demo muestra spread ≈ 0 y **no** hay un atestado commission-only vigente | Ver §9 y §9 bis (con el atestado registrado esta alerta no se emite) |
| `SIGNAL_LOGGED` | Un candidato registró una señal **hipotética** | Solo informativo: no es una recomendación ni una orden |

## 9. Spread cero de la demo, comisión y la puerta P12

> Esta sección describe la regla general (adenda 1), que sigue rigiendo mientras no haya un atestado commission-only **registrado y vigente**. El caso de este proyecto desde el 2026-11-12 —cuenta de
> spread cero con comisión, atestada por el titular— está en **§9 bis**.

Una cuenta demo con **spread 0.00 pip** produce un fill observado «mejor que el contrato» que no es un coste real. Por eso:

* esas operaciones se clasifican `INFORMATIVE_ZERO_SPREAD` (spread < 0.05 pip) y **no cuentan** para promoción (la evidencia `VALID_FORWARD` solo avanza con spread real);
* si ≥ 50 % de los fills de un candidato son «spread cero», su observación de coste es `NOT_PROMOTABLE_ZERO_SPREAD`;
* la **comisión no es observable** en PAPER (no se envían órdenes): el coste pre-registrado (0.8 pip + 7 USD/lote = 1.5 pip; ×1.5 y ×2 como estrés) es solo una referencia.

> **Aviso sobre el tipo de cuenta.** El sufijo `z` de `EURUSDz` suele indicar, en algunos brókeres, una cuenta de tipo «spread cero» (el coste va en comisión): ahí un spread ≈ 0 puede ser real, pero con la regla
> de la adenda 1 esas observaciones tampoco cuentan para promoción, porque la comisión no se mide en PAPER. Para ese tipo de cuenta existe la vía de la adenda 2 (§9 bis): decisión humana explícita +
> atestado de costes registrado. Sin ella, acumular evidencia `VALID_FORWARD` exige una cuenta cuyo spread observado sea realista (≥ 0.05 pip en la mayoría de los quotes).

Para que algún candidato pueda llegar a ser **elegible para revisión humana** hace falta una cuenta (real o demo) con **spread y comisión reales**, y un **atestado humano de costes** (puerta **P12**) en
`reports/paper_forward/COST_ATTESTATION.json`, que solo usted puede escribir con datos de su broker:

Plantilla (sustituya **cada** `<…>` por un dato real de su broker; los dos números van sin comillas; no escriba valores que no haya verificado: con un marcador sin sustituir el atestado se rechaza como ilegible):

```json
{
  "registry_sha256": "<campo registry_sha256 de REGISTRY.json (empieza por 7e1fe85d…)>",
  "account_type": "<real | demo_with_real_costs>",
  "period_start": "<AAAA-MM-DD, primer día del periodo atestado>",
  "period_end": "<AAAA-MM-DD, último día del periodo atestado>",
  "avg_spread_pips": <spread medio observado en pips, número > 0>,
  "round_trip_commission_usd_per_lot": <comisión ida y vuelta en USD por lote, número>,
  "source": "<extracto de la cuenta o especificación del contrato del broker>",
  "attested_by": "<su nombre>"
}
```

El sistema comprueba que el registro coincida, que no falte ningún campo, que `account_type` sea `real` o `demo_with_real_costs`, que `avg_spread_pips` sea > 0 y no supere 0.8 y que la comisión no supere
7 USD/lote. No puede verificar que los números sean ciertos: eso es responsabilidad de quien firma. Si los costes reales son peores que los del contrato, el atestado se rechaza (el coste pre-registrado
sería optimista) y se mantiene `ABSTAIN`. No se cambia el coste del contrato ni los umbrales.

## 9 bis. Cuenta de spread cero con comisión («commission-only»): adenda 2 (vigente desde 2026-11-12)

El titular decidió el 2026-11-12 que su cuenta operativa es una **Exness Zero Spread** (`EURUSDz`): el coste real es comisión, no spread. La **adenda 2**
(`reports/paper_forward/PROTOCOL_ADDENDUM_2.json`, escritura única, solo lectura, encadenada por hash a la adenda 1) lo recoge. **A diferencia de la adenda 1 no se limita a endurecer**: es una
decisión humana que relaja dos reglas, y por eso quedó escrita con quién la tomó y con el estado del ledger en ese momento (0 operaciones cerradas, 0 órdenes observadas).

| | Adenda 1 (sigue rigiendo para `real` y `demo_with_real_costs`) | Adenda 2 (solo `zero_spread_commission_only` con atestado registrado) |
|---|---|---|
| Entrada observada con spread < 0.05 pip | `INFORMATIVE_ZERO_SPREAD`: no cuenta | Cuenta como `VALID_FORWARD` **por atestado**, solo si la fecha de entrada cae en el periodo atestado |
| P12 | spread medio > 0 y ≤ 0.8 pip **y** comisión ≤ 7 USD/lote | spread medio < 0.05 pip, comisión > 0 y **coste total** (spread + comisión/10) ≤ 1.5 pip |
| Divergencia (P10) | ΔR = entrada observada − contrato | Además resta el exceso de la comisión atestada sobre la asumida (aquí 1.0 − 0.7 = 0.3 pip por operación) |

Lo que **no** cambia: el registro, los candidatos, el coste del contrato (todas las puertas se calculan con 1.5 pip, nunca con el atestado), los umbrales P1–P11, y que nada se promueve solo.
El ledger tampoco se reescribe: `trades.csv` conserva la clase **observada**; la capa de promoción (informes, panel, `STATUS_LATEST.json`) aplica la clase efectiva y dice cuántas válidas lo son «por atestado».

**El atestado** (`COST_ATTESTATION.json`) vigente declara spread 0.0 pip + comisión 10 USD/lote ida y vuelta = 1.0 pip, del 2026-11-09 al **2026-12-31**. Solo surte efecto si está **registrado** en la
cadena `COST_ATTESTATION_LOG.jsonl`:

```powershell
python -m ml_trading_pipeline.paper_forward attest-costs --recorded-by "<quién lo registra>"
```

* Si edita el archivo, deja de valer (vuelve a regir la adenda 1) hasta que lo registre otra vez; `verify`, `preflight` y `health` lo avisan.
* **Renovación:** las entradas posteriores al 2026-12-31 volverán a ser informativas. Antes de esa fecha, amplíe `period_end` (manteniendo `period_start`) con datos que haya verificado y ejecute `attest-costs`.
  Cada versión queda en la cadena; un informe de una fecha pasada usa el atestado que estaba registrado en esa fecha.
* Si declara `total_cost_pips_equivalent`, debe coincidir con spread + comisión/10. Un total > 1.5 pip se rechaza: el coste del contrato sería optimista.

**Límites que debe conocer** (también constan en la adenda):

* El PAPER no envía órdenes: **la comisión no se observa nunca** y la veracidad del atestado es responsabilidad de quien lo firma.
* **La cuenta no muestra spread cero todo el día.** El 2026-11-12 a las 22:32 UTC (rollover diario) el preflight midió **1.00 pip** en esta misma demo; los 18 quotes capturados el 2026-11-09 entre
  las 04:15 y las 18:00 UTC tenían spread 0. Una entrada con spread ≥ 0.05 pip se clasifica por su spread observado (regla de la adenda 1); su coste real sería spread + 1.0 pip de comisión
  (2.0 pip en ese ejemplo, más que los 1.5 del contrato). La divergencia (P10) lo descuenta y el informe (§6) compara el spread observado medio con el atestado y avisa si no son coherentes.
* Una demo puede no reproducir el spread de la cuenta real en noticias: eso no es detectable aquí.

## 10. Cuándo un candidato podría pasar de `RESEARCH_ONLY` a `VALIDATED`

Solo con datos forward posteriores al congelado y **todas** las puertas a la vez: P1 ≥ 100 operaciones `VALID_FORWARD` · P2 expectativa neta > 0 · P3 LCB95 por bloques > 0 · P4 PF ≥ 1.10 ·
P5 ≥ 3 de 4 bloques positivos y ninguno > 50 % del R · P6 positivo sin la mejor sesión · P7 positivo con costes ×1.5 (≥ 100 operaciones) · P8 drawdown ≤ 15 % · P9 PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas)
y LCB99 > 0 · P10 paridad con la investigación y ledger íntegro · P11 sin incidentes que invaliden · P12 costes reales atestados. Cumplirlas **no promueve nada**: solo marca el candidato como *elegible
para revisión humana*; `VALIDATED` exige una decisión humana explícita, un registro nuevo y revisar la multiplicidad. Si una falla, se mantiene `ABSTAIN`; no se bajan umbrales, no se retiran los
candidatos que pierden y no se buscan variantes nuevas con los resultados forward.

## 11. Mapa de archivos

| Ruta (`reports/paper_forward/`) | Contenido | ¿Editable? |
|---|---|---|
| `REGISTRY.json` | Registro congelado (candidatos, costes, código) | **Nunca** |
| `PROTOCOL_ADDENDUM_1.json` | Adenda 1 (clases de evidencia, P1–P12), solo lectura | **Nunca** |
| `PROTOCOL_ADDENDUM_2.json` | Adenda 2 (cuentas commission-only; decisión humana del 2026-11-12), solo lectura, encadenada a la adenda 1 | **Nunca** |
| `COST_ATTESTATION.json` | Atestado humano de costes reales (P12) | Solo el titular, con datos verificados; después `attest-costs` |
| `COST_ATTESTATION_LOG.jsonl` | Cadena de hashes de los atestados registrados (quién, cuándo, contenido y estado del ledger) | **Nunca** |
| `<AAAA-MM-DD>/` | Particiones del ledger (`bars_m15`, `quotes`, `htf_bars`, `signals`, `execution_audit`, `trades`) | **Nunca** (selladas = solo lectura) |
| `SEALS.jsonl`, `ANOMALIES.jsonl`, `EVENTS.jsonl` | Sellos encadenados, anomalías del ledger, registro de eventos con hash encadenado | **Nunca** |
| `STATUS_LATEST.json`, `EVIDENCE_LATEST.csv`, `PROMOTION_LATEST.csv`, `ETA_LATEST.csv` | Últimos estados (se reescriben en cada procesado) | No |
| `runtime/` | Latido, estado de alertas y de Telegram, bandera `STOP` | No (no lo borre con el servicio en marcha) |
| `reports/daily/`, `reports/weekly/`, `reports/FINAL_STATUS.md` | Informes regenerables desde el ledger | No (se regeneran) |

## 12. Solución de problemas

* **`preflight` dice que no hay quote o que el mercado está cerrado:** normal de sábado a domingo; el servicio verifica esos puntos en el primer ciclo con el mercado abierto.
* **El panel dice «Nunca iniciado» o «SIN LATIDO»:** el servicio no se ha arrancado en esa carpeta de ledger o se detuvo. `health` y `run`.
* **`run` dice que ya hay un servicio:** hay otro proceso (o se cerró hace < 3 min). Espere o use `--force` solo si está seguro.
* **Cobertura de quotes baja:** hubo cortes del PC/MT5. Las velas se recuperan; los quotes no. Para aceptar que la ejecución observada coincide con el contrato (puerta P10) el protocolo exige cobertura de quotes ≥ 80 %, tasa de fills ≥ 90 %, límite inferior de ΔR ≥ −0,05 R y 0 velas discrepantes.
* **Un día sin velas por festivo del broker:** aparece como hueco en el informe (el calendario FX estándar no conoce los festivos del broker); no invalida nada.
* **Sospecha de que algo cambió:** `python -m ml_trading_pipeline.paper_forward verify` imprime qué archivo, sello o hash no coincide (`"ok": false`, la lista `problems` y código de salida 1).
* **`preflight` falla en «Hora del servidor» con un tick de hace horas:** el terminal acaba de despertar o perdió el feed (el PC se suspendió). Compruebe la conexión de MT5 (barra inferior), espere a que
  lleguen ticks y repita `preflight`. El 2026-11-12 pasó exactamente esto: primer intento con el último tick 7,5 h atrás; un minuto después, `LISTO`.
* **`UnicodeEncodeError` en la consola de Windows:** corregido. Los comandos ya no pueden fallar por un símbolo que la consola no tenga: se sustituye por un equivalente ASCII (`≥` → `>=`, `→` → `->`).
  Para ver los símbolos originales use `$env:PYTHONUTF8 = "1"` (como en §2) o una consola UTF-8.
