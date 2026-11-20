# Preregistro H1/H4 + H2 (dirección) + H3 (volatilidad como filtro) + macro (FOMC)

> **Escrito el 2026-11-08 ANTES de calcular ningún resultado de estas hipótesis.** Hash de la cuadrícula: **`482eae2ccd8dd02f`** (versión `htf-prereg-v1`).
> El hash y el SHA-256 de este documento quedan en `reports/htf/PREREGISTRATION.lock.json` (lo escribe `python -m ml_trading_pipeline.htf_research --lock`);
> `--run` se niega a ejecutar si la cuadrícula cambió después del bloqueo. Todo cambio posterior se anota en la sección 13 («Enmiendas») con motivo y fecha, **nunca** se reescribe lo anterior.

## 0. Qué se sabía antes de escribir esto (declaración de contaminación)

* **No se ha calculado ningún retorno, PnL ni expectativa de las reglas de este documento sobre barras H1/H4 derivadas de M15.** Lo único calculado antes son descriptivos de diseño
  (nº de barras, completitud, contigüidad, frecuencia de disparo de reglas **sin entrenamiento**, mediana de coste en R); ver sección 3.
* Sí se conocen, de etapas previas, resultados agregados en M15 sobre **esta misma ventana de desarrollo**: 1 220 variantes sin ninguna que supere las puertas (Reality Check p = 1.00, SPA p = 0.95,
  nº efectivo de pruebas ≈ 36.2); AUC direccional OOS 0.52–0.53 con IC de validación que incluye 0.5; AUC de volatilidad/timing 0.66–0.71; coste en R ≈ 0.252 (M15), 0.119 (H1), 0.0585 (H4).
  Esas cifras motivan H1/H4 (palanca de coste), H2 (dirección a horizonte largo) y H3 (volatilidad como filtro). **Por eso la ventana de confirmación NO es evidencia independiente**:
  fue vista de forma agregada. Solo el paper forward (barras posteriores a `2026-11-06`) o un bloque nuevo, jamás consultado, lo serían.
* El archivo histórico `data/raw/eurusd.csv` (H1, 2021-01 → 2026-08) se usó en las etapas 1–2 (investigación de borde con modelos de ML) y llega hasta el holdout; **no se usa aquí** y no cuenta como bloque virgen.
* Holdout histórico (desde `2026-01-20 13:30 UTC`, `HOLDOUT_LOOKS_BEFORE = 1`): **no se abre, no se reutiliza, no se agrega a H1/H4**. El mercado H1/H4 se construye solo con las velas M15 de desarrollo
  (`dev_market`: hasta `2026-01-20 06:45 UTC`) y hay una aserción y una prueba que lo verifican.

## 1. Alcance y límites

* Sin `--mode real`, sin órdenes a un broker, sin forzar operaciones, sin claves en código/logs/CSV/Git (las claves solo en `.env`, ignorado por Git), sin scraping no autorizado.
* **Coste fijo, no se modifica para que una estrategia pase**: spread 0.8 pip + comisión 7 USD/lote ida y vuelta (0.7 pip) + slippage 0 ⇒ 1.5 pip de coste teórico; estrés ×1.5 (2.25 pip) y ×2 (3.0 pip).
* No se promete rentabilidad. El resultado por defecto es **ABSTAIN**; solo cambia con evidencia que cumpla *todas* las puertas de la sección 10.

## 2. Contrato de ejecución (único, idéntico al de etiquetas, backtest y paper)

Señal al cierre de la barra `t`; entrada en el `Open` de `t+1` ± (spread/2 + slippage); barreras desde el precio rellenado con el ATR de la barra de señal; SL antes que TP si ambos tocan;
salida TIME al `Close` de la barra `entrada + horizonte − 1`; un solo trade abierto (la salida se procesa antes que la señal de la misma barra); riesgo 1 % del capital, lote máximo 5.
Paridad verificada en `docs/AUDITORIA_PARIDAD_V2.md` (0 discrepancias en 11 979 095 comparaciones de campo).

Decisiones de implementación fijadas **antes** de ver resultados:

| decisión | valor | motivo |
|---|---|---|
| Barras | H1 = 4 velas M15, H4 = 16 velas M15; cubos de reloj UTC (H4: 00/04/08/12/16/20) | independiente del horario de verano; reproducible |
| Barra completa | tiene todas sus velas M15; solo las completas emiten señal | una barra parcial (apertura/cierre semanal, huecos) distorsiona rango y ATR |
| Siguiente barra contigua | si `t+1` no es exactamente la barra siguiente (cierre de semana, hueco), la señal **no se ejecuta** | la capa de órdenes pendientes cancela un fill en otra vela (`quote_in_later_candle`) |
| ATR | Wilder, periodo 14 barras de la propia temporalidad | misma definición que el contrato (`FeatureEngineer.atr`) |
| Ratio de volatilidad | `ATR / media móvil de 100 barras del ATR`; puerta F0 ≥ 0.9 (contrato), F1 ≥ 1.1 | misma definición que el contrato |
| Stop sin TP | «sin TP» = TP a 99 ATR (inalcanzable): salida por tiempo con stop de desastre | permite medir la salida por tiempo con riesgo acotado |
| Gap a través del stop | el contrato rellena el SL en el precio del stop aunque la barra abra más allá: **se mide cuánto cuesta** (columna `conf_mean_r_gap_aware`) pero **no se cambia el contrato** | sesgo optimista conocido, relevante en posiciones de varios días |

## 3. Datos y ventanas (conteos exactos, solo descriptivos)

Fuente: `data/raw/eurusd_m15_mt5.csv` (99 999 velas, 2022-11-02 02:45 → 2026-11-06 21:30 UTC; hash en `data/raw/MANIFEST.json`), cargado con `load_utc` (UTC verdadero). Desarrollo: 79 973 velas M15 (hasta 2026-01-20 06:45 UTC).

| | H1 | H4 |
|---|---|---|
| barras de desarrollo | 19 996 | 5 172 |
| barras completas | 19 990 (99.97 %) | 4 822 (93.2 %; las barras 20–24 UTC del domingo y del viernes son parciales) |
| siguiente barra contigua | 99.13 % | 96.66 % |
| **descubrimiento** (apertura) | 2022-11-02 02:00 → 2024-06-07 06:00 (9 965 barras) | 2022-11-02 00:00 → 2024-06-03 04:00 (2 551 barras) |
| purga entre ventanas | 34 barras (= horizonte máximo 32 + 2) | 34 barras |
| **confirmación** | 2024-06-10 17:00 → 2026-01-20 06:00 (9 997 barras) | 2024-06-10 20:00 → 2026-01-20 04:00 (2 587 barras) |
| 4 folds de confirmación (barras) | 2 499 / 2 500 / 2 499 / 2 499 | 644 / 649 / 646 / 648 |
| máx. de trades sin solapamiento en confirmación | 624 (h = 16) · 312 (h = 32) | 161 (h = 16) · **80 (h = 32)** |
| mediana del coste en R con SL = 1 ATR | 0.120 | 0.0584 |

La confirmación es la ventana OOS de M15 (4 folds de test, `make_bar_folds(79 973, 3, 4)`, desde 2024-06-10 16:45 UTC), de modo que Reality Check/SPA comparan todo en la **misma ventana de días**.

**Límite de potencia, declarado de antemano:** en H4 con horizonte 32 no caben 100 operaciones (máx. 80); con horizonte 16 solo una regla casi siempre activa puede acercarse a 100.
Toda variante con < 100 operaciones de confirmación se etiqueta `underpowered`, se reporta y **no puede validarse** (G1). Con n = 100 y σ ≈ 1 R, el IC95 % mide ≈ ±0.20 R: solo expectativas ≳ +0.2 R son detectables.

## 4A. Preregistro H1 (temporalidad 1 hora) — H1 del enunciado

Familias de reglas (señal con datos hasta el cierre de la barra `t`; sin entrenamiento salvo `BIAS`, cuya tabla se estima solo con descubrimiento y se congela):

| regla | definición | variantes |
|---|---|---|
| `MOM{16,32}_{mom,rev}` | `ret_N = (Close_t − Close_{t−N}) / ATR_t`; lado = signo (mom) o −signo (rev); sin umbral de intensidad | 4 |
| `RNGEXP{1.5,2}_fade` | `TR_t / ATR_{t−1} ≥ k`; lado = −signo(Close_t − Open_t) (reversión tras expansión de rango) | 2 |
| `ASIAN_{cont,fade}` | rango asiático UTC (H1: barras 00–06, deben existir y ser completas); primera barra de la ventana 07–11 cuyo cierre rompe el rango emite **una** señal por día: continuación o fallo | 2 |
| `BIAS_{hour,dow}` | sesgo por hora UTC (24 cubos) o día de la semana (5): media de `(Close_{t+h} − Open_{t+1}) / ATR_t` en descubrimiento (etiquetas dentro de descubrimiento), se opera el signo si n ≥ 100 y \|t\| ≥ 2 con n/h observaciones efectivas (h = horizonte de la barrera) | 2 |

Barreras (4): `h16 TP1.5/SL1` · `h16 sin TP/SL2` · `h32 TP2/SL1` · `h32 sin TP/SL2`. Filtro de volatilidad (2): F0 ratio ≥ 0.9, F1 ratio ≥ 1.1. Sin filtro de sesión adicional.

**Conteo exacto H1: 10 reglas × 4 barreras × 2 filtros = 80 variantes** (+ 8 controles aleatorios, ver sección 8).

## 4B. Preregistro H4 (temporalidad 4 horas) — preregistro SEPARADO

Mismas reglas, barreras y filtros, con estas particularidades:

* `ASIAN`: rango asiático = barras H4 de las 00:00 y 04:00 UTC (ambas completas); ventana de ruptura = barras de las 08:00 y 12:00 UTC.
* `BIAS_hour` tiene 6 cubos (hora de apertura de la barra); `BIAS_dow` 5.
* **Conteo exacto H4: 10 × 4 × 2 = 80 variantes** (+ 8 controles). Total H1 + H4: **160 variantes** y 16 controles.
* Potencia: ver sección 3 (las variantes de horizonte 32 no pueden alcanzar 100 operaciones; se reportan igualmente).

## 5. Estadística de cada variante (todas se reportan; ninguna se omite por su resultado)

* Descubrimiento y confirmación por separado, a ×1, ×1.5 y ×2 (cada multiplicador con su propio calendario de trades): n, expectativa neta en R, IC95 % bootstrap estacionario (bloque medio de 10 trades), PF, % ganadoras,
  drawdown (riesgo fijo de 100 USD por R), PSR; además expectativa **bruta** (mid) = neta + coste en R, mezcla de salidas SL/TP/TIME, barras en posición, *gap-through-stop*.
* Folds: expectativa y n por cada uno de los 4 folds de confirmación, folds positivos, y cuota del mejor fold en el R neto.
* **Candidato por descubrimiento (una selección por temporalidad)**: el máximo de expectativa neta ×1 en descubrimiento entre variantes con ≥ 30 operaciones de descubrimiento. Se congela y se mide una vez en confirmación.
  Es el único «mejor» que se destaca; la mejor de la confirmación **no** se usa para nada.
* Estado de la comparación «¿mejora H1/H4 la expectativa neta?»: mediana de expectativa neta y fracción de variantes positivas por temporalidad frente a (i) los controles aleatorios de la misma barrera y (ii) las cifras M15 de la etapa 3.
  La caída del coste en R es un efecto **mecánico**: lo que importa es si la expectativa **bruta** supera 0.

## 6. H2 — dirección a 16–32 barras (solo desarrollo; sin AUC como criterio)

* Variantes: temporalidad {H1, H4} × horizonte {16, 32} = **4 variantes**; barrera «sin TP, SL 2 ATR» del horizonte; filtro F0.
* Variables (causales, en unidades de ATR): `ret_1, ret_4, ret_16, ret_32, dist_sma50, atr_volatility_ratio, tr_ratio`. Modelo: `StandardScaler + LogisticRegression(C = 0.05)`. Objetivo: `1[Close_{t+h} > Open_{t+1}]`.
* Entrenamiento con el 70 % inicial del descubrimiento (etiquetas dentro de ese tramo); **umbral p ∈ {0.52, 0.54, 0.56, 0.58, 0.60}** elegido SOLO con el 30 % final del descubrimiento (tras purga) y **congelado**:
  aceptado si n ≥ 30, expectativa > 0, límite inferior 80 % > 0, PF ≥ 1.10 y drawdown ≤ 20 %; si ninguno cumple, la variante **se abstiene** (0 operaciones). Lado: LONG si p ≥ θ, SHORT si p ≤ 1 − θ.
* Confirmación una sola vez con el modelo y el umbral congelados. Comparadores: deriva (siempre LONG / siempre SHORT en las mismas entradas), lado aleatorio con las mismas entradas (2 000 sorteos, valor p), no operar (0) y ×1.5 de coste.
  Las 5 evaluaciones de umbral en confirmación se tabulan como **informativas** (no se elige umbral con ellas). El AUC se reporta solo como diagnóstico.
* Conteo: 4 decisiones (+ 20 evaluaciones informativas).

## 7. H3 — volatilidad como filtro, no como alfa

* Sin variantes nuevas: comparación **pareada** F1 − F0 sobre las mismas reglas × barreras y temporalidad: Δ expectativa neta, Δ expectativa bruta (mid), Δ coste en R, nº de pares que mejoran e IC95 % bootstrap
  por bloques de la diferencia diaria media. Si la mejora es solo Δ coste en R con Δ bruto ≈ 0, el filtro no crea expectativa (efecto mecánico, coherente con los controles aleatorios de etapas previas).

## 8. Controles (no son hipótesis; no entran en Reality Check)

`RANDOM_p5`: 5 % de las barras con lado aleatorio (semilla 5) × 4 barreras × 2 filtros × 2 temporalidades = **16 controles**. Si un control aprobara las puertas, el canal (calendario, filtros, costes) tiene un defecto y se detiene el análisis.

## 9. H4 del enunciado — macro (solo eventos programados; ruta de sorpresa desactivada)

* **Fuente y disponibilidad:** `data/external/macro/economic_calendar_first_release.csv` (141 eventos: 71 FOMC 2019–2027, 35 GDP y 35 PCE de BEA desde 2025); manifiesto en `docs/MANIFIESTO_DATOS_MACRO.md` (URL, licencia, SHA-256, tamaño, columnas, zona horaria,
  disponibilidad histórica, revisada vs primera publicación). `release_time` = comunicado FOMC 14:00 ET → UTC con DST (`et_to_utc`, verificado con los comunicados de 2024-07-31 y 2026-01-28); `available_at` = `release_time` + 1 min.
* **No se usa:** consenso (no existe: la ruta `release_surprise_features` lanza `SurpriseUnavailable`; no se inventa), GDP/PCE (cobertura desde 2025, < 20 eventos de desarrollo por tipo), NFP/IPC (BLS devolvió 403; no se elude),
  FRED (sin clave y con términos restrictivos), tasas BCE/FRED (series lentas `slow_regime_only`: nunca decisiones intradía alrededor de anuncios).
* **Eventos de desarrollo:** los FOMC con `release_time` entre 2022-11-02 y 2026-01-20 (el módulo imprime el conteo exacto antes de cualquier prueba; se espera ≈ 26; **< 30 ⇒ todas las pruebas son exploratorias**).
* **Ventanas** (relativas al comunicado): antes `[−4 h, 0)`, durante `[0, +1 h)`, después `[+1 h, +5 h)`. **Controles:** las mismas horas ET en miércoles sin evento a ±1 día (solo desarrollo).
* **Hipótesis (4 pruebas):**
  * `M1` compresión previa: rango M15 realizado en `[−4 h, 0)` < controles (mediana del log-ratio < 0, Wilcoxon unilateral).
  * `M2` expansión en el anuncio: rango en `[0, +1 h)` > controles (mediana del log-ratio > 0). **Es también la prueba de sanidad de la hora UTC del calendario**: con ventanas desplazadas ±2 h (placebo) no debe haber efecto; si M2 falla, la alineación horaria es incorrecta.
  * `M3` continuación / reversión (2 variantes): decisión en `release_time + 60 min` (`available_at ≤ decisión`, unión `merge_asof(..., direction="backward")`); lado = signo de `Close_{+60 min} − Close_{0}`; entrada en el Open siguiente;
    contrato único en M15 con barrera `h16 sin TP / SL 2 ATR`. Exploratoria (n < 30): se reporta y su serie diaria entra al Reality Check, pero no puede validarse (G1).
* Pruebas obligatorias (`tests/test_macro_event_study.py`): modificar o borrar publicaciones **futuras** no cambia ninguna ventana ni decisión pasada; la decisión nunca usa un `available_at` posterior a ella; los controles excluyen días de evento.
* Respuesta honesta esperada: con ≈ 26 eventos y sin consenso, «¿aporta la macro señal direccional?» **no es contestable con potencia**; lo que sí puede contestarse es si la volatilidad programada se comporta como se espera.

## 10. Multiplicidad, criterios de éxito y estados

* **Pruebas primarias: 160 (H1/H4) + 4 (H2) + 4 (macro) = 168.** Informativas: 16 controles, 20 evaluaciones de umbral H2, la comparación pareada H3.
* Se calculan: Reality Check de White y SPA de Hansen sobre la serie diaria OOS (a) de la familia nueva y (b) **acumulada con las 1 220 variantes previas** (930 de la etapa 3, 240 de la selección anidada y 50 de las hipótesis económicas M15); número efectivo de pruebas por correlación
  (razón de participación y clústeres); DSR con n bruto y n efectivo; sensibilidad del bloque (5/10/20/40 días). **Nunca se promueve la mejor de miles sin ajustar.**
* **Puertas** (`paper_validation`, sin aflojar): G1 ≥ 100 operaciones · G2 expectativa neta > 0 · G3 límite inferior 95 % por bloques > 0 · G4 PF ≥ 1.10 · G5 positiva en ≥ 3 de 4 folds · G6 ningún fold aporta > 50 % del R neto ·
  G7 expectativa > 0 con costes ×1.5 · G8 drawdown ≤ 15 % · G9 PSR ≥ 0.95 y DSR (n efectivo) ≥ 0.90 · G10 RC y SPA ≤ 0.10 · G11 paridad exacta (aprobada en V2).
* **Estados:** `VALIDATED` (paper) solo si una variante supera G1–G11 **y** la evidencia forward de la sección 11; `RESEARCH_ONLY` para los candidatos congelados que se observan en forward sin haberlas superado; `ABSTAIN` en cualquier otro caso.
  Si ninguna variante supera las puertas: ABSTAIN, con todas las hipótesis autorizadas completadas y reportadas.

## 11. Paper forward (Fase 3): evidencia inicial

* Datos: barras posteriores a `2026-11-06 21:30 UTC`; se guardan por separado del desarrollo y del holdout, inmutables por fecha en `reports/paper_forward/`.
* Estrategia congelada (registro con hash del código, del preregistro y de los datos, parámetros, tabla de sesgo y SHA-256 del modelo); **sin reentrenar** en forward. Candidatos: el «candidato por descubrimiento» de cada temporalidad y cualquier variante H2 con umbral aceptado.
* Por barra nueva: variables, señal congelada, bid/ask/mid/spread observados, fill hipotético, resultado al cierre y diferencias con el contrato histórico (Open[t+1] histórico vs fill observado en pips).
* **Evidencia inicial** exige: ≥ 100 operaciones forward, expectativa neta > 0, IC95 % por bloques con límite inferior > 0, positiva con costes ×1.5 y sin divergencia significativa investigación/backtest/live. Hoy hay **0** operaciones forward.

## 12. Sesgos y límites conocidos (declarados de antemano)

1. La confirmación ya fue vista de forma agregada (sección 0): sirve para **descartar**, no para validar de forma definitiva.
2. El contrato rellena el SL en el precio del stop aunque haya gap: optimista en H4/h32 (varios días y fines de semana); se mide, no se corrige.
3. La regla de contigüidad elimina ≈ 0.9 % (H1) y ≈ 3.3 % (H4) de las señales (cierre semanal y huecos).
4. Las barras H4 parciales (≈ 6.8 %) nunca emiten señal; su precio sí participa en la simulación de salidas.
5. El spread de la demo es 0 salvo en el rollover: el coste del contrato (1.5 pip) es una **suposición**, no una medición; el paper forward registrará el coste observado.
6. El horario de verano mueve la apertura de Londres ±1 h respecto de los cubos UTC fijos: las reglas de sesión usan UTC constante (declarado, no corregido).

## 13. Enmiendas (solo se añade; vacío en el momento del bloqueo)

* **A1 (2026-11-08, tras el bloqueo y tras un humo en modo rápido sobre un subconjunto, antes de la corrida completa):** el humo mostró que las tablas `BIAS_*` salen vacías (ninguna hora/día alcanza |t| ≥ 2
  con n/h observaciones efectivas ⇒ esas variantes no operan). **No se cambia ninguna regla, umbral ni la cuadrícula** (el hash sigue siendo `482eae2ccd8dd02f`): solo se añade a la salida el max |t| por tabla
  (`bias_tables.json → diagnostics`) para poder reportar cuánto faltó. Los resultados del humo (subconjunto de 48 variantes y 16 controles, en un directorio temporal) no se usaron para decidir nada.
* **A2 (2026-11-08, antes de inspeccionar ninguna cifra real del estudio macro):** detalles de implementación del estudio de eventos que el preregistro no fijaba. **No cambia ninguna de las 4 pruebas, sus direcciones ni la cuadrícula** (hash `482eae2ccd8dd02f`).
  1. Línea base de `M1`/`M2` = **mediana global** de los rangos de la misma ventana en los controles (miércoles 14:00 ET sin evento a ±1 día). Estadístico por evento: `log(rango_evento / mediana_controles)`; Wilcoxon de rangos con signo
     unilateral (`M1`: `less`; `M2`: `greater`) e IC 95 % bootstrap (2 000 remuestreos, semilla 7) de la mediana. Sensibilidad (no decisoria): línea base = mediana de los 10 controles más próximos en fecha.
  2. Rango = máx High − mín Low de las velas M15 con apertura dentro de la ventana; solo cuentan ventanas completas y alineadas (sin huecos de datos).
  3. Placebos de ±2 h = ventanas de 1 h en `[−3 h, −2 h)` y `[+2 h, +3 h)` con las mismas reglas. La ventana «después» `[+1 h, +5 h)` es solo descriptiva (no es una de las 4 pruebas).
  4. **Diagnóstico de alineación horaria** (informativo; no es una de las 4 pruebas): perfil de la mediana del rango por barra M15 (−8 … +12 barras) relativo a los controles. La ventana de 1 h con mayor razón media debe **empezar en el
     comunicado ± 2 barras** (la rueda de prensa de las 14:30 ET puede mover el máximo hasta 30 min; un error de horario de verano o de huso desplaza ±4 barras). Una primera versión (pico de una sola barra en el offset 0) se sustituyó
     antes de mirar cualquier cifra real porque una prueba sintética mostró que es ruido cuando la ráfaga dura varias barras. Si el diagnóstico falla, `M2`/`M3` se reportan como «alineación no confirmada» y no se interpretan.
  5. `M3`: la barra de decisión es la que abre en `release_time + 45 min` (cierra a +60 min); el «cierre previo» es el de la vela que abre 15 min antes del comunicado. Se excluyen los eventos con hueco de datos en esa hora y los de primera
     hora plana. Se evalúa en las ventanas de descubrimiento y confirmación del M15 con costes ×1, ×1.5 y ×2; la serie diaria de confirmación entra al Reality Check acumulado.
  6. La suite de pruebas (`tests/test_macro_event_study.py`) ejecutó el estudio dos veces sobre datos reales en un directorio temporal antes de esta enmienda (determinismo y ausencia de holdout); sus salidas no se inspeccionaron.
