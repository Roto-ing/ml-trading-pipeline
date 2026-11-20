# Manifiesto de datos macro externos

> Generado por `python -m ml_trading_pipeline.macro_data --doc` a partir de `data/external/macro/MANIFEST.json` (2026-11-09 04:11 UTC). Ninguna clave API aparece en este documento, en el manifiesto, en los CSV ni en los logs (`redact`, probado en `tests/test_macro_data.py`).

## 1. Resumen

* **Obtenido:** 2 archivo(s) curado(s): `ecb_policy_rates`, `economic_calendar_first_release`.
* **No obtenido:** 5 fuente(s): `bls_schedule_2019_2026`, `ecb_meeting_calendar`, `eurostat_release_calendar`, `pmi_retail_sales_ez_cpi`, `fred_policy_rates` (razones en la sección 3).
* Alcance: solo lo autorizado por el usuario (Grupo A: tasas oficiales; Grupo B: calendario de fuentes oficiales). Ningún dato macro se ha usado todavía en un modelo: el uso se limita a `scheduled_event_features` (tipo/hora de evento conocidos de antemano) y a variables lentas (`slow_regime_only`).

### Hallazgo que condiciona el uso

* **No hay consenso histórico ni primera publicación de ningún indicador** (BLS devolvió HTTP 403 al cliente automatizado; FRED/ALFRED exige la clave del propio usuario y sus términos prohíben extraer datos con scripts). Por eso `consensus_available = False` en todas las filas y la ruta `release_surprise_features` está **desactivada**; no se ha inventado ningún consenso.
* **Cobertura desigual del calendario:** FOMC 2019–2027 completo; BEA solo 2025–2027. Cada fila lleva `coverage_start/coverage_end` y las variables de evento devuelven **NaN fuera de la cobertura** (nunca «no hay evento»), para no confundir ausencia de datos con ausencia de evento.

## 2. Archivos obtenidos

### `ecb_policy_rates`

| campo | valor |
|---|---|
| archivo | `data/external/macro/ecb_policy_rates.csv` |
| filas | 1863 |
| tamaño (bytes) | 439,505 |
| SHA-256 | `bc9c1e504f02ec7afe1e1a50dd7f820abd6683e36a91b10b3d0e863c479e5c3d` |
| descargado (UTC) | 2026-11-08T06:57:48.411984+00:00 |
| fuente | BCE — ECB Data Portal (API SDMX pública) |
| URL / endpoint | https://data-api.ecb.europa.eu/service/data/<flujo>/<clave>?format=csvdata&startPeriod=2015-01-01 |
| licencia o términos | Copyright © Banco Central Europeo. Su web permite el uso libre de la información obtenida directamente de ella citando al BCE como fuente (https://www.ecb.europa.eu/services/disclaimer/html/index.en.html). El BCE no cobra ni licencia el uso del €STR. |
| columnas | series_id, kind, observation_date, value, unit, available_at, anchor_pre_window, vintage_status, slow_regime_only, source, title |
| zona horaria | UTC (observation_date = fecha civil de la serie; available_at en UTC) |
| disponibilidad histórica | Serie histórica completa desde la fecha pedida; DFR/MRO fechadas por entrada en vigor; €STR por fecha de referencia. |
| regla de `available_at` | Instante UTC más temprano de conocimiento, **conservador**. * Tipos de política (DFR, MRO): la fecha de la serie es la de entrada en vigor (``with effect from``), posterior o igual al anuncio (14:15 CET del día de la reunión). Se toma el **final** de esa fecha (00:00 UTC del día siguiente): nunca antes del anuncio real. * €STR: la tasa de la fecha de referencia *D* se publica el siguiente día hábil TARGET a las 8:00 CET; se usa la siguiente fecha con observación de la propia serie (día hábil TARGET real, incluidos festivos) a las 09:00 UTC; para la última observación, el siguiente día laborable a las 09:00 UTC. |
| uso previsto | Régimen de tasas (slow_regime_only): solo variables diarias/semanales, nunca decisión intradía alrededor de un anuncio. |
| estado de vintage | not_revised_by_construction (decisiones de política; €STR no se revisa salvo correcciones excepcionales: tratada como slow_regime_only) |
| contiene datos revisados | False |
| contiene primera publicación | True |
| requiere clave API | False |


**Atribución:** Fuente: Banco Central Europeo, ECB Data Portal.

Descargas crudas de origen:

| bytes | raw | series_id | sha256 | url |
|---|---|---|---|---|
| 7278 | data/external/macro/raw/ecb_sdmx_ecb_dfr/20261108T065744025095Z/payload.csv | ECB_DFR | 2eacfa8315e4d375155b21bd1cd4f21bfdb7d34198eb3797d7501c844f8fee13 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV?format=csvdata&startPeriod=2015-01-01 |
| 8981 | data/external/macro/raw/ecb_sdmx_ecb_mro/20261108T065745825113Z/payload.csv | ECB_MRO | b8851919b92c074993d3997596d02821a1372b6a6f79a34b31dbe87c7df77ba3 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.MRR_FR.LEV?format=csvdata&startPeriod=2015-01-01 |
| 564756 | data/external/macro/raw/ecb_sdmx_estr/20261108T065748312289Z/payload.csv | ESTR | 4bfcb7322ec9fff03654fb16c9408aac2ac7ee7bd41fc47a2e9e9f3dc15425c6 | https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata&startPeriod=2015-01-01 |


### `economic_calendar_first_release`

| campo | valor |
|---|---|
| archivo | `data/external/macro/economic_calendar_first_release.csv` |
| filas | 141 |
| tamaño (bytes) | 78,378 |
| SHA-256 | `acb80a937886f3b91519d7369c340c33b558aebaee09151ff64a60396ebb01a3` |
| descargado (UTC) | 2026-11-08T07:01:31.847555+00:00 |
| fuente | Calendarios oficiales: Reserva Federal (FOMC) y BEA |
| URL / endpoint | https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm · https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm · https://apps.bea.gov/API/signup/release_dates.json |
| licencia o términos | Obra del Gobierno de EE. UU./Reserva Federal; contenido público de federalreserve.gov. Las páginas de calendario no declaran restricciones de acceso automatizado; se hicieron peticiones puntuales con pausa y User-Agent genérico. Hora del comunicado verificada: «For release at 2:00 p.m. EST/EDT» (comunicados 2024-07-31 y 2026-01-28). ¦ Información pública del Bureau of Economic Analysis (apps.bea.gov, «Machine-Readable Format JSON» enlazado desde https://www.bea.gov/news/schedule). Obra del Gobierno de EE. UU. |
| columnas | event_id, event, event_group, country, release_time, available_at, actual, consensus, previous, actual_is_first_release, first_release_verified, consensus_available, surprise_route_eligible, scheduled, meeting_kind, coverage_start, coverage_end, schedule_known_lead_days_min, release_time_basis, source, source_url, license_terms |
| zona horaria | UTC (release_time y available_at); las horas locales ET se convierten con el cambio horario de Nueva York |
| disponibilidad histórica | FOMC: todas las reuniones programadas 2019–2027 (el calendario se publica con >1 año de antelación). BEA: solo 2025–2027. NO incluye BLS (HTTP 403 a clientes automatizados), BCE, Eurostat, PMI ni comercio minorista (sin fuente oficial verificable y legítima). |
| regla de `available_at` | available_at = release_time + 1 min (latencia mínima); schedule_known_lead_days_min = 7 días: las variables «horas hasta el próximo evento» se limitan a 7 días. |
| uso previsto | Ruta scheduled_event_features (tipo y hora conocidos de antemano). NO hay consenso ni valor actual: la ruta release_surprise_features queda DESACTIVADA (consensus_available=False en todas las filas). |
| estado de vintage | schedule_only (sin valores publicados: no hay revisiones que filtrar) |
| contiene datos revisados | False |
| contiene primera publicación | False |
| requiere clave API | False |


Descargas crudas de origen:

| events_parsed | id | meetings_parsed | raw | sha256 | url |
|---|---|---|---|---|---|
| — | fed_fomc_calendar | 57 | data/external/macro/raw/fed_fomc_calendar/20261108T070127655633Z/payload.html | 4983fc8a903eae2cef2df08b54c5f0c5dec71c17705fce158be97d2d1a74667c | https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm |
| — | fed_fomc_hist_2019 | 9 | data/external/macro/raw/fed_fomc_hist_2019/20261108T070129164037Z/payload.html | de42ab28ca37019f450cb720c11c966fe9853a0f9200e0fd750d82cacc70704c | https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm |
| — | fed_fomc_hist_2020 | 14 | data/external/macro/raw/fed_fomc_hist_2020/20261108T070130674955Z/payload.html | 345ac6ca1936b92a4d41f05f3fa7bd8c35ffc95160f704f3979a0974cef1d0ff | https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm |
| 70 | bea_release_dates_json | — | data/external/macro/raw/bea_release_dates_json/20261108T070131787771Z/payload.json | 5774525c10ec63520b36b7647a11fad4d192f5d1d609074109f692acd29ce721 | https://apps.bea.gov/API/signup/release_dates.json |


## 3. Fuentes NO obtenidas y por qué

| id | razón | uso previsto |
|---|---|---|
| bls_schedule_2019_2026 | HTTP 403 al cliente automatizado (User-Agent genérico). Política: no eludir la barrera anti-bots ni usar un navegador para esquivarla; BLS pide contacto en el User-Agent y no se usa el correo del usuario sin su permiso. | NFP, desempleo y CPI de EE. UU. (08:30 ET) |
| ecb_meeting_calendar | El calendario oficial de reuniones del BCE solo lista reuniones futuras; usar solo las fechas con cambio de tipos codificaría el resultado (sesgo de selección). | — |
| eurostat_release_calendar | Sin fuente histórica máquina-legible verificada (el calendario es JS y el .ics solo es prospectivo). | — |
| pmi_retail_sales_ez_cpi | Sin fuente oficial gratuita: PMI (S&P Global/ISM) es comercial; ventas minoristas las publica el Census (no autorizado); IPC/PIB/paro de la zona euro requieren Eurostat. | — |
| fred_policy_rates | No hay FRED_API_KEY en .env/entorno. La API de FRED exige clave propia (gratuita: https://fredaccount.stlouisfed.org/apikeys) y los términos de su web prohíben extraer datos con scripts; por eso no se usó fredgraph.csv. Además sus términos resumidos restringen el uso para ML: pendiente de confirmación del usuario. | Régimen de tasas (slow_regime_only) |


### Lo que desbloquearía cada acción del usuario

| Acción del usuario | Qué se desbloquea | Nota |
|---|---|---|
| Crear `.env` con `FRED_API_KEY` (gratuita) **y** confirmar que sus términos permiten el uso en un pipeline de ML | `fred_policy_rates.csv` (DFF, rango objetivo, SOFR, DGS3MO/2/5/10) y, con `output_type=4`, primera publicación con fecha de vintage | Los términos resumidos de FRED restringen el uso «para desarrollar o entrenar software o aprendizaje automático»; no se usó FRED sin esa confirmación |
| Autorizar un contacto en el `User-Agent` para BLS o guardar a mano las páginas `/schedule/AAAA/home.htm` | NFP, desempleo y CPI de EE. UU. (08:30 ET) desde 2019; `parse_bls_schedule_html` ya existe | Sin valores publicados ni consenso |
| Proveer una API comercial/académica con licencia explícita y su clave | `actual`/`consensus`/`previous` con primera publicación → activa `release_surprise_features` | Debe traer `release_time` UTC, `available_at` y bandera de primera publicación |

## 4. Descargas crudas (evidencia)

Cada descarga está en su propio directorio nuevo `data/external/macro/raw/<fuente>/<sello UTC>/` con `payload.*` y `meta.json`. La fila `bls_schedule_2019` con HTTP 403 es la evidencia del bloqueo; las páginas `fed_statement_sample_*` verifican la hora de los comunicados del FOMC.

| fuente | http | bytes | sha256 | recuperado_utc | url |
|---|---|---|---|---|---|
| bea_release_dates_json | 200 | 12096 | 5774525c10ec6352… | 2026-11-08T06:57:50 | https://apps.bea.gov/API/signup/release_dates.json |
| bea_release_dates_json | 200 | 12096 | 5774525c10ec6352… | 2026-11-08T07:01:31 | https://apps.bea.gov/API/signup/release_dates.json |
| bls_schedule_2019 | 403 | 1323 | 85568745ef781fb6… | 2026-11-08T06:57:49 | https://www.bls.gov/schedule/2019/home.htm |
| ecb_sdmx_ecb_dfr | 200 | 6682 | 81dadedd9d988f06… | 2026-11-08T06:57:09 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV?format=csvdata&startPeriod=2019-01-01 |
| ecb_sdmx_ecb_dfr | 200 | 7278 | 2eacfa8315e4d375… | 2026-11-08T06:57:44 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV?format=csvdata&startPeriod=2015-01-01 |
| ecb_sdmx_ecb_mro | 200 | 8240 | 77ba4f26589d1a92… | 2026-11-08T06:57:11 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.MRR_FR.LEV?format=csvdata&startPeriod=2019-01-01 |
| ecb_sdmx_ecb_mro | 200 | 8981 | b8851919b92c0749… | 2026-11-08T06:57:45 | https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.MRR_FR.LEV?format=csvdata&startPeriod=2015-01-01 |
| ecb_sdmx_estr | 200 | 564756 | 4bfcb7322ec9fff0… | 2026-11-08T06:57:13 | https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata&startPeriod=2019-01-01 |
| ecb_sdmx_estr | 200 | 564756 | 4bfcb7322ec9fff0… | 2026-11-08T06:57:48 | https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata&startPeriod=2015-01-01 |
| fed_fomc_calendar | 200 | 166350 | 11e1c077f3858d79… | 2026-11-08T06:57:49 | https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm |
| fed_fomc_calendar | 200 | 166350 | 4983fc8a903eae2c… | 2026-11-08T07:01:27 | https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm |
| fed_fomc_hist_2019 | 200 | 97520 | 826e8d4602c97937… | 2026-11-08T06:58:42 | https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm |
| fed_fomc_hist_2019 | 200 | 97520 | de42ab28ca37019f… | 2026-11-08T07:01:29 | https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm |
| fed_fomc_hist_2020 | 200 | 98731 | 5341abafafea1e44… | 2026-11-08T06:58:43 | https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm |
| fed_fomc_hist_2020 | 200 | 98731 | 345ac6ca1936b92a… | 2026-11-08T07:01:30 | https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm |
| fed_statement_sample_2024_07 | 200 | 82691 | e42d3e841aa562d2… | 2026-11-08T06:58:46 | https://www.federalreserve.gov/newsevents/pressreleases/monetary20240731a.htm |
| fed_statement_sample_2026_01 | 200 | 82285 | 1fa6a6fb01da22c4… | 2026-11-08T06:58:45 | https://www.federalreserve.gov/newsevents/pressreleases/monetary20260128a.htm |


## 5. Garantías anti-fuga (cada una con test)

* `available_at ≤ decision_time` en todo join; unión **backward** (`merge_asof(..., direction="backward")`); la última observación disponible, nunca la siguiente.
* Modificar publicaciones **futuras** (cambiar valores y borrar filas con `available_at > T`) no altera ninguna característica con `decision_time ≤ T`.
* Series de tasas: `available_at` conservador (BCE: fin del día de entrada en vigor; €STR: siguiente día hábil TARGET 09:00 UTC; FRED: 2 días hábiles de EE. UU.).
* `slow_regime_only`: solo variables diarias/semanales; nunca decisión intradía alrededor de un anuncio.
* Sin datos de BCE/Fed de **resultado** codificados como evento: solo reuniones programadas y conocidas de antemano.
