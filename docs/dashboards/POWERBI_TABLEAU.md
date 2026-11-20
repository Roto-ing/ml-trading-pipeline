# Dashboard profesional en Power BI / Tableau (Requisito R7)

> **Alcance honesto.** **Tableau: dashboard real incluido** (§6): [`tableau/EURUSD_Command_Center_Alpha.twbx`](tableau/EURUSD_Command_Center_Alpha.twbx)
> (y `.twb` suelto) con 7 hojas, 1 dashboard, 9 KPIs, filtros rápidos y acciones de resaltado, generado por
> `scripts/build_tableau_workbook.py` y **abierto con Tableau Desktop 2026.3** instalado en esta máquina (carga las hojas y los
> datos sin errores; las tarjetas de KPI y los filtros del dashboard final no pudieron inspeccionarse visualmente tras el
> último ajuste, revísalos al abrirlo). **Power BI no está instalado aquí**, por lo que el `.pbix` (binario propietario) no se
> genera: se entregan tablas planas, medidas DAX y diseño de páginas para construirlo en ~20 min.
> Todo lo demás es reproducible: tablas planas validadas por
> esquema (`python -m ml_trading_pipeline.bi_validation`), medidas DAX listas para pegar
> ([`powerbi_measures.dax`](powerbi_measures.dax)), un tema de color ([`powerbi_theme.json`](powerbi_theme.json)), el diseño
> exacto de cada página y los pasos de Tableau. El Streamlit Command Center (`frontend/pages/2_Validacion_Estrategia.py`)
> lee las mismas fuentes, así que los KPIs coinciden entre las tres herramientas.

## 0. Reproducción en 4 comandos

```bash
python -m ml_trading_pipeline.data_sources --register-only     # manifiesto SHA-256 de los datos reales
python -m ml_trading_pipeline.experiments                      # 24 experimentos pre-registrados → estado final
python -m ml_trading_pipeline.benchmark_real                   # serial vs multiprocessing vs Spark sobre datos reales
python -m ml_trading_pipeline.bi_validation                    # escribe y valida data/processed/bi/*.csv
```

## 1. Modelo de datos (esquema validado por `bi_validation.REQUIRED_TABLES`)

```mermaid
erDiagram
  fact_strategy_state ||--o{ fact_experiments : "run_id"
  fact_experiments ||--o{ fact_experiment_folds : "exp_id"
  fact_experiments ||--o{ fact_threshold_candidates : "exp_id"
  fact_strategy_state ||--o{ fact_holdout_summary : "run_id"
  fact_trades_reference
  fact_data_quality
  fact_performance_real
  fact_kpi
```

| Tabla | Grano | Columnas clave |
|---|---|---|
| `fact_strategy_state` | corrida | `state` (VALIDATED/RESEARCH_ONLY/ABSTAIN), `reason`, `experiment`, `config_hash`, `holdout_passed`, `holdout_failures` |
| `fact_experiments` | experimento (24) | `exp_id`, `horizon`, `tp`, `sl`, `rr`, `cross`, `val_folds_accepted`, `val_rank_lcb_r`, `dev_state`, `decision`, `selected_for_holdout` |
| `fact_experiment_folds` | experimento × fold × modelo | `variant`, `threshold_accepted`, `val_best_lcb_r`, métricas informativas `info_*` de dev-test |
| `fact_threshold_candidates` | umbral evaluado | `threshold`, `n_trades`, `expectancy_r`, `expectancy_lcb_r`, `profit_factor`, `accepted`, motivo de rechazo |
| `fact_holdout_summary` | población en el holdout | estrategia · señal primaria sin ML · **no operar** · candidato rechazado (sombra) con `expectancy_r`, IC, `profit_factor`, `net_pnl`, `total_cost` |
| `fact_trades_reference` | operación OOS (señal sin ML) | `entry_time`, `session`, `hour_utc`, `direction`, `r_multiple`, `net_pips`, `cost_pips` — referencia, **no operada** |
| `fact_data_quality` | archivo del manifiesto | `rows`, `megabytes`, `first/last_timestamp`, `sha256`, `duplicates`, `invalid_ohlc_bars`, `tz_verdict`, `license` |
| `fact_performance_real` | carga × n workers | `workload`, `workers`, `wall_time_s`, `speedup`, `efficiency`, `throughput_tasks_per_s`, `peak_rss_mb` |
| `fact_kpi` | tarjeta | `kpi`, `value`, `unit`, `status` (`ok`/`warn`/`alert`/`info`) |

### Power BI: importación

1. *Obtener datos → Texto/CSV* y cargar los CSV de `data/processed/bi/` (codificación UTF-8).
2. *Transformar datos*: `*_timestamp`, `entry_time` como Fecha/Hora; `threshold`, `expectancy_*`, `profit_factor` como Decimal;
   `accepted`, `selected_for_holdout`, `cross` como Verdadero/Falso.
3. *Vista de modelo*: `fact_experiments[exp_id]` 1→* `fact_experiment_folds[exp_id]` y 1→* `fact_threshold_candidates[exp_id]`
   (dirección de filtro: de `fact_experiments` hacia las demás).
4. Importa [`powerbi_theme.json`](powerbi_theme.json) (*Vista → Temas → Examinar*) y pega las medidas de
   [`powerbi_measures.dax`](powerbi_measures.dax) en una tabla de medidas vacía.
5. Crea la jerarquía **Horizonte → TP:SL → Experimento** en `fact_experiments` (drill-down) y **Año → Mes → Día** sobre
   `fact_trades_reference[entry_time]`.

## 2. KPIs (≥ 3, todos neto de costes)

| KPI | Medida | Regla de color |
|---|---|---|
| Estado de la estrategia | `[Estado]` | **Gris/ámbar/rojo; nunca verde salvo VALIDATED** |
| Expectativa neta ± IC (R/trade) | `[Expectativa R]`, `[IC bajo R]`, `[IC alto R]` | rojo si el límite inferior ≤ 0 |
| Profit factor neto | `[Profit Factor]` | rojo si ≤ 1 |
| Máx. drawdown | `[Max DD]` | — |
| Costes acumulados | `[Costes]` | siempre visibles |
| Cobertura de señales | `[Cobertura]` = trades ejecutados / señales primarias | informativo |
| Umbrales evaluados / aceptados | `[Umbrales probados]`, `[Umbrales aceptados]` | — |
| Speedup / eficiencia | `[Speedup]`, `[Eficiencia]` | informativo |
| Calidad de datos | `[Filas duplicadas + OHLC inválidas]` | rojo si > 0 |

## 3. Páginas y *storytelling* (≥ 5 visuales, filtros cruzados y drill-down)

**Página 1 · "¿Hay una ventaja neta? Decisión"**

| # | Visual | Campos | Interacción |
|---|---|---|---|
| KPI ×4 | Tarjetas | Estado, Expectativa R (IC), Profit factor, Costes | Responden a segmentadores |
| V1 | Barras con barras de error | `fact_holdout_summary`: población × `expectancy_r` con `expectancy_ci_lo/hi` | Comparar estrategia / señal sin ML / **no operar (0)** / candidato rechazado |
| V2 | Embudo / tabla | `fact_threshold_candidates`: motivo de rechazo × conteo | **Filtro cruzado** con V3 |
| V3 | Dispersión | `fact_experiments`: `val_rank_lcb_r` (x) vs `val_folds_accepted` (y), color `horizon`, tamaño `info_auto_trades` | **Drill-down** Horizonte → TP:SL → Experimento |
| V4 | Matriz con formato condicional | filas `rr`, columnas `horizon`, valor `positive_rate_dev` | Clic filtra V2/V3 |
| V5 | Tabla de detalle | `fact_experiments` ordenada por evidencia | **Drill-through** a `fact_experiment_folds` |

**Página 2 · "¿Por qué se abstiene? Costes y régimen"**: heatmap `session × hour_utc` de `r_multiple` medio (de
`fact_trades_reference`), barras `cost_pips` por sesión, curva de R acumulada de la señal sin ML con banda de IC, histograma de
`net_pips`. Segmentadores: `direction`, `session`.

**Página 3 · "¿Sobre qué datos e infraestructura?"**: tabla de `fact_data_quality` (filas, MB, duplicados, veredicto UTC),
tarjeta "registros reales", líneas `speedup`/`efficiency` vs `workers` por carga (con la diagonal ideal), `peak_rss_mb`, y
la topología de red (`docs/network/generated/topology.mmd`).

Mensaje narrativo: *datos reales y auditados → 24 hipótesis pre-registradas → la evidencia en validation no supera cero →
holdout sellado evaluado una sola vez → `ABSTAIN` es la decisión de riesgo, con el motivo visible*.

## 4. Tableau (equivalente)

1. *Conectar → Archivo de texto* con `fact_experiments.csv`; añade `fact_experiment_folds.csv` y `fact_threshold_candidates.csv`
   como **relaciones** sobre `exp_id`.
2. Campos calculados:
   - `Profit Factor = SUM(IF [pnl]>0 THEN [pnl] END) / ABS(SUM(IF [pnl]<0 THEN [pnl] END))`
   - `Estado color = IF [state]='VALIDATED' THEN 'ok' ELSEIF [state]='RESEARCH_ONLY' THEN 'warn' ELSE 'alert' END`
3. Interactividad: **acción de filtro** (*Dashboard → Acciones → Filtro*, origen = matriz `rr × horizon`, destino = todas las
   hojas), **jerarquía** Horizonte → TP:SL → Experimento (botón +), **acción de parámetro** para cambiar la población del holdout.

## 5. Principios de percepción aplicados

- Estado y motivo arriba a la izquierda (lectura en Z). Una métrica por tarjeta.
- Escala **divergente centrada en 0** para expectativa; el verde está reservado a `VALIDATED`. En `ABSTAIN` no aparece texto
  de "rentable" ni verde.
- Toda comparación incluye la referencia **no operar = 0 R** y el IC: un número aislado no informa.
- Todas las cifras son netas de spread, comisión y slippage; nota metodológica visible (embargo, holdout sellado).

## 6. Tableau: libro real de la búsqueda de señal (`tableau/EURUSD_Command_Center_Alpha.twbx`)

Reproducir: `python -m ml_trading_pipeline.alpha_report` (genera `data/processed/bi/fact_alpha_*.csv`) y luego
`python scripts/build_tableau_workbook.py` (el `.twb` apunta a la ruta absoluta de `data/processed/bi`; el `.twbx` lleva los CSV
dentro y se puede mover).

| Elemento | Detalle |
|---|---|
| Fuentes | `fact_alpha_experiments` (930 experimentos pre-registrados), `fact_alpha_oos_trades_top` (30 mejores por validation, R acumulado 1×/2×), `fact_alpha_cost_drag`, `fact_alpha_kpi` |
| KPIs (9) | estado, experimentos, candidatas evaluadas, `validated_dev`, p Reality Check, p SPA, mejor expectativa OOS con ≥ 100 trades, holdout abierto, aperturas del holdout |
| Visuales (7 hojas) | KPIs · Decisiones (barras, paleta sin verde) · Validación vs OOS (dispersión) · Expectativa por target/modelo · Mapa horizonte × TP (heatmap) · Coste sin edge · Curva OOS (30 curvas) |
| Filtros | target, modelo, variables (aplican a las hojas de `fact_alpha_experiments`) |
| Interacción | 2 acciones de resaltado (target, experimento); jerarquías drill-down `Horizonte > TP > SL` y `Target > Modelo > Variables` |
| Mensaje | título: «Sin edge neto validado: el sistema continúa investigando y no abre operaciones»; ningún elemento usa verde para estados |
