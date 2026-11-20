# Arquitectura del sistema de analítica de exposición cambiaria

**Problema reformulado.** Pymes importadoras/exportadoras y áreas de tesorería deciden cuándo cubrir o diferir su exposición
EUR/USD con poca evidencia cuantitativa y sin trazabilidad. El sistema es una plataforma de **analítica y control de riesgo
cambiario**: mide, con datos reales y costes explícitos, si existe una ventaja estadística neta antes de recomendar actuar, y
**se abstiene con el motivo visible** cuando no la hay. No promete rentabilidad ni ejecuta órdenes (`--mode real` bloqueado).

**ODS.** *ODS 8* (meta 8.3 y 8.10: empresas pequeñas con acceso a análisis financiero responsable y menos pérdidas por
decisiones sin evidencia) y *ODS 9* (meta 9.3 acceso de pequeñas empresas a servicios financieros y 9.c infraestructura de
datos fiable; uso eficiente del cómputo). Fuentes verificables: BIS Triennial Survey 2025 (el mercado FX mueve ≈ USD 9.6 bn
diarios), metadatos del indicador SDG 9.3.2 (UNIDO/Banco Mundial) y la Agenda 2030 (ONU, A/RES/70/1).

**Ética, sesgo y transparencia.** Datos de una cuenta demo de broker (uso académico; licencia en el manifiesto); sin datos
personales; el sesgo principal es el de selección múltiple (24 hipótesis × 15 744 umbrales), controlado con holdout sellado,
IC bootstrap y DSR; todas las decisiones, hashes y motivos quedan en un registro append-only. Un `ABSTAIN` es un resultado
de control de riesgo, no un fallo.

## 1. Diagrama de bloques (mercado → procesamiento → modelo → almacenamiento → dashboard)

```mermaid
flowchart TB
  subgraph Z1["Zona 1 · Ingesta (R1 · VLAN 10 · 172.16.0.192/27)"]
    MT5[(Broker MT5<br/>NAT overload en R4)] --> EXP[data_sources.py<br/>copy_rates_range trimestral]
    EXP --> MAN[MANIFEST.json<br/>SHA-256 · rango · licencia · lag]
    MAN --> QC[Auditoría UTC · duplicados · OHLC · gaps]
  end
  subgraph Z2["Zona 2 · Procesamiento (R2 · VLAN 20)"]
    QC --> FE[Features causales + cross-asset<br/>DXY · GBPUSD · USDJPY solo hacia atrás]
    FE --> LAB[Etiqueta neta: contrato único<br/>entrada t+1 · spread · slippage · SL antes de TP · TIME]
    LAB --> GRID[24 experimentos pre-registrados<br/>multiprocessing · reintentos]
    GRID --> WF[Walk-forward con embargo<br/>selección solo en validation]
    WF --> GATE{Compuerta<br/>VALIDATED / RESEARCH_ONLY / ABSTAIN}
    GATE --> HO[Holdout sellado<br/>se evalúa una vez]
    QC --> PAN[Panel real 335 711 filas · 22 MB]
    PAN --> SPK[Apache Spark ETL<br/>local n · features + etiquetas]
    PAN --> MPB[Serial vs multiprocessing<br/>speedup · eficiencia · fallos]
  end
  subgraph Z3["Zona 3 · Almacenamiento y visualización (R3 · VLAN 30/31/40)"]
    HO --> REG[(registry.jsonl<br/>append-only + hashes)]
    HO & SPK & MPB --> BI[(Star schema<br/>data/processed/bi)]
    BI --> ST[Streamlit Command Center]
    BI --> PBI[Power BI / Tableau]
    GATE --> ART[(strategy_decision.json)]
  end
  subgraph ZD["DMZ (R4 · 172.16.1.8/29)"]
    PROXY[Proxy HTTPS<br/>solo reportes publicados] -.tcp/8000 solo lectura.-> ST
  end
```

## 2. Requisitos R1–R9 y evidencia

| Req. | Implementación | Evidencia (archivo / comando) |
|---|---|---|
| R1 · Problema real, ODS, ética | Sección superior de este documento; paper IEEE v2 (§I, §VIII) | `docs/ARQUITECTURA.md`, `docs/ieee/paper_*_v2.*` |
| R2 · Red (≥ 3 routers/switches, VLSM, OSPF/EIGRP, ACL/SSH/NAT, DMZ) | `network.py`: 4 routers, 3 switches, 11 subredes VLSM (7 LAN + 4 enlaces WAN) en `172.16.0.0/23`, OSPF MD5 área 0 (EIGRP alternativo), `ACL_ANALISTAS`, `ACL_DMZ_IN`, `ACL_BORDE_IN`, NAT overload + NAT estático, SSH v2 | `python -m ml_trading_pipeline.network docs/network/generated` → `addressing_table.md`, `segment_component_map.md`, `connectivity_tests.md`, `configs/*.txt`; `tests/test_network_*.py` |
| R3 · Multiprocessing | `parallel/executor.py`; features, triple barrera por descomposición de dominio con halo y walk-forward sobre datos reales | `python -m ml_trading_pipeline.benchmark_real` → `reports/real_benchmarks/<id>/scaling.csv` |
| R4 · Spark ≥ 100 000 registros / 10 MB sobre datos reales | `distributed/spark_job.py` + `benchmark_real.py` sobre el panel real (335 711 filas, 22.4 MB, 0 sintéticas; EURUSD M15/M5/H1 y GBPUSD) | `data/processed/real_panel/panel_manifest.json`, acuerdo Spark↔NumPy en `summary.json` |
| R5 · Speedup, eficiencia, throughput, memoria, escalabilidad, fallos | `benchmark_real.py` (T₁ en proceso fresco, RSS pico con `psutil`, fallos inyectados con reintento y recuperación serial, digest de salida idéntico) | `scaling.csv`, `summary.json → equivalence / fault_tolerance` |
| R6 · ≥ 6 figuras EDA | `eda_real.py`: 6 figuras de datos + 2 de experimentos | `docs/figures_real/real_01…08_*.png` |
| R7 · Dashboards | Streamlit: páginas «Validación de estrategia» y «Experimentos, datos e infraestructura»; Power BI/Tableau: tablas validadas + medidas DAX + guía (el binario `.pbix` no se genera aquí) | `frontend/pages/`, `docs/dashboards/`, `python -m ml_trading_pipeline.bi_validation` |
| R8 · Paper IEEE en inglés (+ español) | `scripts/build_ieee_paper_v2.py` (cifras leídas de los artefactos) | `docs/ieee/paper_en_v2.tex/.docx`, `paper_es_v2.*` |
| R9 · Decisión honesta VALIDATED PAPER / ABSTAIN WITH EVIDENCE | `experiments.py` + `strategy_state.py`: solo `VALIDATED` abre posiciones paper | `reports/experiments/<id>/`, `docs/DIAGNOSTICO_EFECTIVIDAD.md` |

## 3. Segmentos de red ↔ componentes reales

Generado desde `network.COMPONENT_MAP` (`docs/network/generated/segment_component_map.md`):

| Segmento | Componente real | Control |
|---|---|---|
| LAN-INGESTA | `data_sources.py`, manifiesto | salida por NAT; retorno solo TCP *established* |
| LAN-PROCESAMIENTO | features, experimentos, Spark, multiprocessing | inaccesible desde analistas |
| LAN-ALMACENAMIENTO | registro, tablas BI | inaccesible desde analistas y DMZ |
| LAN-VISUALIZACION | Streamlit, gateway BI, API de solo lectura | analistas: 80/443/8501/8000; DMZ: solo 8000 |
| LAN-ANALISTAS | consumidores del dashboard | DHCP + `ACL_ANALISTAS` |
| LAN-GESTION | monitoreo (syslog/SNMP), SSH | VLAN 99, SSH v2 |
| LAN-DMZ | proxy HTTPS y SFTP de reportes anonimizados | `ACL_DMZ_IN`, único puerto publicado 443 |

## 4. Controles contra fuga de información (data leakage)

1. **Features causales**: ventanas hacia atrás y MTF H4/D1 con `shift(1)` sobre barras macro cerradas
   (`test_features_do_not_change_when_future_is_altered`).
2. **Cross-asset sin futuro**: alineación exacta por timestamp y `ffill(limit=2)`, **nunca `bfill`**; alterar el futuro de
   EUR/USD o del otro activo no cambia ninguna feature pasada (`tests/test_data_and_experiments.py`).
3. **Partición temporal con embargo** (TRAIN | gap | VAL | gap | TEST) y **holdout final sellado** con embargo ≥ horizonte;
   mutar los precios posteriores al corte no cambia etiqueta ni feature del desarrollo.
4. **Todo lo aprendido se ajusta solo en TRAIN del fold**; calibración, umbral y sesión solo en VAL; TEST/holdout una vez.
5. **Un contrato de ejecución** para etiquetas, backtest y paper (`execution.py`), con equivalencia probada.
6. **El paralelismo no cambia los resultados**: digests idénticos serial vs paralelo vs Spark (`summary.json → equivalence`).
7. **Datos inmutables**: `verify_manifest` detecta cualquier cambio en un CSV; el hash de configuración incluye los hashes de datos.

## 5. Atomicidad, reproducibilidad e idempotencia

- Cada corrida escribe en un directorio temporal y lo publica con `os.replace`; el registro es *append-only*.
- Semillas fijas y tareas deterministas: misma entrada, misma salida con cualquier número de workers; el modelo desplegado se
  reconstruye y se comprueba (`reproduced_exactly`).
- Los CSV de BI se escriben a un archivo temporal y luego `os.replace`.
