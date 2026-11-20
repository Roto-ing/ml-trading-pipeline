# Entrega de avance — Computación Paralela y Distribuida (Proyecto Integrador IV)

Fuente: «Lineamientos de entrega de avance – Proyecto Integrador», Universidad Santo Tomás Tunja, Facultad de Ingeniería de
Datos e Inteligencia Artificial. Este documento mapea cada lineamiento a su evidencia en el repositorio y dice cómo verificarla.

> **Fecha límite.** El encabezado del documento de lineamientos dice *sábado 20 de noviembre de 2026, 23:59*; la sección 4 dice
> *sábado 14 de noviembre de 2026, 23:59*. Son contradictorias (y el 20 de noviembre de 2026 cae viernes): confirmar la fecha
> vigente con el docente.

## 1. Matriz de cumplimiento

| Lineamiento | Estado | Evidencia | Verificación |
|---|---|---|---|
| **Reporte en PDF** adjunto | Cumple | `docs/ieee/paper_es_v2.pdf` (11 págs.) y `docs/ieee/paper_en_v2.pdf` (10 págs.), generados desde el mismo código que el `.tex`/`.docx` | `python scripts\build_ieee_paper_v2.py` y `powershell -ExecutionPolicy Bypass -File scripts\export_paper_pdf.ps1` |
| **A. Documento técnico IEEE** — Introducción | Cumple | §I del paper (mercado FX, pymes, reformulación, contribuciones, organización del artículo) | PDF, §I |
| **A.** Planteamiento del problema **vinculado a un ODS** | Cumple | §II «Planteamiento del problema y ODS»: problema, problema computacional, objetivos general y específicos y alineación con el ODS 8 (meta 8.3) y el ODS 9 (meta 9.3); metas 8.10 y 9.c como secundarias e indirectas | PDF, §II; fuentes [ONU A/RES/70/1, metadatos SDG 9.3.2] |
| **A.** Estructura general del sistema | Cumple | §IV «Arquitectura del sistema y red»: flujo de datos, diagrama de bloques (Fig. 4), topología (Fig. 5), VLSM, mapa segmento→componente, pruebas de conectividad. Detalle en `docs/ARQUITECTURA.md` | PDF, §IV |
| Formato IEEE | Cumple | Plantilla `IEEEtran` (conference) en `docs/ieee/paper_*_v2.tex` (lista para Overleaf) y `.docx` a dos columnas; referencias numeradas en orden de cita | `docs/ieee/` |
| **B. Computación paralela en Python** (`multiprocessing`) | Cumple | `src/ml_trading_pipeline/parallel/executor.py`: `ProcessPoolExecutor` con contexto `spawn`, reintentos por tarea, recuperación serial si muere un worker, un hilo BLAS por worker, datos compartidos por `initializer`. Cargas: ingeniería de variables (6 series), triple barrera neta por descomposición de dominio con halo, walk-forward (12 tareas) | `tests/test_parallel_equivalence.py`, `tests/test_parallel_real.py` |
| **B.** Procesamiento distribuido con **Apache Spark** (opcional: «y/o») | Cumple | `src/ml_trading_pipeline/distributed/spark_job.py`: ETL + controles de calidad + features + triple barrera 100 % con funciones nativas de ventana, sobre un panel real de 335 711 filas (22.39 MB, 0 sintéticas) | `tests/test_spark_equivalence.py`; acuerdo Spark↔NumPy en `summary.json` |
| **B.** **Reporte inicial de rendimiento** (speedup y eficiencia) | Cumple | `reports/real_benchmarks/20261120T141930Z/` (`scaling.csv`, `benchmark_raw.csv`, `summary.json`): T₁ en proceso fresco, mediana y desviación de **3 repeticiones**, S_n = T₁/Tₙ, E_n = S_n/n, Karp–Flatt, ajuste de Amdahl, throughput, memoria pico, desbalance de carga. En el paper: Tabla V (mejor speedup por carga), Fig. 6 (curvas S_n y E_n) y Tabla VI (todas las mediciones) | `python -m ml_trading_pipeline.benchmark_real --repeats 3` |
| Equivalencia de resultados y tolerancia a fallos | Cumple | Salidas idénticas por digest para todo n (4 cargas); con una excepción inyectada por tarea se recuperan las 8 tareas; si muere un worker el ejecutor completa en serie con salida idéntica; Spark coincide con el kernel NumPy en 99 939 eventos (100 %) | `summary.json → equivalence, fault_tolerance, spark` |
| **C. Integración con otras asignaturas** — Redes | Cumple | `docs/network/GUIA_PACKET_TRACER.md` + `docs/network/generated/` (direccionamiento VLSM, configuraciones IOS de 4 routers y 3 switches, pruebas de conectividad), generados desde `network.py` y validados por tests. Sin archivo `.pkt` (decisión del grupo) | `python -m ml_trading_pipeline.network docs\network\generated`; `tests/test_network_*.py` |
| **C.** Integración con otras asignaturas — Analítica | Cumple parcial | Command Center Streamlit, 8 figuras EDA reales, esquema estrella validado, medidas DAX y libro Tableau (`docs/dashboards/tableau/*.twb/.twbx`). **No hay `.pbix`** de Power BI (debe construirse en Power BI Desktop a partir de `docs/dashboards/POWERBI_TABLEAU.md`) | `python -m streamlit run frontend\app.py` |
| **Reproducibilidad** | Cumple, con una condición | Código y scripts versionados; benchmark con un solo comando; cifras del paper leídas de `reports/` (ninguna escrita a mano); hash SHA-256 de cada serie en `data/raw/MANIFEST.json`. **Condición:** `data/raw/*` está en `.gitignore`, así que quien clone el repositorio necesita los 6 CSV (≈ 35 MB) para correr el benchmark | ver §3 |
| **Repositorio oficial (GitHub/GitLab)** | **Parcial: falta publicarlo (requiere al grupo)** | Repositorio git local en la raíz con el commit inicial (rama `main`, 780 archivos, `.git` ≈ 36 MB; sin `venv`, `runtime`, `data/raw`, `data/processed`, `.env` ni ajustes locales de Claude). Falta la cuenta y la URL del repositorio remoto | ver §4 |
| Entrega en el campus virtual (Semana 14) | **Pendiente (requiere al grupo)** | Subir los PDF y el enlace del repositorio | — |

## 2. Resultados de rendimiento (corrida `20261120T141930Z`, mediana de 3 repeticiones)

Hardware: AMD64 Family 25 Model 117 (8 núcleos físicos / 16 lógicos), 15.3 GB de RAM, Windows 11, Python 3.13.14, Java 8.

| Carga | Tareas | T₁ (s) | Mejor Tₙ (s) | S | E | Fracción serial de Amdahl |
|---|---:|---:|---|---:|---:|---:|
| Ingeniería de variables (multiprocessing) | 6 | 12.57 | 6.73 (n = 6) | 1.87 | 0.31 | 0.46 |
| Triple barrera, descomposición de dominio (multiprocessing) | 16 | 7.64 | 4.89 (n = 4) | 1.56 | 0.39 | 0.76 |
| Walk-forward (multiprocessing) | 12 | 111.57 | 25.29 (n = 8) | 4.41 | 0.55 | 0.14 |
| ETL + features + etiquetas (Spark `local[n]`) | 335 711 filas | 22.65 | 10.63 (n = 12) | 2.13 | 0.18 | 0.48 |

Lectura honesta de los resultados (también en el paper):

* El walk-forward es la única carga que escala bien (E = 0.89 con n = 2, 0.55 con n = 8) porque sus tareas son pesadas; se
  detiene en n = 8 = núcleos físicos.
* La triple barrera por descomposición de dominio **no escala** (S ≤ 1.56 y S ≈ 1.0 con n = 16): su kernel es tan barato que el
  arranque de procesos y la serialización dominan. Se reporta como resultado negativo.
* Con **una sola repetición** (corrida previa del 2026-11-08) el speedup de Spark parecía 3.08×; con tres repeticiones la
  mediana es 2.13×: la primera medición de T₁ incluía arranque en frío de la JVM. Por eso el reporte usa mediana ± desviación.
* La memoria pico de Spark (2 965 MB) es el máximo de toda la serie `local[n]`, porque la JVM se reinicia en cada n.

## 3. Reproducción paso a paso

```powershell
# 0. Requisitos: Python >= 3.10 (probado con 3.13), Java 8/11/17 para Spark (java -version) y los CSV de data\raw
python -m pip install -e ".[all]"

# 1. Hashear y auditar los datos reales de data\raw (re-registra cada archivo en data\raw\MANIFEST.json)
python -m ml_trading_pipeline.data_sources --register-only

# 2. Benchmark serial vs multiprocessing vs Spark (≈ 30 min con 3 repeticiones; --quick = solo n=1 y n=max, --skip-spark)
python -m ml_trading_pipeline.benchmark_real --repeats 3

# 3. Pruebas de equivalencia serial/paralelo/Spark y de tolerancia a fallos
python -m pytest tests\test_parallel_equivalence.py tests\test_parallel_real.py tests\test_spark_equivalence.py -q

# 4. Reporte IEEE con las cifras de la corrida vigente (reports\REAL_BENCH_LATEST.json) y PDF
python scripts\build_ieee_paper_v2.py
powershell -ExecutionPolicy Bypass -File scripts\export_paper_pdf.ps1
```

Notas de entorno: con Python 3.13 en Windows los workers Python de PySpark no arrancan, por eso el job de Spark usa solo la API
nativa de la JVM (sin UDF). `export_paper_pdf.ps1` necesita Microsoft Word; sin Word, abrir el `.docx` y usar *Guardar como PDF*
o compilar el `.tex` en Overleaf.

## 4. Pendientes que dependen del grupo

1. **Repositorio.** Git 2.56 ya está instalado y el commit inicial existe, con una identidad provisional
   (`Proyecto Integrador USTA <noreply@example.invalid>`) para no publicar ningún correo personal. Falta crear un repositorio
   vacío en GitHub/GitLab (privado, compartido con el docente) y, desde la raíz del proyecto (abrir una terminal nueva para que
   `git` esté en el PATH):

   ```powershell
   git config --global user.name "Tu Nombre"
   git config --global user.email "tu-correo-o-noreply-de-github"
   git commit --amend --reset-author --no-edit     # sustituye la identidad provisional
   git remote add origin <URL-del-repositorio>
   git push -u origin main
   ```

   `.gitignore` excluye `venv/`, `runtime/`, `data/raw/*`, `data/processed/*`, `.env` y `.claude/settings.local.json`. Si el
   repositorio es privado y se quiere que el benchmark sea reproducible sin pasos extra, añadir los 6 CSV de `data/raw` (≈ 35 MB;
   son datos de una cuenta demo de broker para uso académico, ver la nota de licencia en `data/raw/MANIFEST.json`) con
   `git add -f data/raw/*.csv data/raw/MANIFEST.json` y un commit nuevo antes del `push`.
2. **Autores.** El paper lista un solo autor (Diego Alejandro Soler Soler, en `AUTHORS` de `scripts/build_ieee_paper_v2.py`);
   añadir a los demás integrantes antes de entregar y volver a ejecutar el paso 4 de §3.
3. **Power BI.** Si la rúbrica de Analítica exige `.pbix`, construirlo en Power BI Desktop con las tablas y medidas DAX ya
   validadas; el repositorio no puede generar ese binario.
4. **Campus virtual.** Subir los dos PDF y el enlace del repositorio en el espacio de la Semana 14.
