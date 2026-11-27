# Este archivo: genera la version corta (4 paginas) del reporte IEEE.
"""Versión corta y sencilla del reporte IEEE de avance (español + inglés).

Uso::

    python scripts/build_ieee_paper_short.py
    powershell -ExecutionPolicy Bypass -File scripts\\export_paper_pdf.ps1 -Names avance_es,avance_en

Reutiliza las cifras de ``reports/`` (mismas fuentes que ``build_ieee_paper_v2.py``): ninguna cifra está escrita a mano.
Salidas en ``docs/ieee/``: ``avance_es.tex/.docx`` y ``avance_en.tex/.docx``. La versión extendida (``paper_*_v2``) no se toca.

El texto en español es el redactado por el grupo (2026-11-20); solo las cifras se rellenan desde los reportes.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_ieee_paper_v2 as v2  # noqa: E402
import paper_figures  # noqa: E402
from paper_render import to_docx, to_latex  # noqa: E402

from ml_trading_pipeline import network  # noqa: E402

OUT, FIG = v2.OUT, v2.FIG
num, c = v2.num, v2.c


def content(D: dict, lang: str) -> list:
    E = lang == "en"
    tr = lambda en, es: en if E else es  # noqa: E731
    S, B, sc, A = D["S"], D["B"], D["sc"], D["A"]
    panel, hw, reps = B["panel"], B.get("hardware", {}), max(1, int(B.get("repeats", 1)))
    eq, ft = B["equivalence"], B["fault_tolerance"]
    agree = B["spark"]["agreement_with_numpy"]
    _, best = v2.scaling_rows(sc, panel["rows"])
    ho = S["holdout"]
    prim, strat = ho["primary_no_ml"], ho["strategy"]
    n_exp, n_cand = S["n_experiments"], S["n_candidates_tested_total"]
    aS = A["S"]
    a_n, a_cand, rc_p = aS["n_experiments"], aS["n_candidates_tested"], aS["reality_check"]["rc_p"]

    # Este texto describe un resultado de abstención; si el estado cambia, el generador debe fallar en vez de mentir.
    assert S["decision"]["state"] == "ABSTAIN" and int(strat["n_trades"]) == 0, "el texto de §VI asume la decisión ABSTAIN"
    assert all(eq.values()), f"salidas no idénticas entre n: {eq}"
    assert ft["injected_exception"]["identical_output"] and ft["worker_crash"]["identical_output"], "tolerancia a fallos no verificada"

    wf, sp, fe, tb = (best[k] for k in ("real_walkforward_m15", "spark_etl_features_labels", "real_feature_engineering",
                                         "real_triple_barrier_decomp"))
    first = lambda w: sc[sc["workload"] == w].sort_values("workers").iloc[0]  # noqa: E731
    last = lambda w: sc[sc["workload"] == w].sort_values("workers").iloc[-1]  # noqa: E731
    wf_t1, sp_t1 = float(first("real_walkforward_m15")["wall_time_s"]), float(first("spark_etl_features_labels")["wall_time_s"])
    wf_tn, sp_tn, wf_n = float(wf["wall_time_s"]), float(sp["wall_time_s"]), int(wf["workers"])
    tb_last = last("real_triple_barrier_decomp")
    f_wf = float(first("real_walkforward_m15")["amdahl_serial_fraction"])
    phys, logical, ram = hw.get("physical_cpus", "?"), hw.get("logical_cpus", "?"), hw.get("ram_gb", "?")
    vl = network.plan()
    n_inj = ft["injected_exception"]["tasks"]
    n_cmp, pct = agree["compared_events"], 100 * float(agree["label_agreement"])
    rows_, mb = f"{panel['rows']:,}", panel["megabytes"]
    # Mismos datos que la tabla del paper largo; solo cambian los nombres de las cargas y los encabezados por unos más claros.
    names = {"real feature engineering": tr("Feature engineering", "Ingeniería de variables"),
             "real triple barrier decomp": tr("Triple barrier", "Triple barrera"),
             "real walkforward m15": "Walk-forward", "spark etl features labels": tr("Spark ETL", "ETL con Spark")}
    detail = [[names[r[0]], *r[1:]] for r in v2.scaling_detail(sc)]
    header = tr(["Workload", "n", "Tn (s)", "SD (s)", "S", "E", "Karp–Flatt", "Imbalance", "Peak MB"],
                ["Carga", "n", "Tn (s)", "DE (s)", "S", "E", "Karp–Flatt", "Desbalance", "Mem. pico (MB)"])

    title = tr("FX Risk Analytics with Parallel Processing", "Analítica de riesgo cambiario con procesamiento paralelo")
    abstract = tr(
        f"Small businesses that buy or sell in dollars or euros often decide how to hedge their currency risk without clear evidence. "
        f"We built a platform that checks, with real EUR/USD data, whether an edge really exists after costs, and that prefers to "
        f"abstain when it does not. To keep the analysis fast we parallelised it with multiprocessing and Apache Spark over {rows_} "
        f"records: the walk-forward step dropped from {wf_t1:.0f} s to {wf_tn:.0f} s (a {num(wf['speedup'])}x speedup) "
        f"and every result stayed identical. The system also includes a segmented network and a dashboard.",
        f"Las pymes que importan o exportan (dolares o euros) tienden a tomar decisiones de coberturas de riesgo cambiario sin "
        f"evidencia. Creamos una plataforma que verifica (con datos reales EUR/USD) si realmente hay ventaja netas de costes. Es decir, "
        f"si no hay ventajas se abstiene. Para hacerlo ágil usamos multiprocessing. Usamos Apache Spark para acelerar también. Tenemos "
        f"{rows_} registros. El walk forward se acelera de {wf_t1:.0f}s a {wf_tn:.0f}s (speedup {num(wf['speedup'])}x). Todos los "
        f"resultados fueron idénticos. También tenemos una red segmentada y un dashboard.")

    return [
        ("title", title), ("authors", v2.AUTHORS), ("abstract", abstract),
        ("keywords", tr("currency risk, SMEs, parallel processing, Apache Spark, speedup, SDG",
                        "Riesgo cambiario, Pymes, Procesamiento paralelo, Apache Spark, Speedup, ODS")),

        ("h1", tr("Introduction", "Introducción")),
        ("p", tr(f"The foreign-exchange market moves about USD 9.6 trillion a day {c('bis')}. A small company that imports or exports feels "
                 f"that movement in its costs and margins, but it rarely has a way to tell whether the advice it receives is any good. "
                 f"That is hard to judge even for experts: forecasting currencies out of sample has been difficult for decades {c('meese')}, "
                 f"and most leveraged retail clients lose money {c('esma')}.",
                 f"El mercado de divisas es muy grande (~9,6 billones de dolares movidos diariamente {c('bis')}). Para una pyme que "
                 f"importa/exporta es muy importante porque afecta a sus costes/márgenes. Sin embargo, casi nunca pueden saber si lo que les "
                 f"recomiendan es bueno. Incluso es complicado para los expertos. Predicción fuera de muestra de divisas es complicado desde "
                 f"hace décadas {c('meese')}. La mayoría de clientes minoristas apalancados pierden dinero {c('esma')}.")),
        ("p", tr("So we did not build a trading robot. We built an analysis platform that answers one honest question: is there a real "
                 "edge, after costs, that justifies acting? If there is not, the system abstains and explains why.",
                 "Por ello, no hemos desarrollado ningún robot de trading. Hemos creado una plataforma analítica que verifica si realmente "
                 "hay ventaja (netas de costes). En caso de que no haya ninguna, se abstiene. Se explica por qué.")),
        ("p", tr("This progress report shows how the system is organised, the parallel and distributed processing module with its "
                 "performance report (speedup and efficiency), and how it connects to the network and the dashboard.",
                 "Avance. El sistema está organizado de esta manera. Hay un módulo de procesamiento paralelo y distribuido (con su reporte "
                 "de rendimiento: speedup y eficiencia). Está conectado con la red y el dashboard.")),

        ("h1", tr("Problem statement and SDG alignment", "Planteamiento del problema y ODS")),
        ("p", tr("The problem. A company exposed to the dollar or the euro needs to know whether a hedging or trading strategy keeps an edge "
                 "once spread, commission and slippage are paid, and it needs to show how it reached that conclusion. We state it like this: "
                 "given real EUR/USD series and a single execution contract that includes costs, decide, with pre-registered validation that "
                 "never peeks at the future, whether there is an edge that justifies recommending anything; if not, abstain.",
                 "El problema. Para una empresa expuesta al dólar o euro es importante saber si una estrategia de cobertura o operativa tiene "
                 "alguna ventaja (netas de spread, comisión y deslizamiento). Se debe demostrar que así es. Con series reales de EUR/USD y un "
                 "único contrato de ejecución (con costes) se debe decidir (con una validación pre-registrada, sin mirar el futuro) si hay "
                 "ventaja para recomendar algo. En caso contrario, se abstiene.")),
        ("p", tr(f"The computing problem. Answering rigorously takes time: every candle must be labelled, models must be trained period by "
                 f"period, and everything is repeated for each experiment ({n_cand:,} thresholds in the first grid and {a_cand:,} in the "
                 f"second) over {rows_} records. Run serially, each iteration is slow; run in parallel, we must make sure the results do not change.",
                 f"El problema de cómputo. Es un problema que lleva tiempo resolver correctamente. Por ejemplo, hay que etiquetar cada vela. "
                 f"También es necesario entrenar modelos tramo a tramo. Esto es necesario en cada experimento ({n_cand:,} umbrales en la "
                 f"primera rejilla y {a_cand:,} en la segunda). Esto hay que hacerlo sobre {rows_} registros. En serie es lento. En paralelo "
                 f"hay que asegurar que no varíe.")),
        ("p", tr("Our objectives are:", "Objetivos:")),
        ("bullets", tr(["build a reproducible pipeline with real, traceable data;",
                        "speed it up with multiprocessing and Spark and measure speedup and efficiency from 1 to 16 processes;",
                        "connect it to a segmented network and a dashboard."],
                       ["Crear un pipeline reproducible (con datos reales y trazables).",
                        "Acélérarlo con multiprocessing y spark (medir speedup y eficiencia (de 1 a 16 procesos)).",
                        "Integrarlo con una red segmentada y dashboard."])),
        ("p", tr(f"SDG alignment. The work targets SDG 8 (target 8.3, support for the growth of micro, small and medium-sized enterprises, "
                 f"including access to financial services) and SDG 9 (target 9.3, wider access of small enterprises to financial services) "
                 f"{c('un', 'sdg932')}: it gives a company without a quantitative team an analysis it can audit. Targets 8.10 and 9.c are "
                 f"touched only indirectly, and we report the computing cost, following the Green AI recommendation {c('green')}.",
                 f"Alineación con los ODS. Este trabajo está alineado con el ODS 8 (Meta 8.3: apoyo al crecimiento de las micro, pequeñas y "
                 f"medianas empresas (incluido el acceso a servicios financieros)) y también con el ODS 9 (Meta 9.3: Mayor acceso a servicios "
                 f"financieros para pequeñas empresas) {c('un', 'sdg932')}. Se trata de ofrecer a una empresa (sin equipo cuantitativo) un "
                 f"análisis auditable. También toca en menor medida las metas 8.10 y 9.c. Se reporta el coste de cómputo (recomendado por "
                 f"Green AI {c('green')}).")),

        ("h1", tr("How the system is organised", "Cómo está organizado el sistema")),
        ("p", tr("Data follows a simple path (Fig. <<fig:arch>>): it is downloaded from the market, validated, processed in parallel, fed to "
                 "the model, stored and finally shown on a dashboard. Between the model and the final decision there is a gate: only if the "
                 "evidence is solid does the system recommend anything; otherwise it abstains.",
                 "Los datos van por un camino sencillo (ver Fig. <<fig:arch>>). Descargan del mercado. Se validan. Se procesan en paralelo. "
                 "Alimentan el modelo. Se almacenan. Se muestran en un dashboard. Entre el modelo y la decisión final hay una compuerta. Si "
                 "no hay evidencia sólida, se abstiene.")),
        ("fig", str(FIG / f"sys_architecture_{lang}.png"),
         tr("System architecture, from market data to dashboard, with the decision gate.",
            "Arquitectura del sistema (del mercado al dashboard). Compuesta por una compuerta de decisión."), "fig:arch", True),
        ("p", tr(f"Everything runs on a segmented enterprise network (Fig. <<fig:net>>): a private /23 block {c('rfc1918')} split by VLSM "
                 f"into {len(vl)} subnets, four routers running OSPF {c('ospf')}, three switches with VLANs, access lists, NAT, SSH and a "
                 f"border DMZ. Each segment is assigned to a real part of the pipeline (ingestion, processing, storage, visualisation), and "
                 f"the configurations are generated from code so the documentation never drifts away from them.",
                 f"Todo funciona sobre una red empresarial segmentada (ver Fig. <<fig:net>>). Hay un bloque privado (/23) {c('rfc1918')} que "
                 f"está dividido en {len(vl)} sub-redes (VLSM). Hay 4 routers (OSPF) {c('ospf')}. Además hay 3 switches (con VLAN). También "
                 f"hay listas de acceso y NAT. Hay SSH. Hay una DMZ de borde. Cada uno de estos segmentos corresponde a una parte real del "
                 f"pipeline (ingesta, procesamiento, almacenamiento y visualización). Todas las configuraciones se generan desde código. De "
                 f"esta forma nunca hay divergencias entre documentación y configuración.")),
        ("fig", str(FIG / f"net_topology_{lang}.png"),
         tr("Network topology, generated from the same code that produces the router configurations.",
            "Topología de la red (generada con el mismo código que genera las configuraciones de los routers)."), "fig:net", True),

        ("h1", tr("The data", "Los datos")),
        ("p", tr(f"We use real EUR/USD, GBP/USD, USD/JPY and DXY series exported from a MetaTrader 5 demo terminal (academic use). Every file "
                 f"has a SHA-256 hash and is checked for duplicates, gaps and time zone (UTC). For the performance tests we built a panel of "
                 f"{rows_} records ({mb} MB) with not a single synthetic row.",
                 f"Se han usado series reales de EUR/USD, GBP/USD, USD/JPY y DXY. Estas series se han exportado de un terminal demo de "
                 f"MetaTrader 5 (uso académico). Cada archivo tiene un hash SHA-256. Se ha verificado que no haya duplicados. También se ha "
                 f"comprobado que no haya saltos. También se ha verificado la zona horaria (UTC). Para las pruebas de rendimiento se ha "
                 f"construido un panel de {rows_} registros (sin filas sintéticas).")),

        ("h1", tr("Parallel and distributed processing", "Procesamiento paralelo y distribuido")),
        ("p", tr(f"We parallelised four workloads on real data. With multiprocessing: (1) feature engineering over six series; (2) triple-barrier "
                 f"labelling, which marks each candle according to whether the price first hits the profit target, the stop or the time limit, "
                 f"splitting the series into chunks; and (3) the walk-forward, which trains on the past and tests on the next period, 12 tasks "
                 f"in all. With Apache Spark {c('zaharia')}: the full ETL (quality checks, features and labels) over the {rows_}-row panel, in local mode.",
                 f"Se han paralelizado 4 cargas (con datos reales). Con multiprocessing se han paralelizado: 1) Ingeniería de variables "
                 f"(6 series). 2) Etiquetado (triple barrera). Aquí se etiqueta cada vela (si toca primero la ganancia o la pérdida o se acaba "
                 f"el tiempo). Se divide la serie en tramos. 3) Walk-forward. Aquí se usa el pasado para entrenar y el siguiente tramo para "
                 f"testear. Total 12 tareas. Con Apache Spark {c('zaharia')} se ha hecho el ETL completo (calidad, variables y etiquetas) "
                 f"sobre el panel ({rows_} filas). (Modo local)")),
        ("p", tr(f"We measured the wall time Tn with n processes, from 1 to 16. Speedup is S = T1/Tn and efficiency is E = S/n; T1 is measured "
                 f"in a fresh process and each point is the median of {reps} runs {c('amdahl', 'karp')}. The machine has {phys} physical "
                 f"cores, {logical} logical ones and {ram} GB of RAM, running Windows.",
                 f"Se mide el tiempo de pared Tn (con n procesos). Se mide de 1 a 16. Speedup S=T1/Tn. Eficiencia E=S/n. T1 se mide en un "
                 f"nuevo proceso. Cada punto es la mediana de {reps} corridas {c('amdahl', 'karp')}. Máquina con {phys} núcleos físicos "
                 f"({logical} lógicos). {ram} GB de RAM. Windows.")),
        ("fig", str(FIG / f"perf_speedup_efficiency_{lang}.png"),
         tr("Measured speedup and parallel efficiency on the real panel (multiprocessing and Apache Spark local[n]).",
            "Medición de speedup y eficiencia paralela (panel real). (multiprocessing y Apache Spark local[n])"), "fig:perf", True),
        ("table", tr(f"Scaling detail: median of {reps} run{'s' if reps != 1 else ''} per point (SD = standard deviation of wall time)",
                     f"Detalle de escalamiento. (Mediana de {reps} corrida{'s' if reps != 1 else ''} por punto). (DE: desviación estándar tiempo de pared)"),
         header, detail, "tab:scaling", True),
        ("p", tr(f"What the numbers say (Fig. <<fig:perf>> and Table <<tab:scaling>>). The walk-forward responds best: it drops from "
                 f"{wf_t1:.1f} s to {wf_tn:.1f} s with {wf_n} processes (S = {num(wf['speedup'])}, "
                 f"E = {num(wf['efficiency'])}) and stops improving once it reaches the {phys} physical cores; Amdahl's fit gives a serial "
                 f"fraction of {f_wf:.2f}, i.e. a theoretical ceiling near {1 / f_wf:.1f}x. Spark goes from {sp_t1:.1f} s to "
                 f"{sp_tn:.1f} s (S = {num(sp['speedup'])}), a more modest gain because with {rows_} rows the JVM start-up and "
                 f"data shuffling weigh a lot. Feature engineering reaches S = {num(fe['speedup'])}. And triple-barrier labelling barely "
                 f"improves (best S = {num(tb['speedup'])}; with {int(tb_last['workers'])} processes it is at {num(tb_last['speedup'])}): its "
                 f"calculation is so cheap that starting processes and copying data costs more than it saves. We report it as it is: not "
                 f"everything speeds up.",
                 f"Qué dicen los números. (Ver fig. <<fig:perf>> y tabla <<tab:scaling>>). El walk-forward es el que mejor responde. Con "
                 f"{wf_n} procesos mejora de {wf_t1:.1f}s a {wf_tn:.1f}s (speedup {num(wf['speedup'])}). En este caso la eficiencia es "
                 f"{num(wf['efficiency'])}. Con {phys} núcleos físicos se detiene. (El ajuste de Amdahl da una fracción serial de "
                 f"{f_wf:.2f}. Teóricamente debería tener un techo de ~{1 / f_wf:.1f}x). Con spark mejora de {sp_t1:.1f}s a {sp_tn:.1f}s "
                 f"(speedup {num(sp['speedup'])}). En este caso el gancho es más pequeño. Esto es debido a que el número de filas es alto "
                 f"({rows_}). Por ello el arranque de la JVM y el reparto de datos es significativo. En el caso de la ingeniería de "
                 f"variables se alcanza a un speedup de {num(fe['speedup'])}. En el caso del etiquetado de triple barrera casi no mejora "
                 f"(mejor speedup de {num(tb['speedup'])}). Con {int(tb_last['workers'])} procesos queda en {num(tb_last['speedup'])}. En "
                 f"este caso es tan barato que vale más el tiempo de arranque de procesos y copia de datos que lo que se ahorra.")),
        ("p", tr(f"Being faster is worthless if the answer changes. So we checked that the outputs are identical for any number of processes, "
                 f"and that the executor tolerates failures: a failed task is retried (all {n_inj} tasks with an injected failure recovered), "
                 f"and if a process dies the executor finishes the job serially with the same result. Spark's labels also match the NumPy "
                 f"code on {n_cmp:,} events ({pct:.0f}% agreement).",
                 f"Si no es más rápido de la misma manera no sirve. Comprobamos que los resultados son idénticos independientemente del número "
                 f"de procesos. Además, el ejecutor es tolerante a fallos. Las {n_inj} tareas con fallo inyectado se recuperaron. Si hay un "
                 f"fallo en un proceso se reintenta. Si muere un proceso termina el trabajo en serie (con el mismo resultado). Por otro lado, "
                 f"las etiquetas de spark concuerdan con las del código numpy en {n_cmp:,} eventos ({pct:.0f}% de acuerdo).")),

        ("h1", tr("What the analysis found", "Qué encontramos con el análisis")),
        ("p", tr(f"The result is unglamorous but honest: we found no edge that survives costs. We tried {n_exp} pre-registered ideas and "
                 f"evaluated the chosen one only once, on a final stretch of {ho['events']:,} events that nobody had looked at; the basic "
                 f"signal loses {num(-prim['expectancy_r'])} R per trade over {int(prim['n_trades'])} trades (R is the risk taken on each "
                 f"trade). A second search of {a_n} experiments found nothing either (Reality Check p = {num(rc_p)}). So the system "
                 f"abstains, and we consider that a good risk-control result: avoiding a systematic loss also protects a small business.",
                 f"El resultado es poco bonito pero honesto. No hay ventajas netas de costes. Se han probado {n_exp} ideas pre-registradas. "
                 f"La elegida se ha probado sólo una vez (en un tramo final de {ho['events']:,} eventos que nadie había visto). La señal "
                 f"básica pierde {num(-prim['expectancy_r'])} R por operación (en {int(prim['n_trades'])} operaciones). (R es el riesgo "
                 f"asumido en cada operación). Además, en una segunda búsqueda ({a_n} experimentos) tampoco se ha encontrado nada (Reality "
                 f"Check, p={num(rc_p)}). Por ello se abstiene. Es un buen resultado de control de riesgo. Evitar la perdida sistemática "
                 f"también protege a la pyme.")),

        ("h1", tr("Conclusions", "Conclusiones")),
        ("p", tr(f"We built a reproducible pipeline whose parallel module is already measured on real data: up to {num(wf['speedup'])}x in the "
                 f"walk-forward and {num(sp['speedup'])}x in Spark, with identical results and failure tolerance. The limits are clear: a "
                 f"single machine, Windows, Spark in local mode, and light workloads that do not scale. Next we want to distribute the tasks "
                 f"better and try a cluster. All code and results are in the repository.",
                 f"Hemos construido un pipeline reproducible. En el módulo paralelo hemos medido (con datos reales) hasta "
                 f"{num(wf['speedup'])}x (walk forward) y {num(sp['speedup'])}x (spark). Los resultados son idénticos. También es "
                 f"tolerante a fallos. Los límites son claros: es en una única máquina. Con windows. Con spark en modo local. Son cargas "
                 f"ligeras (no escalan). El siguiente paso es mejorar la distribución de tareas. Pruebas en clúster. Todo el código y "
                 f"resultados están en el repositorio.")),
        ("refs", []),
    ]


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    D = v2.load()
    for lang in ("en", "es"):  # las figuras se regeneran para que el reporte no dependa de corridas anteriores del paper largo
        paper_figures.system_diagram(FIG, lang)
        paper_figures.topology_diagram(FIG, lang)
        paper_figures.speedup_figure(FIG, lang, D["raw"], D["sc"], D["B"].get("hardware", {}).get("physical_cpus"))
    for lang in ("es", "en"):
        v2._order.clear()
        blocks = content(D, lang)
        refs = [v2.REF[k] for k in v2._order]  # solo lo citado: v2.finalize añade una referencia extra que aquí no se usa
        blocks = v2.resolve_refs([(b[0], refs) if b[0] == "refs" else b for b in blocks])
        (OUT / f"avance_{lang}.tex").write_text(to_latex(blocks, lang), encoding="utf-8")
        to_docx(blocks, OUT / f"avance_{lang}.docx", FIG, lang)
        words = sum(len(b[1].split()) for b in blocks if b[0] in ("p", "abstract"))
        print(f"avance_{lang}: {len(v2._order)} referencias, ~{words} palabras")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
