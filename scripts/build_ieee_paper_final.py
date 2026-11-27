# Este archivo: genera el documento tecnico final (informe IEEE en ingles y espanol) que muestra como se cumplen los lineamientos.
"""Documento técnico final del Proyecto Integrador (IEEE Conference, inglés y español).

Uso::

    python scripts/build_ieee_paper_final.py
    powershell -ExecutionPolicy Bypass -File scripts\\export_paper_pdf.ps1 -Names final_es,final_en
    python scripts/package_delivery.py

Sigue la estructura de la plantilla de los lineamientos (título y autores, resumen ≤ 200 palabras, 4-6 términos, secciones I-IX,
≥ 8 referencias IEEE) y añade una sección con la matriz de cumplimiento de los requisitos R1-R9 y el mapa fase → CRISP-DM.
Todas las cifras salen de ``reports/`` y de los manifiestos (mismas fuentes que ``build_ieee_paper_v2.py``).
Salidas en ``docs/ieee/``: ``final_en.tex/.docx`` y ``final_es.tex/.docx``.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_ieee_paper_v2 as v2  # noqa: E402
import paper_figures  # noqa: E402
import team  # noqa: E402
from paper_render import to_docx, to_latex  # noqa: E402

from ml_trading_pipeline import network  # noqa: E402

OUT, FIG = v2.OUT, v2.FIG
num, signed, c = v2.num, v2.signed, v2.c

# referencias que no estan en el paper largo
v2.REF.update({
    "crispdm": "P. Chapman et al., “CRISP-DM 1.0: Step-by-step data mining guide,” SPSS Inc., Chicago, IL, USA, 2000.",
    "kdd": "U. Fayyad, G. Piatetsky-Shapiro, and P. Smyth, “From data mining to knowledge discovery in databases,” AI Mag., vol. 17, no. 3, "
           "pp. 37–54, 1996.",
    "mpl": "J. D. Hunter, “Matplotlib: A 2D graphics environment,” Comput. Sci. Eng., vol. 9, no. 3, pp. 90–95, 2007.",
    "seaborn": "M. L. Waskom, “seaborn: Statistical data visualization,” J. Open Source Softw., vol. 6, no. 60, p. 3021, 2021.",
    "cleveland": "W. S. Cleveland and R. McGill, “Graphical perception: Theory, experimentation, and application to the development of "
                 "graphical methods,” J. Amer. Statist. Assoc., vol. 79, no. 387, pp. 531–554, 1984.",
    "fuller": "V. Fuller and T. Li, “Classless Inter-domain Routing (CIDR): The Internet address assignment and aggregation plan,” "
              "IETF RFC 4632, 2006.",
    "vlan": "IEEE Standard for Local and Metropolitan Area Networks—Bridges and Bridged Networks, IEEE Std 802.1Q-2018, 2018.",
})


def tableau_counts() -> tuple[int, int, int]:
    """Hojas, dashboards y acciones del libro de Tableau generado (se cuentan en el XML, no se escriben a mano)."""
    x = (ROOT / "docs" / "dashboards" / "tableau" / "EURUSD_Command_Center_Alpha.twb").read_text(encoding="utf-8")
    return len(re.findall(r"<worksheet ", x)), len(re.findall(r"<dashboard ", x)), len(re.findall(r"<action ", x))


def content(D: dict, lang: str) -> list:
    E = lang == "en"
    tr = lambda en, es: en if E else es  # noqa: E731
    S, reg, B, sc, A, Lt = D["S"], D["reg"], D["B"], D["sc"], D["A"], D["L"]
    panel, hw, reps = B["panel"], B.get("hardware", {}), max(1, int(B.get("repeats", 1)))
    eq, ft = B["equivalence"], B["fault_tolerance"]
    agree = B["spark"]["agreement_with_numpy"]
    _, best = v2.scaling_rows(sc, panel["rows"])
    ho = S["holdout"]
    prim, strat = ho["primary_no_ml"], ho["strategy"]
    n_exp, n_cand = S["n_experiments"], S["n_candidates_tested_total"]
    aS, aaud = A["S"], A["audit"]
    a_n, a_cand, rc = aS["n_experiments"], aS["n_candidates_tested"], aS["reality_check"]
    nulld = aaud["maxT_null"]["dir_spread"]
    lp, lv, lh, lm, lf = Lt["parity"], Lt["paper"], Lt["htf"], Lt["macro"], Lt["fwd"]
    rch = lh["reality_check_cumulative"]
    m2 = next(e for e in lm["m1_m2"] if str(e["test"]).startswith("M2"))

    # El texto describe un resultado de abstención y salidas idénticas: si cambian, el generador falla en vez de mentir.
    assert S["decision"]["state"] == "ABSTAIN" and int(strat["n_trades"]) == 0, "el texto asume la decisión ABSTAIN"
    assert all(eq.values()), f"salidas no idénticas entre n: {eq}"
    assert ft["injected_exception"]["identical_output"] and ft["worker_crash"]["identical_output"], "tolerancia a fallos no verificada"
    assert lh["state"] == "ABSTAIN" and int(lh["variants_passing_all_gates"]) == 0

    wf, sp, fe, tb = (best[k] for k in ("real_walkforward_m15", "spark_etl_features_labels", "real_feature_engineering",
                                         "real_triple_barrier_decomp"))
    first = lambda w: sc[sc["workload"] == w].sort_values("workers").iloc[0]  # noqa: E731
    wf_t1, wf_tn, wf_n = float(first("real_walkforward_m15")["wall_time_s"]), float(wf["wall_time_s"]), int(wf["workers"])
    names = {"real feature engineering": tr("Feature engineering", "Ingeniería de variables"),
             "real triple barrier decomp": tr("Triple barrier", "Triple barrera"),
             "real walkforward m15": "Walk-forward", "spark etl features labels": tr("Spark ETL", "ETL con Spark")}
    detail = [[names[r[0]], *r[1:]] for r in v2.scaling_detail(sc)]
    n_inj = ft["injected_exception"]["tasks"]
    n_cmp, pct = agree["compared_events"], 100 * float(agree["label_agreement"])
    rows_, mb = f"{panel['rows']:,}", panel["megabytes"]
    phys, logical, ram = hw.get("physical_cpus", "?"), hw.get("logical_cpus", "?"), hw.get("ram_gb", "?")
    vl = network.plan()
    seg = {"ANALISTAS": ("Analysts", "Analistas"), "PROCESAMIENTO": ("Processing", "Procesamiento"), "INGESTA": ("Ingestion", "Ingesta"),
           "ALMACENAMIENTO": ("Storage", "Almacenamiento"), "VISUALIZACION": ("Visualization", "Visualización"),
           "GESTION": ("Management", "Gestión"), "DMZ": ("DMZ", "DMZ")}
    seg_name = lambda n: seg[n[4:]][0 if E else 1] if n.startswith("LAN-") else n.replace("WAN-", "WAN ")  # noqa: E731
    vlsm = [[seg_name(s.name), s.vlan or "–", s.hosts, str(s.network), f"{s.router} {s.interface}"] for s in vl.values()]
    cmap = [  # segmento -> componente del pipeline y control (texto corto; el detalle completo esta en network.COMPONENT_MAP)
        [tr("Ingestion", "Ingesta"), tr("MT5 candle export to CSV with SHA-256 manifest", "Exportación de velas de MT5 a CSV con manifiesto SHA-256"),
         tr("Outbound only through NAT overload; return traffic limited to established TCP",
            "Salida solo por NAT overload; el retorno se limita a TCP established")],
        [tr("Processing", "Procesamiento"), tr("Features, net labels, walk-forward, Spark, multiprocessing",
                                                "Variables, etiquetas netas, walk-forward, Spark, multiprocessing"),
         tr("Not reachable from analysts; authenticated OSPF between routers", "Inaccesible desde analistas; OSPF autenticado entre routers")],
        [tr("Storage", "Almacenamiento"), tr("Experiment registry, BI tables, data lake", "Registro de experimentos, tablas BI, data lake"),
         tr("Not reachable from analysts or the DMZ", "Inaccesible desde analistas y desde la DMZ")],
        [tr("Visualization", "Visualización"), tr("Streamlit Command Center, BI gateway, read-only API", "Command Center de Streamlit, gateway BI, API de solo lectura"),
         tr("Analysts: ports 80/443/8501/8000; DMZ: only read-only 8000", "Analistas: puertos 80/443/8501/8000; DMZ: solo 8000 de solo lectura")],
        [tr("Analysts", "Analistas"), tr("Dashboard consumers (SME treasury staff)", "Consumidores del dashboard (tesorería de pymes)"),
         tr("Scoped DHCP; inbound ACL_ANALISTAS", "DHCP acotado; ACL_ANALISTAS de entrada")],
        [tr("Management", "Gestión"), tr("Monitoring: syslog, SNMP, SSH administration", "Monitoreo: syslog, SNMP, administración por SSH"),
         tr("SSH v2 only, local login, isolated VLAN 99", "Solo SSH v2, login local, VLAN 99 aislada")],
        ["DMZ", tr("Controlled publication of reports (HTTPS proxy, SFTP)", "Publicación controlada de reportes (proxy HTTPS, SFTP)"),
         tr("ACL_DMZ_IN denies DMZ-to-inside except tcp/8000; only 443 enters, via static NAT",
            "ACL_DMZ_IN niega DMZ→interior salvo tcp/8000; solo entra el 443, por NAT estático")],
    ]
    n_conn = len(network.connectivity_tests(vl))
    n_ws, n_dash, n_act = tableau_counts()
    n_kpi = len(pd.read_csv(ROOT / "data" / "processed" / "bi" / "fact_kpi.csv"))
    n_pages = len(list((ROOT / "frontend" / "pages").glob("*.py")))
    n_eda = len(list((ROOT / "docs" / "figures_real").glob("real_*.png")))
    par_fields = int(lp["trade_level"]["field_comparisons"]) + int(lp["sequence"]["field_comparisons"])
    par_mism = int(lp["trade_level"]["mismatches"]) + int(lp["sequence"]["mismatches"])

    def hrow(label, s):
        n = int(s.get("n_trades", 0) or 0)
        if n == 0:
            return [label, 0, tr("0 (abstains)", "0 (se abstiene)"), "–", "–", "0"]
        lo, hi = (s.get("ci") or {}).get("expectancy_r", [None, None])
        return [label, n, signed(s.get("expectancy_r")), f"[{num(lo, 2)}, {num(hi, 2)}]", num(s.get("profit_factor")), f"{s.get('net_pnl', 0):,.0f}"]

    ho_rows = [[tr("No trade", "No operar"), 0, "0", "–", "–", "0"],
               hrow(tr("Deployed strategy", "Estrategia desplegada"), strat),
               hrow(tr("Primary signal, no ML", "Señal primaria sin ML"), prim)]

    title = tr("Integrated Analytics System for FX-Exposure Risk: Segmented Network, Parallel and Distributed Processing, and Interactive Dashboards",
               "Sistema integrado de analítica de riesgo cambiario: red segmentada, procesamiento paralelo y distribuido y dashboards interactivos")
    abstract = tr(
        f"Small and medium enterprises (SMEs) that import or export in USD or EUR decide when to hedge their EUR/USD exposure with little "
        f"quantitative evidence and no audit trail. We present an integrated analytics system that checks, on real hashed market data, whether "
        f"a net-of-cost statistical edge exists and abstains, showing the reason, when it does not. The system joins three components: a "
        f"segmented enterprise network (VLSM over 172.16.0.0/23, OSPF, ACLs, NAT, DMZ); parallel and distributed processing with "
        f"multiprocessing and Apache Spark over {rows_} records ({mb} MB), which speeds up the walk-forward stage {num(wf['speedup'])}x with "
        f"identical outputs; and interactive dashboards with explicit KPIs. A pre-registered search, evaluated on a sealed holdout and "
        f"corrected for multiple testing, finds no net edge, so the system abstains. The work supports SDG 8 and SDG 9 by making auditable "
        f"FX-risk analysis affordable for small firms.",
        f"Las pequeñas y medianas empresas (pymes) que importan o exportan en USD o EUR deciden cuándo cubrir su exposición EUR/USD con "
        f"poca evidencia cuantitativa y sin trazabilidad. Presentamos un sistema integrado de analítica que verifica, con datos de mercado "
        f"reales y con hash, si existe una ventaja estadística neta de costes y se abstiene, mostrando el motivo, cuando no existe. El "
        f"sistema une tres componentes: una red empresarial segmentada (VLSM sobre 172.16.0.0/23, OSPF, ACL, NAT, DMZ); procesamiento "
        f"paralelo y distribuido con multiprocessing y Apache Spark sobre {rows_} registros ({mb} MB), que acelera {num(wf['speedup'])}x la "
        f"etapa de walk-forward con salidas idénticas; y dashboards interactivos con KPI explícitos. Una búsqueda pre-registrada, evaluada "
        f"en un holdout sellado y corregida por pruebas múltiples, no halla ventaja neta, por lo que el sistema se abstiene. El trabajo "
        f"apoya los ODS 8 y 9 al abaratar un análisis de riesgo cambiario auditable para empresas pequeñas.")
    assert len(abstract.split()) <= 200, f"el resumen ({lang}) pasa de 200 palabras: {len(abstract.split())}"

    comp_rows = [
        ["R1", tr("Real problem and SDG", "Problema real y ODS"),
         tr("FX exposure of SMEs; SDG 8 (target 8.3) and SDG 9 (target 9.3); users and beneficiaries defined (Sec. II).",
            "Exposición cambiaria de las pymes; ODS 8 (meta 8.3) y ODS 9 (meta 9.3); usuarios y beneficiarios definidos (Sec. II)."),
         tr("Met", "Cumple")],
        ["R2", tr("Network in Packet Tracer (≥ 3 routers, switches, VLSM, routing)", "Red en Packet Tracer (≥ 3 routers, switches, VLSM, enrutamiento)"),
         tr(f"4 routers, 3 switches, {len(vl)} VLSM subnets, OSPF area 0 with MD5 (EIGRP alternative), VLANs, DHCP, ACLs, NAT, SSH, DMZ; "
            f"IOS configurations, address tables and {n_conn} connectivity tests are generated from one source and unit-tested; the .pkt "
            f"file is not included and is built by following the guide (Sec. V).",
            f"4 routers, 3 switches, {len(vl)} subredes VLSM, OSPF área 0 con MD5 (EIGRP alternativo), VLAN, DHCP, ACL, NAT, SSH, DMZ; "
            f"las configuraciones IOS, las tablas de direcciones y {n_conn} pruebas de conectividad se generan de una sola fuente y se "
            f"prueban; el archivo .pkt no se incluye y se arma siguiendo la guía (Sec. V)."),
         tr("Partial", "Parcial")],
        ["R3", tr("Parallel processing in Python", "Procesamiento paralelo en Python"),
         tr("Fault-tolerant multiprocessing pool: feature engineering, domain-decomposed labelling and walk-forward (Sec. VI).",
            "Pool de multiprocessing tolerante a fallos: ingeniería de variables, etiquetado por descomposición de dominio y walk-forward (Sec. VI)."),
         tr("Met", "Cumple")],
        ["R4", tr("Spark on ≥ 100,000 records or 10 MB", "Spark con ≥ 100 000 registros o 10 MB"),
         tr(f"{rows_} real records, {mb} MB, no synthetic rows; Spark labels agree with the NumPy kernel on {n_cmp:,} events (Sec. VI).",
            f"{rows_} registros reales, {mb} MB, sin filas sintéticas; las etiquetas de Spark coinciden con el kernel NumPy en {n_cmp:,} eventos (Sec. VI)."),
         tr("Met", "Cumple")],
        ["R5", tr("Speedup and efficiency", "Speedup y eficiencia"),
         tr(f"T1 in a fresh process, median of {reps} runs, S, E, Karp–Flatt, Amdahl fraction, memory and fault injection (Fig. <<fig:perf>>, Table <<tab:scaling>>).",
            f"T1 en un proceso nuevo, mediana de {reps} corridas, S, E, Karp–Flatt, fracción de Amdahl, memoria e inyección de fallos (Fig. <<fig:perf>>, Tabla <<tab:scaling>>)."),
         tr("Met", "Cumple")],
        ["R6", tr("≥ 6 Python visualizations", "≥ 6 visualizaciones en Python"),
         tr(f"{n_eda} Matplotlib/Seaborn figures on the real data; six are shown in Sec. VII, all are in the repository.",
            f"{n_eda} figuras Matplotlib/Seaborn sobre los datos reales; seis se muestran en la Sec. VII y todas están en el repositorio."),
         tr("Met", "Cumple")],
        ["R7", tr("Interactive dashboard (≥ 5 views, 3 KPIs, 2 interaction types)", "Dashboard interactivo (≥ 5 vistas, 3 KPI, 2 tipos de interacción)"),
         tr(f"Tableau workbook with {n_ws} sheets, {n_dash} dashboard, quick filters and {n_act} highlight actions, opened in Tableau Desktop; "
            f"Streamlit Command Center with {n_pages} pages and {n_kpi} KPIs; DAX measures for Power BI (the .pbix is not generated) (Sec. VII).",
            f"Libro de Tableau con {n_ws} hojas, {n_dash} dashboard, filtros rápidos y {n_act} acciones de resaltado, abierto en Tableau Desktop; "
            f"Command Center de Streamlit con {n_pages} páginas y {n_kpi} KPI; medidas DAX para Power BI (no se genera el .pbix) (Sec. VII)."),
         tr("Met", "Cumple")],
        ["R8", tr("IEEE Conference report in English", "Reporte IEEE Conference en inglés"),
         tr("This document: two-column IEEE format, complete in English and in Spanish, IEEE-style references.",
            "Este documento: formato IEEE de dos columnas, completo en inglés y en español, referencias en estilo IEEE."),
         tr("Met", "Cumple")],
        ["R9", tr("Saber Pro-type question", "Pregunta tipo Saber Pro"),
         tr("A practice bank with one question per course, built on this project’s own numbers, for the individual written exam.",
            "Un banco de práctica con una pregunta por asignatura, construido con las cifras de este proyecto, para la evaluación escrita individual."),
         tr("Prepared", "Preparado")],
    ]
    phase_rows = [
        [tr("1. Problem definition and network design", "1. Definición del problema y diseño de red"), tr("Business understanding", "Comprensión del negocio"),
         tr("SDG 8/9, users, VLSM plan, OSPF configurations", "ODS 8/9, usuarios, plan VLSM, configuraciones OSPF"), "II, V"],
        [tr("2. Data acquisition and parallel/distributed processing", "2. Adquisición de datos y procesamiento paralelo/distribuido"),
         tr("Data understanding and preparation", "Comprensión y preparación de datos"),
         tr("MetaTrader 5 export with SHA-256 manifest, multiprocessing, Spark", "Exportación de MetaTrader 5 con manifiesto SHA-256, multiprocessing, Spark"), "VI, VIII"],
        [tr("3. Exploratory analysis and visualization in Python", "3. Análisis exploratorio y visualización en Python"),
         tr("Data understanding, modeling and evaluation", "Comprensión de datos, modelado y evaluación"),
         tr(f"{n_eda} Matplotlib/Seaborn figures; net-of-cost labels, calibrated models, embargoed walk-forward, sealed holdout, multiplicity control",
            f"{n_eda} figuras Matplotlib/Seaborn; etiquetas netas de costes, modelos calibrados, walk-forward con embargo, holdout sellado, "
            f"control de multiplicidad"), "VII–IX"],
        [tr("4. Interactive dashboards", "4. Dashboards interactivos"), tr("Deployment", "Despliegue"),
         tr("Streamlit Command Center, Tableau workbook, DAX measures", "Command Center de Streamlit, libro de Tableau, medidas DAX"), "VII"],
        [tr("5. Integration, tests and documentation", "5. Integración, pruebas y documentación"), tr("Deployment and evaluation", "Despliegue y evaluación"),
         tr("650 automated tests, execution-parity audit, forward paper tracking, this report", "650 pruebas automáticas, auditoría de paridad de ejecución, paper forward, este informe"), "IV, X"],
    ]
    later_rows = [
        [tr("Execution parity (fields)", "Paridad de ejecución (campos)"), f"{par_fields:,}", tr(f"{par_mism} mismatches", f"{par_mism} discrepancias"), "–"],
        [tr("PAPER validation, M15", "Validación PAPER, M15"), f"{int(lv['variants_evaluated']):,}",
         tr(f"{int(lv['variants_passing_all_gates'])} pass", f"{int(lv['variants_passing_all_gates'])} pasan"), num(lv["rc_p"], 2)],
        [tr("H1/H4, H2 and FOMC", "H1/H4, H2 y FOMC"), f"{int(lh['n_new_primary_tests'])}",
         tr(f"{int(lh['variants_passing_all_gates'])} pass", f"{int(lh['variants_passing_all_gates'])} pasan"), num(rch["rc_p"], 2)],
    ]

    def fig(name, cap_en, cap_es, label, wide=False):
        return ("fig", str(FIG / name.replace(".png", f"_{lang}.png")), tr(cap_en, cap_es), label, wide)

    blocks: list = [
        ("title", title), ("authors", v2.AUTHORS), ("abstract", abstract),
        ("keywords", tr("network infrastructure, parallel computing, distributed processing, data visualization, business intelligence, "
                        "sustainable development",
                        "infraestructura de red, computación paralela, procesamiento distribuido, visualización de datos, inteligencia de negocios, "
                        "desarrollo sostenible")),

        # ---- I ------------------------------------------------------------------------------------------------------------
        ("h1", tr("Introduction", "Introducción")),
        ("p", tr(f"Foreign exchange is the largest financial market, with about USD 9.6 trillion traded per day {c('bis')}. SMEs that import or "
                 f"export in USD or EUR feel that movement directly in their costs and margins, yet they rarely have the tools to quantify it or "
                 f"to audit the advice they receive: out-of-sample FX forecasting has resisted structural models since the 1980s {c('meese')}, "
                 f"backtests overfit easily {c('bailey14', 'harvey')}, and regulators restrict leveraged retail products because most clients "
                 f"lose money {c('esma')}.",
                 f"El mercado de divisas es el mayor mercado financiero, con unos 9,6 billones de USD diarios {c('bis')}. Las pymes que importan "
                 f"o exportan en USD o EUR sienten ese movimiento en sus costes y márgenes, pero rara vez cuentan con herramientas para "
                 f"cuantificarlo o auditar la asesoría que reciben: pronosticar divisas fuera de muestra se resiste a los modelos estructurales "
                 f"desde los años ochenta {c('meese')}, los backtests se sobreajustan con facilidad {c('bailey14', 'harvey')} y los "
                 f"reguladores restringen los productos apalancados minoristas porque la mayoría de los clientes pierde dinero {c('esma')}.")),
        ("p", tr("This project answers with a system, not with a trading robot. It is an FX-risk analytics platform that asks one question, "
                 "“is there a statistically defensible edge, net of costs, that justifies acting?”, and abstains, showing the reason, when the "
                 "answer is no. It is the integrating project of three courses (Networks and Infrastructure, Parallel and Distributed "
                 "Computing, and Data Analytics and Visualization): a segmented network, an accelerated processing layer and interactive "
                 "dashboards serve the same decision. Section X shows how each guideline of the project is met.",
                 "Este proyecto responde con un sistema, no con un robot de trading. Es una plataforma de analítica de riesgo cambiario que se "
                 "hace una pregunta, «¿existe una ventaja estadísticamente defendible, neta de costes, que justifique actuar?», y se abstiene, "
                 "mostrando el motivo, cuando la respuesta es no. Es el proyecto integrador de tres asignaturas (Redes e Infraestructura, "
                 "Computación Paralela y Distribuida, y Analítica y Visualización de Datos): una red segmentada, una capa de procesamiento "
                 "acelerada y dashboards interactivos sirven a la misma decisión. La Sección X muestra cómo se cumple cada lineamiento del proyecto.")),

        # ---- II -----------------------------------------------------------------------------------------------------------
        ("h1", tr("Problem Statement and SDG Alignment", "Planteamiento del problema y ODS")),
        ("p", tr("Problem. SMEs exposed to USD or EUR lack (i) a quantitative way to tell whether a hedging or trading recommendation keeps an "
                 "edge once spread, commission and slippage are paid and (ii) an auditable record of how a conclusion was reached. The users "
                 "and beneficiaries are the treasury staff and analysts of small firms, who consume the dashboards, and the engineers who "
                 "operate the pipeline. Formally: given real, hashed EUR/USD series and one net-of-cost execution contract, decide, with "
                 "pre-registered and leakage-free validation, whether an edge exists that justifies recommending any action; otherwise abstain "
                 "with the reason visible.",
                 "Problema. Las pymes expuestas al USD o al EUR carecen de (i) una forma cuantitativa de saber si una recomendación de cobertura "
                 "u operación conserva una ventaja una vez pagados spread, comisión y slippage y de (ii) un registro auditable de cómo se llegó "
                 "a una conclusión. Los usuarios y beneficiarios son el personal de tesorería y los analistas de empresas pequeñas, que "
                 "consumen los dashboards, y los ingenieros que operan el pipeline. Formalmente: dadas series reales de EUR/USD con hash y un "
                 "único contrato de ejecución neto de costes, decidir, con validación pre-registrada y sin fuga de información, si existe una "
                 "ventaja que justifique recomendar alguna acción; en caso contrario, abstenerse mostrando el motivo.")),
        ("p", tr(f"Computational problem. Answering honestly is compute-intensive: every bar is labelled with a net triple-barrier outcome, models "
                 f"are trained inside embargoed walk-forward folds, and everything is repeated for {n_cand:,} thresholds in the first grid and "
                 f"{a_cand:,} in the second stage over {rows_} real records. Run serially it slows every iteration; run carelessly in "
                 f"parallel it can silently change the results, so equivalence is verified by digest.",
                 f"Problema computacional. Responder con honestidad exige mucho cómputo: cada vela se etiqueta con un resultado de triple barrera "
                 f"neto, los modelos se entrenan en folds walk-forward con embargo y todo se repite para {n_cand:,} umbrales en la primera "
                 f"rejilla y {a_cand:,} en la segunda etapa sobre {rows_} registros reales. En serie frena cada iteración; en paralelo sin "
                 f"cuidado puede alterar los resultados sin avisar, por lo que la equivalencia se verifica por digest.")),
        ("bullets", tr(["Networks: design a segmented, routed network with VLSM addressing, OSPF and complete documentation;",
                        "Parallel and distributed computing: accelerate the pipeline with multiprocessing and Spark and report speedup, efficiency, "
                        "scalability and fault tolerance;",
                        "Analytics and visualization: produce at least six exploratory figures and interactive dashboards with strategic KPIs;",
                        "Integration: tie the three layers to one auditable decision, and report negative results honestly."],
                       ["Redes: diseñar una red segmentada y enrutada con direccionamiento VLSM, OSPF y documentación completa;",
                        "Computación paralela y distribuida: acelerar el pipeline con multiprocessing y Spark y reportar speedup, eficiencia, "
                        "escalabilidad y tolerancia a fallos;",
                        "Analítica y visualización: producir al menos seis figuras exploratorias y dashboards interactivos con KPI estratégicos;",
                        "Integración: ligar las tres capas a una decisión auditable y reportar con honestidad los resultados negativos."])),
        ("p", tr(f"SDG alignment. The primary alignment is with SDG 8 (target 8.3, support for productive activities and for the growth of "
                 f"micro, small and medium-sized enterprises) and SDG 9 (target 9.3, access of small enterprises to financial services) "
                 f"{c('un', 'sdg932')}. The work lowers the cost of an evidence-based, auditable FX-exposure analysis for firms without a "
                 f"quantitative team, and it reports its own computational cost, following the Green AI recommendation {c('green')}.",
                 f"Alineación con los ODS. La alineación principal es con el ODS 8 (meta 8.3, apoyo a las actividades productivas y al "
                 f"crecimiento de las micro, pequeñas y medianas empresas) y con el ODS 9 (meta 9.3, acceso de las pequeñas empresas a los "
                 f"servicios financieros) {c('un', 'sdg932')}. El trabajo abarata un análisis de exposición cambiaria auditable y basado en "
                 f"evidencia para empresas sin equipo cuantitativo y reporta su propio coste computacional, según la recomendación de Green AI "
                 f"{c('green')}.")),

        # ---- III ----------------------------------------------------------------------------------------------------------
        ("h1", tr("Related Work", "Trabajos relacionados")),
        ("p", tr(f"Predictability and validation. Structural FX models rarely beat a random walk out of sample {c('meese')}, and the more "
                 f"strategies are tried, the more likely the best one is a false discovery {c('bailey14', 'harvey')}. The literature answers "
                 f"with purged and embargoed validation and triple-barrier labelling {c('lopez')}, with tests that account for data snooping, "
                 f"White’s Reality Check {c('white')} and Hansen’s SPA {c('hansen')}, and with the deflated Sharpe ratio {c('dsr')}. We adopt "
                 f"all of them. Parallel processing. Apache Spark {c('zaharia')} popularised in-memory batch analytics; speedup claims are "
                 f"bounded by Amdahl’s law {c('amdahl')} and diagnosed with the Karp–Flatt metric {c('karp')}. Network design. Private "
                 f"addressing {c('rfc1918')}, VLSM and CIDR {c('fuller')}, VLANs {c('vlan')}, OSPF {c('ospf')}, NAT {c('nat')} and SSH {c('ssh')} are "
                 f"standard. These strands are usually treated apart; here they are tied to one auditable decision, and every network segment "
                 f"is mapped to a concrete pipeline component.",
                 f"Predictibilidad y validación. Los modelos estructurales de divisas rara vez superan a un paseo aleatorio fuera de muestra "
                 f"{c('meese')} y, cuantas más estrategias se prueban, más probable es que la mejor sea un falso descubrimiento "
                 f"{c('bailey14', 'harvey')}. La literatura responde con validación purgada y con embargo y etiquetado de triple barrera "
                 f"{c('lopez')}, con pruebas que corrigen el data snooping, el Reality Check de White {c('white')} y el SPA de Hansen "
                 f"{c('hansen')}, y con el Sharpe deflactado {c('dsr')}. Adoptamos todos. Procesamiento paralelo. Apache Spark {c('zaharia')} "
                 f"popularizó la analítica por lotes en memoria; las afirmaciones de speedup están acotadas por la ley de Amdahl {c('amdahl')} y "
                 f"se diagnostican con la métrica de Karp–Flatt {c('karp')}. Diseño de red. El direccionamiento privado {c('rfc1918')}, VLSM y "
                 f"CIDR {c('fuller')}, las VLAN {c('vlan')}, OSPF {c('ospf')}, NAT {c('nat')} y SSH {c('ssh')} son estándar. Estas líneas suelen "
                 f"tratarse por separado; aquí se ligan a una decisión auditable y cada segmento de red se asigna a un componente concreto "
                 f"del pipeline.")),

        # ---- IV -----------------------------------------------------------------------------------------------------------
        ("h1", tr("Proposed System", "Sistema propuesto")),
        ("p", tr("Fig. <<fig:arch>> shows the data flow: market → ingestion → processing → model → storage → dashboard. A single decision gate "
                 "(VALIDATED, RESEARCH_ONLY or ABSTAIN) governs everything downstream: only a VALIDATED strategy may open paper positions, and "
                 "real-order mode is disabled. The three courses meet at three points. The network hosts each stage in its own segment "
                 "(Table <<tab:map>>); the processing layer applies one execution contract and its speed is measured (Sec. VI); and the "
                 "dashboards read the same star-schema tables that the BI tools use.",
                 "La Fig. <<fig:arch>> muestra el flujo de datos: mercado → ingesta → procesamiento → modelo → almacenamiento → dashboard. Una sola "
                 "compuerta de decisión (VALIDATED, RESEARCH_ONLY o ABSTAIN) rige todo lo posterior: solo una estrategia VALIDATED puede abrir "
                 "posiciones paper y el modo de órdenes reales está deshabilitado. Las tres asignaturas se encuentran en tres puntos. La red "
                 "aloja cada etapa en su propio segmento (Tabla <<tab:map>>); la capa de procesamiento aplica un contrato de ejecución único y "
                 "se mide su velocidad (Sec. VI); y los dashboards leen las mismas tablas de esquema estrella que usan las herramientas BI, "
                 "que usan las herramientas BI.")),
        ("fig", str(FIG / f"sys_architecture_final_{lang}.png"), tr("System architecture: market to dashboard, with the sealed-holdout decision gate.",
                                                            "Arquitectura: del mercado al dashboard, con la compuerta de decisión de holdout sellado."), "fig:arch", True),
        ("table", tr("Network segment to pipeline component and control", "Segmento de red → componente del pipeline y control"),
         [tr("Segment", "Segmento"), tr("Pipeline component", "Componente del pipeline"), tr("Control", "Control")], cmap, "tab:map", True,
         r"p{0.13\textwidth}p{0.36\textwidth}p{0.43\textwidth}", [1.1, 2.8, 3.3]),

        # ---- V ------------------------------------------------------------------------------------------------------------
        ("h1", tr("Network Infrastructure", "Infraestructura de red")),
        ("p", tr(f"The network (Fig. <<fig:net>>) uses the private block 172.16.0.0/23 {c('rfc1918')}, split by VLSM into {len(vl)} subnets "
                 f"(seven LANs and four point-to-point links, Table <<tab:vlsm>>), allocated from the largest requirement to the smallest {c('fuller')}. "
                 f"Four routers run OSPF area 0 with MD5 authentication {c('ospf')}, with a serial backup path whose cost is higher than the "
                 f"Gigabit route, so traffic fails over without intervention; an EIGRP configuration is provided as an alternative. Three "
                 f"access switches carry 802.1Q VLANs {c('vlan')}; analysts receive addresses by DHCP, management is by SSH v2 {c('ssh')}, and "
                 f"the border router applies NAT overload {c('nat')}. A DMZ hangs from the border router and exposes only an HTTPS reverse "
                 f"proxy through a static NAT entry. Access follows least privilege: analysts are allowed only the dashboard ports towards "
                 f"the visualization zone and are denied direct access to storage and processing, the DMZ cannot initiate connections inward "
                 f"except to a read-only API port, and inbound traffic from outside is limited to established TCP plus HTTPS to the proxy. "
                 f"Configurations, address tables and {n_conn} connectivity tests are generated from one source file, so the documentation cannot "
                 f"drift from the configuration, and unit tests validate them.",
                 f"La red (Fig. <<fig:net>>) usa el bloque privado 172.16.0.0/23 {c('rfc1918')}, dividido por VLSM en {len(vl)} subredes (siete "
                 f"LAN y cuatro enlaces punto a punto, Tabla <<tab:vlsm>>), asignadas del mayor requerimiento al menor {c('fuller')}. Cuatro "
                 f"routers ejecutan OSPF área 0 con autenticación MD5 {c('ospf')}, con una ruta serial de respaldo de costo mayor que la ruta "
                 f"Gigabit, de modo que el tráfico conmuta solo ante una falla; se entrega una configuración EIGRP como alternativa. Tres "
                 f"switches de acceso llevan VLAN 802.1Q {c('vlan')}; los analistas reciben direcciones por DHCP, la gestión es por SSH v2 "
                 f"{c('ssh')} y el router de borde aplica NAT overload {c('nat')}. Una DMZ cuelga del router de borde y expone solo un proxy "
                 f"inverso HTTPS mediante NAT estático. El acceso sigue el mínimo privilegio: a los analistas solo se les permiten los puertos "
                 f"de dashboard hacia la zona de visualización y se les niega el acceso directo a almacenamiento y procesamiento, la DMZ no "
                 f"puede iniciar conexiones hacia adentro salvo a un puerto de API de solo lectura y el tráfico entrante desde fuera se limita "
                 f"a TCP established más HTTPS hacia el proxy. Las configuraciones, las tablas de direcciones y {n_conn} pruebas de conectividad se "
                 f"generan de un solo archivo fuente, así que la documentación no se desvía de la configuración, y pruebas unitarias las validan.")),
        ("fig", str(FIG / f"net_topology_{lang}.png"), tr("Network topology (generated from the same code that emits the IOS configurations).",
                                                         "Topología de red (generada con el mismo código que emite las configuraciones IOS)."), "fig:net", True),
        ("table", tr("VLSM plan over 172.16.0.0/23", "Plan VLSM sobre 172.16.0.0/23"),
         [tr("Segment", "Segmento"), "VLAN", tr("Hosts", "Hosts"), tr("Network", "Red"), "Router/If"], vlsm, "tab:vlsm"),

        # ---- VI -----------------------------------------------------------------------------------------------------------
        ("h1", tr("Parallel and Distributed Processing", "Procesamiento paralelo y distribuido")),
        ("p", tr(f"Three workloads run with a fault-tolerant multiprocessing pool (spawn context, per-task retries, serial recovery if a worker "
                 f"dies, one BLAS thread per worker): feature engineering for six series, net triple-barrier labelling by domain decomposition "
                 f"with a halo equal to the holding horizon, and the walk-forward training tasks. An Apache Spark job {c('zaharia')} performs "
                 f"the ETL, per-series quality checks, features and labels with native window functions over the {rows_}-row, {mb} MB real "
                 f"panel in local[n] mode. Speedup and efficiency are defined below, with T(1) measured in a fresh single-worker process; the "
                 f"serial fraction is estimated with Amdahl’s law and the Karp–Flatt metric {c('amdahl', 'karp')}. Hardware: "
                 f"{phys} physical / {logical} logical CPUs, {ram} GB of RAM, Windows. Every point is the median of {reps} runs.",
                 f"Tres cargas corren con un pool de multiprocessing tolerante a fallos (contexto spawn, reintentos por tarea, recuperación "
                 f"serial si muere un worker, un hilo BLAS por worker): ingeniería de variables de seis series, etiquetado neto de triple barrera "
                 f"por descomposición de dominio con un halo igual al horizonte de tenencia y las tareas de entrenamiento del walk-forward. Un "
                 f"trabajo de Apache Spark {c('zaharia')} realiza el ETL, controles de calidad por serie, variables y etiquetas con funciones de "
                 f"ventana nativas sobre el panel real de {rows_} filas y {mb} MB en modo local[n]. El speedup y la eficiencia se definen abajo, "
                 f"con T(1) medido en un proceso nuevo de un worker; la fracción serial se estima con la ley de Amdahl y la "
                 f"métrica de Karp–Flatt {c('amdahl', 'karp')}. Hardware: {phys} CPU físicas / {logical} lógicas, {ram} GB de RAM, Windows. "
                 f"Cada punto es la mediana de {reps} corridas.")),
        ("eq", r"S_n=\frac{T_1}{T_n},\qquad E_n=\frac{S_n}{n}", "S(n) = T(1) / T(n),     E(n) = S(n) / n"),
        ("fig", str(FIG / f"perf_speedup_efficiency_{lang}.png"),
         tr("Measured speedup and parallel efficiency on the real panel (multiprocessing and Apache Spark local[n]).",
            "Speedup y eficiencia paralela medidos sobre el panel real (multiprocessing y Apache Spark local[n])."), "fig:perf", True),
        ("p", tr(f"Table <<tab:scaling>> lists every measurement. The walk-forward workload is the one that scales: S = {num(wf['speedup'])} and "
                 f"E = {num(wf['efficiency'])} at n = {wf_n} (from {wf_t1:.0f} s to {wf_tn:.0f} s), limited by its 12 heterogeneous tasks. "
                 f"The Spark ETL reaches S = {num(sp['speedup'])}; feature engineering S = {num(fe['speedup'])}; and the net-label domain "
                 f"decomposition does not scale (S = {num(tb['speedup'])}) because its kernel is so cheap that process start-up and "
                 f"serialization dominate, which we report as a negative result. Outputs are digest-identical for every worker count; with one "
                 f"injected exception per task all {n_inj} tasks were recovered by retries with identical output, and when a worker process "
                 f"dies the executor completes serially with identical output. Spark labels agree with the NumPy kernel on {n_cmp:,} real "
                 f"events ({pct:.3f}% agreement). Scalability is therefore sub-linear and bounded by the serial fraction, as Amdahl’s law predicts.",
                 f"La Tabla <<tab:scaling>> lista cada medición. La carga que escala es el walk-forward: S = {num(wf['speedup'])} y "
                 f"E = {num(wf['efficiency'])} en n = {wf_n} (de {wf_t1:.0f} s a {wf_tn:.0f} s), limitada por sus 12 tareas heterogéneas. El "
                 f"ETL de Spark alcanza S = {num(sp['speedup'])}; la ingeniería de variables S = {num(fe['speedup'])}; y la descomposición de "
                 f"dominio del etiquetado neto no escala (S = {num(tb['speedup'])}) porque su kernel es tan barato que el arranque de procesos "
                 f"y la serialización dominan, lo que reportamos como resultado negativo. Las salidas son idénticas por digest para todo "
                 f"número de workers; con una excepción inyectada por tarea las {n_inj} tareas se recuperaron con reintentos y salida "
                 f"idéntica, y si muere un proceso worker el ejecutor completa en serie con salida idéntica. Las etiquetas de Spark coinciden "
                 f"con el kernel NumPy en {n_cmp:,} eventos reales ({pct:.3f} % de acuerdo). La escalabilidad es por tanto sublineal y está "
                 f"acotada por la fracción serial, como predice la ley de Amdahl.")),
        ("table", tr(f"Scaling detail: median of {reps} runs per point (SD = standard deviation; S = T1/Tn; E = S/n)",
                     f"Detalle de escalamiento: mediana de {reps} corridas por punto (DE = desviación estándar; S = T1/Tn; E = S/n)"),
         tr(["Workload", "n", "Tn (s)", "SD (s)", "S", "E", "Karp–Flatt", "Imbalance", "Peak MB"],
            ["Carga", "n", "Tn (s)", "DE (s)", "S", "E", "Karp–Flatt", "Desbalance", "Mem. pico (MB)"]), detail, "tab:scaling", True),

        # ---- VII ----------------------------------------------------------------------------------------------------------
        ("h1", tr("Data Visualization and Dashboards", "Visualización de datos y dashboards")),
        ("p", tr(f"Exploratory analysis. {n_eda} figures were produced with Matplotlib {c('mpl')} and Seaborn {c('seaborn')} on the real data; "
                 f"six are shown here (Figs. <<fig:price>> to <<fig:grid>>) and all of them are in the repository. Price and volatility change "
                 f"regime over the period; M15 returns are heavy-tailed (Fig. <<fig:ret>>); the range concentrates around 12–15 UTC, when "
                 f"London and New York overlap (Fig. <<fig:range>>); the correlation with DXY stays close to −1 while the one with USD/JPY "
                 f"swings widely (Fig. <<fig:corr>>); the round-trip cost is a large fraction of the risk when the stop is narrow "
                 f"(Fig. <<fig:cost>>); and the net positive-label rate stays below 0.45 in every configuration (Fig. <<fig:grid>>). Together "
                 f"they explain why even the primary signal loses money before any model.",
                 f"Análisis exploratorio. Se produjeron {n_eda} figuras con Matplotlib {c('mpl')} y Seaborn {c('seaborn')} sobre los datos reales; "
                 f"aquí se muestran seis (Figs. <<fig:price>> a <<fig:grid>>) y todas están en el repositorio. El precio y la volatilidad "
                 f"cambian de régimen en el periodo; los retornos M15 tienen colas pesadas (Fig. <<fig:ret>>); el rango se concentra hacia las "
                 f"12–15 UTC, cuando se solapan Londres y Nueva York (Fig. <<fig:range>>); la correlación con DXY se mantiene cercana a −1 "
                 f"mientras que la de USD/JPY oscila mucho (Fig. <<fig:corr>>); el coste ida y vuelta es una fracción grande del riesgo cuando "
                 f"el stop es estrecho (Fig. <<fig:cost>>); y la tasa de etiquetas positivas netas se mantiene por debajo de 0,45 en toda "
                 f"configuración (Fig. <<fig:grid>>). En conjunto explican que incluso la señal primaria pierda dinero antes de cualquier modelo.")),
        fig("real_01_price_volatility.png", "EUR/USD M15 price and realised volatility.", "Precio EUR/USD M15 y volatilidad realizada.", "fig:price"),
        fig("real_02_return_distribution.png", "M15 returns: heavy tails against a fitted normal.",
            "Retornos M15: colas pesadas frente a una normal ajustada.", "fig:ret"),
        fig("real_03_range_hour_dow.png", "Mean M15 range by UTC hour and weekday.", "Rango M15 medio por hora UTC y día de la semana.", "fig:range"),
        fig("real_04_cross_asset_correlation.png", "Rolling 60-day correlation of EUR/USD with DXY, GBP/USD and USD/JPY.",
            "Correlación móvil de 60 días de EUR/USD con DXY, GBP/USD y USD/JPY.", "fig:corr"),
        fig("real_06_cost_in_R_by_hour.png", "Round-trip cost in R by hour: a fixed cost weighs more when the stop is narrow.",
            "Coste ida y vuelta en R por hora: un coste fijo pesa más cuando el stop es estrecho.", "fig:cost"),
        fig("real_07_positive_rate_grid.png", "Net-of-cost positive-label rate by target/stop ratio and horizon.",
            "Tasa de etiquetas positivas netas de costes por razón objetivo/stop y horizonte.", "fig:grid"),
        ("p", tr(f"Dashboards. The Streamlit Command Center ({n_pages} pages) shows the strategy state and its exact reason, the holdout comparison, "
                 f"expectancy with confidence intervals, costs, the filtering reason of every threshold, data quality from the manifest, the "
                 f"processing benchmarks and the execution audit; nothing is coloured green unless the state is VALIDATED. "
                 f"The same star schema feeds a Tableau workbook ({n_ws} sheets, {n_dash} dashboard, quick filters and {n_act} highlight actions "
                 f"that link the views) and DAX measures with a theme and a page-by-page guide for Power BI. Design follows graphical "
                 f"perception principles {c('cleveland')}: one message per view, position and length for comparisons, colour reserved for state, "
                 f"and a storyline that goes from the decision, to the reason for abstaining, to the evidence behind it.",
                 f"Dashboards. El Command Center de Streamlit ({n_pages} páginas) muestra el estado de la estrategia y su motivo exacto, la "
                 f"comparación del holdout, la expectativa con intervalos de confianza, los costes, el motivo de filtrado de cada umbral, la "
                 f"calidad de datos del manifiesto, los benchmarks de procesamiento y la auditoría de ejecución; nada se pinta de verde "
                 f"salvo que el estado sea VALIDATED. El mismo esquema estrella alimenta un libro de Tableau ({n_ws} hojas, {n_dash} "
                 f"dashboard, filtros rápidos y {n_act} acciones de resaltado que enlazan las vistas) y medidas DAX con un tema "
                 f"y una guía por página para Power BI. El diseño sigue principios de percepción gráfica {c('cleveland')}: un mensaje por "
                 f"vista, posición y longitud para comparar, color reservado al estado y un guion que va de la decisión, al motivo de la "
                 f"abstención y a la evidencia que la respalda.")),

        # ---- VIII ---------------------------------------------------------------------------------------------------------
        ("h1", tr("Methodology", "Metodología")),
        ("p", tr(f"The work follows the knowledge-discovery process {c('kdd')} organised as CRISP-DM {c('crispdm')}; Table <<tab:phases>> maps "
                 f"it to the five phases of the project. No cloud service is used: the platform runs on a local network and Spark runs in "
                 f"local[n] mode; moving the same job to a cluster is future work and was not measured.",
                 f"El trabajo sigue el proceso de descubrimiento de conocimiento {c('kdd')} organizado como CRISP-DM {c('crispdm')}; la Tabla "
                 f"<<tab:phases>> lo asigna a las cinco fases del proyecto. No se usa ningún servicio en la nube: la plataforma corre en una "
                 f"red local y Spark corre en modo local[n]; llevar el mismo trabajo a un clúster es trabajo futuro y no se midió.")),
        ("table", tr("Project phases, CRISP-DM and evidence", "Fases del proyecto, CRISP-DM y evidencia"),
         [tr("Project phase", "Fase del proyecto"), "CRISP-DM", tr("Evidence", "Evidencia"), tr("Sec.", "Sec.")], phase_rows, "tab:phases", True,
         r"p{0.27\textwidth}p{0.16\textwidth}p{0.42\textwidth}p{0.06\textwidth}", [2.0, 1.4, 3.3, 0.5]),
        ("p", tr("Execution contract. A signal at the close of bar t enters at the open of t+1 with half the spread and the slippage against "
                 "the trader; the stop is evaluated before the target inside the same bar; positions exit by time; commission is charged "
                 "round trip. A label is positive if and only if the net result is positive. Labels, backtest and the paper-trading engine "
                 "share this code, and equivalence tests verify identical entries, exits and PnL.",
                 "Contrato de ejecución. Una señal al cierre de la barra t entra en la apertura de t+1 con la mitad del spread y el slippage en "
                 "contra; el stop se evalúa antes que el objetivo dentro de la misma barra; las posiciones salen por tiempo; la comisión se "
                 "cobra ida y vuelta. Una etiqueta es positiva si y solo si el resultado neto es positivo. Etiquetas, backtest y motor de paper "
                 "trading comparten este código y pruebas de equivalencia verifican entradas, salidas y PnL idénticos.")),
        ("p", tr(f"Models and validation. Models are the base rate, a regularised logistic regression and a random forest {c('breiman', 'sklearn')}, "
                 f"later an ensemble with monotone spline calibration. The first 80% of the bars is development and the last 20% a sealed holdout "
                 f"separated by an embargo {c('lopez')}; inside development an expanding walk-forward selects model, threshold and session on "
                 f"validation only. A strategy is VALIDATED only if the aggregated development criteria hold (at least 100 trades, expectancy "
                 f"> 0 with a positive bootstrap lower bound, profit factor ≥ 1.15, bounded drawdown, positive in most folds and at 1.5x "
                 f"costs) and the holdout confirms it. Hypotheses are pre-registered with a hash and every trial is counted for the "
                 f"multiplicity tests {c('white', 'hansen', 'dsr')}.",
                 f"Modelos y validación. Los modelos son la tasa base, una regresión logística regularizada y un random forest "
                 f"{c('breiman', 'sklearn')}, más tarde un ensamble con calibración spline monótona. El primer 80 % de las barras es "
                 f"desarrollo y el último 20 % un holdout sellado separado por un embargo {c('lopez')}; dentro del desarrollo un walk-forward "
                 f"expansivo elige modelo, umbral y sesión solo con validation. Una estrategia es VALIDATED solo si se cumplen los criterios "
                 f"agregados del desarrollo (≥ 100 operaciones, expectativa > 0 con límite inferior bootstrap positivo, profit factor ≥ 1,15, "
                 f"drawdown acotado, positiva en la mayoría de los folds y con costes ×1,5) y el holdout lo confirma. Las hipótesis se "
                 f"pre-registran con un hash y cada prueba se cuenta para los tests de multiplicidad {c('white', 'hansen', 'dsr')}.")),

        # ---- IX -----------------------------------------------------------------------------------------------------------
        ("h1", tr("Results", "Resultados")),
        ("p", tr(f"First stage. {n_exp} pre-registered experiments and {n_cand:,} thresholds were evaluated on validation; none shows a "
                 f"positive lower bound in more than one fold. The chosen experiment was evaluated once on the sealed holdout of {ho['events']:,} "
                 f"events (Table <<tab:holdout>>): the deployed strategy abstains (0 trades, 0 R, the same as not trading) while the primary "
                 f"signal it would filter loses {num(-prim['expectancy_r'])} R per trade over {int(prim['n_trades'])} trades (profit factor "
                 f"{num(prim['profit_factor'])}). Second stage. A signal audit on the training window shows that no feature predicts direction "
                 f"beyond a permutation null (p = {num(nulld['p_value'], 2)}); {a_n} pre-registered experiments ({a_cand:,} candidates) pass "
                 f"no development gate, and White’s Reality Check gives p = {num(rc['rc_p'], 2)}.",
                 f"Primera etapa. Se evaluaron {n_exp} experimentos pre-registrados y {n_cand:,} umbrales en validation; ninguno muestra un "
                 f"límite inferior positivo en más de un fold. El experimento elegido se evaluó una vez en el holdout sellado de {ho['events']:,} "
                 f"eventos (Tabla <<tab:holdout>>): la estrategia desplegada se abstiene (0 operaciones, 0 R, igual que no operar) mientras que "
                 f"la señal primaria que filtraría pierde {num(-prim['expectancy_r'])} R por operación en {int(prim['n_trades'])} operaciones "
                 f"(profit factor {num(prim['profit_factor'])}). Segunda etapa. Una auditoría de señal con la ventana de entrenamiento muestra "
                 f"que ninguna variable predice la dirección más allá de un nulo por permutación (p = {num(nulld['p_value'], 2)}); "
                 f"{a_n} experimentos pre-registrados ({a_cand:,} candidatos) no pasan ninguna puerta del desarrollo y el Reality Check de "
                 f"White da p = {num(rc['rc_p'], 2)}.")),
        ("table", tr("Sealed holdout, net of spread, commission and slippage", "Holdout sellado, neto de spread, comisión y slippage"),
         tr(["Population", "Trades", "E[R]", "95% CI", "PF", "Net PnL (USD)"], ["Población", "Operaciones", "E[R]", "IC 95 %", "PF", "PnL neto (USD)"]),
         ho_rows, "tab:holdout"),
        ("p", tr(f"Third stage. An independent reference implementation of the execution contract reproduced {par_fields:,} compared fields "
                 f"with {par_mism} mismatches; the PAPER validation gates leave none of {int(lv['variants_evaluated']):,} variants standing; and "
                 f"{int(lh['n_new_primary_tests'])} new pre-registered tests on H1/H4 bars, H2 direction and FOMC events pass none of the 11 gates "
                 f"(cumulative Reality Check p = {num(rch['rc_p'], 2)} over {int(lh['n_raw_cumulative']):,} tests). H1/H4 improve net expectancy "
                 f"over M15 only mechanically, because the cost in R weighs less; over {int(m2['n_events'])} FOMC releases the range of the "
                 f"release hour is {num(m2['median_ratio'], 1)} times that of control hours, so volatility is predictable but direction is not "
                 f"testable with so few events (Table <<tab:later>>). The {len(lf['candidates'])} remaining candidates were frozen on "
                 f"{str(lf['frozen_utc'])[:10]} for forward paper tracking in read-only mode; at {str(lf['generated_utc'])[:10]} there were "
                 f"{int(lf['ledger']['n_sealed'])} sealed days, {int(lf['ledger']['replay_mismatches'])} replay mismatches and no valid forward "
                 f"trades yet, so the state remains {lf['global_state']}.",
                 f"Tercera etapa. Una implementación de referencia independiente del contrato de ejecución reprodujo {par_fields:,} campos "
                 f"comparados con {par_mism} discrepancias; las puertas de validación PAPER no dejan en pie ninguna de las "
                 f"{int(lv['variants_evaluated']):,} variantes; y {int(lh['n_new_primary_tests'])} pruebas nuevas pre-registradas sobre barras "
                 f"H1/H4, dirección H2 y eventos del FOMC no pasan ninguna de las 11 puertas (Reality Check acumulado p = {num(rch['rc_p'], 2)} "
                 f"sobre {int(lh['n_raw_cumulative']):,} pruebas). H1/H4 mejoran la expectativa neta frente a M15 solo de forma mecánica, "
                 f"porque el coste en R pesa menos; en {int(m2['n_events'])} comunicados del FOMC el rango de la hora del comunicado es "
                 f"{num(m2['median_ratio'], 1)} veces el de las horas de control, así que la volatilidad es predecible pero la dirección no "
                 f"se puede contrastar con tan pocos eventos (Tabla <<tab:later>>). Los {len(lf['candidates'])} candidatos restantes se congelaron "
                 f"el {str(lf['frozen_utc'])[:10]} para el seguimiento forward en modo de solo lectura; al {str(lf['generated_utc'])[:10]} había "
                 f"{int(lf['ledger']['n_sealed'])} días sellados, {int(lf['ledger']['replay_mismatches'])} discrepancias de repetición y aún "
                 f"ninguna operación forward válida, por lo que el estado sigue siendo {lf['global_state']}.")),
        ("table", tr("Third-stage checks (RC p: White’s Reality Check, cumulative for H1/H4, H2 and FOMC)",
                     "Comprobaciones de la tercera etapa (p de RC: Reality Check de White, acumulado en H1/H4, H2 y FOMC)"),
         [tr("Stage", "Etapa"), tr("Tests", "Pruebas"), tr("Result", "Resultado"), tr("RC p", "p de RC")], later_rows, "tab:later"),

        # ---- X ------------------------------------------------------------------------------------------------------------
        ("h1", tr("Integration and Compliance with the Project Guidelines", "Integración y cumplimiento de los lineamientos del proyecto")),
        ("p", tr("Table <<tab:comp>> checks each mandatory technical requirement of the guidelines against the evidence in this work and states "
                 "its status without rounding up. The integration is end to end: one command (the research module of the package) runs "
                 "the exploratory analysis, the walk-forward, the Monte Carlo, the serial, multiprocessing and Spark benchmarks and the BI "
                 "export in nine stages, and the dashboards read its outputs. A suite of 650 automated tests (all passed at delivery, one skipped) covers "
                 "serial/parallel equivalence, Spark/NumPy agreement, no look-ahead, the VLSM plan, the network configurations and the "
                 "dashboards. The rubric criteria are addressed in Sec. II (problem and SDG), V (network), VI (parallel and distributed), "
                 "VII (analytics and visualization), IV and X (integration and demonstration) and in this document (IEEE format, English and Spanish).",
                 "La Tabla <<tab:comp>> contrasta cada requisito técnico obligatorio de los lineamientos con la evidencia de este trabajo e "
                 "indica su estado sin redondear hacia arriba. La integración es de punta a punta: un solo comando (el módulo "
                 "research del paquete) ejecuta el análisis exploratorio, el walk-forward, el Monte Carlo, los benchmarks serial, "
                 "multiprocessing y Spark y la exportación BI en nueve etapas, y los dashboards leen sus salidas. Una suite de 650 pruebas "
                 "automáticas (todas aprobadas en la entrega, una omitida) cubre la equivalencia serial/paralelo, el acuerdo Spark/NumPy, la ausencia de "
                 "look-ahead, el plan VLSM, las configuraciones de red y los dashboards. Los criterios de la rúbrica se atienden en las Sec. II "
                 "(problema y ODS), V (red), VI (paralelo y distribuido), VII (analítica y visualización), IV y X (integración y demostración) "
                 "y en este documento (formato IEEE, inglés y español).")),
        ("table", tr("Mandatory technical requirements: evidence and status", "Requisitos técnicos obligatorios: evidencia y estado"),
         [tr("Req.", "Req."), tr("Requirement", "Requisito"), tr("Evidence in this work", "Evidencia en este trabajo"), tr("Status", "Estado")],
         comp_rows, "tab:comp", True, r"p{0.05\textwidth}p{0.2\textwidth}p{0.57\textwidth}p{0.09\textwidth}", [0.4, 1.6, 4.4, 0.8]),

        # ---- XI -----------------------------------------------------------------------------------------------------------
        ("h1", tr("Ethics, Limitations and Reproducibility", "Ética, limitaciones y reproducibilidad")),
        ("bullets", [
            tr("Ethics and data: no personal data are used; the market data come from a broker demo account for academic use, with the licence "
               "note stored in the manifest. Multiple testing is the main bias risk and is controlled with a sealed holdout, pre-registration "
               "and Reality Check/SPA; an abstention is reported as a risk-control result, never as a failure. Nothing here is investment advice.",
               "Ética y datos: no se usan datos personales; los datos de mercado vienen de una cuenta demo de un broker para uso académico, con la "
               "nota de licencia guardada en el manifiesto. Las pruebas múltiples son el principal riesgo de sesgo y se controlan con holdout "
               "sellado, pre-registro y Reality Check/SPA; una abstención se reporta como resultado de control de riesgo, nunca como un fallo. "
               "Nada de esto es asesoría de inversión."),
            tr("Limitations: one broker feed, one instrument, a fixed cost assumption, speedups measured on one machine, a Tableau workbook "
               "generated programmatically, no Power BI .pbix, no Packet Tracer .pkt file, and no cloud deployment.",
               "Limitaciones: un feed de un broker, un instrumento, un supuesto de coste fijo, speedups medidos en una sola máquina, un libro "
               "de Tableau generado por programa, sin .pbix de Power BI, sin archivo .pkt de Packet Tracer y sin despliegue en la nube."),
            tr("Reproducibility: fixed seeds, deterministic tasks, SHA-256 hashed data and one command per stage; the source code, the "
               "datasets and a README with run instructions are delivered in the accompanying archive.",
               "Reproducibilidad: semillas fijas, tareas deterministas, datos con hash SHA-256 y un comando por etapa; el código fuente, los "
               "datasets y un README con instrucciones de ejecución se entregan en el archivo que acompaña a este informe."),
        ]),

        # ---- XII ----------------------------------------------------------------------------------------------------------
        ("h1", tr("Conclusions", "Conclusiones")),
        ("p", tr(f"The three courses are integrated around one auditable decision. The segmented network places every stage in its own "
                 f"segment, the parallel and distributed layer speeds up the heavy stages (S = {num(wf['speedup'])} on the walk-forward) without "
                 f"changing a single output, and the dashboards show the result without dressing an abstention as a success. The rigorous answer "
                 f"to the guiding question was negative: no net-of-cost edge survived a pre-registered, multiplicity-corrected protocol over "
                 f"{int(lh['n_raw_cumulative']):,} tests, and the system abstained with evidence. Future work includes the Packet Tracer file "
                 f"and the Power BI report, consensus macro data, more instruments, a cluster or cloud run of the Spark job, and, only if a "
                 f"hypothesis is validated, a longer forward paper-trading period.",
                 f"Las tres asignaturas se integran en torno a una decisión auditable. La red segmentada ubica cada etapa en su propio segmento, "
                 f"la capa paralela y distribuida acelera las etapas pesadas (S = {num(wf['speedup'])} en el walk-forward) sin cambiar una "
                 f"sola salida, y los dashboards muestran el resultado sin disfrazar una abstención de éxito. La respuesta rigurosa a la "
                 f"pregunta guía fue negativa: ninguna ventaja neta de costes sobrevivió a un protocolo pre-registrado y corregido por "
                 f"multiplicidad en {int(lh['n_raw_cumulative']):,} pruebas, y el sistema se abstuvo con evidencia. Como trabajo futuro: el "
                 f"archivo de Packet Tracer y el reporte de Power BI, datos macro de consenso, más instrumentos, una corrida del trabajo de "
                 f"Spark en clúster o nube y, solo si una hipótesis se valida, un periodo más largo de paper trading forward.")),
        ("refs", []),
        ("decl", tr("Declaration of AI use", "Declaración de uso de inteligencia artificial"), tr(team.AI_DECL["en"], team.AI_DECL["es"])),
    ]
    return blocks


def finalize(blocks: list) -> list:
    refs = [v2.REF[k] for k in v2._order]
    assert len(refs) >= 8, "los lineamientos piden al menos 8 referencias"
    blocks = v2.resolve_refs([(b[0], refs) if b[0] == "refs" else b for b in blocks])
    # v2.resolve_refs solo sustituye en parrafos; aqui tambien en las celdas de las tablas (p. ej. la matriz de cumplimiento)
    nums, f, t = {}, 0, 0
    for b in blocks:
        if b[0] == "fig":
            f += 1
            nums[b[3]] = str(f)
        elif b[0] == "table":
            t += 1
            nums[b[4]] = v2._ROMAN[t - 1]

    def sub(cell):
        if not isinstance(cell, str):
            return cell
        missing = [k for k in re.findall(r"<<([\w:]+)>>", cell) if k not in nums]
        assert not missing, f"referencia cruzada sin destino en una tabla: {missing}"
        return re.sub(r"<<([\w:]+)>>", lambda m: nums[m.group(1)], cell)

    return [(*b[:3], [[sub(x) for x in row] for row in b[3]], *b[4:]) if b[0] == "table" else b for b in blocks]


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    for lang, src in (("es", ROOT / "docs" / "figures_real"), ("en", ROOT / "docs" / "figures_real" / "en")):
        for name in sorted(src.glob("real_*.png")):
            shutil.copyfile(name, FIG / name.name.replace(".png", f"_{lang}.png"))
    for lang in ("en", "es"):
        paper_figures.system_diagram(FIG, lang, tags=False)
        paper_figures.topology_diagram(FIG, lang)
    D = v2.load()
    for lang in ("en", "es"):
        paper_figures.speedup_figure(FIG, lang, D["raw"], D["sc"], D["B"].get("hardware", {}).get("physical_cpus"))
    for lang in ("en", "es"):
        v2._order.clear()
        blocks = finalize(content(D, lang))
        (OUT / f"final_{lang}.tex").write_text(to_latex(blocks, lang), encoding="utf-8")
        to_docx(blocks, OUT / f"final_{lang}.docx", FIG, lang)
        print(f"final_{lang}: {len(v2._order)} referencias citadas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
