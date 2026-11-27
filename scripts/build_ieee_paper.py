# Este archivo: genera el paper IEEE de la primera version (ingles y espanol).
"""Genera el paper IEEE (inglés y español) con las cifras de la última corrida.

Uso::

    python scripts/build_ieee_paper.py            # usa reports/LATEST.json
    python scripts/build_ieee_paper.py --run reports/runs/<id>

Salidas en ``docs/ieee/``: ``paper_en.tex``, ``paper_es.tex`` (IEEEtran, listos para Overleaf),
``paper_en.docx``, ``paper_es.docx`` y ``figures/``. Ninguna cifra está escrita a mano: todo se lee de
``summary.json`` y de los CSV de la corrida.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import paper_figures  # noqa: E402
from paper_render import to_docx, to_latex  # noqa: E402

from ml_trading_pipeline import network  # noqa: E402

AUTHORS = [("Diego Alejandro Soler Soler",
            r"Ingeniería de Datos e Inteligencia Artificial\\Universidad Santo Tomás, Colombia\\"
            r"Proyecto Integrador – IV semestre, 2026-2")]

REFS = [
    "M. López de Prado, Advances in Financial Machine Learning. Hoboken, NJ, USA: Wiley, 2018.",
    "L. Breiman, “Random forests,” Mach. Learn., vol. 45, no. 1, pp. 5–32, 2001.",
    "P. Geurts, D. Ernst, and L. Wehenkel, “Extremely randomized trees,” Mach. Learn., vol. 63, no. 1, pp. 3–42, 2006.",
    "G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in Proc. NeurIPS, 2017, pp. 3146–3154.",
    "G. W. Brier, “Verification of forecasts expressed in terms of probability,” Mon. Weather Rev., vol. 78, no. 1, pp. 1–3, 1950.",
    "A. Niculescu-Mizil and R. Caruana, “Predicting good probabilities with supervised learning,” in Proc. ICML, 2005, pp. 625–632.",
    "P. H. C. Eilers and B. D. Marx, “Flexible smoothing with B-splines and penalties,” Stat. Sci., vol. 11, no. 2, pp. 89–121, 1996.",
    "J. Michańków, P. Sakowski, and R. Ślepaczuk, “Mean absolute directional loss as a new loss function for machine learning "
    "problems in algorithmic investment strategies,” arXiv:2309.10546, 2023.",
    "J. Michańków, P. Sakowski, and R. Ślepaczuk, “Generalized mean absolute directional loss as a solution to overfitting and "
    "high transaction costs in machine learning models used in high-frequency algorithmic investment strategies,” arXiv:2412.18405, 2024.",
    "D. H. Bailey and M. López de Prado, “The Sharpe ratio efficient frontier,” J. Risk, vol. 15, no. 2, pp. 3–44, 2012.",
    "D. H. Bailey and M. López de Prado, “The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and "
    "non-normality,” J. Portfolio Manage., vol. 40, no. 5, pp. 94–107, 2014.",
    "D. N. Politis and J. P. Romano, “The stationary bootstrap,” J. Amer. Statist. Assoc., vol. 89, no. 428, pp. 1303–1313, 1994.",
    "M. Zaharia et al., “Apache Spark: A unified engine for big data processing,” Commun. ACM, vol. 59, no. 11, pp. 56–65, 2016.",
    "G. M. Amdahl, “Validity of the single processor approach to achieving large scale computing capabilities,” in Proc. AFIPS "
    "Spring Joint Comput. Conf., 1967, pp. 483–485.",
    "A. H. Karp and H. P. Flatt, “Measuring parallel processor performance,” Commun. ACM, vol. 33, no. 5, pp. 539–543, 1990.",
    "J. Moy, “OSPF version 2,” IETF RFC 2328, 1998.",
    "D. Savage et al., “Cisco's Enhanced Interior Gateway Routing Protocol (EIGRP),” IETF RFC 7868, 2016.",
    "Y. Rekhter et al., “Address allocation for private internets,” IETF RFC 1918, 1996.",
    "Bank for International Settlements, “Triennial Central Bank Survey of foreign exchange and OTC derivatives markets in 2022,” BIS, Basel, 2022.",
    "European Securities and Markets Authority, “ESMA agrees to prohibit binary options and restrict CFDs to protect retail "
    "investors,” Press release ESMA71-98-128, 2018.",
    "R. Schwartz, J. Dodge, N. A. Smith, and O. Etzioni, “Green AI,” Commun. ACM, vol. 63, no. 12, pp. 54–63, 2020.",
    "United Nations General Assembly, “Transforming our world: The 2030 Agenda for Sustainable Development,” A/RES/70/1, 2015.",
    "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
]


# ---------------------------------------------------------------------------
def load(run: Path | None) -> tuple[dict, Path]:
    if run is None:
        latest = json.loads((ROOT / "reports" / "LATEST.json").read_text(encoding="utf-8"))
        run = Path(latest["path"])
        run = run if run.is_absolute() else ROOT / run
    return json.loads((run / "summary.json").read_text(encoding="utf-8")), run


def pct(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def perf_rows(run: Path) -> tuple[list, dict]:
    path = run / "performance" / "scaling.csv"
    if not path.exists():
        return [], {}
    t = pd.read_csv(path)
    rows, best = [], {}
    for w, g in t.groupby("workload"):
        g = g.sort_values("workers")
        last = g.iloc[-1]
        b = g.loc[g["speedup"].idxmax()]
        best[w] = {"S": float(b["speedup"]), "n": int(b["workers"]), "E": float(b["efficiency"]),
                   "T1": float(g.iloc[0]["wall_time_s"]), "Tn": float(b["wall_time_s"]),
                   "f": float(last["amdahl_serial_fraction"]), "kf": float(last["karp_flatt"]),
                   "tasks": int(last["tasks"])}
        rows.append([w.replace("_", " "), int(last["tasks"]), num(g.iloc[0]["wall_time_s"], 1),
                     f"{num(b['wall_time_s'], 1)} (n={int(b['workers'])})", num(b["speedup"]), num(b["efficiency"]),
                     num(last["karp_flatt"], 3), num(last["amdahl_serial_fraction"], 3)])
    return rows, best


def fold_rows(run: Path) -> list:
    f = pd.read_csv(run / "walkforward" / "folds.csv")
    out = []
    for _, r in f.sort_values(["fold", "variant"]).iterrows():
        out.append([int(r["fold"]), r["variant"], str(r["test_start"])[:10], int(r["trades"]), pct(r["return"]),
                    num(r["sharpe"]), pct(r["max_drawdown"]), num(r["brier"], 4), num(r["brier_reference"], 4)])
    return out


def vlsm_rows() -> list:
    p = network.plan()
    return [[s.name.replace("LAN-", "").replace("WAN-", "WAN "), s.vlan or "–", s.hosts, str(s.network),
             str(next(s.network.hosts())) if not s.name.startswith("WAN") else "–", f"{s.router} {s.interface}"]
            for s in p.values()]


# ---------------------------------------------------------------------------
def content(S: dict, run: Path, lang: str) -> list:
    dq, ds = S["data_quality"], S["dataset"]
    wf = S["walkforward"]
    B, O = wf["baseline"], wf["optimized"]
    Bf, Of, Ba, Oa = B["financial"], O["financial"], B["advanced"], O["advanced"]
    nf = wf["n_folds"]
    sc, sp = S.get("scenarios", {}), S.get("spark", {})
    mc = S.get("montecarlo", {})
    mcp = S.get("montecarlo_prob_positive", {})
    prow, best = perf_rows(run)
    eq = S.get("parallel_equivalence", {})
    fm = S.get("final_model", {})
    folds_traded_o = sum(1 for r in fold_rows(run) if r[1] == "optimized" and r[3] > 0)
    cal = [c for c in S.get("calibration_by_fold", []) if c.get("variant") == "optimized"]
    n_spline = sum(1 for c in cal if c.get("method") == "cubic_bspline_monotone")
    wfb = best.get("walkforward_folds", {})
    mcb = best.get("montecarlo_paths", {})
    feb = best.get("feature_engineering_paths", {})
    tbb = best.get("triple_barrier_domain_decomp", {})
    spb = best.get("spark_etl_features_labels", {})
    o_mc = mc.get("optimized", {})
    b_mc = mc.get("baseline", {})

    def mcs(d, k, stat):
        try:
            return d[k][stat]
        except Exception:
            return None

    fig = run / "figures"
    E = lang == "en"
    sfx = "_en" if E else ""
    tr = (lambda en, es: en if E else es)
    best_brier = min(Ba["brier_score"], Oa["brier_score"])
    target_en = ("below the 0.20 target" if Oa["brier_score"] < 0.20 else
                 f"just above the 0.20 target (the baseline calibrator reaches {num(Ba['brier_score'], 4)})"
                 if Ba["brier_score"] < 0.20 else "close to, but not below, the 0.20 target")
    target_es = ("por debajo del objetivo de 0,20" if Oa["brier_score"] < 0.20 else
                 f"apenas por encima del objetivo de 0,20 (el calibrador del baseline llega a {num(Ba['brier_score'], 4)})"
                 if Ba["brier_score"] < 0.20 else "cerca del objetivo de 0,20, sin superarlo")
    if folds_traded_o == 0:
        abst_en = (f"The optimized variant abstained in all {nf} folds: VAL never validated a cost-adjusted edge, so its "
                   f"equity stays flat ({pct(Of['cumulative_return'])}) and the baseline's loss is avoided.")
        abst_es = (f"La variante optimizada se abstuvo en los {nf} folds: VAL nunca validó un edge neto de costos, por lo "
                   f"que su capital permanece plano ({pct(Of['cumulative_return'])}) y se evita la pérdida del baseline.")
        abs_short_en, abs_short_es = "in every test window", "en todas las ventanas de prueba"
    else:
        abst_en = (f"The optimized variant traded in {folds_traded_o} of {nf} folds; in the rest VAL did not validate a "
                   f"cost-adjusted edge and the system abstained. It returned {pct(Of['cumulative_return'])} with a "
                   f"drawdown of {pct(Of['maximum_drawdown'])}.")
        abst_es = (f"La variante optimizada operó en {folds_traded_o} de {nf} folds; en el resto VAL no validó un edge "
                   f"neto de costos y el sistema se abstuvo. Obtuvo {pct(Of['cumulative_return'])} con un drawdown de "
                   f"{pct(Of['maximum_drawdown'])}.")
        abs_short_en, abs_short_es = "in most test windows", "en la mayoría de ventanas de prueba"
    madl_o, g2_o, wei_o = Oa.get("madl"), Oa.get("gmadl_2"), Oa.get("wei")
    if madl_o is not None and g2_o is not None and madl_o < 0 < g2_o:
        tail_en = (f"The directional metrics expose a tail asymmetry: MADL is slightly negative ({num(madl_o, 2)} bp) and "
                   f"WEI ({num(wei_o, 3)}) is marginally below chance, so small moves are anticipated a little better than "
                   f"random, yet GMADL₂ is positive ({num(g2_o, 2)}): the largest moves, which dominate PnL, are mostly "
                   f"mispredicted. This is exactly the tail risk GMADL₂ is designed to reveal.")
        tail_es = (f"Las métricas direccionales revelan una asimetría de cola: MADL es levemente negativo "
                   f"({num(madl_o, 2)} pb) y WEI ({num(wei_o, 3)}) queda apenas por debajo del azar, así que los "
                   f"movimientos pequeños se anticipan algo mejor que al azar; pero GMADL₂ es positivo ({num(g2_o, 2)}): "
                   f"los movimientos más grandes, que dominan el PnL, se predicen mal en su mayoría. Ese es justamente el "
                   f"riesgo de cola que GMADL₂ busca exponer.")
    else:
        tail_en = (f"Directional metrics agree: MADL {num(madl_o, 2)} bp, GMADL₂ {num(g2_o, 2)}, WEI {num(wei_o, 3)}.")
        tail_es = (f"Las métricas direccionales coinciden: MADL {num(madl_o, 2)} pb, GMADL₂ {num(g2_o, 2)}, "
                   f"WEI {num(wei_o, 3)}.")
    b_line_en = (f"for the baseline the median Sharpe is {num(mcs(b_mc, 'sharpe', '50%'))} (P5 "
                 f"{num(mcs(b_mc, 'sharpe', '5%'))}, P95 {num(mcs(b_mc, 'sharpe', '95%'))}) and "
                 f"{pct(mcp.get('baseline'), 0)} of paths end with a profit")
    b_line_es = (f"para el baseline la mediana del Sharpe es {num(mcs(b_mc, 'sharpe', '50%'))} (P5 "
                 f"{num(mcs(b_mc, 'sharpe', '5%'))}, P95 {num(mcs(b_mc, 'sharpe', '95%'))}) y el "
                 f"{pct(mcp.get('baseline'), 0)} de los caminos termina con ganancia")
    if folds_traded_o == 0:
        mc_en = (f"In the Monte Carlo over {mcb.get('tasks', '?')} test-block bootstraps, the optimized model again "
                 f"abstains on every path; {b_line_en}.")
        mc_es = (f"En el Monte Carlo sobre {mcb.get('tasks', '?')} bootstraps del bloque de prueba, el modelo optimizado "
                 f"vuelve a abstenerse en todos los caminos; {b_line_es}.")
    else:
        mc_en = (f"In the Monte Carlo over test-block bootstraps the optimized model has a median Sharpe of "
                 f"{num(mcs(o_mc, 'sharpe', '50%'))} (P5 {num(mcs(o_mc, 'sharpe', '5%'))}, P95 "
                 f"{num(mcs(o_mc, 'sharpe', '95%'))}); {b_line_en}.")
        mc_es = (f"En el Monte Carlo sobre bootstraps del bloque de prueba, el modelo optimizado tiene una mediana de "
                 f"Sharpe de {num(mcs(o_mc, 'sharpe', '50%'))} (P5 {num(mcs(o_mc, 'sharpe', '5%'))}, P95 "
                 f"{num(mcs(o_mc, 'sharpe', '95%'))}); {b_line_es}.")
    years = f"{str(dq['start'])[:10]} – {str(dq['end'])[:10]}"

    blocks: list = [
        ("title", tr("Calibrated Meta-Labeling for EUR/USD on a Segmented Enterprise Network: Parallel Walk-Forward "
                     "Validation, Distributed Feature Engineering and Interactive Analytics",
                     "Meta-etiquetado calibrado para EUR/USD sobre una red empresarial segmentada: validación "
                     "walk-forward paralela, ingeniería de variables distribuida y analítica interactiva")),
        ("authors", AUTHORS),
        ("abstract", tr(
            f"Retail foreign-exchange traders face noisy prices, transaction costs and weak risk discipline. We present an "
            f"end-to-end data analytics system for EUR/USD that integrates (i) a segmented enterprise network designed in "
            f"Cisco Packet Tracer with VLSM over 172.16.0.0/23 and OSPF area 0 across four routers, (ii) parallel "
            f"(multiprocessing) and distributed (Apache Spark) processing of {sc.get('rows', 0):,} bootstrap records "
            f"({sc.get('size_mb', 0)} MB), and (iii) interactive dashboards with strategic KPIs. A meta-labeling classifier "
            f"over a triple-barrier target (1.5:1 ATR) is upgraded to an out-of-fold weighted ensemble with a monotone cubic "
            f"B-spline calibrator, and evaluated with a {nf}-fold embargoed walk-forward protocol and contiguous, cost-aware "
            f"backtests. Calibration lowers the out-of-sample Brier score from {num(Oa['brier_raw'], 3)} to "
            f"{num(Oa['brier_score'], 3)}, but discrimination remains close to the base rate (reference "
            f"{num(O['brier_reference'], 3)}), so the validated abstention rule keeps the optimized system out of the "
            f"market {abs_short_en} (return {pct(Of['cumulative_return'])}, versus {pct(Bf['cumulative_return'])} for the "
            f"baseline). "
            f"Parallel walk-forward attains a {num(wfb.get('S'))}x speedup on {wfb.get('n', '?')} workers. The system "
            f"supports SDG 9 through efficient, resilient infrastructure and SDG 8.10 through risk-aware financial analytics.",
            f"Los operadores minoristas de divisas enfrentan precios ruidosos, costos de transacción y una gestión de riesgo "
            f"débil. Se presenta un sistema de analítica de datos de extremo a extremo para EUR/USD que integra (i) una red "
            f"empresarial segmentada diseñada en Cisco Packet Tracer con VLSM sobre 172.16.0.0/23 y OSPF área 0 entre cuatro "
            f"routers, (ii) procesamiento paralelo (multiprocessing) y distribuido (Apache Spark) de {sc.get('rows', 0):,} "
            f"registros bootstrap ({sc.get('size_mb', 0)} MB) y (iii) dashboards interactivos con KPIs estratégicos. Un "
            f"meta-clasificador sobre un objetivo de triple barrera (1.5:1 ATR) se eleva a un ensamble con pesos fuera de "
            f"pliegue y un calibrador B-spline cúbico monótono, y se evalúa con walk-forward de {nf} folds con embargo y "
            f"backtests contiguos con costos. La calibración reduce el Brier fuera de muestra de {num(Oa['brier_raw'], 3)} a "
            f"{num(Oa['brier_score'], 3)}, pero la discriminación queda cerca de la tasa base (referencia "
            f"{num(O['brier_reference'], 3)}); por ello la regla de abstención validada mantiene al sistema optimizado fuera "
            f"del mercado {abs_short_es} (retorno {pct(Of['cumulative_return'])} frente a "
            f"{pct(Bf['cumulative_return'])} del baseline). El walk-forward paralelo alcanza un speedup de "
            f"{num(wfb.get('S'))}x con {wfb.get('n', '?')} workers. El sistema aporta al ODS 9 y al ODS 8.10.")),
        ("keywords", tr("network infrastructure, VLSM, OSPF, parallel computing, Apache Spark, probability calibration, "
                        "meta-labeling, data visualization, sustainable development",
                        "infraestructura de red, VLSM, OSPF, computación paralela, Apache Spark, calibración "
                        "probabilística, meta-etiquetado, visualización de datos, desarrollo sostenible")),
    ]

    # I. Introduction ------------------------------------------------------
    blocks += [
        ("h1", tr("Introduction", "Introducción")),
        ("p", tr(
            "The foreign-exchange market is the largest financial market in the world, with an average daily turnover "
            "of about USD 7.5 trillion in 2022, and EUR/USD is its most traded pair [19]. Digital platforms have lowered "
            "the barrier to entry for retail participants, but not the difficulty: European regulators reported that "
            "between 74% and 89% of retail accounts lose money when trading leveraged contracts for difference [20]. "
            "A preliminary survey and focus group with retail traders in Tunja (Colombia), carried out by the author, "
            "found reliance on isolated indicator signals and informal risk management.",
            "El mercado de divisas es el mayor mercado financiero del mundo, con un volumen diario promedio cercano a "
            "USD 7,5 billones en 2022, y EUR/USD es su par más negociado [19]. Las plataformas digitales redujeron la "
            "barrera de entrada para el inversionista minorista, pero no la dificultad: los reguladores europeos "
            "reportaron que entre el 74% y el 89% de las cuentas minoristas pierden dinero al operar contratos por "
            "diferencia apalancados [20]. Un estudio exploratorio previo del autor con operadores de Tunja (Colombia) "
            "encontró dependencia de señales aisladas y una gestión de riesgo informal.")),
        ("p", tr(
            "This project frames the problem within SDG 9 (resilient infrastructure, innovation and efficient use of "
            "computing resources) and SDG 8.10 (strengthening access to financial services with adequate safeguards) "
            "[22]. Rather than promising profits, the system turns a trading hypothesis into an auditable pipeline: "
            "data are acquired over a segmented network, processed in parallel and distributed engines with measured "
            "efficiency, and communicated through dashboards that report out-of-sample evidence, including the "
            "decision to abstain.",
            "El proyecto se enmarca en el ODS 9 (infraestructura resiliente, innovación y uso eficiente de los "
            "recursos de cómputo) y el ODS 8.10 (acceso a servicios financieros con salvaguardas adecuadas) [22]. En "
            "lugar de prometer rentabilidad, el sistema convierte una hipótesis de trading en un pipeline auditable: los "
            "datos se adquieren sobre una red segmentada, se procesan con motores paralelos y distribuidos de "
            "eficiencia medida, y se comunican mediante dashboards que reportan evidencia fuera de muestra, incluida la "
            "decisión de abstenerse.")),
    ]

    # II. Problem statement -------------------------------------------------
    blocks += [
        ("h1", tr("Problem Statement", "Planteamiento del problema")),
        ("p", tr(
            f"Given {dq['rows']:,} hourly EUR/USD bars ({years}) exported from MetaTrader 5, decide at each primary "
            f"trend-following event whether to take the trade, so that the decision (a) uses only information available "
            f"at the bar close, (b) yields calibrated probabilities, (c) remains profitable after spread (0.8 pip) and "
            f"commission, and (d) can be recomputed quickly enough to support periodic re-training. A previous version of "
            f"the pipeline (rf_v001) reported a Sharpe ratio of 3.32 on 920 test events. Our audit found two simulation "
            f"defects that inflate that figure: the backtest iterated only over event rows, so entries and exits jumped "
            f"between non-consecutive bars, and the Sharpe ratio was annualized with M15 periods (96×252) on H1 data, "
            f"which overstates it by a factor of two. Measuring the edge correctly is therefore part of the problem.",
            f"Dadas {dq['rows']:,} velas horarias de EUR/USD ({years}) exportadas desde MetaTrader 5, se debe decidir en "
            f"cada evento primario de seguimiento de tendencia si se toma la operación, de modo que la decisión (a) use "
            f"solo información disponible al cierre de la vela, (b) produzca probabilidades calibradas, (c) sea rentable "
            f"después de spread (0,8 pips) y comisión, y (d) pueda recalcularse con rapidez para reentrenamientos "
            f"periódicos. Una versión previa del pipeline (rf_v001) reportó un Sharpe de 3,32 sobre 920 eventos de prueba. "
            f"La auditoría encontró dos defectos de simulación que inflan esa cifra: el backtest recorría solo las "
            f"filas-evento, de modo que entradas y salidas saltaban entre velas no consecutivas, y el Sharpe se "
            f"anualizaba con periodos M15 (96×252) sobre datos H1, lo que lo sobreestima por un factor de dos. Medir el "
            f"edge correctamente es, por tanto, parte del problema.")),
    ]

    # III. Related work ------------------------------------------------------
    blocks += [
        ("h1", tr("Related Work", "Trabajos relacionados")),
        ("p", tr(
            "López de Prado [1] introduced triple-barrier labeling, meta-labeling, sample uniqueness weights and purged, "
            "embargoed cross-validation for financial machine learning. Tree ensembles such as random forests [2], "
            "extremely randomized trees [3] and gradient boosting [4] are standard non-linear learners for tabular "
            "features, but their scores are poorly calibrated [6]. Platt scaling and isotonic regression are the usual "
            "remedies; penalized B-splines [7] offer a smooth middle ground. Probability quality is measured with the "
            "Brier score [5]. For trading, directional losses such as MADL [8] and GMADL [9] weight errors by the "
            "magnitude of the realized return, and the probabilistic and deflated Sharpe ratios [10], [11] correct for "
            "non-normality and multiple testing. On the systems side, Spark [13] is the reference engine for distributed "
            "data processing, and Amdahl's law [14] and the Karp–Flatt metric [15] are used to interpret parallel "
            "performance. Student projects usually treat these strands separately; the gap addressed here is their "
            "integration into one reproducible system whose network, compute and analytics layers are designed and "
            "measured together.",
            "López de Prado [1] introdujo el etiquetado de triple barrera, el meta-etiquetado, los pesos por unicidad y la "
            "validación cruzada purgada con embargo para el aprendizaje automático financiero. Los ensambles de árboles, "
            "como random forests [2], árboles extremadamente aleatorizados [3] y gradient boosting [4], son aprendices no "
            "lineales estándar para datos tabulares, pero sus puntajes están mal calibrados [6]. El escalamiento de Platt "
            "y la regresión isotónica son los remedios habituales; los B-splines penalizados [7] ofrecen un punto medio "
            "suave. La calidad probabilística se mide con el puntaje de Brier [5]. En trading, pérdidas direccionales como "
            "MADL [8] y GMADL [9] ponderan el error por la magnitud del retorno realizado, y los Sharpe probabilístico y "
            "deflactado [10], [11] corrigen la no normalidad y las pruebas múltiples. En sistemas, Spark [13] es el motor "
            "de referencia para procesamiento distribuido, y la ley de Amdahl [14] y la métrica de Karp–Flatt [15] "
            "sirven para interpretar el rendimiento paralelo. Los proyectos académicos suelen tratar estos frentes por "
            "separado; la brecha que se aborda aquí es su integración en un único sistema reproducible, cuyas capas de "
            "red, cómputo y analítica se diseñan y miden en conjunto.")),
    ]

    # IV. Proposed system -----------------------------------------------------
    blocks += [
        ("h1", tr("Proposed System", "Sistema propuesto")),
        ("p", tr(
            "Fig. 1 shows the block diagram. Zone 1 polls MetaTrader 5 through the edge router with NAT and enforces a "
            "strict UTC bar-close rule. Zone 2 computes causal features, labels events, and runs the walk-forward, Monte "
            "Carlo and Spark workloads. Zone 3 stores a star schema that feeds Streamlit, Power BI and Tableau, plus the "
            "frozen model artifacts used for paper trading. Every run is atomic: outputs are written to a staging "
            "directory and promoted with an atomic rename only if all nine stages succeed.",
            "La Fig. 1 muestra el diagrama de bloques. La Zona 1 consulta MetaTrader 5 a través del router de borde con "
            "NAT y aplica una regla estricta de cierre de vela en UTC. La Zona 2 calcula variables causales, etiqueta "
            "eventos y ejecuta las cargas walk-forward, Monte Carlo y Spark. La Zona 3 almacena un modelo estrella que "
            "alimenta Streamlit, Power BI y Tableau, además de los artefactos congelados del modelo usados en paper "
            "trading. Cada corrida es atómica: las salidas se escriben en un directorio staging y se promueven con un "
            "renombrado atómico solo si las nueve etapas terminan.")),
        ("fig", str(fig / f"sys_architecture_{lang}.png"), tr(
            "End-to-end architecture mapped onto the three network zones.",
            "Arquitectura de extremo a extremo sobre las tres zonas de red."), "fig:arch", True),
    ]

    # V. Network ----------------------------------------------------------------
    blocks += [
        ("h1", tr("Network Infrastructure", "Infraestructura de red")),
        ("p", tr(
            "The topology (Fig. 2) uses four Cisco 2911 routers and three 2960 switches. R1, R2 and R3 form a triangle: "
            "two GigE links carry the main path (OSPF cost 10 with a 10 Gb/s reference bandwidth) and a serial link "
            "(cost 6476) between R1 and R3 is a backup that takes over automatically when a GigE link fails. R4 is the "
            "edge router; it performs NAT overload towards the simulated broker network (198.51.100.0/29) and injects a "
            "default route into OSPF. R2 and R3 use 802.1Q router-on-a-stick to serve the processing, management, "
            "storage, visualization and analyst VLANs. OSPF adjacencies use MD5 authentication, LAN interfaces are "
            "passive, R3 provides DHCP to analysts, and an extended ACL lets analysts reach only the dashboard services "
            "(HTTP/HTTPS/8501/8000), never the database or the cluster. An EIGRP (AS 100) configuration is supplied for "
            "comparison [16], [17].",
            "La topología (Fig. 2) usa cuatro routers Cisco 2911 y tres switches 2960. R1, R2 y R3 forman un triángulo: "
            "dos enlaces GigE llevan la ruta principal (costo OSPF 10 con ancho de banda de referencia de 10 Gb/s) y un "
            "enlace serial R1–R3 (costo 6476) actúa como respaldo y entra en servicio automáticamente si falla un enlace "
            "GigE. R4 es el router de borde: aplica NAT overload hacia la red simulada del broker (198.51.100.0/29) e "
            "inyecta la ruta por defecto en OSPF. R2 y R3 usan router-on-a-stick 802.1Q para las VLAN de procesamiento, "
            "gestión, almacenamiento, visualización y analistas. Las adyacencias OSPF usan autenticación MD5, las "
            "interfaces LAN son pasivas, R3 entrega DHCP a los analistas y una ACL extendida solo les permite llegar a "
            "los servicios de dashboards (HTTP/HTTPS/8501/8000), nunca a la base de datos ni al clúster. Se incluye una "
            "configuración EIGRP (AS 100) para comparar [16], [17].")),
        ("fig", str(fig / f"net_topology_{lang}.png"), tr(
            "Enterprise topology: OSPF triangle with serial backup and NAT edge.",
            "Topología empresarial: triángulo OSPF con respaldo serial y borde NAT."), "fig:net", True),
        ("p", tr(
            "Table I lists the VLSM plan over the private block 172.16.0.0/23 [18]. Segments are allocated from the "
            "largest to the smallest, each with the minimum prefix such that $2^{32-p}-2 \\ge$ hosts. The plan uses 280 of "
            "512 addresses (54.7%), and the rest is reserved for growth. A Python module generates the tables and the IOS "
            "configurations from a single source and unit tests check that no subnets overlap, that every prefix is "
            "minimal, and that every connected network is advertised in OSPF.",
            "La Tabla I presenta el plan VLSM sobre el bloque privado 172.16.0.0/23 [18]. Los segmentos se asignan de "
            "mayor a menor, cada uno con el prefijo mínimo tal que $2^{32-p}-2 \\ge$ hosts. Se usan 280 de 512 "
            "direcciones (54,7%) y el resto queda reservado para crecimiento. Un módulo de Python genera las tablas y las "
            "configuraciones IOS desde una única fuente, y pruebas unitarias verifican que no haya solapamientos, que cada "
            "prefijo sea mínimo y que toda red conectada quede anunciada en OSPF.")),
        ("table", tr("VLSM addressing plan (172.16.0.0/23)", "Plan de direccionamiento VLSM (172.16.0.0/23)"),
         [tr("Segment", "Segmento"), "VLAN", "Hosts", tr("Network", "Red"), "Gateway", tr("Router/If", "Router/Int.")],
         vlsm_rows(), "tab:vlsm", True),
    ]

    # VI. Parallel & distributed -------------------------------------------------
    blocks += [
        ("h1", tr("Parallel and Distributed Processing", "Procesamiento paralelo y distribuido")),
        ("h2", tr("Multiprocessing", "Multiprocesamiento")),
        ("p", tr(
            "A fault-tolerant executor built on ProcessPoolExecutor (spawn context) runs four CPU-bound workloads: "
            f"(1) the {nf}-fold walk-forward for both model variants ({wfb.get('tasks', '?')} tasks, longest-processing-"
            f"time-first ordering); (2) Monte Carlo evaluation of the frozen model on {mcb.get('tasks', '?')} bootstrap "
            f"paths; (3) feature engineering over {feb.get('tasks', '?')} scenario paths; and (4) triple-barrier labeling "
            f"by domain decomposition, where each chunk carries a halo of $H+1$ bars so that labels are bit-identical to "
            f"the serial kernel. Large shared inputs are loaded once per worker through an initializer, workers pin BLAS "
            f"and OpenMP threads to one to avoid oversubscription, failed tasks are retried, and a broken pool falls "
            f"back to serial execution. Serial and parallel outputs were compared on every run: "
            f"{', '.join(f'{k}={v}' for k, v in eq.items())}.",
            "Un ejecutor tolerante a fallos sobre ProcessPoolExecutor (contexto spawn) ejecuta cuatro cargas intensivas "
            f"en CPU: (1) el walk-forward de {nf} folds para ambas variantes ({wfb.get('tasks', '?')} tareas, con las "
            f"tareas más largas primero); (2) la evaluación Monte Carlo del modelo congelado sobre "
            f"{mcb.get('tasks', '?')} caminos bootstrap; (3) la ingeniería de variables sobre {feb.get('tasks', '?')} "
            f"caminos de escenarios; y (4) el etiquetado de triple barrera por descomposición de dominio, donde cada bloque "
            f"lleva un halo de $H+1$ velas para que las etiquetas sean idénticas bit a bit a las del kernel serial. Los "
            f"insumos compartidos grandes se cargan una vez por worker mediante un initializer, los workers fijan los "
            f"hilos BLAS/OpenMP en uno para evitar sobre-suscripción, las tareas fallidas se reintentan y un pool roto "
            f"pasa a ejecución serial. En cada corrida se comparan las salidas serial y paralela: "
            f"{', '.join(f'{k}={v}' for k, v in eq.items())}.")),
        ("h2", "Apache Spark"),
        ("p", tr(
            f"A stationary block bootstrap that preserves the hour of day [12] expands the real series into "
            f"{sc.get('paths', '?')} paths ({sc.get('rows', 0):,} rows, {sc.get('size_mb', 0)} MB). The Spark job [13] "
            f"reads the CSV with an explicit schema and uses only the native JVM DataFrame API: window functions "
            f"partitioned by path compute log-returns, true range, ATR, realized volatility, moving averages, z-scores, "
            f"RSI and Bollinger width, and $H$ lead() columns evaluate the triple barrier without loops. On the real path "
            f"the Spark labels match the NumPy kernel exactly. The job labeled {sp.get('labeled_events', 0):,} events; "
            f"the take-profit rate is {pct(sp.get('tp_rate_real'))} on the real path and "
            f"{pct(sp.get('tp_rate_bootstrap_mean'))} ± {pct(sp.get('tp_rate_bootstrap_std'))} across bootstrap paths.",
            f"Un bootstrap estacionario por bloques que conserva la hora del día [12] expande la serie real a "
            f"{sc.get('paths', '?')} caminos ({sc.get('rows', 0):,} filas, {sc.get('size_mb', 0)} MB). El job de Spark "
            f"[13] lee el CSV con un esquema explícito y usa solo la API DataFrame nativa de la JVM: funciones de ventana "
            f"particionadas por camino calculan log-retornos, true range, ATR, volatilidad realizada, medias móviles, "
            f"z-scores, RSI y ancho de Bollinger, y $H$ columnas lead() evalúan la triple barrera sin bucles. Sobre el "
            f"camino real, las etiquetas de Spark coinciden exactamente con las del kernel NumPy. El job etiquetó "
            f"{sp.get('labeled_events', 0):,} eventos; la tasa de take-profit es {pct(sp.get('tp_rate_real'))} en el "
            f"camino real y {pct(sp.get('tp_rate_bootstrap_mean'))} ± {pct(sp.get('tp_rate_bootstrap_std'))} entre "
            f"caminos bootstrap.")),
        ("h2", tr("Performance", "Rendimiento")),
        ("p", tr(
            "Strong scaling is reported as speedup $S_n=T_1/T_n$, efficiency $E_n=S_n/n$ and the Karp–Flatt serial "
            "fraction $e_n=(1/S_n-1/n)/(1-1/n)$ [15]; an Amdahl fit [14] gives the asymptotic bound. To keep the "
            "comparison fair, $T_1$ is measured in a fresh single-worker pool, under the same conditions as $T_n$ "
            f"(Table II, Fig. 3). The walk-forward reaches $S={num(wfb.get('S'))}$ with {wfb.get('n', '?')} workers "
            f"($E={num(wfb.get('E'))}$). Its scaling is limited by the duration of the longest fold, the classic "
            f"granularity problem. Monte Carlo reaches $S={num(mcb.get('S'))}$. Labeling, a fine-grained workload "
            f"($T_1$={num(tbb.get('T1'), 1)} s), is dominated by process start-up and serialization; that is the "
            f"textbook case where parallelism does not pay off. Spark reaches $S={num(spb.get('S'))}$ from local[1] to "
            f"local[{spb.get('n', '?')}].",
            "El escalamiento fuerte se reporta con el speedup $S_n=T_1/T_n$, la eficiencia $E_n=S_n/n$ y la fracción serial "
            "de Karp–Flatt $e_n=(1/S_n-1/n)/(1-1/n)$ [15]; un ajuste de Amdahl [14] da la cota asintótica. Para que la "
            "comparación sea justa, $T_1$ se mide en un pool nuevo de un solo worker, en las mismas condiciones que $T_n$ "
            f"(Tabla II, Fig. 3). El walk-forward alcanza $S={num(wfb.get('S'))}$ con {wfb.get('n', '?')} workers "
            f"($E={num(wfb.get('E'))}$); su escalamiento lo limita la duración del fold más largo, el problema clásico de "
            f"granularidad. Monte Carlo alcanza $S={num(mcb.get('S'))}$. El etiquetado, una carga de grano fino "
            f"($T_1$={num(tbb.get('T1'), 1)} s), queda dominado por el arranque de procesos y la serialización: es el caso "
            f"de libro en que el paralelismo no compensa. Spark alcanza $S={num(spb.get('S'))}$ de local[1] a "
            f"local[{spb.get('n', '?')}].")),
        ("table", tr("Strong-scaling results (best $n$)", "Resultados de escalamiento fuerte (mejor $n$)"),
         [tr("Workload", "Carga"), tr("Tasks", "Tareas"), "$T_1$ (s)", "$T_n$ (s)", "$S_n$", "$E_n$", "$e_{KF}$", "$f_{Amdahl}$"],
         prow, "tab:perf", True),
        ("fig", str(fig / f"res_03_speedup_efficiency{sfx}.png"), tr(
            "Speedup and efficiency versus workers.", "Speedup y eficiencia según el número de workers."), "fig:speedup"),
    ]

    # VII. Visualization ---------------------------------------------------------
    blocks += [
        ("h1", tr("Data Visualization and Dashboards", "Visualización de datos y dashboards")),
        ("p", tr(
            "The EDA produces nine Matplotlib/Seaborn figures: price and rolling volatility, return distribution with Q-Q "
            "plot, hourly range boxplots by session, clustered Spearman correlation heatmap, pairplot and violin plots "
            "of the selected features by label, ACF of returns and absolute returns, a day×hour heatmap and the "
            "quarterly label base rate. They show fat tails, no linear autocorrelation in returns but long memory in "
            "volatility, and strong intraday seasonality that peaks in the London–New York overlap (Fig. 4).",
            "El EDA genera nueve figuras con Matplotlib/Seaborn: precio y volatilidad móvil, distribución de retornos con "
            "gráfico Q-Q, boxplots del rango horario por sesión, mapa de calor de correlación de Spearman con clustering, "
            "pairplot y gráficos de violín de las variables seleccionadas por etiqueta, ACF de retornos y de retornos "
            "absolutos, un mapa de calor día×hora y la tasa base trimestral de la etiqueta. Muestran colas pesadas, "
            "ausencia de autocorrelación lineal en los retornos pero memoria larga en la volatilidad, y una "
            "estacionalidad intradía marcada que alcanza su máximo en el solape Londres–Nueva York (Fig. 4).")),
        ("fig", str(fig / f"eda_03_hourly_range_boxplot{sfx}.png"), tr(
            "Range per hourly bar by UTC hour and trading session.",
            "Rango por vela según hora UTC y sesión de mercado."), "fig:eda"),
        ("p", tr(
            "The Streamlit dashboard and its Power BI/Tableau counterparts read the same star schema (nine tables). "
            "They show three strategic KPIs (cumulative return, profit factor, maximum drawdown) plus trades, hit rate, "
            "global Sharpe and Brier with its base-rate reference, across ten visualizations: equity and underwater "
            "curves, a year→month→session sunburst, a monthly return heatmap, PnL by session and volatility regime, "
            "return distribution by exit type, reliability diagram, fold metrics, Monte Carlo distributions, "
            "speedup/efficiency, and the network topology with its VLSM table. Interactivity includes a temporal range "
            "selector, cross-filters by regime, session and direction, drill-down in the sunburst, and click-to-filter "
            "on the monthly heatmap. The narrative follows three questions: does it work out of sample, why, and at what "
            "computational cost.",
            "El dashboard de Streamlit y sus equivalentes en Power BI/Tableau leen el mismo modelo estrella (nueve "
            "tablas). Muestran tres KPIs estratégicos (retorno acumulado, profit factor, drawdown máximo), además de "
            "operaciones, tasa de acierto, Sharpe global y Brier frente a su referencia de tasa base, en diez "
            "visualizaciones: curvas de capital y underwater, sunburst año→mes→sesión, mapa de calor de retornos "
            "mensuales, PnL por sesión y régimen de volatilidad, distribución de retornos por tipo de salida, diagrama de "
            "confiabilidad, métricas por fold, distribuciones Monte Carlo, speedup/eficiencia y la topología con su tabla "
            "VLSM. La interactividad incluye un selector de rango temporal, filtros cruzados por régimen, sesión y "
            "dirección, drill-down en el sunburst y filtrado por clic en el mapa de calor mensual. La narrativa responde "
            "tres preguntas: ¿funciona fuera de muestra?, ¿por qué? y ¿a qué costo computacional?")),
    ]

    # VIII. Methodology -------------------------------------------------------------
    blocks += [
        ("h1", tr("Methodology", "Metodología")),
        ("p", tr(
            f"The work follows CRISP-DM. Features come from four families (trend, volatility, momentum, flow) plus H4/D1 "
            f"context computed on closed macro bars. A primary rule proposes a side when slope, momentum, trend strength, "
            f"volatility regime and a CUSUM-style activity filter agree with the 200-bar trend. This produced "
            f"{ds['events']:,} events with a take-profit base rate of {pct(ds['positive_rate'])}. Each event is labeled 1 "
            f"if the 1.5 ATR take-profit is hit before the 1.0 ATR stop within five bars, entering at the next open; ties "
            f"inside a bar count as stops. In each fold, selection by correlation, mutual information and MDA [1], "
            f"variance auditing, hyper-parameter search and ensemble weighting use TRAIN only. Calibration and the "
            f"financial threshold use VAL only, and TEST is used once. A gap of five events separates the three blocks.",
            f"El trabajo sigue CRISP-DM. Las variables provienen de cuatro familias (tendencia, volatilidad, momentum y "
            f"flujo) más contexto H4/D1 calculado sobre velas macro cerradas. Una regla primaria propone un lado cuando la "
            f"pendiente, el momentum, la fuerza de tendencia, el régimen de volatilidad y un filtro de actividad tipo "
            f"CUSUM coinciden con la tendencia de 200 velas. Esto produjo {ds['events']:,} eventos con una tasa base de "
            f"take-profit de {pct(ds['positive_rate'])}. Cada evento se etiqueta 1 si el take-profit de 1,5 ATR se "
            f"alcanza antes que el stop de 1,0 ATR dentro de cinco velas, con entrada en el open siguiente; los empates "
            f"dentro de una vela cuentan como stop. En cada fold, la selección por correlación, información mutua y MDA "
            f"[1], la auditoría de varianza, la búsqueda de hiperparámetros y la ponderación del ensamble usan solo TRAIN. "
            f"La calibración y el umbral financiero usan solo VAL, y TEST se usa una sola vez. Un gap de cinco eventos "
            f"separa los tres bloques.")),
        ("p", tr(
            "The optimized model combines RF, ExtraTrees, histogram gradient boosting and LightGBM. Their convex weights "
            "minimize the out-of-fold log-loss of an inner expanding walk-forward. The calibrator maps logit scores "
            "through a cubic B-spline basis with knots at quantiles and an L2-penalized logistic link. The number of "
            "knots and $C$ are chosen by blocked cross-validated Brier score, with Platt scaling as a competing "
            "candidate, and the curve is then projected onto non-decreasing functions with PAV. Because the projection "
            "is monotone, signal ranking does not change; only the scale is corrected. The threshold is the VAL "
            "percentile (P70–P95) that maximizes a profit-factor utility with at least 20 trades and PF ≥ 1.25 after "
            "costs. If no candidate qualifies, the fold abstains.",
            "El modelo optimizado combina RF, ExtraTrees, gradient boosting por histogramas y LightGBM. Sus pesos "
            "convexos minimizan la log-loss fuera de pliegue de un walk-forward interno expansivo. El calibrador "
            "transforma los puntajes logit con una base B-spline cúbica con nudos en cuantiles y un enlace logístico "
            "penalizado L2. El número de nudos y $C$ se eligen por Brier con validación cruzada por bloques, con Platt "
            "como candidato rival, y la curva se proyecta luego sobre funciones no decrecientes mediante PAV. Como la "
            "proyección es monótona, el ranking de señales no cambia; solo se corrige la escala. El umbral es el "
            "percentil de VAL (P70–P95) que maximiza una utilidad basada en profit factor con al menos 20 operaciones y "
            "PF ≥ 1,25 neto de costos. Si ningún candidato califica, el fold se abstiene.")),
        ("p", tr("Directional and probabilistic quality are measured with (in basis points, with forecast "
                 "$\\hat{R}_i=s_i(p_i-p_{be})$, $p_{be}=0.4$):",
                 "La calidad direccional y probabilística se mide con (en puntos básicos, con pronóstico "
                 "$\\hat{R}_i=s_i(p_i-p_{be})$, $p_{be}=0,4$):")),
        ("eq", r"\mathrm{MADL}=\frac{1}{N}\sum_i -\operatorname{sign}(R_i\hat{R}_i)\,|R_i|",
         "MADL = (1/N) Σ −sign(R·R̂)·|R|"),
        ("eq", r"\mathrm{GMADL}_b=\frac{1}{N}\sum_i -\Big(\sigma(aR_i\hat{R}_i)-\tfrac12\Big)|R_i|^{b}",
         "GMADL_b = (1/N) Σ −(σ(a·R·R̂) − 1/2)·|R|^b"),
        ("eq", r"\mathrm{WEI}=\frac{\sum_i |R_i|\,\mathbb{1}[\operatorname{sign}R_i\neq\operatorname{sign}\hat{R}_i]}{\sum_i|R_i|}",
         "WEI = Σ|R|·1[sign R ≠ sign R̂] / Σ|R|"),
        ("p", tr(
            "with $b=2$ (GMADL₂) to emphasize tail moves. WEI is this project's operational definition of a "
            "magnitude-weighted directional error (0.5 corresponds to chance). We also report the Brier score, ECE, "
            "PSR/DSR [10], [11], Sortino, Calmar and trade CVaR at 95%.",
            "con $b=2$ (GMADL₂) para enfatizar los movimientos de cola. WEI es la definición operativa de este proyecto "
            "para un error direccional ponderado por magnitud (0,5 equivale al azar). También se reportan el Brier, ECE, "
            "PSR/DSR [10], [11], Sortino, Calmar y el CVaR al 95% por operación.")),
    ]

    # IX. Results -------------------------------------------------------------------
    res_rows = [
        [tr("Cumulative return", "Retorno acumulado"), pct(Bf["cumulative_return"]), pct(Of["cumulative_return"])],
        [tr("Sharpe (annualized, H1)", "Sharpe (anualizado, H1)"), num(Bf["sharpe_ratio"]), num(Of["sharpe_ratio"])],
        [tr("Max drawdown", "Drawdown máximo"), pct(Bf["maximum_drawdown"]), pct(Of["maximum_drawdown"])],
        ["Profit factor", num(Bf["profit_factor"]), num(Of["profit_factor"])],
        [tr("Trades", "Operaciones"), int(Bf["number_of_trades"]), int(Of["number_of_trades"])],
        [tr("Win rate", "Tasa de acierto"), pct(Bf["win_rate"], 1), pct(Of["win_rate"], 1)],
        [tr("Brier raw → calibrated", "Brier bruto → calibrado"),
         f"{num(Ba['brier_raw'], 4)} → {num(Ba['brier_score'], 4)}", f"{num(Oa['brier_raw'], 4)} → {num(Oa['brier_score'], 4)}"],
        [tr("Brier reference (base rate)", "Brier referencia (tasa base)"), num(B["brier_reference"], 4), num(O["brier_reference"], 4)],
        ["ECE raw → calibrated" if E else "ECE bruto → calibrado",
         f"{num(Ba['ece_raw'], 3)} → {num(Ba['ece'], 3)}", f"{num(Oa['ece_raw'], 3)} → {num(Oa['ece'], 3)}"],
        ["MADL (bp)", num(Ba.get("madl"), 3), num(Oa.get("madl"), 3)],
        ["GMADL₂", num(Ba.get("gmadl_2"), 3), num(Oa.get("gmadl_2"), 3)],
        ["WEI", num(Ba.get("wei"), 3), num(Oa.get("wei"), 3)],
        ["PSR (SR>0)", num(Ba.get("psr_vs_0"), 3), num(Oa.get("psr_vs_0"), 3)],
        [tr("Folds with positive return", "Folds con retorno positivo"), f"{B['folds_positive']}/{nf}", f"{O['folds_positive']}/{nf}"],
    ]
    blocks += [
        ("h1", tr("Results and Discussion", "Resultados y discusión")),
        ("p", tr(
            f"Table III summarizes the chained out-of-sample evidence over {nf} test windows. Buy-and-hold over the same "
            f"windows returned {pct(wf.get('buy_and_hold_return'))}, and taking every primary signal without the "
            f"meta-filter returned {pct(wf.get('primary_only_return_compounded'))}. The baseline (rf_v001 logic with "
            f"contiguous simulation and correct annualization) returned {pct(Bf['cumulative_return'])} with a Sharpe of "
            f"{num(Bf['sharpe_ratio'])}, a drawdown of {pct(Bf['maximum_drawdown'])} and a profit factor of "
            f"{num(Bf['profit_factor'])} over {int(Bf['number_of_trades'])} trades. The earlier claim of Sharpe 3.32 is "
            f"therefore not reproduced under a rigorous protocol. {abst_en}",
            f"La Tabla III resume la evidencia fuera de muestra encadenada sobre {nf} ventanas de prueba. Comprar y "
            f"mantener en las mismas ventanas rindió {pct(wf.get('buy_and_hold_return'))}, y tomar todas las señales "
            f"primarias sin meta-filtro rindió {pct(wf.get('primary_only_return_compounded'))}. El baseline (lógica "
            f"rf_v001 con simulación contigua y anualización correcta) obtuvo {pct(Bf['cumulative_return'])}, con Sharpe "
            f"de {num(Bf['sharpe_ratio'])}, drawdown de {pct(Bf['maximum_drawdown'])} y profit factor de "
            f"{num(Bf['profit_factor'])} en {int(Bf['number_of_trades'])} operaciones. Por lo tanto, el Sharpe de 3,32 "
            f"reportado antes no se reproduce bajo un protocolo riguroso. {abst_es}")),
        ("table", tr("Chained out-of-sample walk-forward results", "Resultados walk-forward fuera de muestra encadenados"),
         [tr("Metric", "Métrica"), "Baseline rf_v001", tr("Optimized v2", "Optimizado v2")], res_rows, "tab:res"),
        ("fig", str(fig / f"res_01_oos_equity_drawdown{sfx}.png"), tr(
            "Chained out-of-sample equity and drawdown; dotted lines mark the start of each test window.",
            "Capital y drawdown fuera de muestra encadenados; las líneas punteadas marcan el inicio de cada ventana de "
            "prueba."), "fig:equity"),
        ("p", tr(
            f"Calibration works as intended. The class-weighted ensemble's raw probabilities are biased upward (Brier "
            f"{num(Oa['brier_raw'], 3)}, ECE {num(Oa['ece_raw'], 3)}); after calibration the Brier falls to "
            f"{num(Oa['brier_score'], 4)}, {target_en}, with ECE {num(Oa['ece'], 3)} (Fig. 6). Cross-validation "
            f"chose the monotone cubic spline in {n_spline} of {len(cal)} folds and Platt scaling in the rest, which "
            f"shows the selection is data-driven rather than fixed. Nevertheless, the calibrated Brier stays close to the "
            f"base-rate reference ({num(O['brier_reference'], 4)}), so the skill score is "
            f"{num(Oa.get('brier_skill_vs_train_rate'), 3)}, and WEI ({num(Oa.get('wei'), 3)}) and MADL are close to "
            f"chance. The features carry little out-of-sample information about which hourly trend events will reach "
            f"1.5 ATR first. {tail_en} The abstention rule converts this into lower exposure rather than hidden losses. "
            f"{mc_en}",
            f"La calibración cumple su función. Las probabilidades brutas del ensamble con pesos por clase están sesgadas "
            f"al alza (Brier {num(Oa['brier_raw'], 3)}, ECE {num(Oa['ece_raw'], 3)}); tras calibrar, el Brier baja a "
            f"{num(Oa['brier_score'], 4)}, {target_es}, con ECE {num(Oa['ece'], 3)} (Fig. 6). La "
            f"validación cruzada eligió el spline cúbico monótono en {n_spline} de {len(cal)} folds y Platt en el resto, "
            f"lo que muestra que la selección depende de los datos y no es fija. Aun así, el Brier calibrado queda cerca "
            f"de la referencia de tasa base ({num(O['brier_reference'], 4)}), con un skill score de "
            f"{num(Oa.get('brier_skill_vs_train_rate'), 3)}, y tanto WEI ({num(Oa.get('wei'), 3)}) como MADL quedan "
            f"cerca del azar. Las variables aportan poca información fuera de muestra sobre qué eventos de tendencia "
            f"horaria alcanzarán primero 1,5 ATR. {tail_es} La regla de abstención convierte esa realidad en menor "
            f"exposición, no en pérdidas ocultas. {mc_es}")),
        ("fig", str(fig / f"res_02_reliability{sfx}.png"), tr(
            "Reliability diagram (raw versus calibrated) and density of calibrated probabilities.",
            "Diagrama de confiabilidad (bruta frente a calibrada) y densidad de las probabilidades calibradas."), "fig:rel"),
        ("table", tr("Per-fold out-of-sample metrics", "Métricas fuera de muestra por fold"),
         ["Fold", tr("Variant", "Variante"), tr("Test start", "Inicio test"), "Trades", tr("Return", "Retorno"),
          "Sharpe", "MDD", "Brier", "Ref."], fold_rows(run), "tab:folds", True),
    ]

    # X. Conclusions -----------------------------------------------------------------
    blocks += [
        ("h1", tr("Conclusions and Future Work", "Conclusiones y trabajo futuro")),
        ("p", tr(
            "We integrated a routed, segmented network design, measured parallel and distributed processing, calibrated "
            "machine learning and interactive analytics into one reproducible system. Three lessons stand out. First, "
            "evaluation details (contiguous simulation, correct annualization, embargoed walk-forward) can change a "
            "reported Sharpe from excellent to negative; auditing them is part of the engineering. Second, monotone "
            f"B-spline calibration reliably fixes the scale of the probabilities (best Brier {num(best_brier, 4)}) but cannot create "
            "discrimination that the features lack. Third, parallel speedup is bounded by task granularity and start-up "
            "overhead, as Amdahl and Karp–Flatt predict, so coarse-grained independent tasks (folds, Monte Carlo paths) "
            "are where parallelism pays off.",
            "Se integraron en un solo sistema reproducible el diseño de una red segmentada y enrutada, el procesamiento "
            "paralelo y distribuido con rendimiento medido, el aprendizaje automático calibrado y la analítica "
            "interactiva. Se destacan tres lecciones. Primera: los detalles de la evaluación (simulación contigua, "
            "anualización correcta, walk-forward con embargo) pueden llevar un Sharpe reportado de excelente a negativo; "
            "auditarlos es parte de la ingeniería. Segunda: la calibración B-spline monótona corrige de forma fiable la "
            f"escala de las probabilidades (mejor Brier {num(best_brier, 4)}), pero no puede crear la discriminación que les falta "
            "a las variables. Tercera: el speedup paralelo está acotado por la granularidad de las tareas y el costo de "
            "arranque, como predicen Amdahl y Karp–Flatt, de modo que el paralelismo rinde en tareas independientes de "
            "grano grueso (folds, caminos Monte Carlo).")),
        ("p", tr(
            f"The production model{'' if fm.get('trading_enabled') else ' is saved with trading disabled, because its validation window did not confirm an edge; it'} "
            f"remains available for paper trading. Future work: acquire true M15 history from MetaTrader 5 (the "
            f"configuration expects it), extend to multiple currency pairs to raise sample size, study alternative "
            f"primary rules with the same protocol, deploy the Spark job on the four-worker cluster of Zone 2, and track "
            f"energy per run to quantify the computational footprint [21].",
            f"El modelo de producción{'' if fm.get('trading_enabled') else ' se guarda con el trading desactivado, porque su ventana de validación no confirmó un edge; '}"
            f"{'queda' if fm.get('trading_enabled') else 'sigue'} disponible para paper trading. Trabajo futuro: obtener "
            f"historia M15 real desde MetaTrader 5 (la configuración la espera), ampliar a varios pares de divisas para "
            f"aumentar el tamaño muestral, estudiar reglas primarias alternativas con el mismo protocolo, desplegar el job "
            f"de Spark en el clúster de cuatro workers de la Zona 2 y medir la energía por corrida para cuantificar la "
            f"huella computacional [21].")),
        ("refs", REFS),
    ]
    return blocks


def english_figures(run: Path) -> None:
    """Re-dibuja en inglés las 4 figuras de resultados que usa el paper (desde los CSV de la corrida)."""
    from ml_trading_pipeline import eda
    from ml_trading_pipeline.data import OHLCVDataLoader
    from ml_trading_pipeline.walkforward import chain_equity

    out = run / "figures"
    data = OHLCVDataLoader.load_mt5_csv(ROOT / "data" / "raw" / "eurusd.csv")
    eda._style()
    eda.fig_hourly_boxplot(data, out, lang="en")
    folds = pd.read_csv(run / "walkforward" / "folds.csv")
    curves = {}
    for v in ("baseline", "optimized"):
        e = pd.read_csv(run / "walkforward" / f"equity_{v}.csv", index_col=0, parse_dates=True)["equity"]
        curves[f"{v} (OOS)"] = e
    bh = []
    for _, r in folds[folds["variant"] == "baseline"].iterrows():
        w = data.loc[pd.Timestamp(r["test_start"]):pd.Timestamp(r["test_end"])]["Close"]
        bh.append(pd.DataFrame({"timestamp": w.index, "equity": (w / w.iloc[0] * 10_000).to_numpy()}))
    curves["Buy & Hold"] = chain_equity(bh, 10_000.0)
    eda.fig_oos_equity(curves, folds, out, lang="en")
    eda.fig_reliability(pd.read_csv(run / "walkforward" / "predictions.csv"), out, lang="en")
    perf = run / "performance" / "scaling.csv"
    if perf.exists():
        eda.fig_speedup(pd.read_csv(perf), out, lang="en")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    args = ap.parse_args()
    summary, run = load(args.run)
    out = ROOT / "docs" / "ieee"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    english_figures(run)
    for png in (run / "figures").glob("*.png"):
        shutil.copy2(png, figs / png.name)
    for lang in ("en", "es"):
        paper_figures.system_diagram(run / "figures", lang)
        paper_figures.topology_diagram(run / "figures", lang)
        for name in (f"sys_architecture_{lang}.png", f"net_topology_{lang}.png"):
            shutil.copy2(run / "figures" / name, figs / name)
        blocks = content(summary, run, lang)
        (out / f"paper_{lang}.tex").write_text(to_latex(blocks, lang), encoding="utf-8")
        to_docx(blocks, out / f"paper_{lang}.docx", figs, lang)
        print(out / f"paper_{lang}.tex", out / f"paper_{lang}.docx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
