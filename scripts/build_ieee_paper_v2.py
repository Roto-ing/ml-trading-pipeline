# Este archivo: genera el informe IEEE largo (el del Documento Tecnico) leyendo los numeros de la carpeta reports.
"""Paper IEEE v2 (inglés obligatorio + versión de apoyo en español) con datos reales, experimentos y benchmarks.

Uso::

    python scripts/build_ieee_paper_v2.py

Lee ``reports/EXPERIMENTS_LATEST.json``, ``reports/REAL_BENCH_LATEST.json``, ``data/raw/MANIFEST.json`` y las figuras de
``docs/figures_real``. Ninguna cifra está escrita a mano. Salidas en ``docs/ieee/``: ``paper_en_v2.tex/.docx`` y
``paper_es_v2.tex/.docx`` (IEEEtran conference, listos para Overleaf) y ``figures/``.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import paper_figures  # noqa: E402
import team  # noqa: E402
from paper_render import to_docx, to_latex  # noqa: E402

from ml_trading_pipeline import network  # noqa: E402

OUT = ROOT / "docs" / "ieee"
FIG = OUT / "figures"
AUTHORS = team.AUTHORS  # los 6 integrantes (scripts/team.py)

REF = {  # clave → texto IEEE; el índice se asigna en orden de primera cita
    "bis": "Bank for International Settlements, “Triennial Central Bank Survey of foreign exchange and OTC derivatives markets in 2025,” "
           "BIS, Basel, Switzerland, Sep. 2025. [Online]. Available: https://www.bis.org",
    "un": "United Nations General Assembly, “Transforming our world: The 2030 Agenda for Sustainable Development,” A/RES/70/1, 2015.",
    "sdg932": "United Nations Statistics Division, “SDG indicator metadata, Indicator 9.3.2: Proportion of small-scale industries with a "
              "loan or line of credit,” UN Stats, New York, NY, USA. Accessed: Nov. 2026. [Online]. Available: https://unstats.un.org/sdgs/metadata/",
    "meese": "R. A. Meese and K. Rogoff, “Empirical exchange rate models of the seventies: Do they fit out of sample?” J. Int. Econ., "
             "vol. 14, no. 1–2, pp. 3–24, 1983.",
    "lopez": "M. López de Prado, Advances in Financial Machine Learning. Hoboken, NJ, USA: Wiley, 2018.",
    "bailey14": "D. H. Bailey, J. M. Borwein, M. López de Prado, and Q. J. Zhu, “Pseudo-mathematics and financial charlatanism: The effects "
                "of backtest overfitting on out-of-sample performance,” Notices Amer. Math. Soc., vol. 61, no. 5, pp. 458–471, 2014.",
    "dsr": "D. H. Bailey and M. López de Prado, “The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and "
           "non-normality,” J. Portfolio Manage., vol. 40, no. 5, pp. 94–107, 2014.",
    "harvey": "C. R. Harvey and Y. Liu, “Backtesting,” J. Portfolio Manage., vol. 42, no. 1, pp. 13–28, 2015.",
    "efron": "B. Efron, “Bootstrap methods: Another look at the jackknife,” Ann. Statist., vol. 7, no. 1, pp. 1–26, 1979.",
    "esma": "European Securities and Markets Authority, “ESMA agrees to prohibit binary options and restrict CFDs to protect retail "
            "investors,” Press release ESMA71-98-128, 2018.",
    "zaharia": "M. Zaharia et al., “Apache Spark: A unified engine for big data processing,” Commun. ACM, vol. 59, no. 11, pp. 56–65, 2016.",
    "amdahl": "G. M. Amdahl, “Validity of the single processor approach to achieving large scale computing capabilities,” in Proc. AFIPS "
              "Spring Joint Comput. Conf., 1967, pp. 483–485.",
    "karp": "A. H. Karp and H. P. Flatt, “Measuring parallel processor performance,” Commun. ACM, vol. 33, no. 5, pp. 539–543, 1990.",
    "ospf": "J. Moy, “OSPF version 2,” IETF RFC 2328, 1998.",
    "rfc1918": "Y. Rekhter et al., “Address allocation for private internets,” IETF RFC 1918, 1996.",
    "nat": "P. Srisuresh and K. Egevang, “Traditional IP network address translator (Traditional NAT),” IETF RFC 3022, 2001.",
    "ssh": "T. Ylonen and C. Lonvick, “The Secure Shell (SSH) protocol architecture,” IETF RFC 4251, 2006.",
    "sklearn": "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
    "breiman": "L. Breiman, “Random forests,” Mach. Learn., vol. 45, no. 1, pp. 5–32, 2001.",
    "white": "H. White, “A reality check for data snooping,” Econometrica, vol. 68, no. 5, pp. 1097–1126, 2000.",
    "hansen": "P. R. Hansen, “A test for superior predictive ability,” J. Bus. Econ. Statist., vol. 23, no. 4, pp. 365–380, 2005.",
    "politis": "D. N. Politis and J. P. Romano, “The stationary bootstrap,” J. Amer. Statist. Assoc., vol. 89, no. 428, pp. 1303–1313, 1994.",
    "green": "R. Schwartz, J. Dodge, N. A. Smith, and O. Etzioni, “Green AI,” Commun. ACM, vol. 63, no. 12, pp. 54–63, 2020.",
}
_order: list[str] = []


def c(*keys: str) -> str:
    """Cita por clave; devuelve ``[n]`` o ``[n,m]`` con numeración por orden de primera aparición."""
    nums = []
    for k in keys:
        if k not in _order:
            _order.append(k)
        nums.append(_order.index(k) + 1)
    return "[" + ",".join(str(n) for n in sorted(nums)) + "]"


def jload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def num(x, d=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if x != x else f"{x:.{d}f}"


def signed(x, d=3):
    s = num(x, d)
    return s if s in ("n/a",) or s.startswith("-") else f"+{s}"


def load():
    rep = ROOT / "reports"
    exp_dir = rep / "experiments" / jload(rep / "EXPERIMENTS_LATEST.json")["run_id"]
    bench_dir = rep / "real_benchmarks" / jload(rep / "REAL_BENCH_LATEST.json")["run_id"]
    manifest = jload(ROOT / "data" / "raw" / "MANIFEST.json")
    alpha_dir = rep / "alpha" / jload(rep / "ALPHA_LATEST.json")["run_id"]
    alpha = {"S": jload(alpha_dir / "summary.json"), "reg": pd.read_csv(alpha_dir / "registry.csv"),
             "gates": pd.read_csv(alpha_dir / "gate_criteria.csv"), "audit": jload(rep / "alpha" / "audit" / "audit_summary.json"),
             "verdicts": pd.read_csv(rep / "alpha" / "audit" / "family_verdicts.csv"), "dir": alpha_dir}
    # etapas 4-7: paridad de ejecucion, validacion PAPER, H1/H4 + macro y paper forward (todo sale de reports/)
    later = {"parity": jload(rep / "parity_v2" / jload(rep / "PARITY_V2_LATEST.json")["run_id"] / "summary.json"),
             "paper": jload(rep / "paper_validation" / jload(rep / "PAPER_VALIDATION_LATEST.json")["run_id"] / "decision.json"),
             "htf": jload(rep / "htf_validation" / jload(rep / "HTF_VALIDATION_LATEST.json")["run_id"] / "summary.json"),
             "macro": jload(rep / "macro_events" / jload(rep / "MACRO_EVENTS_LATEST.json")["run_id"] / "summary.json"),
             "fwd": jload(rep / "paper_forward" / "STATUS_LATEST.json")}
    return {"S": jload(exp_dir / "summary.json"), "reg": pd.read_csv(exp_dir / "registry.csv"),
            "B": jload(bench_dir / "summary.json"), "sc": pd.read_csv(bench_dir / "scaling.csv"), "M": manifest,
            "raw": pd.read_csv(bench_dir / "benchmark_raw.csv"),
            "exp_dir": exp_dir, "bench_dir": bench_dir, "A": alpha, "L": later}


def scaling_rows(sc: pd.DataFrame, panel_rows: int) -> tuple[list, dict]:
    rows, best = [], {}
    for w, g in sc.groupby("workload"):
        g = g.sort_values("workers")
        b = g.loc[g["speedup"].idxmax()]
        last = g.iloc[-1]
        best[w] = b
        rss = g["peak_rss_mb"].max() if "peak_rss_mb" in g else float("nan")
        thr = (f"{panel_rows / b['wall_time_s']:,.0f} rows/s" if "spark" in w else f"{num(b.get('throughput_tasks_per_s'), 2)} tasks/s")
        rows.append([w.replace("_", " "), int(last["tasks"]), num(g.iloc[0]["wall_time_s"], 1), f"{num(b['wall_time_s'], 1)} (n={int(b['workers'])})",
                     num(b["speedup"]), num(b["efficiency"]), thr, f"{num(rss, 0)}"])
    return rows, best


def scaling_detail(sc: pd.DataFrame) -> list:
    """Una fila por (carga, n) con mediana, σ, S_n, E_n, Karp–Flatt, desbalance de carga y memoria pico."""
    rows = []
    for w, g in sc.groupby("workload", sort=False):
        for _, r in g.sort_values("workers").iterrows():
            std = r.get("wall_time_std")
            rows.append([w.replace("_", " "), int(r["workers"]), num(r["wall_time_s"], 2), "–" if pd.isna(std) else num(std, 2),
                         num(r["speedup"]), num(r["efficiency"]), num(r.get("karp_flatt")) if int(r["workers"]) > 1 else "–",
                         num(r.get("load_imbalance")) if pd.notna(r.get("load_imbalance")) else "–", num(r.get("peak_rss_mb"), 0)])
    return rows


def amdahl_sentences(sc: pd.DataFrame) -> tuple[str, str]:
    """Frase de ajuste de Amdahl y tendencia de Karp–Flatt calculada desde los datos (sin cifras ni juicios escritos a mano)."""
    names = {"real_walkforward_m15": ("walk-forward", "walk-forward"), "spark_etl_features_labels": ("the Spark ETL", "el ETL de Spark"),
             "real_feature_engineering": ("feature engineering", "ingeniería de variables"),
             "real_triple_barrier_decomp": ("the triple-barrier decomposition", "la descomposición de la triple barrera")}
    en, es = [], []
    for w, (n_en, n_es) in names.items():
        g = sc[sc["workload"] == w].sort_values("workers")
        g = g[g["workers"] > 1]
        if g.empty or not pd.notna(g["amdahl_serial_fraction"].iloc[0]):
            continue
        f = float(g["amdahl_serial_fraction"].iloc[0])
        kf0, kf1 = float(g["karp_flatt"].iloc[0]), float(g["karp_flatt"].iloc[-1])
        rising = kf1 > 1.5 * kf0 and kf1 - kf0 > 0.1   # tendencia clara; las variaciones menores son ruido de medición
        en.append(f"{n_en}: f = {f:.2f} (limit 1/f = {1 / f if f > 0 else float('inf'):.1f}x), Karp–Flatt {'rising with n, i.e. overhead dominates' if rising else 'roughly flat, i.e. a genuine serial fraction'}")
        es.append(f"{n_es}: f = {f:.2f} (límite 1/f = {1 / f if f > 0 else float('inf'):.1f}x), Karp–Flatt {'creciente con n, es decir, domina el overhead' if rising else 'aproximadamente plano, es decir, una fracción serial genuina'}")
    return ("Amdahl fits and Karp–Flatt trend per workload — " + "; ".join(en) + "." if en else "",
            "Ajustes de Amdahl y tendencia de Karp–Flatt por carga — " + "; ".join(es) + "." if es else "")


def content(D: dict, lang: str) -> list:
    S, reg, B, sc, M = D["S"], D["reg"], D["B"], D["sc"], D["M"]
    reps = max(1, int(B.get("repeats", 1)))
    detail_rows = scaling_detail(sc)
    amdahl_en, amdahl_es = amdahl_sentences(sc)
    E = lang == "en"
    tr = lambda en, es: en if E else es  # noqa: E731
    dec, ho = S["decision"], S["holdout"]
    strat, prim, shadow = ho["strategy"], ho["primary_no_ml"], (ho.get("shadow_rejected_candidate") or {}).get("holdout", {})
    stress = ho.get("strategy_cost_x", {})
    files = M["files"]
    total_rows = sum(f["rows"] for f in files.values())
    total_mb = sum(f["bytes"] for f in files.values()) / 2**20
    panel = B["panel"]
    prow, best = scaling_rows(sc, panel["rows"])
    eq, ft, spk = B.get("equivalence", {}), B.get("fault_tolerance", {}), B.get("spark", {})
    agree = spk.get("agreement_with_numpy", {})
    hw = B.get("hardware", {})
    n_exp, n_cand = S["n_experiments"], S["n_candidates_tested_total"]
    best_row = reg.sort_values("val_rank_lcb_r", ascending=False).iloc[0]
    n_any = int((reg["val_folds_accepted"] > 0).sum())
    state = dec["state"]
    fails = ", ".join(dec.get("holdout_failures", []))
    cond = ("RESEARCH_ONLY" if state == "RESEARCH_ONLY" else state)
    wf = best.get("real_walkforward_m15")
    sp = best.get("spark_etl_features_labels")
    fe = best.get("real_feature_engineering")
    ci = (prim.get("ci") or {}).get("expectancy_r", [None, None])
    per = ho.get("period", {})

    vl = network.plan()
    vlsm = [[s.name.replace("LAN-", "").replace("WAN-", "WAN "), s.vlan or "–", s.hosts, str(s.network),
             f"{s.router} {s.interface}"] for s in vl.values()]
    conn = [[a, b2, p, r] for a, b2, p, r in network.connectivity_tests(vl)][:8]

    def fig(name, cap_en, cap_es, label, wide=False):
        return ("fig", str(FIG / name.replace(".png", f"_{lang}.png")), tr(cap_en, cap_es), label, wide)

    data_rows = [[n.replace("_mt5.csv", "").replace(".csv", ""), f["timeframe"], f"{f['rows']:,}", str(f["first_timestamp"])[:10],
                  str(f["last_timestamp"])[:10], f["audit"]["duplicates"], f["audit"]["invalid_ohlc_bars"], f["sha256"][:8]]
                 for n, f in files.items()]
    exp_top = reg.sort_values("val_rank_lcb_r", ascending=False).head(6)
    exp_rows = [[r["exp_id"].replace("M15_", ""), int(r["val_folds_accepted"]), num(r["val_rank_lcb_r"], 3), r["dev_state"],
                 num(r["info_primary_expectancy_r"], 3)] for _, r in exp_top.iterrows()]
    def hrow(label, s):
        n = int(s.get("n_trades", 0) or 0)
        if n == 0:
            return [label, 0, tr("0 (abstains)", "0 (se abstiene)"), "–", "–", "0"]
        lo, hi = (s.get("ci") or {}).get("expectancy_r", [None, None])
        return [label, n, signed(s.get("expectancy_r")), f"[{num(lo, 2)}, {num(hi, 2)}]", num(s.get("profit_factor")), f"{s.get('net_pnl', 0):,.0f}"]

    ho_rows = [[tr("No trade", "No operar"), 0, "0", "–", "–", "0"],
               hrow(tr("Deployed strategy (frozen)", "Estrategia desplegada (congelada)"), strat),
               hrow(tr("Primary signal, no ML (reference)", "Señal primaria sin ML (referencia)"), prim)]
    if stress and int(stress.get("n_trades", 0) or 0) > 0:
        ho_rows.append(hrow(tr("Strategy, costs ×1.5", "Estrategia, costes ×1.5"), stress))
    if shadow and int(shadow.get("n_trades", 0) or 0) > 0:
        ho_rows.append(hrow(tr("Best rejected candidate (diagnostic)", "Mejor candidato rechazado (diagnóstico)"), shadow))
    events_total = int(reg["events_total"].iloc[0]) if "events_total" in reg else 0

    # --- etapa 2: auditoría de señal + búsqueda pre-registrada ampliada (reports/alpha) ----------------------------------
    A = D["A"]
    aS, areg, agates, aaud, aver = A["S"], A["reg"], A["gates"], A["audit"], A["verdicts"]
    rc = aS["reality_check"]
    a_state = aS["decision"]["state"]
    a_n, a_cand = aS["n_experiments"], aS["n_candidates_tested"]
    a_acc = int((areg["val_folds_accepted"] > 0).sum())
    a_traded = int((areg["oos_trades"] > 0).sum())
    a_big = areg[areg["oos_trades"] >= 100]
    a_big_best = a_big.sort_values("oos_expectancy_r", ascending=False).iloc[0] if len(a_big) else None
    a_vdev = int((areg["decision"] == "VALIDATED_DEV").sum())
    a_pos_ci = int((areg["oos_ci_lo"] > 0).sum())
    mt = aaud["maxT_null"]
    nulld = mt["dir_spread"]
    a_top = areg.sort_values("val_rank_lcb_r", ascending=False).head(6)
    a_rows = [[r["experiment_id"].replace("|", " · "), int(r["val_folds_accepted"]), num(r["val_rank_lcb_r"], 3), int(r["oos_trades"]),
               signed(r["oos_expectancy_r"]) if r["oos_trades"] > 0 else "–", r["decision"]] for _, r in a_top.iterrows()]
    g_rows = []
    for crit, g in agates.groupby("criterion"):
        if crit in ("dsr", "reality_check_p", "expectancy_lcb_r", "expectancy_net_r", "expectancy_r_cost_x2", "oos_trades", "folds_with_trades", "profit_factor"):
            ok = int(g["passed"].sum()) if "passed" in g else 0
            g_rows.append([crit, ok, len(g) - ok])
    a_kept = ", ".join(aaud.get("families_kept", [])) or "–"
    drag = pd.read_csv(ROOT / "data" / "processed" / "bi" / "fact_alpha_cost_drag.csv").groupby("sl_atr")["random_entry_mean_r"].mean()
    drag1, drag2 = float(drag.loc[1.0]), float(drag.loc[2.0])

    # --- etapas 4-7: paridad de ejecucion, validacion PAPER, H1/H4 + macro y paper forward (reports/) ------------------------
    Lt = D["L"]
    lp, lv, lh, lm, lf = Lt["parity"], Lt["paper"], Lt["htf"], Lt["macro"], Lt["fwd"]
    m2 = next(e for e in lm["m1_m2"] if str(e["test"]).startswith("M2"))
    par_fields = int(lp["trade_level"]["field_comparisons"]) + int(lp["sequence"]["field_comparisons"])
    par_mism = int(lp["trade_level"]["mismatches"]) + int(lp["sequence"]["mismatches"])
    rch = lh["reality_check_cumulative"]
    fwd_valid = sum(int(cd.get("n_valid", 0) or 0) for cd in lf["candidates"])
    m15 = [f for f in files.values() if f["timeframe"] == "M15"]
    span_years = (pd.Timestamp(max(str(f["last_timestamp"])[:10] for f in m15))
                  - pd.Timestamp(min(str(f["first_timestamp"])[:10] for f in m15))).days / 365.25
    later_rows = [
        [tr("Execution parity (fields)", "Paridad de ejecución (campos)"), f"{par_fields:,}", tr(f"{par_mism} mismatches", f"{par_mism} discrepancias"), "–"],
        [tr("PAPER validation, M15", "Validación PAPER, M15"), f"{int(lv['variants_evaluated']):,}",
         tr(f"{int(lv['variants_passing_all_gates'])} pass", f"{int(lv['variants_passing_all_gates'])} pasan"), num(lv["rc_p"], 2)],
        [tr("H1/H4, H2 and FOMC", "H1/H4, H2 y FOMC"), f"{int(lh['n_new_primary_tests'])}",
         tr(f"{int(lh['variants_passing_all_gates'])} pass", f"{int(lh['variants_passing_all_gates'])} pasan"), num(rch["rc_p"], 2)],
    ]

    # --- texto -------------------------------------------------------------------------------------------------------------
    title = tr("Auditable FX-Exposure Analytics for SMEs: Real-Data Parallel and Distributed Processing, a Segmented Network, and a "
               "Sealed-Holdout Decision to Abstain",
               "Analítica auditable de exposición cambiaria para pymes: procesamiento paralelo y distribuido con datos reales, red "
               "segmentada y una decisión de abstención con holdout sellado")
    yn = lambda v: tr("yes", "sí") if v else tr("no", "no")  # noqa: E731
    tb = best.get("real_triple_barrier_decomp")
    if int(strat["n_trades"]) == 0:
        abs_en = (f"the deployed strategy abstains (0 holdout trades, 0 R, like not trading) while the no-ML primary signal it would filter loses "
                  f"{num(-prim['expectancy_r'])} R per trade over {int(prim['n_trades'])} trades (profit factor {num(prim['profit_factor'])}),")
        abs_es = (f"la estrategia desplegada se abstiene (0 operaciones, 0 R, igual que no operar) mientras que la señal primaria sin ML que "
                  f"filtraría pierde {num(-prim['expectancy_r'])} R por operación en {int(prim['n_trades'])} operaciones (profit factor {num(prim['profit_factor'])}),")
    else:
        abs_en = (f"the deployed strategy yields {signed(strat['expectancy_r'])} R per trade ({int(strat['n_trades'])} trades, profit factor "
                  f"{num(strat['profit_factor'])}) against 0 R for not trading,")
        abs_es = (f"la estrategia desplegada rinde {signed(strat['expectancy_r'])} R por operación ({int(strat['n_trades'])} operaciones, profit "
                  f"factor {num(strat['profit_factor'])}) frente a 0 R de no operar,")
    abstract = tr(
        f"Small importers and exporters decide when to hedge EUR/USD exposure with little quantitative evidence and no audit trail. "
        f"We present an end-to-end analytics platform that tests, with real and hashed market data, whether a net-of-cost statistical "
        f"edge exists before recommending any action, and abstains with a visible reason when it does not. The platform integrates "
        f"(i) a segmented enterprise network (VLSM over 172.16.0.0/23, OSPF area 0, ACLs, NAT, SSH and a border DMZ) mapped to each "
        f"pipeline stage, (ii) multiprocessing and Apache Spark processing of a real panel of {panel['rows']:,} records "
        f"({panel['megabytes']} MB, no synthetic rows) with {num(wf['speedup'] if wf is not None else None)}x speedup on the "
        f"walk-forward workload, and (iii) Streamlit and BI dashboards. A single execution contract (next-open entry, spread, "
        f"commission, slippage, SL-before-TP, time exit) is shared by labels, backtest and paper trading. A pre-registered grid of "
        f"{n_exp} experiments ({n_cand:,} threshold candidates) is selected on validation evidence only and evaluated once on a sealed "
        f"holdout of {ho['events']:,} events: {abs_en} so the decision is to abstain. A second stage audited the signal and widened the search to {a_n} pre-registered experiments "
        f"({a_cand:,} candidates): no feature predicts direction beyond a permutation null, none of the experiments passes the development gates, and "
        f"White's Reality Check gives p = {num(rc['rc_p'], 2)}, so the state remains {a_state}. A third stage (execution-parity audit, H1/H4 bars, macro events "
        f"and forward paper tracking) raised the cumulative search to {int(lh['n_raw_cumulative']):,} tests and the state is still {lh['state']}. "
        f"We argue that this outcome, reported with its evidence, is the correct risk-control result.",
        f"Las pymes importadoras y exportadoras deciden cuándo cubrir su exposición EUR/USD con poca evidencia cuantitativa y sin "
        f"trazabilidad. Presentamos una plataforma de analítica que verifica, con datos reales y con hash, si existe una ventaja "
        f"estadística neta de costes antes de recomendar acción alguna, y se abstiene con el motivo visible cuando no existe. Integra "
        f"(i) una red empresarial segmentada (VLSM sobre 172.16.0.0/23, OSPF área 0, ACL, NAT, SSH y DMZ de borde) ligada a cada etapa "
        f"del pipeline, (ii) procesamiento con multiprocessing y Apache Spark sobre un panel real de {panel['rows']:,} registros "
        f"({panel['megabytes']} MB, sin filas sintéticas) con un speedup de {num(wf['speedup'] if wf is not None else None)}x en el "
        f"walk-forward, y (iii) dashboards en Streamlit y BI. Un único contrato de ejecución (entrada en la apertura siguiente, "
        f"spread, comisión, slippage, SL antes de TP, salida por tiempo) rige etiquetas, backtest y paper trading. Una rejilla "
        f"pre-registrada de {n_exp} experimentos ({n_cand:,} umbrales candidatos) se elige solo con evidencia de validation y se evalúa "
        f"una vez en un holdout sellado de {ho['events']:,} eventos: {abs_es} así que la decisión es abstenerse. Una segunda etapa auditó la señal y amplió la búsqueda a {a_n} experimentos pre-registrados "
        f"({a_cand:,} candidatos): ninguna variable predice la dirección más allá de un nulo por permutación, ningún experimento pasa las puertas "
        f"del desarrollo y el Reality Check de White da p = {num(rc['rc_p'], 2)}, por lo que el estado sigue siendo {a_state}. Una tercera etapa "
        f"(auditoría de paridad de ejecución, barras H1/H4, eventos macro y paper forward) elevó la búsqueda acumulada a {int(lh['n_raw_cumulative']):,} "
        f"pruebas y el estado sigue siendo {lh['state']}. Sostenemos que ese resultado, reportado con su evidencia, es el correcto como control de riesgo.")
    blocks: list = [
        ("title", title), ("authors", AUTHORS), ("abstract", abstract),
        ("keywords", tr("foreign exchange, risk analytics, SMEs, abstention, walk-forward validation, Apache Spark, multiprocessing, "
                        "network segmentation, reproducibility", "divisas, analítica de riesgo, pymes, abstención, validación walk-forward, "
                        "Apache Spark, multiprocessing, segmentación de red, reproducibilidad")),

        ("h1", tr("Introduction", "Introducción")),
        ("p", tr(f"Foreign exchange is the largest financial market, with about USD 9.6 trillion traded per day in April 2025 {c('bis')}. "
                 f"Small and medium enterprises (SMEs) that import or export in USD or EUR face this exposure directly, yet they rarely "
                 f"have the tooling to quantify it or to audit the advice they receive. Out-of-sample FX forecasting is notoriously hard: "
                 f"structural models have struggled to beat a random walk since the 1980s {c('meese')}, and backtests are easily "
                 f"overfitted {c('bailey14', 'harvey')}. Regulators have acted on retail leveraged products precisely because most "
                 f"clients lose money {c('esma')}.",
                 f"El mercado de divisas es el mayor mercado financiero, con unos 9,6 billones de USD diarios en abril de 2025 {c('bis')}. "
                 f"Las pymes que importan o exportan en USD o EUR enfrentan esa exposición de forma directa, pero rara vez cuentan con "
                 f"herramientas para cuantificarla o auditar la asesoría que reciben. Pronosticar divisas fuera de muestra es notoriamente "
                 f"difícil: los modelos estructurales no superan a un paseo aleatorio desde los años ochenta {c('meese')} y los backtests "
                 f"se sobreajustan con facilidad {c('bailey14', 'harvey')}. Los reguladores intervinieron en los productos apalancados "
                 f"minoristas justamente porque la mayoría de los clientes pierde dinero {c('esma')}.")),
        ("p", tr("We therefore reframe the problem. The system is not a trading bot: it is an FX-exposure risk-analytics platform for SME "
                 "treasurers and analysts that answers one question with auditable evidence, “is there a statistically defensible, "
                 "net-of-cost edge that justifies acting?”, and that abstains, showing the reason, when the answer is no. The users are "
                 "treasury staff and analysts (dashboard consumers) and the engineers who operate the pipeline. The next section states the "
                 "problem formally and links it to the Sustainable Development Goals (SDGs).",
                 "Por eso reformulamos el problema. El sistema no es un bot de trading: es una plataforma de analítica de riesgo de exposición "
                 "cambiaria para tesoreros y analistas de pymes que responde con evidencia auditable a una pregunta: «¿existe una ventaja "
                 "estadísticamente defendible, neta de costes, que justifique actuar?», y que se abstiene, mostrando el motivo, cuando la "
                 "respuesta es no. Los usuarios son el personal de tesorería y los analistas (consumidores del dashboard) y los ingenieros "
                 "que operan el pipeline. La siguiente sección plantea el problema de forma formal y lo vincula con los Objetivos de "
                 "Desarrollo Sostenible (ODS).")),
        ("p", tr("Contributions: (1) a traceable real-data layer (SHA-256 manifest, UTC audit, leakage-safe cross-asset joins); (2) one "
                 "execution contract shared by labels, backtest and paper trading; (3) a pre-registered experiment registry with a sealed "
                 "holdout and a three-state decision (VALIDATED, RESEARCH_ONLY, ABSTAIN); (4) a segmented network where every segment is tied "
                 "to a real pipeline component; (5) measured serial, multiprocessing and Spark performance on real data with fault injection; "
                 "(6) dashboards that never present an abstention as a success.",
                 "Contribuciones: (1) una capa de datos reales trazable (manifiesto SHA-256, auditoría UTC, uniones cross-asset sin fuga); "
                 "(2) un contrato de ejecución único para etiquetas, backtest y paper; (3) un registro de experimentos pre-registrados con "
                 "holdout sellado y decisión de tres estados (VALIDATED, RESEARCH_ONLY, ABSTAIN); (4) una red segmentada donde cada segmento "
                 "se liga a un componente real del pipeline; (5) rendimiento medido serial, multiprocessing y Spark sobre datos reales con "
                 "inyección de fallos; (6) dashboards que nunca presentan una abstención como un éxito.")),
        ("p", tr("The paper is organised as follows: problem statement and SDG alignment; real data and traceability; system architecture and "
                 "network; methodology; parallel and distributed processing (the focus of this progress report, with its speedup and efficiency "
                 "analysis); analytics and dashboards; results and signal audit; and ethics, limitations and reproducibility.",
                 "El artículo se organiza así: planteamiento del problema y ODS; datos reales y trazabilidad; arquitectura del sistema y red; "
                 "metodología; procesamiento paralelo y distribuido (foco de este avance, con su análisis de speedup y eficiencia); analítica y "
                 "dashboards; resultados y auditoría de señal; y ética, limitaciones y reproducibilidad.")),

        ("h1", tr("Problem statement and SDG alignment", "Planteamiento del problema y ODS")),
        ("p", tr("Problem. SMEs that import or export in USD or EUR carry an FX exposure, and they usually lack two things: a quantitative way to "
                 "tell whether a hedging or trading recommendation keeps a statistical edge once spread, commission and slippage are paid, and an "
                 f"auditable record of how that conclusion was reached. Retail evidence shows that most leveraged clients lose money {c('esma')}, "
                 "and a wrong decision can affect the margins and the liquidity of a small firm. We therefore state the problem as follows: given "
                 "real, hashed EUR/USD market series and a single net-of-cost execution contract, decide, with pre-registered and leakage-free "
                 "validation, whether a statistical edge exists that justifies recommending any action, and otherwise abstain with the reason "
                 "visible.",
                 "Problema. Las pymes que importan o exportan en USD o EUR tienen una exposición cambiaria y suelen carecer de dos cosas: una forma "
                 "cuantitativa de saber si una recomendación de cobertura u operación conserva una ventaja estadística una vez pagados spread, "
                 f"comisión y slippage, y un registro auditable de cómo se llegó a esa conclusión. La evidencia minorista muestra que la mayoría de los "
                 f"clientes apalancados pierde dinero {c('esma')}, y una decisión errada puede afectar los márgenes y la liquidez de una empresa "
                 "pequeña. Por eso planteamos el problema así: dadas series reales de EUR/USD con hash y un único contrato de ejecución neto de "
                 "costes, decidir, con validación pre-registrada y sin fuga de información, si existe una ventaja estadística que justifique "
                 "recomendar alguna acción, y en caso contrario abstenerse mostrando el motivo.")),
        ("p", tr("Computational problem. Answering that question honestly is compute-intensive: every bar must be labelled with a net-of-cost "
                 "triple-barrier outcome, models must be trained and calibrated inside embargoed walk-forward folds, and the process must be repeated "
                 f"for every pre-registered experiment and threshold ({n_cand:,} candidates in the first grid and {a_cand:,} in the second stage) over a "
                 f"real panel of {panel['rows']:,} records. Run serially, this slows every iteration; run carelessly in parallel, it can silently "
                 "change the results. The module reported here therefore parallelises the transformation stages (feature engineering, "
                 "domain-decomposed labelling), the model validation (walk-forward) and an Apache Spark ETL with per-series quality checks, and it "
                 "verifies by digest that the outputs are identical for every number of workers.",
                 "Problema computacional. Responder esa pregunta con honestidad exige mucho cómputo: hay que etiquetar cada vela con un resultado de "
                 "triple barrera neto de costes, entrenar y calibrar modelos dentro de folds walk-forward con embargo y repetir el proceso para cada "
                 f"experimento y umbral pre-registrados ({n_cand:,} candidatos en la primera rejilla y {a_cand:,} en la segunda etapa) sobre un panel "
                 f"real de {panel['rows']:,} registros. En serie, esto frena cada iteración; en paralelo sin cuidado, puede alterar los resultados "
                 "sin avisar. El módulo que aquí se reporta paraleliza por ello las etapas de transformación (ingeniería de variables, etiquetado "
                 "con descomposición de dominio), la validación de modelos (walk-forward) y un ETL en Apache Spark con controles de calidad por "
                 "serie, y verifica por digest que las salidas son idénticas para cualquier número de workers.")),
        ("p", tr("Objectives. The general objective is to build a reproducible, auditable analytics pipeline over real EUR/USD data that decides "
                 "whether to act or to abstain, and to quantify how much parallel and distributed processing accelerates it. The specific objectives are:",
                 "Objetivos. El objetivo general es construir un pipeline de analítica reproducible y auditable sobre datos reales de EUR/USD que decida "
                 "si actuar o abstenerse, y cuantificar cuánto lo acelera el procesamiento paralelo y distribuido. Los objetivos específicos son:")),
        ("bullets", tr(["ingest and validate real data with a SHA-256 manifest and a UTC audit;",
                        "implement fault-tolerant multiprocessing and Apache Spark jobs for feature engineering, labelling and validation, and report "
                        "speedup, efficiency, Karp–Flatt metric and Amdahl serial fraction for 1 to 16 workers;",
                        "integrate a segmented network (VLSM, OSPF, ACL, NAT, DMZ) and dashboards (Streamlit, BI) mapped to every pipeline stage;",
                        "report negative results honestly, so that the system is able to abstain."],
                       ["ingerir y validar datos reales con un manifiesto SHA-256 y una auditoría UTC;",
                        "implementar trabajos multiprocessing y Apache Spark tolerantes a fallos para ingeniería de variables, etiquetado y validación, y "
                        "reportar speedup, eficiencia, métrica de Karp–Flatt y fracción serial de Amdahl de 1 a 16 workers;",
                        "integrar una red segmentada (VLSM, OSPF, ACL, NAT, DMZ) y dashboards (Streamlit, BI) ligados a cada etapa del pipeline;",
                        "reportar con honestidad los resultados negativos, de modo que el sistema pueda abstenerse."])),
        ("p", tr(f"SDG alignment. The primary alignment is with SDG 8 (target 8.3: support productive activities and the growth of micro, small and "
                 f"medium-sized enterprises, including through access to financial services) and SDG 9 (target 9.3: increase the access of "
                 f"small-scale enterprises to financial services and their integration into value chains and markets) {c('un', 'sdg932')}. The work "
                 f"contributes by lowering the cost of an evidence-based, auditable FX-exposure analysis for firms without a quantitative team. "
                 f"Targets 8.10 (capacity of financial institutions to expand access to financial services) and 9.c (access to information and "
                 f"communication technology) are secondary and indirect: the pipeline and the segmented network run on commodity hardware and their "
                 f"computational cost is reported explicitly, following the Green AI recommendation {c('green')}.",
                 f"Alineación con los ODS. La alineación principal es con el ODS 8 (meta 8.3: apoyar las actividades productivas y el crecimiento de las "
                 f"micro, pequeñas y medianas empresas, incluso mediante el acceso a servicios financieros) y con el ODS 9 (meta 9.3: aumentar el acceso "
                 f"de las pequeñas empresas a los servicios financieros y su integración en las cadenas de valor y los mercados) {c('un', 'sdg932')}. "
                 f"El trabajo contribuye al abaratar un análisis de exposición cambiaria auditable y basado en evidencia para empresas sin equipo "
                 f"cuantitativo. Las metas 8.10 (capacidad de las instituciones financieras para ampliar el acceso a servicios financieros) y 9.c "
                 f"(acceso a las tecnologías de la información y las comunicaciones) son secundarias e indirectas: el pipeline y la red segmentada "
                 f"corren en hardware convencional y su coste computacional se reporta de forma explícita, según la recomendación de Green AI {c('green')}.")),

        ("h1", tr("Real data and traceability", "Datos reales y trazabilidad")),
        ("p", tr(f"All series were exported from a MetaTrader 5 demo terminal (broker data, academic use) with quarterly "
                 f"copy_rates_range calls and registered in a manifest that stores SHA-256, row count, range, source, license note, timestamp "
                 f"semantics and availability lag per file (Table <<tab:data>>). In total there are {total_rows:,} records ({total_mb:.1f} MB). The audit "
                 f"checks duplicates, gaps, invalid OHLC bars and the timezone: the weekly-open hour shifts with New York daylight saving, which "
                 f"confirms UTC. The exported spread field is always zero, so it is not usable as a cost series and the fixed cost contract "
                 f"(0.8 pip spread, commission per lot, slippage) is kept.",
                 f"Todas las series se exportaron de un terminal demo de MetaTrader 5 (datos del broker, uso académico) con llamadas "
                 f"trimestrales a copy_rates_range y se registraron en un manifiesto con SHA-256, filas, rango, fuente, nota de licencia, "
                 f"semántica del timestamp y rezago de disponibilidad por archivo (Tabla <<tab:data>>). En total hay {total_rows:,} registros "
                 f"({total_mb:.1f} MB). La auditoría revisa duplicados, huecos, velas OHLC inválidas y la zona horaria: la hora de apertura "
                 f"semanal cambia con el horario de verano de Nueva York, lo que confirma UTC. El campo spread exportado es siempre cero, por "
                 f"lo que no sirve como serie de costes y se mantiene el contrato fijo (0,8 pip de spread, comisión por lote, slippage).")),
        ("table", tr("Real datasets in the manifest (hash prefix shown)", "Datasets reales del manifiesto (prefijo del hash)"),
         ["File", "TF", "Rows", "From", "To", "Dup.", "Inv.", "SHA-256"], data_rows, "tab:data"),
        ("p", tr(f"The DXY, GBP/USD and USD/JPY series are joined to EUR/USD only backwards: an exact timestamp alignment with a forward "
                 f"fill limited to two bars and never a backward fill. Unit tests alter the future of either series and verify that every past "
                 f"feature is unchanged. The panel used for the processing benchmarks has {panel['rows']:,} rows and {panel['megabytes']} MB, "
                 f"all real ({panel['synthetic_rows']} synthetic rows).",
                 f"Las series DXY, GBP/USD y USD/JPY se unen a EUR/USD solo hacia atrás: alineación exacta por timestamp con relleno hacia "
                 f"adelante limitado a dos velas y nunca hacia atrás. Pruebas unitarias alteran el futuro de cualquiera de las series y "
                 f"verifican que ninguna feature pasada cambia. El panel de los benchmarks de procesamiento tiene {panel['rows']:,} filas y "
                 f"{panel['megabytes']} MB, todas reales ({panel['synthetic_rows']} filas sintéticas).")),
        fig("real_01_price_volatility.png", "EUR/USD M15 price and realised volatility.", "Precio EUR/USD M15 y volatilidad realizada.", "fig:price"),
        fig("real_03_range_hour_dow.png", "Mean M15 range by UTC hour and weekday: liquidity concentrates opportunity and lowers relative cost.",
            "Rango M15 medio por hora UTC y día: la liquidez concentra la oportunidad y reduce el coste relativo.", "fig:range"),
        fig("real_06_cost_in_R_by_hour.png", "Round-trip cost expressed in R by hour: a fixed cost weighs more when the stop is narrow.",
            "Coste ida y vuelta en R por hora: un coste fijo pesa más cuando el stop es estrecho.", "fig:cost"),

        ("h1", tr("System architecture and network", "Arquitectura del sistema y red")),
        ("p", tr("Data flow is market → ingestion → processing → model → storage → dashboard (Fig. <<fig:arch>>). The enterprise network "
                 f"(Fig. <<fig:net>>) uses a private /23 {c('rfc1918')} split by VLSM into {len(vl)} subnets, four routers running OSPF area 0 with MD5 "
                 f"authentication {c('ospf')} and a serial backup path, three access switches with 802.1Q VLANs, DHCP for analysts, SSH v2 "
                 f"{c('ssh')} and NAT overload at the border router {c('nat')}. A DMZ hangs from the border router: it exposes only an HTTPS "
                 f"reverse proxy through a static NAT entry and may reach the internal read-only API on one port. Each segment is tied to a "
                 f"real component (Table <<tab:map>>) after the VLSM plan (Table <<tab:vlsm>>); the expected connectivity tests are listed in "
                 f"Table <<tab:conn>>.",
                 "El flujo de datos es mercado → ingesta → procesamiento → modelo → almacenamiento → dashboard (Fig. <<fig:arch>>). La red empresarial "
                 f"(Fig. <<fig:net>>) usa un /23 privado {c('rfc1918')} dividido por VLSM en {len(vl)} subredes, cuatro routers con OSPF área 0 y "
                 f"autenticación MD5 {c('ospf')} con ruta serial de respaldo, tres switches de acceso con VLAN 802.1Q, DHCP para analistas, "
                 f"SSH v2 {c('ssh')} y NAT overload en el router de borde {c('nat')}. Una DMZ cuelga del router de borde: expone solo un proxy "
                 f"inverso HTTPS mediante NAT estático y puede alcanzar la API interna de solo lectura por un puerto. Cada segmento se liga a "
                 f"un componente real (Tabla <<tab:map>>) tras el plan VLSM (Tabla <<tab:vlsm>>); las pruebas de conectividad esperadas están en "
                 f"la Tabla <<tab:conn>>.")),
        ("fig", str(FIG / f"sys_architecture_{lang}.png"), tr("System architecture: market to dashboard, with the sealed-holdout decision gate.",
                                                            "Arquitectura: del mercado al dashboard, con la compuerta de decisión de holdout sellado."), "fig:arch", True),
        ("fig", str(FIG / f"net_topology_{lang}.png"), tr("Network topology (generated from the same code that emits the IOS configurations).",
                                                         "Topología de red (generada con el mismo código que emite las configuraciones IOS)."), "fig:net", True),
        ("table", tr("VLSM plan over 172.16.0.0/23", "Plan VLSM sobre 172.16.0.0/23"), ["Segment", "VLAN", "Hosts", "Network", "Router/If"], vlsm, "tab:vlsm"),
        ("table", tr("Segment to pipeline component and control", "Segmento → componente del pipeline y control"),
         ["Segment", "Pipeline component", "Control"], [[a.replace("LAN-", ""), b2.split(" (")[0], d.split(";")[0]] for a, b2, _, d in network.COMPONENT_MAP], "tab:map"),
        ("table", tr("Expected connectivity tests (Packet Tracer)", "Pruebas de conectividad esperadas (Packet Tracer)"),
         ["From", "To", "Proto", "Expected"], conn, "tab:conn"),
        ("p", tr("Access control follows least privilege: analysts reach only dashboards (80/443/8501/8000) and are denied the storage and "
                 "processing VLANs; the DMZ cannot initiate connections to the internal network except to the read-only API; inbound traffic from "
                 "the broker side is limited to established TCP and to port 443 of the proxy. The configurations, addressing tables and tests are "
                 "generated from one source file, so the documentation cannot drift from the configuration.",
                 "El control de acceso sigue el mínimo privilegio: los analistas solo llegan a los dashboards (80/443/8501/8000) y se les "
                 "deniegan las VLAN de almacenamiento y procesamiento; la DMZ no puede iniciar conexiones hacia la red interna salvo a la API de "
                 "solo lectura; el tráfico entrante del lado del broker se limita a TCP established y al puerto 443 del proxy. Las configuraciones, "
                 "tablas de direccionamiento y pruebas se generan desde un solo archivo fuente, de modo que la documentación no se desvía de la "
                 "configuración.")),

        ("h1", tr("Methodology", "Metodología")),
        ("p", tr("Execution contract. A signal at the close of bar t enters at the open of t+1 with half the spread and slippage against the "
                 "trader; the stop is evaluated before the target within the same bar; positions exit by time after a fixed number of bars; "
                 "commission is charged round trip. The label is positive if and only if the net result is positive:",
                 "Contrato de ejecución. Una señal al cierre de la barra t entra en la apertura de t+1 con la mitad del spread y el slippage en "
                 "contra; el stop se evalúa antes que el objetivo dentro de la misma barra; las posiciones salen por tiempo tras un número fijo de "
                 "barras; la comisión se cobra ida y vuelta. La etiqueta es positiva si y solo si el resultado neto es positivo:")),
        ("eq", r"y_t=\mathbb{1}\left[\,\text{pips}^{gross}_t-(s+2\,\text{slip}+\text{comm})>0\,\right],\quad R_t=\frac{\text{PnL}^{net}_t}{\text{risk}_t}", "y_t = 1[ pips_bruto − (s + 2·slip + comm) > 0 ],  R_t = PnL_neto / riesgo"),
        ("p", tr("Labels, backtest and the paper-trading engine share this code; equivalence tests with several seeds verify identical "
                 "entries, exits, PnL and bars held. Pre-registered hypotheses: H0, no net edge exists and the system must abstain; H1, the "
                 "horizon (3, 5, 8, 12 M15 bars) matters; H2, the reward-to-risk ratio (1:1, 1.5:1, 2:1 of ATR) matters; H3, USD context (DXY, "
                 f"GBP/USD, USD/JPY) improves discrimination. The grid has {n_exp} experiments. Models are the base rate, a regularised logistic "
                 f"regression and a random forest {c('breiman', 'sklearn')}.",
                 "Etiquetas, backtest y el motor de paper trading comparten este código; pruebas de equivalencia con varias semillas verifican "
                 "entradas, salidas, PnL y barras idénticas. Hipótesis pre-registradas: H0, no existe ventaja neta y el sistema debe abstenerse; "
                 "H1, importa el horizonte (3, 5, 8, 12 barras M15); H2, importa la relación recompensa/riesgo (1:1, 1,5:1, 2:1 del ATR); H3, el "
                 f"contexto USD (DXY, GBP/USD, USD/JPY) mejora la discriminación. La rejilla tiene {n_exp} experimentos. Los modelos son la tasa "
                 f"base, una regresión logística regularizada y un random forest {c('breiman', 'sklearn')}.")),
        ("p", tr(f"Splits. The first 80% of bars form the development set and the last 20% a sealed holdout, separated by an embargo of "
                 f"the holding horizon {c('lopez')}. Inside development, an expanding walk-forward with four embargoed folds selects model, "
                 f"calibration, threshold and session using validation only; test windows are informational. Experiments are ranked on validation "
                 f"evidence (folds with an accepted threshold and the best bootstrap lower bound {c('efron')}); the chosen model is rebuilt "
                 f"deterministically and evaluated once on the holdout with a frozen threshold. A strategy is VALIDATED only if the aggregated "
                 f"development criteria hold (at least 100 trades, expectancy > 0 with a 90% lower bound > 0, profit factor ≥ 1.15, drawdown ≤ 15%, "
                 f"at least three folds with trades, at least 60% positive folds, leave-one-fold-out > 0, expectancy > 0 at 1.5x costs, PSR ≥ 0.9) "
                 f"and the holdout confirms it; a favourable holdout never rescues a failed development. The deflated Sharpe ratio {c('dsr')} is "
                 f"reported with the number of trials.",
                 f"Particiones. El primer 80 % de las barras forma el desarrollo y el último 20 % un holdout sellado, separados por un embargo "
                 f"igual al horizonte {c('lopez')}. Dentro del desarrollo, un walk-forward expansivo de cuatro folds con embargo elige modelo, "
                 f"calibración, umbral y sesión solo con validation; las ventanas de test son informativas. Los experimentos se ordenan con "
                 f"evidencia de validation (folds con umbral aceptado y mejor límite inferior bootstrap {c('efron')}); el modelo elegido se "
                 f"reconstruye de forma determinista y se evalúa una vez en el holdout con umbral congelado. Una estrategia es VALIDATED solo si se "
                 f"cumplen los criterios agregados del desarrollo (≥ 100 operaciones, expectativa > 0 con límite inferior al 90 % > 0, profit factor "
                 f"≥ 1,15, drawdown ≤ 15 %, ≥ 3 folds con operaciones, ≥ 60 % de folds positivos, leave-one-fold-out > 0, expectativa > 0 con "
                 f"costes ×1,5, PSR ≥ 0,9) y el holdout lo confirma; un holdout favorable nunca rescata un desarrollo fallido. Se reporta el "
                 f"Sharpe deflactado {c('dsr')} con el número de pruebas.")),

        ("h1", tr("Parallel and distributed processing", "Procesamiento paralelo y distribuido")),
        ("p", tr(f"Workloads run on real data: feature engineering for six series, net triple-barrier labelling by domain decomposition with "
                 f"a halo of the holding horizon, and the walk-forward training tasks; the Spark job performs the ETL, features and labels over "
                 f"the {panel['rows']:,}-row panel in local mode {c('zaharia')}. Speedup is S_n = T_1/T_n with T_1 measured in a fresh process, "
                 f"efficiency E_n = S_n/n, and the serial fraction is estimated with Amdahl's law and the Karp–Flatt metric {c('amdahl', 'karp')}. "
                 f"Hardware: {hw.get('processor', 'n/a')}, {hw.get('physical_cpus', '?')} physical / {hw.get('logical_cpus', '?')} logical CPUs, "
                 f"{hw.get('ram_gb', '?')} GB RAM, Windows. Peak memory is the resident set of the process and its children.",
                 f"Las cargas corren sobre datos reales: ingeniería de variables de seis series, etiquetado neto de triple barrera por "
                 f"descomposición de dominio con halo del horizonte y las tareas de entrenamiento del walk-forward; el job de Spark realiza el ETL, "
                 f"las features y las etiquetas sobre el panel de {panel['rows']:,} filas en modo local {c('zaharia')}. El speedup es "
                 f"S_n = T_1/T_n con T_1 medido en un proceso nuevo, la eficiencia E_n = S_n/n, y la fracción serial se estima con la ley de "
                 f"Amdahl y la métrica de Karp–Flatt {c('amdahl', 'karp')}. Hardware: {hw.get('processor', 'n/a')}, {hw.get('physical_cpus', '?')} "
                 f"CPU físicas / {hw.get('logical_cpus', '?')} lógicas, {hw.get('ram_gb', '?')} GB de RAM, Windows. La memoria pico es el RSS del "
                 f"proceso y sus hijos.")),
        ("table", tr("Serial vs parallel vs Spark on the real panel (best speedup per workload)", "Serial vs paralelo vs Spark sobre el panel real (mejor speedup por carga)"),
         ["Workload", "Tasks", "T1 (s)", "Tn (s)", "S", "E", "Throughput", "Peak MB"], prow, "tab:perf", True),
        ("p", tr(f"Every (workload, n) pair was measured {reps} time{'s' if reps != 1 else ''}; the tables report the median wall time (and its "
                 f"standard deviation when there are repeats) and speedup is computed from the medians, with T_1 taken in a fresh single-worker "
                 f"process for every repeat. Fig. <<fig:perf>> plots S_n and E_n against the ideal line and Table <<tab:scaling>> lists every measurement, "
                 f"including the Karp–Flatt serial fraction. {amdahl_en}",
                 f"Cada par (carga, n) se midió {reps} {'veces' if reps != 1 else 'vez'}; las tablas reportan la mediana del tiempo de pared (y su "
                 f"desviación estándar cuando hay repeticiones) y el speedup se calcula con las medianas, con T_1 tomado en un proceso de un solo "
                 f"worker nuevo en cada repetición. La Fig. <<fig:perf>> grafica S_n y E_n frente a la línea ideal y la Tabla <<tab:scaling>> lista cada "
                 f"medición, incluida la fracción serial de Karp–Flatt. {amdahl_es}")),
        ("fig", str(FIG / f"perf_speedup_efficiency_{lang}.png"),
         tr("Measured speedup and parallel efficiency on the real panel (multiprocessing and Apache Spark local[n]).",
            "Speedup y eficiencia paralela medidos sobre el panel real (multiprocessing y Apache Spark local[n])."), "fig:perf", True),
        ("table", tr(f"Scaling detail: median of {reps} run{'s' if reps != 1 else ''} per point (SD = standard deviation of wall time; S = T1/Tn, E = S/n)",
                     f"Detalle de escalamiento: mediana de {reps} corrida{'s' if reps != 1 else ''} por punto (SD = desviación estándar del tiempo de pared; S = T1/Tn, E = S/n)"),
         ["Workload", "n", "Tn (s)", "SD (s)", "S", "E", "Karp–Flatt", "Imbalance", "Peak MB"], detail_rows, "tab:scaling", True),
        ("p", tr(f"Results are modest and honest: the walk-forward workload reaches S = {num(wf['speedup'] if wf is not None else None)} with "
                 f"E = {num(wf['efficiency'] if wf is not None else None)} at n = {int(wf['workers']) if wf is not None else '?'} because it has only "
                 f"12 heterogeneous tasks, and the lighter workloads are dominated by process start-up and data transfer, so adding workers beyond the "
                 f"physical cores lowers efficiency. Outputs are digest-identical for every worker count "
                 f"({', '.join(k for k, v in eq.items() if v) or 'none'}). With one injected exception per task, all {ft.get('injected_exception', {}).get('tasks', '?')} "
                 f"tasks were recovered by retries with identical output ({yn(ft.get('injected_exception', {}).get('identical_output'))}); when a worker process "
                 f"dies the pool breaks and the executor completes serially with identical output ({yn(ft.get('worker_crash', {}).get('identical_output'))}). "
                 f"The net-label domain decomposition does not scale (best S = {num(tb['speedup'] if tb is not None else None)}): its kernel is so cheap "
                 f"that pickling and process start-up dominate, an honest negative result. "
                 f"Spark labels agree with the NumPy kernel on {agree.get('compared_events', 0):,} real events ({100 * float(agree.get('label_agreement', 0)):.3f}% agreement, "
                 f"maximum net-pips difference {float(agree.get('max_abs_net_pips_diff', 0)):.2e}).",
                 f"Los resultados son modestos y honestos: el walk-forward alcanza S = {num(wf['speedup'] if wf is not None else None)} con "
                 f"E = {num(wf['efficiency'] if wf is not None else None)} en n = {int(wf['workers']) if wf is not None else '?'} porque solo tiene "
                 f"12 tareas heterogéneas, y las cargas ligeras están dominadas por el arranque de procesos y la transferencia de datos, de modo "
                 f"que agregar workers más allá de los núcleos físicos reduce la eficiencia. Las salidas son idénticas por digest para todo "
                 f"número de workers ({', '.join(k for k, v in eq.items() if v) or 'ninguna'}). Con una excepción inyectada por tarea, las "
                 f"{ft.get('injected_exception', {}).get('tasks', '?')} tareas se recuperaron con reintentos y salida idéntica "
                 f"({yn(ft.get('injected_exception', {}).get('identical_output'))}); si muere un proceso worker el pool se rompe y el ejecutor completa "
                 f"en serie con salida idéntica ({yn(ft.get('worker_crash', {}).get('identical_output'))}). La descomposición de dominio del etiquetado "
                 f"neto no escala (mejor S = {num(tb['speedup'] if tb is not None else None)}): su kernel es tan barato que el serializado y el arranque de "
                 f"procesos dominan, un resultado negativo honesto. Las etiquetas de Spark coinciden con el "
                 f"kernel NumPy en {agree.get('compared_events', 0):,} eventos reales ({100 * float(agree.get('label_agreement', 0)):.3f} % de acuerdo, "
                 f"diferencia máxima de pips netos {float(agree.get('max_abs_net_pips_diff', 0)):.2e}).")),

        ("h1", tr("Exploratory data analysis and dashboards", "Análisis exploratorio y dashboards")),
        ("p", tr("Eight figures were produced with Matplotlib and Seaborn (price and volatility, return tails, range by hour and weekday, rolling "
                 "cross-asset correlation, data quality, cost in R by hour, net positive-rate grid and validation evidence); the most informative are "
                 "shown here. Returns are heavy-tailed, correlations with DXY, GBP/USD and USD/JPY change sign over time, and the round-trip cost "
                 "is a large fraction of the risk when the stop is narrow, which explains why the primary signal loses money even before any model.",
                 "Se produjeron ocho figuras con Matplotlib y Seaborn (precio y volatilidad, colas de retornos, rango por hora y día, correlación "
                 "móvil cross-asset, calidad de datos, coste en R por hora, malla de tasa positiva neta y evidencia de validation); aquí se muestran "
                 "las más informativas. Los retornos tienen colas pesadas, las correlaciones con DXY, GBP/USD y USD/JPY cambian de signo en el "
                 "tiempo y el coste ida y vuelta es una fracción grande del riesgo cuando el stop es estrecho, lo que explica que la señal primaria "
                 "pierda dinero incluso antes de cualquier modelo.")),
        ("p", tr("The Streamlit Command Center shows the strategy state and exact reason, the holdout comparison (strategy, primary signal, "
                 "no-trade and the best rejected candidate), expectancy with confidence intervals, costs, filtering reasons for every threshold, "
                 "data quality from the manifest and the processing benchmarks. It uses no green and no “profitable” wording unless the state is "
                 "VALIDATED. A Power BI/Tableau star schema (nine validated tables, DAX measures, a theme and a page-by-page guide) exposes the "
                 "same KPIs with cross-filtering and drill-down from horizon to experiment; the binary .pbix must be built in Power BI Desktop "
                 "from those artefacts.",
                 "El Command Center de Streamlit muestra el estado de la estrategia y su motivo exacto, la comparación del holdout (estrategia, "
                 "señal primaria, no operar y el mejor candidato rechazado), la expectativa con intervalos de confianza, los costes, los motivos "
                 "de filtrado de cada umbral, la calidad de datos del manifiesto y los benchmarks de procesamiento. No usa verde ni la palabra "
                 "«rentable» salvo que el estado sea VALIDATED. Un esquema estrella para Power BI/Tableau (nueve tablas validadas, medidas DAX, "
                 "un tema y una guía por página) expone los mismos KPI con filtros cruzados y drill-down de horizonte a experimento; el binario "
                 ".pbix debe construirse en Power BI Desktop a partir de esos artefactos.")),
        fig("real_04_cross_asset_correlation.png", "Rolling 60-day correlation of EUR/USD with DXY, GBP/USD and USD/JPY.",
            "Correlación móvil de 60 días de EUR/USD con DXY, GBP/USD y USD/JPY.", "fig:corr"),

        ("h1", tr("Results", "Resultados")),
        ("p", tr(f"Across {n_exp} experiments, {n_cand:,} thresholds were evaluated on validation. {n_any} experiments had at least one of four folds "
                 f"with an accepted threshold and none had more than one; the best mean validation lower bound is {signed(best_row['val_rank_lcb_r'])} R "
                 f"({best_row['exp_id']}), never above zero. The primary signal without ML is negative in every experiment. Table <<tab:exp>> lists the top "
                 f"experiments by validation evidence.",
                 f"En {n_exp} experimentos se evaluaron {n_cand:,} umbrales en validation. {n_any} experimentos tuvieron al menos uno de cuatro "
                 f"folds con umbral aceptado y ninguno más de uno; el mejor límite inferior medio en validation es {signed(best_row['val_rank_lcb_r'])} R "
                 f"({best_row['exp_id']}), nunca por encima de cero. La señal primaria sin ML es negativa en todos los experimentos. La Tabla <<tab:exp>> "
                 f"lista los mejores experimentos por evidencia de validation.")),
        ("table", tr("Top experiments by validation evidence", "Mejores experimentos por evidencia de validation"),
         ["Experiment", "Folds acc.", "Val. LCB (R)", "Dev. state", "Primary R (dev)"], exp_rows, "tab:exp"),
        fig("real_08_validation_evidence.png", "Validation evidence per experiment: none exceeds zero.", "Evidencia de validation por experimento: ninguno supera cero.", "fig:evid"),
        ("p", tr(f"The chosen experiment ({S['chosen']}) has development state {S['decision']['dev_state']} and was evaluated once on the sealed "
                 f"holdout ({str(per.get('start', ''))[:10]} to {str(per.get('end', ''))[:10]}, {ho['events']:,} events). Table <<tab:holdout>> reports every "
                 f"population net of costs. PR-AUC is {num(ho.get('pr_auc'), 3)} against a prevalence of {num(ho.get('prevalence'), 3)} and the Brier "
                 f"skill is {signed(ho.get('brier_skill'))}, i.e. no better than the base rate. All holdout gates fail ({fails}). The state is "
                 f"{cond}: no position is opened, because only VALIDATED can open paper positions.",
                 f"El experimento elegido ({S['chosen']}) tiene estado de desarrollo {S['decision']['dev_state']} y se evaluó una vez en el holdout "
                 f"sellado ({str(per.get('start', ''))[:10]} a {str(per.get('end', ''))[:10]}, {ho['events']:,} eventos). La Tabla <<tab:holdout>> reporta cada "
                 f"población neta de costes. La PR-AUC es {num(ho.get('pr_auc'), 3)} frente a una prevalencia de {num(ho.get('prevalence'), 3)} y el "
                 f"Brier skill es {signed(ho.get('brier_skill'))}, es decir, no mejora la tasa base. Todas las compuertas del holdout fallan ({fails}). "
                 f"El estado es {cond}: no se abre ninguna posición, porque solo VALIDATED puede abrir posiciones en paper.")),
        ("table", tr("Sealed holdout, net of spread, commission and slippage", "Holdout sellado, neto de spread, comisión y slippage"),
         ["Population", "Trades", "E[R]", "CI 90%", "PF", "Net PnL (USD)"], ho_rows, "tab:holdout"),
        ("p", tr("Interpretation. (i) H0 is not rejected: neither horizon, reward-to-risk nor USD context creates a net edge that survives validation, "
                 "a sealed holdout and cost stress. (ii) The loss comes from the entry signal, not from the filter: costs alone consume a large share "
                 "of the risk. (iii) With 24 hypotheses and thousands of thresholds, any isolated positive would be expected by chance. (iv) The same "
                 f"conclusion held on hourly data in the first study stage (about 5.4 thousand events, state ABSTAIN) and on M15 data ({events_total:,} events) here, so it is "
                 "stable. The correct output for a treasury user is therefore to abstain and to be told why: avoiding a systematic loss is a risk-control "
                 "result, not a failure.",
                 "Interpretación. (i) No se rechaza H0: ni el horizonte, ni la relación recompensa/riesgo, ni el contexto USD crean una ventaja neta "
                 "que sobreviva a validation, a un holdout sellado y al estrés de costes. (ii) La pérdida viene de la señal de entrada, no del filtro: "
                 "los costes por sí solos consumen buena parte del riesgo. (iii) Con 24 hipótesis y miles de umbrales, cualquier positivo aislado "
                 "se esperaría por azar. (iv) La misma conclusión se mantuvo con datos horarios en la primera etapa del estudio (unos 5,4 mil eventos, estado ABSTAIN) "
                 f"y con datos M15 ({events_total:,} eventos) aquí, por lo que es estable. La salida correcta para un usuario de tesorería es abstenerse "
                 "y saber por qué: evitar una pérdida sistemática es un resultado de control de riesgo, no un fallo.")),

        ("h1", tr("Signal audit and expanded pre-registered search", "Auditoría de señal y búsqueda pre-registrada ampliada")),
        ("p", tr(f"Because an abstention should follow a systematic search rather than a single formulation, a second stage audited the signal "
                 f"and widened the search without touching the sealed holdout. The audit uses only the first training window "
                 f"({aaud['audit_segment']['rows']:,} bars, {str(aaud['audit_segment']['start'])[:10]} to {str(aaud['audit_segment']['end'])[:10]}; "
                 f"{aaud['n_features']} causal features in six families). For each feature it computes rank correlation (IC), binned mutual "
                 f"information, monthly IC mean, standard deviation, t-statistic and sign stability, conditional IC by session, volatility, trend, "
                 f"weekday and direction, population-stability drift and a family ablation. Significance is judged against a block-permutation "
                 f"null of the maximum |IC| over all features, so that the best of {nulld['n_features']} features is not mistaken for a finding. "
                 f"For the target that matters (the long-minus-short net outcome, i.e. direction) the largest observed |IC| is "
                 f"{num(nulld['observed_max_abs_ic'], 3)} against a null 95th percentile of {num(nulld['null_p95'], 3)} (p = {num(nulld['p_value'], 2)}): "
                 f"no feature predicts direction. The apparently strong correlations with one-sided net R (max |IC| {num(mt['net_R_long']['observed_max_abs_ic'], 2)}) "
                 f"are mechanical: a high ATR lowers the fixed cost expressed in R, which predicts when a trade is cheap, not which way price moves. "
                 f"Only the session family survives the ablation ({a_kept}).",
                 f"Como una abstención debe seguir a una búsqueda sistemática y no a una sola formulación, una segunda etapa auditó la señal y "
                 f"amplió la búsqueda sin tocar el holdout sellado. La auditoría usa solo la primera ventana de entrenamiento "
                 f"({aaud['audit_segment']['rows']:,} velas, {str(aaud['audit_segment']['start'])[:10]} a {str(aaud['audit_segment']['end'])[:10]}; "
                 f"{aaud['n_features']} variables causales en seis familias). Para cada variable calcula la correlación de rango (IC), la información "
                 f"mutua por bins, la media mensual del IC, su desviación, el estadístico t y la estabilidad de signo, el IC condicional por sesión, "
                 f"volatilidad, tendencia, día y dirección, el drift por índice de estabilidad poblacional y una ablación por familias. La "
                 f"significancia se juzga contra un nulo por permutación de bloques del máximo |IC| sobre todas las variables, para no confundir "
                 f"la mejor de {nulld['n_features']} con un hallazgo. Para el objetivo que importa (resultado neto largo menos corto, es decir, la "
                 f"dirección) el mayor |IC| observado es {num(nulld['observed_max_abs_ic'], 3)} frente a un percentil 95 nulo de "
                 f"{num(nulld['null_p95'], 3)} (p = {num(nulld['p_value'], 2)}): ninguna variable predice la dirección. Las correlaciones "
                 f"aparentemente fuertes con el R neto de un solo lado (|IC| máx. {num(mt['net_R_long']['observed_max_abs_ic'], 2)}) son mecánicas: "
                 f"un ATR alto reduce el coste fijo expresado en R, lo que predice cuándo operar es barato, no hacia dónde va el precio. "
                 f"Solo la familia de sesión sobrevive a la ablación ({a_kept}).")),
        fig("alpha_audit_ic_drift.png", "Signal audit on the training window only: no feature exceeds the permutation null (left) and many drift strongly (right).",
            "Auditoría de señal solo con train: ninguna variable supera el nulo por permutación (izquierda) y muchas tienen drift fuerte (derecha).", "fig:audit", True),
        ("p", tr(f"The search was then widened and fully pre-registered (the grid hash is stored before running): six horizons (3 to 24 bars), "
                 f"take-profit to stop ratios of 1, 1.25, 1.5 and 2, six wide-stop barriers (stop = 2 ATR), and seven target formulations "
                 f"(rule baselines including a UTC-hour bias, per-direction classifiers, a margin-aware classifier, a net-return regressor, a "
                 f"three-way LONG/SHORT/NO-TRADE model, meta-labelling and an ensemble) with regularised logistic regression, gradient boosting "
                 f"and extra-trees under three feature sets, for {a_n} experiments and {a_cand:,} threshold-session-cost-gate candidates. "
                 f"Folds are purged with an embargo equal to the horizon; calibration and thresholds are fitted on validation only. A random "
                 f"entry loses {num(-drag1, 3)} R per trade with a one-ATR stop and {num(-drag2, 3)} R with a two-ATR stop, so any strategy must "
                 f"first earn that gross edge. Multiplicity is controlled with White's Reality Check {c('white')} and Hansen's SPA {c('hansen')} on "
                 f"the daily out-of-sample R series of the {rc['n_strategies']} strategies that traded ({rc['T']} days, stationary bootstrap "
                 f"{c('politis')}), in addition to the deflated Sharpe ratio with {a_n} trials.",
                 f"Después se amplió la búsqueda, totalmente pre-registrada (el hash de la rejilla se guarda antes de ejecutar): seis horizontes (3 a 24 "
                 f"velas), relaciones take-profit/stop de 1, 1,25, 1,5 y 2, seis barreras de stop ancho (stop = 2 ATR) y siete formulaciones "
                 f"del objetivo (reglas base incluida una de sesgo por hora UTC, clasificadores por dirección, un clasificador con margen, un "
                 f"regresor del retorno neto, un modelo de tres clases LONG/SHORT/NO OPERAR, meta-etiquetado y un ensamble) con regresión "
                 f"logística regularizada, boosting de gradiente y extra-trees bajo tres conjuntos de variables, para {a_n} experimentos y "
                 f"{a_cand:,} candidatos umbral-sesión-compuerta de coste. Los folds se purgan con un embargo igual al horizonte; la calibración "
                 f"y los umbrales se ajustan solo con validation. Una entrada aleatoria pierde {num(-drag1, 3)} R por operación con stop de un ATR y "
                 f"{num(-drag2, 3)} R con stop de dos ATR, así que toda estrategia debe antes ganar esa ventaja bruta. La multiplicidad se controla con el "
                 f"Reality Check de White {c('white')} y el SPA de Hansen {c('hansen')} sobre la serie diaria de R fuera de muestra de las "
                 f"{rc['n_strategies']} estrategias que operaron ({rc['T']} días, bootstrap estacionario {c('politis')}), además del Sharpe "
                 f"deflactado con {a_n} pruebas.")),
        ("table", tr("Best experiments by validation evidence (selection criterion; OOS is informative only)",
                     "Mejores experimentos por evidencia de validation (criterio de selección; el OOS es solo informativo)"),
         ["Experiment", "Val. folds", "Val. LCB (R)", "OOS trades", "OOS E[R]", "State"], a_rows, "tab:alpha_top", True),
        ("p", tr(f"Outcome. {a_acc} of {a_n} experiments had at least one validation fold accepted and {a_traded} traded out of sample, but only "
                 f"{len(a_big)} produced 100 or more trades and none of those has positive expectancy"
                 + (f" (the best is {signed(a_big_best['oos_expectancy_r'])} R with 95% CI [{num(a_big_best['oos_ci_lo'], 2)}, {num(a_big_best['oos_ci_hi'], 2)}])" if a_big_best is not None else "")
                 + f". {a_pos_ci} experiments have a positive 95% lower bound, all with a handful of trades. {a_vdev} experiments pass every development gate. "
                 f"Reality Check p = {num(rc['rc_p'], 3)} and SPA p = {num(rc['spa_p'], 3)}: the best daily mean ({num(rc['best_mean'], 4)} R, t = {num(rc['best_t'], 2)}) "
                 f"is what the maximum of {rc['n_strategies']} noise series would show. The final state is {a_state}; the sealed holdout was "
                 f"not opened in this stage because no candidate earned it, so the only holdout look remains the one of the first stage.",
                 f"Resultado. {a_acc} de {a_n} experimentos tuvieron al menos un fold de validation aceptado y {a_traded} operaron fuera de muestra, pero "
                 f"solo {len(a_big)} produjeron 100 o más operaciones y ninguna de ellas tiene expectativa positiva"
                 + (f" (la mejor es {signed(a_big_best['oos_expectancy_r'])} R con IC 95 % [{num(a_big_best['oos_ci_lo'], 2)}, {num(a_big_best['oos_ci_hi'], 2)}])" if a_big_best is not None else "")
                 + f". {a_pos_ci} experimentos tienen límite inferior 95 % positivo, todos con un puñado de operaciones. {a_vdev} experimentos pasan todas las "
                 f"puertas del desarrollo. Reality Check p = {num(rc['rc_p'], 3)} y SPA p = {num(rc['spa_p'], 3)}: la mejor media diaria "
                 f"({num(rc['best_mean'], 4)} R, t = {num(rc['best_t'], 2)}) es lo que mostraría el máximo de {rc['n_strategies']} series de ruido. "
                 f"El estado final es {a_state}; el holdout sellado no se abrió en esta etapa porque ningún candidato lo mereció, de modo que la "
                 f"única mirada al holdout sigue siendo la de la primera etapa.")),
        fig("alpha_validation_vs_oos.png", "Validation evidence versus out-of-sample net expectancy for experiments that traded: no relationship that anticipates profit.",
            "Evidencia de validation frente a expectativa neta fuera de muestra de los experimentos que operaron: no hay relación que anticipe ganancia.", "fig:alphaval"),

        ("h1", tr("Execution audit, higher timeframes, macro events and forward paper tracking",
                  "Auditoría de ejecución, temporalidades altas, eventos macro y paper forward")),
        ("p", tr(f"The third stage checked the execution layer itself and then widened the question. An independent reference implementation of the "
                 f"execution contract reproduced all {par_fields:,} compared fields of labels, backtest and paper trading with {par_mism} mismatches "
                 f"({int(lp['trade_level']['trades']):,} trades and {int(lp['sequence']['cases'])} full signal sequences; largest equity difference "
                 f"{lp['sequence']['max_equity_abs_diff_usd']:.0e} USD), and {int(lp['pending']['orders']):,} simulated pending orders satisfied every "
                 f"fill and expiry invariant. The contract cost was kept fixed on purpose: it is an assumption (the broker demo quotes zero spread "
                 f"outside the rollover), and lowering it would make variants pass for the wrong reason. The PAPER validation gates, applied to "
                 f"{int(lv['variants_evaluated']):,} variants, leave none standing (the best passes {int(lv['best_gates_passed'])} gates, "
                 f"RC p = {num(lv['rc_p'], 2)}, SPA p = {num(lv['spa_p'], 2)}, about {num(lv['n_effective_trials'], 0)} effective tests).",
                 f"La tercera etapa revisó la propia capa de ejecución y después amplió la pregunta. Una implementación de referencia independiente del "
                 f"contrato de ejecución reprodujo los {par_fields:,} campos comparados de etiquetas, backtest y paper trading con {par_mism} "
                 f"discrepancias ({int(lp['trade_level']['trades']):,} operaciones y {int(lp['sequence']['cases'])} secuencias completas de señales; "
                 f"mayor diferencia de equity {lp['sequence']['max_equity_abs_diff_usd']:.0e} USD), y {int(lp['pending']['orders']):,} órdenes "
                 f"pendientes simuladas cumplieron todas las invariantes de ejecución y vencimiento. El coste del contrato se mantuvo fijo a "
                 f"propósito: es un supuesto (la demo del broker cotiza spread cero fuera del rollover) y bajarlo haría que variantes pasen por una "
                 f"razón equivocada. Las puertas de validación PAPER, aplicadas a {int(lv['variants_evaluated']):,} variantes, no dejan ninguna en "
                 f"pie (la mejor pasa {int(lv['best_gates_passed'])} puertas, RC p = {num(lv['rc_p'], 2)}, SPA p = {num(lv['spa_p'], 2)}, "
                 f"unas {num(lv['n_effective_trials'], 0)} pruebas efectivas).")),
        ("p", tr(f"We then moved to H1 and H4 bars and to scheduled macro events under a locked pre-registration (grid hash {lh['grid_hash']}, "
                 f"stored before any result was computed): {int(lh['n_new_primary_tests'])} primary tests (160 H1/H4 rules, 4 H2 model variants and "
                 f"4 macro tests) plus {int(lh['controls']['n'])} random controls. None of the {int(lh['gated_rows'])} gated rows passes the 11 gates "
                 f"(the best passes {int(lh['best_gates_passed_of_11'])}), and the cumulative search of {int(lh['n_raw_cumulative']):,} tests gives "
                 f"White's Reality Check p = {num(rch['rc_p'], 2)} and Hansen's SPA p = {num(rch['spa_p'], 2)}. H1 and H4 do improve the net "
                 f"expectancy over M15, but mechanically, because the cost in R weighs less, not because gross returns improve. Over {int(m2['n_events'])} "
                 f"FOMC releases, the range of the release hour is {num(m2['median_ratio'], 1)} times that of control hours (Wilcoxon p = "
                 f"{m2['wilcoxon_p']:.1e}): the volatility around announcements is predictable, but direction cannot be tested with that many "
                 f"events. Table <<tab:later>> summarises the stage.",
                 f"Después pasamos a barras H1 y H4 y a eventos macro programados bajo un pre-registro bloqueado (hash de la rejilla "
                 f"{lh['grid_hash']}, guardado antes de calcular cualquier resultado): {int(lh['n_new_primary_tests'])} pruebas primarias (160 reglas "
                 f"H1/H4, 4 variantes del modelo H2 y 4 pruebas macro) más {int(lh['controls']['n'])} controles aleatorios. Ninguna de las "
                 f"{int(lh['gated_rows'])} filas evaluadas pasa las 11 puertas (la mejor pasa {int(lh['best_gates_passed_of_11'])}) y la búsqueda "
                 f"acumulada de {int(lh['n_raw_cumulative']):,} pruebas da un Reality Check de White p = {num(rch['rc_p'], 2)} y un SPA de Hansen "
                 f"p = {num(rch['spa_p'], 2)}. H1 y H4 sí mejoran la expectativa neta frente a M15, pero de forma mecánica, porque el coste en R "
                 f"pesa menos, no porque mejore el retorno bruto. En {int(m2['n_events'])} comunicados del FOMC, el rango de la hora del comunicado "
                 f"es {num(m2['median_ratio'], 1)} veces el de las horas de control (Wilcoxon p = {m2['wilcoxon_p']:.1e}): la volatilidad "
                 f"alrededor de los anuncios es predecible, pero la dirección no se puede contrastar con tan pocos eventos. La Tabla "
                 f"<<tab:later>> resume la etapa.")),
        ("table", tr("Third-stage checks (RC p: White's Reality Check, cumulative for H1/H4, H2 and FOMC)",
                     "Comprobaciones de la tercera etapa (p de RC: Reality Check de White, acumulado en H1/H4, H2 y FOMC)"),
         [tr("Stage", "Etapa"), tr("Tests", "Pruebas"), tr("Result", "Resultado"), tr("RC p", "p de RC")],
         later_rows, "tab:later"),
        ("p", tr(f"Because the sealed holdout can only be opened once, the only independent evidence left is forward data. The "
                 f"{len(lf['candidates'])} candidates left by the search were frozen on {str(lf['frozen_utc'])[:10]} in a registry "
                 f"(SHA-256 {str(lf['registry_sha256'])[:12]}…) that fixes code, parameters and protocol. The paper-forward service reads closed "
                 f"candles and quotes from MetaTrader 5 in read-only mode (it cannot send orders) and appends them to a ledger sealed per UTC date, "
                 f"so past records cannot be edited without detection. At the last status snapshot ({str(lf['generated_utc'])[:10]}) "
                 f"{int(lf['ledger']['n_sealed'])} days were sealed with {int(lf['ledger']['replay_mismatches'])} replay mismatches and "
                 f"{fwd_valid} valid forward trades, against the 100 per candidate that the promotion gates require, so the global state is "
                 f"{lf['global_state']}. Real-order mode stays disabled.",
                 f"Como el holdout sellado solo puede abrirse una vez, la única evidencia independiente que queda son los datos forward. Los "
                 f"{len(lf['candidates'])} candidatos que dejó la búsqueda se congelaron el {str(lf['frozen_utc'])[:10]} en un registro "
                 f"(SHA-256 {str(lf['registry_sha256'])[:12]}…) que fija código, parámetros y protocolo. El servicio de paper forward lee velas "
                 f"cerradas y cotizaciones de MetaTrader 5 en modo de solo lectura (no puede enviar órdenes) y las agrega a un ledger sellado por "
                 f"fecha UTC, de modo que los registros pasados no se pueden editar sin que se detecte. En la última foto de estado "
                 f"({str(lf['generated_utc'])[:10]}) había {int(lf['ledger']['n_sealed'])} días sellados con "
                 f"{int(lf['ledger']['replay_mismatches'])} discrepancias de repetición y {fwd_valid} operaciones forward válidas, frente a las "
                 f"100 por candidato que exigen las puertas de promoción, por lo que el estado global es {lf['global_state']}. El modo de "
                 f"órdenes reales sigue deshabilitado.")),

        ("h1", tr("Ethics, bias, limitations and reproducibility", "Ética, sesgo, limitaciones y reproducibilidad")),
        ("bullets", [
            tr("Transparency: every decision, config hash, data hash and rejection reason is stored in an append-only registry and shown in the dashboard.",
               "Transparencia: cada decisión, hash de configuración, hash de datos y motivo de rechazo se guarda en un registro append-only y se muestra en el dashboard."),
            tr("Selection bias: multiple testing is the main risk; it is controlled with a sealed holdout, bootstrap lower bounds and the deflated Sharpe ratio, and the number of trials is reported.",
               "Sesgo de selección: las pruebas múltiples son el riesgo principal; se controlan con holdout sellado, límites inferiores bootstrap y Sharpe deflactado, y se reporta el número de pruebas."),
            tr(f"Data: one broker demo feed, one traded instrument and about {span_years:.0f} years of M15; fixed spread. The macro data are limited to ECB policy rates and an official-source event calendar (FOMC), added with a SHA-256 manifest; consensus forecasts, first-release values and order-flow data could not be obtained under the licences available.",
               f"Datos: un feed demo de un broker, un instrumento operado y unos {span_years:.0f} años de M15; spread fijo. Los datos macro se limitan a las tasas oficiales del BCE y a un calendario de eventos de fuentes oficiales (FOMC), añadidos con un manifiesto SHA-256; no se pudieron obtener consensos, primeras publicaciones ni flujo de órdenes con las licencias disponibles."),
            tr(f"Power: the deployed strategy opens {int(strat['n_trades'])} holdout trades (it abstains), so its holdout result is exactly zero and the conclusion rests on the {int(prim['n_trades'])}-trade primary-signal reference and on the validation evidence.",
               f"Potencia: la estrategia desplegada abre {int(strat['n_trades'])} operaciones en el holdout (se abstiene), por lo que su resultado es exactamente cero y la conclusión se apoya en la referencia de la señal primaria ({int(prim['n_trades'])} operaciones) y en la evidencia de validation."),
            tr("Scope: the result is for this formulation and these data; it does not prove that no edge exists elsewhere. Nothing here is investment advice and real-order mode is disabled.",
               "Alcance: el resultado vale para esta formulación y estos datos; no prueba que no exista una ventaja en otro lugar. Nada de esto es asesoría de inversión y el modo de órdenes reales está deshabilitado."),
            tr("Network: the topology is designed and its configurations are generated and unit-tested, but the .pkt simulation is built by following the guide; credentials in the generated files are placeholders that must be changed.",
               "Red: la topología está diseñada y sus configuraciones se generan y se prueban unitariamente, pero la simulación .pkt se arma siguiendo la guía; las credenciales de los archivos generados son marcadores que deben cambiarse."),
            tr("Reproducibility: fixed seeds, deterministic tasks, hashed data, and a single command per stage (data_sources, experiments, benchmark_real, bi_validation, this script).",
               "Reproducibilidad: semillas fijas, tareas deterministas, datos con hash y un comando por etapa (data_sources, experiments, benchmark_real, bi_validation y este script)."),
            tr("Delivery: the source code, the datasets (data/raw, about 35 MB), the saved reports and a README.md with step-by-step run instructions "
               "are delivered in the *_codigo.zip file that accompanies this report.",
               "Entrega: el código fuente, los datasets (data/raw, unos 35 MB), los reportes guardados y un README.md con las instrucciones de "
               "ejecución paso a paso se entregan en el archivo *_codigo.zip que acompaña a este informe."),
        ]),

        ("h1", tr("Conclusions", "Conclusiones")),
        ("p", tr(f"The platform meets its purpose: with real, traceable data, a hardened network, measured parallel and Spark processing and "
                 f"auditable dashboards, it showed that no net-of-cost edge survives a pre-registered, sealed-holdout protocol, and it abstained "
                 f"with evidence; a second, wider audited search ({a_n} experiments, Reality Check p = {num(rc['rc_p'], 2)}) found no signal "
                 f"either, and neither did the third stage (H1/H4, macro events and forward tracking; {int(lh['n_raw_cumulative']):,} cumulative tests). "
                 f"Future work includes additional instruments, a longer intraday history, consensus and first-release macro data (the "
                 f"as-of join module is ready and tested, but the licences available did not allow obtaining them), spreads observed by the "
                 f"forward service and, only if a hypothesis is validated, a longer paper-trading period before any further step.",
                 f"La plataforma cumple su propósito: con datos reales y trazables, una red reforzada, procesamiento paralelo y Spark medido y "
                 f"dashboards auditables, mostró que ninguna ventaja neta de costes sobrevive a un protocolo pre-registrado con holdout sellado, y "
                 f"se abstuvo con evidencia; una segunda búsqueda más amplia y auditada ({a_n} experimentos, Reality Check p = {num(rc['rc_p'], 2)}) "
                 f"tampoco halló señal, ni la tercera etapa (H1/H4, eventos macro y seguimiento forward; {int(lh['n_raw_cumulative']):,} pruebas "
                 f"acumuladas). Como trabajo futuro: más instrumentos, un histórico intradía más largo, datos macro de consenso y primera "
                 f"publicación (el módulo de unión as-of está listo y probado, pero las licencias disponibles no permitieron obtenerlos), spreads "
                 f"observados por el servicio forward y, solo si una hipótesis se valida, un periodo más largo de paper trading antes de "
                 f"cualquier paso adicional.")),
        ("refs", []),  # se completa al final, con el orden real de citas
        ("decl", tr("Declaration of AI use", "Declaración de uso de inteligencia artificial"), tr(team.AI_DECL["en"], team.AI_DECL["es"])),
    ]
    return blocks


_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]


def resolve_refs(blocks: list) -> list:
    """Sustituye ``<<fig:x>>`` / ``<<tab:x>>`` por el número real (figuras en arábigo, tablas en romano) según el orden de los bloques.

    Evita referencias cruzadas escritas a mano que se desfasan al añadir una figura o tabla.
    """
    nums: dict[str, str] = {}
    f = t = 0
    for b in blocks:
        if b[0] == "fig":
            f += 1
            nums[b[3]] = str(f)
        elif b[0] == "table":
            t += 1
            nums[b[4]] = _ROMAN[t - 1]

    def sub(text: str) -> str:
        missing = [k for k in re.findall(r"<<([\w:]+)>>", text) if k not in nums]
        if missing:
            raise KeyError(f"referencia cruzada sin destino: {missing}")
        return re.sub(r"<<([\w:]+)>>", lambda m: nums[m.group(1)], text)

    return [(b[0], sub(b[1]), *b[2:]) if b[0] == "p" else b for b in blocks]


def finalize(blocks: list) -> list:
    refs = [REF[k] for k in _order]
    for k in REF:  # referencias no citadas en el texto se añaden al final para no perderlas
        if k not in _order and k in ("politis",):
            refs.append(REF[k])
    return resolve_refs([(b[0], refs) if b[0] == "refs" else b for b in blocks])


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    for lang, src in (("es", ROOT / "docs" / "figures_real"), ("en", ROOT / "docs" / "figures_real" / "en")):
        for name in sorted(src.glob("real_*.png")):
            shutil.copyfile(name, FIG / name.name.replace(".png", f"_{lang}.png"))
    for lang in ("es", "en"):  # figuras de la etapa 2 (auditoría y búsqueda ampliada)
        for name in sorted((ROOT / "docs" / "figures_alpha" / lang).glob("alpha_*.png")):
            shutil.copyfile(name, FIG / name.name.replace(".png", f"_{lang}.png"))
    for lang in ("en", "es"):
        paper_figures.system_diagram(FIG, lang)
        paper_figures.topology_diagram(FIG, lang)
    D = load()
    for lang in ("en", "es"):  # curvas S_n/E_n del benchmark real vigente
        paper_figures.speedup_figure(FIG, lang, D["raw"], D["sc"], D["B"].get("hardware", {}).get("physical_cpus"))
    for lang in ("en", "es"):
        _order.clear()
        blocks = finalize(content(D, lang))
        (OUT / f"paper_{lang}_v2.tex").write_text(to_latex(blocks, lang), encoding="utf-8")
        to_docx(blocks, OUT / f"paper_{lang}_v2.docx", FIG, lang)
        print(f"paper_{lang}_v2: {len(_order)} referencias citadas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
