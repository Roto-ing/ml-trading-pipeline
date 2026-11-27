# Este archivo: escribe el documento de resultados de H1/H4 y macro.
"""Genera ``docs/RESULTADOS_H1_H4_MACRO.md`` a partir de la validación acumulada (``htf_multiplicity``). Cada cifra sale de los CSV/JSON de las corridas; el texto no cambia el veredicto."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alpha_data import PROJECT_ROOT
from .multiplicity_report import _md
from .paper_validation import GATES

ALL_GATES = GATES + ["G10_rc_spa", "G11_parity"]
GATE_LABEL = {"G1_trades>=100": "G1 ≥ 100 operaciones", "G2_expectancy>0": "G2 expectativa > 0", "G3_lcb95>0": "G3 LCB95 > 0", "G4_pf>=1.10": "G4 PF ≥ 1.10", "G5_pos_folds>=3of4": "G5 ≥ 3/4 folds +",
              "G6_no_fold>50%": "G6 ningún fold > 50 %", "G7_x1.5>0": "G7 ×1.5 > 0", "G8_dd<=15%": "G8 DD ≤ 15 %", "G9_psr>=.95&dsr>=.90": "G9 PSR ≥ .95 y DSR ≥ .90", "G10_rc_spa": "G10 RC y SPA ≤ 0.10",
              "G11_parity": "G11 paridad"}


def _f(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "—" if not np.isfinite(v) else f"{v:.{nd}g}"


def _short(v: str) -> str:
    return v.split(":", 1)[1] if ":" in v else v


def _failed(row: pd.Series) -> str:
    bad = [GATE_LABEL[g].split(" ")[0] for g in ALL_GATES if not bool(row[g])]
    return ", ".join(bad) if bad else "ninguna"


def _rule_table(res: pd.DataFrame) -> pd.DataFrame:
    big = res[res["conf_n"] >= 100]
    t = big.groupby(["tf", "rule"]).agg(variantes=("variant", "size"), mediana_R_neto=("conf_mean_r", "median"), mejor_R_neto=("conf_mean_r", "max"), mediana_R_bruto_mid=("conf_gross_r_mid", "median"),
                                          mediana_coste_R=("conf_cost_r", "median")).reset_index()
    return t


def _mini(df: pd.DataFrame, cols: list[str], nd: int = 3) -> str:
    return _md(df[cols], nd)


def forward_info(root: Path | None = None) -> dict[str, Any] | None:
    """Registro congelado y último estado del paper forward (``None`` si aún no se congeló). El documento solo cita lo que está en esos archivos."""
    base = (root or PROJECT_ROOT) / "reports" / "paper_forward"
    reg_p, st_p = base / "REGISTRY.json", base / "STATUS_LATEST.json"
    if not reg_p.exists():
        return None
    return {"registry": json.loads(reg_p.read_text(encoding="utf-8")), "status": json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else None}


def _forward_bullet(fw: dict[str, Any] | None) -> str:
    if fw is None:
        return "* **Paper forward:** el registro de candidatos aún no se ha congelado (`python -m ml_trading_pipeline.paper_forward freeze`); 0 operaciones forward. Ver `docs/PAPER_FORWARD_H1_H4.md`."
    reg, st = fw["registry"], fw["status"]
    head = (f"* **Paper forward:** {len(reg['candidates'])} candidatos congelados en `RESEARCH_ONLY` el {reg['frozen_utc'][:16].replace('T', ' ')} UTC (registro `{reg['registry_sha256'][:12]}…`); "
            f"la evidencia son solo velas de fechas posteriores al 2026-11-06 (apertura > `{reg['forward_after'][:16].replace('T', ' ')} UTC`) y sin reentrenar. ")
    if not st or not st["data"]["n_m15"]:
        return head + "Al generar este documento **no hay velas forward en el ledger: 0 operaciones forward** (la evidencia inicial exige ≥ 100 por candidato). Ver `docs/PAPER_FORWARD_H1_H4.md`."
    n_tr = ", ".join(f"`{c['id']}` {int(c['n'])}" for c in st["candidates"])
    return head + (f"Al generar este documento: {st['data']['n_m15']} velas M15 forward ({st['data']['first_m15']} → {st['data']['last_m15']}); operaciones hipotéticas cerradas: {n_tr}; "
                   "la evidencia inicial exige ≥ 100 por candidato. Ver `docs/PAPER_FORWARD_H1_H4.md`.")


def write_results_markdown(ctx: dict[str, Any], path: Path) -> None:
    S, gates, ctrl, counts = ctx["summary"], ctx["gates"], ctx["ctrl"], ctx["pass_counts"]
    tfs, ref, dsr, sens, new = ctx["tfs"], ctx["ref"], ctx["dsr"], ctx["sens"], ctx["new"]
    res, h2t, h2s, h3, m3 = new["res"], new["h2t"], new["h2s"], new["h3"], new["m3"]
    macro = new["macro_summary"]
    rcn, rcc = S["reality_check_new"], S["reality_check_cumulative"]
    eff_c, eff_n = S["effective_trials_cumulative"], S["effective_trials_new"]
    htf_id, macro_id = Path(S["htf_run"]).name, Path(S["macro_run"]).name
    gated_rows = gates[gates["source"] == "htf"]
    big = gated_rows[gated_rows["n"] >= 100].sort_values("mean_r", ascending=False)
    n_traded = int((res["conf_n"] > 0).sum())
    n_ge100 = int((res["conf_n"] >= 100).sum())
    top_gates = gates.sort_values(["gates_passed_of_11", "mean_r"], ascending=False).iloc[0]
    lcb_pos = big[big["ci_lo"] > 0]
    sel = new["htf_summary"].get("selected_by_discovery", {})
    m1, m2 = macro["m1_m2"][0], macro["m1_m2"][1]
    al, pl_m, pl_p = macro["alignment"], macro["placebos"]["placebo_minus3h"], macro["placebos"]["placebo_plus2h"]
    tfs_idx = tfs.set_index("tf")
    ref_idx = ref.set_index("familia")
    m15_rules = ref_idx.loc["hipótesis económicas (reglas)"]
    h1_ref, h4_ref = ref_idx.loc["H1 pre-registrado (reglas)"], ref_idx.loc["H4 pre-registrado (reglas)"]
    cost_prof = None
    pv = Path(S["old_family"]["etapa3"]).parents[2] / "reports" / "PAPER_VALIDATION_LATEST.json"
    if pv.exists():
        d = Path(json.loads(pv.read_text(encoding="utf-8"))["path"])
        d = d if d.is_absolute() else pv.parents[1] / d
        if (d / "timeframe_cost_profile.csv").exists():
            cost_prof = pd.read_csv(d / "timeframe_cost_profile.csv")
    m15_cost = f"{float(cost_prof.iloc[0]['cost_r_median']):.2f}" if cost_prof is not None and len(cost_prof) else "≈ 0.25"
    best_row = big.iloc[0] if len(big) else None
    sens_best =sens[sens["variant"] == _short(best_row["variant"])] if best_row is not None else pd.DataFrame()
    neg_blocks = [int(b) for b in sens_best.loc[~sens_best["lcb_positive"], "mean_block_trades"]] if len(sens_best) else []
    dsr_col = next((c for c in dsr.columns if c.startswith("dsr_n_eff=")), None)
    idx_days = pd.DatetimeIndex(new["x1"].index)
    years = max((idx_days[-1] - idx_days[0]).days, 1) / 365.25

    L: list[str] = []
    A = L.append
    A("# Resultados H1/H4 + H2 + macro (FOMC): validación acumulada y estado")
    A("")
    A(f"> Generado por `python -m ml_trading_pipeline.htf_multiplicity` (corrida `{S['run_id']}`) a partir de la corrida H1/H4 `{htf_id}` y del estudio FOMC `{macro_id}`. Preregistro `htf-prereg-v1` "
      f"(hash de la cuadrícula `{S['grid_hash']}`, `docs/PREREGISTRO_H1_H4_MACRO.md`, bloqueado **antes** de calcular ningún resultado). **Holdout sellado: 0 filas leídas** (`HOLDOUT_LOOKS_BEFORE = 1`: ya no es evidencia independiente).")
    A("")
    A(f"## Decisión: **{S['state']}**")
    A("")
    reason = str(S["reason"])
    A(f"{reason[:1].upper() + reason[1:]}. No se promueve ninguna variante, no se habilita `--mode real`, no se envían órdenes y no se promete rentabilidad.")
    A("")
    A("### En una página")
    A("")
    A(f"* **Cobertura.** Se ejecutaron las **{S['n_new_primary_tests']} pruebas primarias** pre-registradas (160 H1/H4 + 4 H2 + 4 macro) y 16 controles aleatorios. De las 160 variantes H1/H4, **{n_traded}** operaron en la ventana OOS "
      f"(las 32 `BIAS_*` no operan: ninguna hora/día alcanzó |t| ≥ 2) y **{n_ge100}** tuvieron ≥ 100 operaciones (G1). Las demás se reportan como «sin potencia», no se descartan.")
    A(f"* **Puertas.** **{S['variants_passing_g1_to_g9']} de {S['gated_rows']}** filas superan G1–G9; **{S['variants_passing_all_gates']}** superan G1–G11. La que más puertas supera (**{int(top_gates['gates_passed_of_11'])} de 11**) es "
      f"`{_short(top_gates['variant'])}` (n = {int(top_gates['n'])}, expectativa {_f(top_gates['mean_r'])} R) y falla: {_failed(top_gates)}.")
    if best_row is not None:
        A(f"* **Único LCB95 > 0 entre las variantes con ≥ 100 operaciones:** " + (", ".join(f"`{_short(v)}`" for v in lcb_pos['variant']) if len(lcb_pos) else "ninguno")
          + f". Con {len(big)} variantes de ≥ 100 operaciones y un IC95 % bilateral se esperan ≈ {0.025 * len(big):.1f} por azar solo (cota si fueran independientes); "
          + (f"la cuota de su mejor fold es {_f(best_row['best_fold_share'])} (G6 exige ≤ 0.5) y la sensibilidad al bloque (§5) da LCB ≤ 0 con bloques de " + (", ".join(map(str, neg_blocks)) or "ninguno") + " operaciones." if len(lcb_pos) else ""))
    A(f"* **Multiplicidad.** Con las {S['n_old_variants']} variantes previas, la búsqueda acumulada es de **{S['n_raw_cumulative']}** pruebas ({eff_c['n_with_trades']} con operaciones; número efectivo ≈ {eff_c['n_eff_participation']:.0f} por ratio "
      f"de participación, {eff_c['n_eff_clusters']:.0f} por clústeres). **White RC p = {rcc['rc_p']:.3f}, Hansen SPA p = {rcc['spa_p']:.3f}** (solo la familia nueva: {rcn['rc_p']:.3f} / {rcn['spa_p']:.3f}). "
      f"El mejor DSR con el número efectivo de pruebas es {_f(dsr[dsr_col].max() if dsr_col else float('nan'))} (la puerta exige ≥ 0.90).")
    A(f"* **¿H1/H4 mejora la expectativa neta frente a M15?** Sí en el neto, **no en el bruto**: la mediana de la expectativa neta de las variantes con ≥ 100 operaciones pasa de {_f(m15_rules['mediana_R_neto'])} R (reglas M15) "
      f"a {_f(h1_ref['mediana_R_neto'])} R (H1) y {_f(h4_ref['mediana_R_neto'])} R (H4); el coste en R cae a {_f(tfs_idx.loc['H1', 'mediana_coste_R'])} (H1) y {_f(tfs_idx.loc['H4', 'mediana_coste_R'])} (H4) frente a {m15_cost} en M15 (SL 1 ATR), "
      f"mientras que el R bruto (sin costes) mediano es {_f(tfs_idx.loc['H1', 'mediana_R_bruto_mid'])} (H1) y {_f(tfs_idx.loc['H4', 'mediana_R_bruto_mid'])} (H4): la mejora es **mecánica (el coste pesa menos)**, no una señal.")
    A(f"* **¿La macro aporta señal?** La **volatilidad** programada sí se comporta como se espera (`M2`: rango de la hora del comunicado ×{m2['median_ratio']:.1f} vs controles, p = {m2['wilcoxon_p']:.1e}, n = {m2['n_events']} FOMC); "
      f"la compresión previa (`M1`) es débil ({m1['median_ratio']:.2f}, p = {m1['wilcoxon_p']:.3f}, IC95 % de la mediana log {m1['median_log_ratio_ci95'][0]:.2f} … {m1['median_log_ratio_ci95'][1]:.2f}: incluye 0 y no sobrevive a 4 pruebas). "
      f"**Dirección:** `M3` (n = {int(m3['conf_n'].iloc[0])} operaciones en confirmación) no muestra expectativa neta > 0 ni en continuación ({_f(m3.loc[0, 'conf_mean_r'])} R) ni en reversión ({_f(m3.loc[1, 'conf_mean_r'])} R); con {m1['n_events']} eventos y sin consenso "
      f"la pregunta direccional **no es contestable con potencia**.")
    fw = forward_info()
    A(_forward_bullet(fw))
    A("")
    A("## 1. Qué es y qué no es evidencia")
    A("")
    A("* La **ventana de confirmación** (2024-06-10 → 2026-01-20) fue vista de forma agregada por las búsquedas M15 previas (etapa 3, anidada, hipótesis económicas) y el H1 heredado (`eurusd.csv`) se consultó en las etapas 1–2: "
      "sirve para **descartar**, no para validar de forma definitiva. Solo cuentan como evidencia independiente (1) barras posteriores a `2026-11-06` (paper forward) o (2) un bloque temporal completamente nuevo que no se haya consultado en ninguna etapa de diseño.")
    A("* Todo el pipeline (barras H1/H4, señales, tablas de sesgo, modelo H2, umbrales) se construye solo con barras de **desarrollo**; las tablas de sesgo y el modelo H2 se ajustan con el descubrimiento; la confirmación se mide una vez.")
    A("* El coste del contrato (0.8 pip + 7 USD/lote = 1.5 pip; ×1.5 = 2.25; ×2 = 3.0) **no se ha cambiado** para que ninguna variante pase, y es una suposición (la demo da spread 0 salvo en el rollover): el paper forward registrará el coste observado.")
    A("")
    A("## 2. H1 y H4: 160 variantes pre-registradas")
    A("")
    A(_md(tfs, 3))
    A("`esperadas_LCB>0_por_azar` = 0.025 × variantes con ≥ 100 operaciones (cota superior si las pruebas fueran independientes; no lo son, así que el número real de falsos positivos es mayor en varianza pero similar en media). "
      "Observado: H1 0 y H4 1: **compatible con el azar**.")
    A("")
    A("**Por regla** (variantes con ≥ 100 operaciones OOS; R neto por operación y R bruto = neto + coste):")
    A("")
    A(_md(_rule_table(res), 3))
    A("**Las diez variantes con más expectativa neta entre las de ≥ 100 operaciones (informativo; ninguna se promueve):**")
    A("")
    cols = ["variant", "n", "mean_r", "ci_lo", "pf", "pos_folds", "best_fold_share", "mean_r_x1_5", "gross_r_mid", "cost_r", "mean_r_gap_aware", "gates_passed_of_11"]
    top = big.head(10).copy()
    top["variant"] = top["variant"].map(_short)
    A(_md(top[cols], 3))
    A("`mean_r_gap_aware` descuenta el *gap-through-stop* (el contrato rellena el SL en el precio del stop aunque la barra abra más allá: optimista; se mide, no se corrige el contrato). La diferencia es pequeña en todas.")
    A("")
    A("## 3. ¿Mejora H1/H4 la expectativa neta frente a M15?")
    A("")
    A(_md(ref, 3))
    if cost_prof is not None:
        A("Coste de ida y vuelta en R con SL = 1 ATR por temporalidad (misma tabla de `AUDITORIA_VALIDACION_PAPER.md`):")
        A("")
        A(_md(cost_prof, 3))
    A(f"* La expectativa neta mediana mejora porque el denominador (el stop en pips) crece: el coste de 1.5 pip pesa {m15_cost} R en M15 (SL 1 ATR), {_f(tfs_idx.loc['H1', 'mediana_coste_R'])} R en H1 y {_f(tfs_idx.loc['H4', 'mediana_coste_R'])} R en H4 con las barreras de la cuadrícula.")
    A(f"* El **R bruto** mediano (neto + coste) es ≈ 0 en ambas ({_f(tfs_idx.loc['H1', 'mediana_R_bruto_mid'])} y {_f(tfs_idx.loc['H4', 'mediana_R_bruto_mid'])}): no hay una señal direccional que sobreviva al coste mejorado; reducir el coste lleva el neto desde claramente negativo a casi cero, no a positivo.")
    A(f"* Variantes con media neta > 0 entre las de ≥ 100 operaciones: M15 reglas {int(m15_rules['media>0'])}/{int(m15_rules['variantes_ge100'])}; H1 {int(h1_ref['media>0'])}/{int(h1_ref['variantes_ge100'])}; H4 {int(h4_ref['media>0'])}/{int(h4_ref['variantes_ge100'])}. "
      f"Con LCB95 > 0: {int(m15_rules['LCB95>0'])}, {int(h1_ref['LCB95>0'])} y {int(h4_ref['LCB95>0'])}. La comparación es **descriptiva** (reglas, barreras y número de variantes distintos), no un experimento pareado.")
    A("")
    A("## 4. Puertas G1–G11 sobre las 166 filas evaluadas (160 H1/H4 + 4 H2 + 2 `M3`)")
    A("")
    cc = counts.copy()
    cc["gate"] = cc["gate"].map(lambda g: GATE_LABEL.get(g, g))
    A(_md(cc, 3))
    A("G10 usa el Reality Check y el SPA **acumulados** (la familia nueva con las 1 220 variantes previas): la puerta más conservadora. "
      "G11 es la paridad exacta del contrato de ejecución (auditoría V2 sobre el contrato M15, 0 discrepancias); H1/H4 usan el mismo kernel (`compute_outcomes`) pero no pasaron por esa auditoría de 11.98 M comparaciones (ver §11). "
      "Complemento: el motor del paper forward (`forward_engine`, que es el que producirá la evidencia independiente) reproduce **operación por operación** el batch de investigación de 5 candidatos × 3 multiplicadores de coste sobre "
      "barras de desarrollo (`tests/test_paper_forward.py::test_forward_engine_equals_the_research_batch_trade_by_trade_on_development_bars`); eso no sustituye a G11 en este documento, solo acota el riesgo de divergencia entre investigación y forward.")
    A("")
    A("**Las diez filas que más puertas superan** (con cualquier número de operaciones; las de < 100 operaciones pueden «superar» varias por pura casualidad de muestras pequeñas, por eso existe G1):")
    A("")
    t10 = gates.sort_values(["gates_passed_of_11", "mean_r"], ascending=False).head(10).copy()
    t10["variant"] = t10["variant"].map(_short)
    t10["puertas_que_fallan"] = t10.apply(_failed, axis=1)
    A(_md(t10[["variant", "n", "mean_r", "ci_lo", "pf", "pos_folds", "best_fold_share", "mean_r_x1_5", "psr", "dsr_n_eff", "gates_passed_of_11", "puertas_que_fallan"]], 3))
    A("")
    A("## 5. Multiplicidad: Reality Check, SPA, número efectivo de pruebas y DSR")
    A("")
    rows = [("familia nueva (H1/H4 + H2 + M3)", rcn)] + [(f"familia nueva, bloque {b} d", v) for b, v in S["reality_check_new_by_block"].items()] + [("**acumulada (1 220 previas + nueva)**", rcc)] + \
           [(f"acumulada, bloque {b} d", v) for b, v in S["reality_check_cumulative_by_block"].items()] + [("nueva, costes ×1.5", S["reality_check_x1_5_new"]), ("acumulada, costes ×1.5 (experimentos + nueva)", S["reality_check_x1_5_cumulative"])]
    A(_md(pd.DataFrame([{"conjunto": n, "estrategias": v["n_strategies"], "días OOS": v["T"], "RC p": v["rc_p"], "SPA p": v["spa_p"], "mejor media diaria (R/día)": v["best_mean"], "t del mejor": v["best_t"]} for n, v in rows]), 4))
    no_col = int(S["n_raw_cumulative"]) - int(eff_c["n_total"])
    A(f"* **Número efectivo de pruebas:** la matriz diaria acumulada tiene {eff_c['n_total']} columnas ({S['n_raw_cumulative']} pruebas contadas; {no_col} no tienen columna porque no generan operaciones: las pruebas de volatilidad `M1`/`M2` "
      f"no son estrategias y las variantes H2 sin umbral aceptado no operan), {eff_c['n_with_trades']} con operaciones, **{eff_c['n_eff_participation']:.1f}** efectivas por ratio de participación y {eff_c['n_eff_clusters']:.0f} por clústeres (|ρ| > 0.5); "
      f"familia nueva {eff_n['n_with_trades']} con operaciones y {eff_n['n_eff_participation']:.1f} efectivas. DSR con n bruto = {S['n_raw_cumulative']} y con n efectivo (las dos columnas, para que ninguna conclusión dependa de cuál se elija):")
    A("")
    A(_md(dsr.assign(variant=dsr["variant"].map(_short)), 3))
    A("**Sensibilidad del IC95 % por bloques** (media de bloque en operaciones; 1 = remuestreo independiente) para las mejores variantes y las elegidas por descubrimiento:")
    A("")
    A(_md(sens[sens["mean_block_trades"] <= sens["n_trades"] / 2], 3))
    A("Solo se muestran bloques ≤ n/2 (un bloque del tamaño de la muestra no es interpretable; el CSV `block_size_sensitivity.csv` los conserva). "
      "Un resultado que solo es significativo con ciertos tamaños de bloque no es evidencia: depende de un supuesto de dependencia que no se puede verificar con ≈ 100–200 operaciones.")
    A("")
    A("## 6. Controles aleatorios (`RANDOM_p5`, 16)")
    A("")
    c = ctrl.copy()
    c["variant"] = c["variant"].map(_short)
    A(_md(c[["variant", "n", "mean_r", "ci_lo", "pf", "pos_folds", "mean_r_x1_5", "gates_passed", "passes_G1_to_G8"]], 3))
    A(f"**{S['controls']['passing_g1_to_g8']} de {S['controls']['n']}** controles superan G1–G8 (si alguno pasara, el canal —calendario, filtros, costes— tendría un defecto y el análisis se detendría). "
      "Varios controles con pocas operaciones tienen medias positivas grandes (p. ej. n = 17–20): es el ruido esperable de muestras pequeñas y ilustra por qué G1/G3 son necesarias.")
    A("")
    A("## 7. H2 — dirección a 16–32 barras (modelo logístico, umbral elegido solo con validation)")
    A("")
    h2rows = []
    for _, b in h2s.iterrows():
        v = b["variant"]
        dec = h2t[(h2t["variant"] == v) & (h2t["is_decision"])]
        row = {"variante": v, "umbral_congelado": b["frozen_threshold"], "aceptada_en_validation": bool(b["val_accepted"]), "AUC_diagnóstico": b.get("conf_auc_diagnostic", np.nan)}
        if len(dec):
            d = dec.iloc[0]
            row.update(n_conf=int(d["conf_n"]), R_neto=d["conf_mean_r"], LCB95=d["conf_ci_lo"], R_x1_5=d["conf_mean_r_x1_5"], deriva_LONG=d["drift_long_mean_r"], deriva_SHORT=d["drift_short_mean_r"],
                       lado_aleatorio=d["random_side_mean_r"], p_lado_aleatorio=d["random_side_p_value"])
        h2rows.append(row)
    h2df = pd.DataFrame(h2rows)
    A(_md(h2df, 3))
    acc = h2df[h2df["aceptada_en_validation"]]
    parts = []
    for _, r in acc.iterrows():
        better = "por encima" if r["R_neto"] > r["deriva_LONG"] else "por debajo"
        parts.append(f"`{r['variante']}` (θ = {r['umbral_congelado']:.2f}): R neto {r['R_neto']:+.3f}, {better} de operar siempre LONG ({r['deriva_LONG']:+.3f}), LCB95 {r['LCB95']:+.3f}, "
                     f"p frente al lado aleatorio {r['p_lado_aleatorio']:.2f}")
    A("Las variantes aceptadas en validation: " + "; ".join(parts) + ". Ninguna tiene LCB95 > 0 ni se distingue con claridad del lado aleatorio (con 2 aceptadas y 168 pruebas primarias, p ≈ 0.05 no es evidencia); "
      "el AUC es solo diagnóstico (no decide). " + ("Las variantes H4 no tuvieron ningún umbral aceptado en validation (sin operaciones de decisión)." if (~h2df["aceptada_en_validation"]).any() else ""))
    A("")
    A("## 8. H3 — el filtro de volatilidad como filtro, no como alfa")
    A("")
    A(_md(h3, 3))
    bits = []
    for _, r in h3.iterrows():
        bits.append(f"{r['tf']}: Δ neto {r['mean_delta_net_r_per_trade']:+.4f} R/operación = {r['mean_delta_gross_r_mid']:+.4f} bruto {(-r['mean_delta_cost_r']):+.4f} por menor coste; "
                    f"mejora el neto en {int(r['pairs_net_improved'])}/{int(r['pairs'])} pares; F1 opera {r['mean_trades_F1']:.0f} vs {r['mean_trades_F0']:.0f} operaciones; Δ diario {r['mean_daily_delta_r']:+.3f} R/día "
                    f"[{r['daily_delta_ci95_lo']:+.3f}, {r['daily_delta_ci95_hi']:+.3f}]")
    A("Efecto pareado F1 (ratio ≥ 1.1) − F0 (ratio ≥ 0.9) sobre las mismas reglas × barreras. " + " | ".join(bits) + ". El neto por operación mejora solo décimas de centésima de R y **en menos de la mitad de los pares**: sin efecto consistente. "
      "La diferencia diaria sumada es positiva sobre todo porque F1 opera la mitad y casi todas las variantes tienen expectativa por operación negativa (menos operaciones perdedoras ⇒ menos pérdida): no es evidencia de alfa. "
      "(Es una comparación pareada, no una de las pruebas primarias.)")
    A("")
    A("## 9. Macro — eventos FOMC programados (ruta de eventos programados; la ruta de sorpresa está desactivada)")
    A("")
    A(f"* Calendario: `data/external/macro/economic_calendar_first_release.csv` (hora oficial del comunicado, 14:00 ET → UTC con cambio horario, `available_at` = `release_time` + 1 min). **{macro['events_used']} eventos** de desarrollo "
      f"(< {macro['min_events_for_inference']} ⇒ **todo exploratorio**) y {macro['controls_valid']} controles (miércoles a las 14:00 ET sin evento a ±1 día). Sin consenso ni primera publicación verificada: **no se inventa consenso**.")
    mt = pd.DataFrame([{"prueba": t["test"], "ventana_h": str(t["window_hours"]), "eventos": t["n_events"], "razón mediana vs controles": t["median_ratio"], "IC95% log-mediana": f"{t['median_log_ratio_ci95'][0]:.2f} … {t['median_log_ratio_ci95'][1]:.2f}",
                       "Wilcoxon p (unilateral)": t["wilcoxon_p"], "sensibilidad: control local p": t["local_control_wilcoxon_p"]} for t in macro["m1_m2"]])
    A("")
    A(_md(mt, 3))
    pr = new["macro_profile"].set_index("offset_bars")["median_ratio_vs_controls"]
    A(f"* **Alineación horaria (diagnóstico A2):** la ventana de 1 h más volátil empieza en el offset {al['best_hour_start_offset_bars']} barras (tolerancia ±{al['tolerance_bars']}); el pico por barra está en el offset {al['peak_bar_offset']} (≈ {al['peak_bar_ratio']:.1f}× los controles) "
      f"= la rueda de prensa de las 14:30 ET; la barra previa al comunicado vale {pr[-1]:.2f}× y la del comunicado salta a {pr[0]:.1f}×: **el calendario está bien alineado** (un error de horario de verano desplazaría ±4 barras). "
      f"{'El diagnóstico pasa en el límite de la tolerancia (offset 2), como cabía esperar si la rueda de prensa es la barra más volátil.' if abs(al['best_hour_start_offset_bars']) == al['tolerance_bars'] else ''}")
    A(f"* **Placebos preregistrados (±2 h):** `−3 h` razón {pl_m['median_ratio']:.2f} (p = {pl_m['wilcoxon_p']:.2f}) → limpio; `+2 h` razón {pl_p['median_ratio']:.2f} (p = {pl_p['wilcoxon_p']:.1e}) → **el placebo +2 h NO es limpio** "
      f"(lo preregistrado era «sin efecto»): la volatilidad posterior al comunicado decae gradualmente (razón por barra: {pr[4]:.1f}× a +1 h, {pr[6]:.1f}× a +1 h 30, {pr[8]:.1f}× a +2 h, {pr[11]:.1f}× a +2 h 45) sin un nuevo salto, "
      "así que una ventana posterior no es un placebo válido (persistencia de la volatilidad); se informa como incumplimiento de la expectativa preregistrada, no se reinterpreta como éxito. "
      "La evidencia de alineación viene del perfil por barra (el salto empieza en la barra 0), no de este placebo.")
    A("")
    m3t = m3[["test", "decisions_in_dev", "signals_exec_ok", "disc_n", "disc_mean_r", "conf_n", "conf_mean_r", "conf_ci_lo", "conf_ci_hi", "conf_mean_r_x1_5", "conf_mean_r_x2", "all_dev_n", "all_dev_mean_r", "all_dev_ci_lo", "all_dev_ci_hi"]]
    A("**`M3`** (decisión en `release_time + 60 min`, lado = signo de `Close_{+60 min} − Close_{0}`, contrato único M15 con barrera h16 / SL 2 ATR sin TP; exploratorio, G1 imposible):")
    A("")
    A(_md(m3t, 3))
    mc, mf = m3.iloc[0], m3.iloc[1]
    A(f"Sobre las {int(mc['all_dev_n'])} operaciones de todo el desarrollo: `M3_cont` {mc['all_dev_mean_r']:+.3f} R (IC95 % {mc['all_dev_ci_lo']:+.2f} … {mc['all_dev_ci_hi']:+.2f}) y `M3_fade` {mf['all_dev_mean_r']:+.3f} R "
      f"(IC95 % {mf['all_dev_ci_lo']:+.2f} … {mf['all_dev_ci_hi']:+.2f}). La diferencia entre ambas (≈ {mc['all_dev_mean_r'] - mf['all_dev_mean_r']:.2f} R) sugeriría una continuación bruta de ≈ {(mc['all_dev_mean_r'] - mf['all_dev_mean_r']) / 2:+.2f} R por operación "
      f"que los costes anulan, pero con n = {int(mc['all_dev_n'])} el IC es amplio: no es una conclusión. **Ninguna** variante es utilizable (n = {int(mc['conf_n'])} en confirmación; G1 exige 100).")
    A("")
    A("## 10. Candidatos congelados para paper forward")
    A("")
    A("Ninguna variante supera las puertas, así que ninguna es `VALIDATED`. Para empezar a acumular evidencia **independiente** se congelan (sin reentrenar) candidatos en estado `RESEARCH_ONLY` (no abren operaciones reales): "
      "los elegidos por la regla pre-registrada de descubrimiento (uno por temporalidad), la variante con el único LCB95 > 0 de la confirmación (marcada **post hoc**: se eligió tras ver resultados) y los modelos H2 con umbral aceptado. "
      "La regla de elección, el registro con hashes y el protocolo diario están en `docs/PAPER_FORWARD_H1_H4.md`; la evidencia forward nunca se mezcla con desarrollo ni holdout.")
    sel_rows = [{"temporalidad": tf, "variante": p["variant"], "n_desc": p["disc_n"], "R_desc": p["disc_mean_r"], "n_conf": p["conf_n"], "R_conf": p["conf_mean_r"], "LCB95_conf": p["conf_ci_lo"], "R_conf_x1.5": p["conf_mean_r_x1_5"]} for tf, p in sel.items()]
    if sel_rows:
        A("")
        A("Elegidas por la regla pre-registrada de descubrimiento (una por temporalidad):")
        A("")
        A(_md(pd.DataFrame(sel_rows), 3))
    if fw is not None:
        reg = fw["registry"]
        rows_fw = []
        for c in reg["candidates"]:
            rs = c["research_stats"]
            rows_fw.append({"candidato": c["id"], "rol": c["role"], "post_hoc": bool(c["post_hoc"]), "estado": c["state"], "n_conf_investigación": rs.get("conf_n"), "R_conf_investigación": rs.get("conf_mean_r"),
                            "LCB95_conf": rs.get("conf_ci_lo")})
        A("")
        A(f"**Registro congelado** (`reports/paper_forward/REGISTRY.json`, sha256 `{reg['registry_sha256']}`; congelado {reg['frozen_utc'][:19].replace('T', ' ')} UTC con el ledger vacío): "
          f"estado global `{reg['global_state']}`; las cifras «conf» son de investigación (ventana de confirmación **no independiente**) y se guardan solo como referencia.")
        A("")
        A(_md(pd.DataFrame(rows_fw), 3))
        A("Con 5 candidatos, el paper forward informa también el LCB al 99 %; cualquier promoción exige decisión humana y un registro nuevo (`docs/PAPER_FORWARD_H1_H4.md` §6).")
    A("")
    A("## 11. Fallos encontrados, resultados invalidados y límites")
    A("")
    A("**Fallos reales encontrados y corregidos en esta tarea** (detalle en `docs/AUDITORIA_PARIDAD_V2.md`): (1) `pending_orders.evaluate_quote`/`live._process_pending` podían registrar como entrada de `t+1` un fill de `t+2` (con ventana de tolerancia ≥ 900 s), "
      "moviendo la expiración TIME una vela; ahora se calcula la vela efectivamente ejecutada y se cancela con `quote_in_later_candle`; (2) `ForexBacktester` operaba con ratio de volatilidad NaN mientras el motor alpha lo excluía (afecta solo a las 154 primeras barras; no cambia resultados previos); "
      "(3) la hora nominal de expiración difiere de la barra real de salida cuando el horizonte cruza un cierre de mercado (documentado; la salida TIME cuenta velas, igual en todos los motores); "
      "(4) el tope `max_lot_size` hace que R ≠ PnL/riesgo planeado con equity alta (cualquier cifra en USD debe salir de `ForexBacktester`).")
    A("**Resultados invalidados o debilitados:** (a) cualquier afirmación de «paridad exacta» que se apoyara solo en V1 (no cubría ×1.5/×2 contra la referencia ni secuencias con lotes y equity); "
      "(b) la cifra Sharpe 3.32 del artículo inicial sigue invalidada (backtest solo sobre filas de eventos y anualización M15 sobre datos H1): nada de esta etapa la rehabilita; (c) la pista «H2: AUC 0.52–0.53 con exceso del decil LONG sobre la deriva» no se confirma como edge en la prueba pre-registrada H1/H4 (no distinguible del lado aleatorio/deriva); "
      "(d) la palanca «subir la temporalidad» de la etapa 4 se confirma como **mecánica** (el coste en R baja) y **no** como fuente de expectativa positiva.")
    A("**Límites declarados de antemano:** confirmación no independiente; SL rellenado en el precio del stop aunque haya gap (optimista, medido en `mean_r_gap_aware`); la regla de contigüidad elimina ≈ 0.9 % (H1) y ≈ 3.3 % (H4) de las señales; las barras H4 parciales (≈ 6.8 %) no emiten señal; "
      "coste = suposición hasta medirlo en forward; sesiones en UTC constante (el horario de verano mueve ±1 h la apertura de Londres); la paridad exacta se auditó sobre el contrato M15 (11.98 M comparaciones): H1/H4 usan el mismo kernel y se cubren con pruebas unitarias, no con esa auditoría; "
      "el sistema live actual opera sobre M15, así que para H1/H4 en forward se usa `paper_forward` con su propio agregador de barras (sin órdenes reales).")
    A("**Enmiendas post-bloqueo (todas antes de ver las cifras afectadas, sin tocar reglas ni cuadrícula):** A1 (diagnóstico de tablas de sesgo vacías) y A2 (detalles del estudio de eventos y diagnóstico de alineación). "
      "La suite de pruebas ejecutó el estudio macro sobre datos reales dos veces antes de A2 (solo comprobó determinismo y ausencia de holdout).")
    lock_p = PROJECT_ROOT / "reports" / "htf" / "PREREGISTRATION.lock.json"
    if lock_p.exists() and fw is not None:
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        cur = fw["registry"]["code"].get("htf_research.py", "")
        A(f"**Brecha de reproducibilidad (cerrada):** el hash de `htf_research.py` anotado en el bloqueo (`{str(lock.get('module_sha256_at_lock', ''))[:12]}…`) no coincide con el del módulo que produjo la corrida (`{cur[:12]}…`): "
          "el módulo se editó después de bloquear (sin cambiar la cuadrícula ni las reglas). Para que la corrida no dependa de la confianza en ese cambio, "
          "`tests/test_htf_research.py::test_full_rerun_reproduces_the_stored_research_artifacts_byte_for_byte` repite la corrida completa bajo el preregistro bloqueado y exige **bytes idénticos** en los diez artefactos guardados.")
    A("")
    A("## 12. Qué cambiaría la decisión y qué necesito de ti")
    A("")
    pace = [(c["id"], c["research_stats"]["conf_n"] / years) for c in fw["registry"]["candidates"] if c["research_stats"].get("conf_n")] if fw is not None else \
           [(p["variant"], p["conf_n"] / years) for p in sel.values()]
    rates = "; ".join(f"`{i}` ≈ {r:.0f}/año (≈ {100 / r:.1f} años por 100)" for i, r in pace)
    span = f"de ≈ {min(100 / r for _, r in pace) * 12:.0f} meses a ≈ {max(100 / r for _, r in pace):.1f} años según el candidato (más el calentamiento)" if pace else "años"
    A("* **Evidencia nueva e independiente:** ≥ 100 operaciones forward de una variante congelada, expectativa neta > 0, IC95 % por bloques con límite inferior > 0, positiva con costes ×1.5 y sin divergencia significativa entre investigación, backtest y live. "
      f"Ritmo de los candidatos (operaciones de confirmación ÷ {years:.2f} años; solo una referencia): {rates}; juntar 100 operaciones forward tomaría {span}, así que se mantiene `ABSTAIN` y la evidencia se acumula pasivamente.")
    A("* **Datos que desbloquearían más potencia (requieren tu permiso/clave):** (1) clave de FRED/ALFRED y confirmación de que sus términos permiten uso en ML; (2) una cadena de contacto para BLS o descargas manuales del calendario (NFP/IPC) — no uso tu correo sin permiso; "
      "(3) una API licenciada de calendario con consenso y primera publicación; (4) exportar de MT5 un bloque H1/H4 anterior a 2021 que **no** se haya consultado nunca (sería el único «bloque temporal completamente nuevo» disponible sin esperar al forward).")
    A("* **No se abre el holdout** (ya tuvo una consulta previa): solo se reutilizaría por decisión explícita tuya y no como evidencia independiente.")
    A("")
    A("## 13. Reproducir")
    A("")
    A("```bash")
    A("python -m ml_trading_pipeline.htf_research --run          # H1/H4/H2/H3 bajo el preregistro bloqueado")
    A("python -m ml_trading_pipeline.macro_event_study          # FOMC M1/M2/M3")
    A("python -m ml_trading_pipeline.htf_multiplicity           # RC/SPA acumulados, DSR, puertas y este documento")
    A("python -m ml_trading_pipeline.paper_forward verify       # registro congelado, deriva de código, convención horaria y sellos del ledger forward")
    A("python -m pytest tests/test_htf_research.py tests/test_macro_event_study.py tests/test_htf_multiplicity.py tests/test_paper_forward.py -q")
    A("```")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
