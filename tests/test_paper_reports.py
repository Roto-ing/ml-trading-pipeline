# Este archivo: pruebas de los informes del paper forward.
"""Informes del paper forward (diario, semanal, final): función pura del ledger, corte «hasta el final del periodo», sin estimaciones con muestras pequeñas, clases de evidencia
separadas, puertas de promoción, incidentes, escritura idempotente y CLI."""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from pf_helpers import FWD, RULE_H1, RULE_H4, add_addendum, audit_rows, fx_m15, make_registry, trades_table

from ml_trading_pipeline import paper_forward as PF
from ml_trading_pipeline import paper_promotion as PP
from ml_trading_pipeline import paper_reports as R
from ml_trading_pipeline import paper_service as S
from ml_trading_pipeline.paper_health import EventLog, contains_trade_advice

NOW_END = pd.Timestamp("2026-12-30", tz="UTC")           # posterior a los datos: las velas se ingieren como «recuperadas del historial»
H1, H4 = RULE_H1["id"], RULE_H4["id"]
OK = (True, "atestado válido (real, 2026-11-09 → 2026-12-09)")
OLD_NS = 1_600_000_000_000_000_000                       # marca de tiempo antigua: si un archivo se reescribe, deja de valerla


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def table_after(text: str, heading: str) -> list[dict[str, str]]:
    """Primera tabla markdown posterior a la línea que empieza por ``heading``; cada fila como {columna: celda}."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(heading))
    rows: list[list[str]] = []
    for ln in lines[start + 1:]:
        if ln.startswith("|"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", ln.strip()[1:-1])]
            if all(c and set(c) <= {"-"} for c in cells):                      # fila separadora
                continue
            rows.append(cells)
        elif rows:
            break
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def row_of(rows: list[dict[str, str]], cid: str, key: str = "Candidato") -> dict[str, str]:
    return next(r for r in rows if r[key].startswith(R._cid(cid)))


def without_integrity(text: str) -> str:
    """La línea de integridad cuenta particiones selladas y eventos de TODO el ledger actual (no es «hasta el periodo»)."""
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("**Integridad:**"))


def clone(world: SimpleNamespace, tmp_path: Path) -> PF.Ledger:
    shutil.copytree(world.root, tmp_path / "ledger")
    return PF.Ledger(tmp_path / "ledger")


def strong(cid: str, seed: int, n: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    return trades_table(n, cid=cid, seed=seed), audit_rows(n, n, cid=cid)


def inject(c: R.Ctx, trades: pd.DataFrame, audit: pd.DataFrame | None = None, attestation: tuple[bool, str] = (False, "sin COST_ATTESTATION.json"), **kw: Any) -> R.Ctx:
    """Contexto con operaciones/auditoría sintéticas (n ≥ 30) y tablas de evidencia y promoción recalculadas con el código real."""
    audit = audit if audit is not None else pd.DataFrame()
    ev = PF.evidence_table(c.reg["candidates"], trades, audit, 100)
    prom = PP.promotion_table(c.reg["candidates"], trades, audit, ledger_ok=True, replay_mismatches=0, invalidating=0, attestation=attestation, addendum_ok=True, n_boot=100)
    return dataclasses.replace(c, trades=trades, audit=audit, ev=ev, prom=prom, attestation=attestation, **kw)


def mixed(cid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """40 operaciones VALID_FORWARD + 35 sin quote observado + 5 de spread cero + 3 no ejecutables (órdenes tardías)."""
    plan = [("VALID_FORWARD", 40, "2026-11-09", 0.9), ("INFORMATIVE_NO_OBSERVED_QUOTE", 35, "2026-11-25", 0.9), ("INFORMATIVE_ZERO_SPREAD", 5, "2026-12-01", 0.0),
            ("EXCLUDED_NOT_EXECUTABLE", 3, "2026-12-03", 0.9)]
    trades, audits = [], []
    for k, (klass, n, start, spread) in enumerate(plan):
        t = trades_table(n, cid=cid, seed=10 + k, klass=klass, start=start, spread=spread)
        t["trade_id"] = f"{k}|" + t["trade_id"]
        trades.append(t)
        if klass in ("VALID_FORWARD", "INFORMATIVE_ZERO_SPREAD"):
            a = audit_rows(n, n, cid=cid, spread=spread, start=start)
        elif klass == "EXCLUDED_NOT_EXECUTABLE":
            a = audit_rows(n, 0, cid=cid, start=start)
        else:
            continue
        a["order_id"] = f"{k}|" + a["order_id"]
        audits.append(a)
    return pd.concat(trades, ignore_index=True), pd.concat(audits, ignore_index=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """28 días de velas FX sintéticas procesadas con el motor congelado: ~86 operaciones H1 de contrato SIN quotes (INFORMATIVE_NO_OBSERVED_QUOTE) y ninguna válida."""
    root = tmp_path_factory.mktemp("reports") / "ledger"
    led = PF.Ledger(root)
    reg = make_registry([RULE_H1, RULE_H4])
    PF.ingest_candles(led, fx_m15(FWD, 28, 1), "test", now=NOW_END)
    PF.process(led, reg, now=NOW_END, n_boot=50)
    return SimpleNamespace(led=led, reg=reg, root=root, ctx=R.build_context(led, reg, None, 100))


@pytest.fixture(scope="module")
def eligible(world):
    t1, a1 = strong(H1, 1)
    t4, a4 = strong(H4, 2)
    return inject(world.ctx, pd.concat([t1, t4], ignore_index=True), pd.concat([a1, a4], ignore_index=True), attestation=OK)


def all_reports(c: R.Ctx) -> dict[str, str]:
    return {"daily": R.daily_markdown(c, "2026-12-04"), "weekly": R.weekly_markdown(c, "2026-11-29"), "final": R.final_markdown(c)}


# ---------------------------------------------------------------------------
# Estructura y reproducibilidad
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,expected", [("daily", list(range(1, 12))), ("weekly", list(range(1, 12))), ("final", list(range(0, 14)))])
def test_every_report_has_its_numbered_sections_once_and_in_order(world, kind, expected):
    text = all_reports(world.ctx)[kind]
    assert [int(m.group(1)) for m in re.finditer(r"^## (\d+)\. ", text, re.MULTILINE)] == expected
    assert "## 2. Cobertura y calidad de datos" in text and "## 8. Puertas de promoción" in text


def test_every_report_states_the_current_decision_and_that_there_is_no_real_mode(world, eligible):
    for c in (world.ctx, eligible):
        for kind, text in all_reports(c).items():
            assert "**Decisión vigente: ABSTAIN.**" in text and "no existe modo de operación real" in text and "no promueve ningún candidato ni promete rentabilidad" in text, kind
            assert "el holdout histórico sigue sellado" in text, kind
    final = R.final_markdown(eligible)
    assert "**ABSTAIN se mantiene.**" in final and "exige cumplir TODAS las puertas P1–P12" in final and "una decisión humana explícita y un registro nuevo" in final


def test_the_same_ledger_always_produces_exactly_the_same_text_and_never_reads_the_clock(world, eligible):
    end = pd.Timestamp("2026-11-13", tz="UTC")
    a = R.daily_markdown(R.build_context(world.led, world.reg, end, 100), "2026-11-12")
    b = R.daily_markdown(R.build_context(world.led, world.reg, end, 100), "2026-11-12")
    assert a == b and R.final_markdown(world.ctx) == R.final_markdown(R.build_context(world.led, world.reg, None, 100))
    assert all_reports(eligible) == all_reports(dataclasses.replace(eligible))                  # incluye estimaciones con bootstrap: la semilla es fija
    src = Path(R.__file__).read_text(encoding="utf-8")
    for forbidden in ("Timestamp.now", "datetime.now", "utcnow", "time.time(", "import random", "np.random", "default_rng"):
        assert forbidden not in src, forbidden


def test_the_context_is_cut_at_the_end_of_the_period(world):
    end = pd.Timestamp("2026-11-12", tz="UTC")
    c = R.build_context(world.led, world.reg, end, 100)
    assert len(c.bars) == int((R._dt(world.ctx.bars["time"]) < end).sum()) and R._dt(c.bars["time"]).max() == end - pd.Timedelta(minutes=15) and c.data_clock == end
    assert (R._dt(c.signals["decision_time"]) < end).all() and (not len(c.trades) or (R._dt(c.trades["exit_time"]) < end).all())
    assert R.build_context(world.led, world.reg, pd.Timestamp("2026-11-12"), 100).end == end          # una fecha sin zona se interpreta como UTC
    assert world.ctx.end is None and len(world.ctx.bars) > len(c.bars)


def test_a_report_for_a_past_day_does_not_change_when_later_data_arrives(world, tmp_path):
    bars = fx_m15(FWD, 28, 1)
    early = PF.Ledger(tmp_path / "early")
    PF.ingest_candles(early, bars[bars.index < pd.Timestamp("2026-11-23", tz="UTC")], "test", now=NOW_END)
    PF.process(early, world.reg, now=NOW_END, n_boot=50)
    end = pd.Timestamp("2026-11-13", tz="UTC")
    a = R.daily_markdown(R.build_context(early, world.reg, end, 100), "2026-11-12")
    b = R.daily_markdown(R.build_context(world.led, world.reg, end, 100), "2026-11-12")
    assert without_integrity(a) == without_integrity(b)                                          # ni una publicación futura cambia una decisión pasada ni el informe de ese día
    assert "Datos hasta 2026-11-13 00:00 UTC" in b and "2026-11-14" not in b and "2026-12" not in b                # el reloj de datos es el corte; nada posterior aparece


@pytest.mark.parametrize("day,expected", [("2026-11-08", "2026-11-08"), ("2026-11-09", "2026-11-08"), ("2026-11-12", "2026-11-08"), ("2026-11-14", "2026-11-08"), ("2026-11-15", "2026-11-15")])
def test_fx_weeks_start_on_sunday(day, expected):
    assert R.week_start_of(day) == expected


# ---------------------------------------------------------------------------
# Muestras pequeñas y clases de evidencia
# ---------------------------------------------------------------------------

def test_with_no_valid_operations_the_report_gives_counts_but_no_estimates(world):
    text = R.final_markdown(world.ctx)
    valid = table_after(text, "### 4A. Resultados netos")
    assert len(valid) == 2 and all(r["n"] == "0" and "muestra insuficiente (n < 30): sin estimaciones" in r["R medio"] and r["IC95 %"] == r["PF"] == r["Drawdown"] == "" for r in valid)
    assert "Ningún candidato alcanza n = 30 operaciones válidas" in text and "ningún resultado de rentabilidad se declara en esta etapa" in text
    informative = table_after(text, "### 4B.")
    h1, h4 = row_of(informative, H1), row_of(informative, H4)
    assert int(h1["n informativas"]) >= 30 and re.fullmatch(r"[-+]\d\.\d{3}", h1["R medio de contrato"])         # resultado de CONTRATO, rotulado como no apto para promoción
    assert h4["n informativas"] == "0" and h4["R medio de contrato"] == "sin estimaciones (n < 30)"
    counts = row_of(table_after(text, "### Recuento por clase"), H1)
    assert counts["4A VALID_FORWARD"] == "0" and counts["4B sin quote observado"] == h1["n informativas"] and counts["Estado (contrato)"] == "INSUFFICIENT_DATA"
    assert "ninguno es elegible para revisión" in text


def test_valid_informative_and_excluded_evidence_are_reported_in_separate_blocks(world):
    t, a = mixed(H1)
    text = R.daily_markdown(inject(world.ctx, t, a, attestation=OK), "2026-12-04")
    counts = row_of(table_after(text, "### Recuento por clase"), H1)
    assert (counts["4A VALID_FORWARD"], counts["4B sin quote observado"], counts["4B spread ≈ 0"], counts["4C no ejecutable"]) == ("40", "35", "5", "3")
    valid = row_of(table_after(text, "### 4A. Resultados netos"), H1)
    assert valid["n"] == "40" and re.fullmatch(r"[-+]\d\.\d{3}", valid["R medio"]) and valid["IC95 %"].startswith("[") and valid["Muestra"] == "exploratorio" and re.fullmatch(r"\d\.\d\d", valid["PF"])
    assert row_of(table_after(text, "### 4A. Resultados netos"), H4)["n"] == "0"
    informative = row_of(table_after(text, "### 4B."), H1)
    assert informative["n informativas"] == "40" and re.fullmatch(r"[-+]\d\.\d{3}", informative["R medio de contrato"])           # 35 sin quote + 5 de spread cero
    cancelled = table_after(text, "### 4C.")
    assert cancelled == [{"Candidato": R._cid(H1), "Motivo": "late_quote", "n": "3"}]
    assert f"**{R._cid(H1)}** — bloques cronológicos positivos" in text and {r["Sesión (hora UTC de entrada)"] for r in table_after(text, f"**{R._cid(H1)}**")} == {"ASIA", "LONDON", "NEWYORK"}


def test_estimates_by_session_are_published_only_for_candidates_with_thirty_valid_operations(world):
    t, a = mixed(H1)
    text = R.daily_markdown(inject(world.ctx, t, a), "2026-12-04")
    assert f"**{R._cid(H4)}** — bloques" not in text and f"**{R._cid(H1)}** — bloques" in text and "Ningún candidato alcanza n = 30" not in text
    base = R.daily_markdown(world.ctx, "2026-12-04")
    assert "Ningún candidato alcanza n = 30 operaciones válidas" in base


def test_zero_spread_observations_are_reported_as_unpromotable_and_only_informative(world):
    t = trades_table(150, cid=H1, seed=1, klass="INFORMATIVE_ZERO_SPREAD")
    a = audit_rows(150, 150, cid=H1, spread=0.0)
    text = R.daily_markdown(inject(world.ctx, t, a, attestation=OK), "2026-12-04")
    assert "**Spread ≈ 0 en ≥ 50 % de los fills:** típico de una demo" in text and "no aptas para promoción" in text
    costs = {r[""]: r["Valor"] for r in table_after(text, "## 6.")}
    assert costs["Fills con spread ≈ 0"] == "100%" and costs["Comisión observada"] == "no observable (referencia 0.7 pip)"
    div = row_of(table_after(text, "Acumulado por candidato"), H1)
    assert div["Observación de coste"] == "NOT_PROMOTABLE_ZERO_SPREAD" and div["Divergencia aceptada"] == "—"
    assert row_of(table_after(text, "### 4A. Resultados netos"), H1)["n"] == "0" and row_of(table_after(text, "### 4B."), H1)["n informativas"] == "150"
    gates = row_of(table_after(text, "## 8."), H1)
    assert gates["P1"] == "✗" and gates["P10"] == "✗" and gates["Elegible"] == "no" and "spread observado ≈ 0" in text


def test_an_observed_spread_is_summarised_by_hour_and_a_healthy_demo_raises_no_zero_spread_warning(world):
    t, a = strong(H1, 1)
    text = R.daily_markdown(inject(world.ctx, t, a, attestation=OK), "2026-12-04")
    assert "Spread ≈ 0 en ≥ 50 %" not in text and "Spread observado por hora UTC (solo horas con ≥ 10 órdenes)" in text
    costs = {r[""]: r["Valor"] for r in table_after(text, "## 6.")}
    assert costs["Fills observados"] == "150" and costs["Spread observado medio (pip)"] == "0.90" and costs["Spread asumido (pip)"] == "0.80" and costs["Fills con spread ≈ 0"] == "0%"
    assert {r["Hora UTC"] for r in table_after(text, "Spread observado por hora UTC")} == {"0", "8", "16"}


# ---------------------------------------------------------------------------
# Puertas, plazo y lenguaje
# ---------------------------------------------------------------------------

def test_a_candidate_that_meets_every_gate_is_only_marked_eligible_for_human_review(eligible):
    text = R.daily_markdown(eligible, "2026-12-04")
    gates = table_after(text, "## 8.")
    h1, h4 = row_of(gates, H1), row_of(gates, H4)
    assert [h1[g] for g in PP.GATE_IDS] == ["✓"] * 12 and h1["Cumple"] == "12/12" and h1["Elegible"] == "sí (revisión humana)" and "⚠" not in h1["Candidato"]
    assert "⚠" in h4["Candidato"] and h4["Elegible"] == "sí (revisión humana)"
    assert "2 candidato(s) elegible(s) para REVISIÓN HUMANA (no es una promoción)" in text and "ninguno es elegible" not in text
    assert f"{R._cid(H1)}: sin bloqueos" in text and "POST HOC: elegida tras ver la confirmación de investigación" in text and f"**P12 (costes reales atestados):** {OK[1]}" in text


def test_one_failed_gate_is_shown_as_a_cross_with_its_blocker_and_the_base_case_blocks_everything(world, eligible):
    base = R.daily_markdown(world.ctx, "2026-12-04")
    h1 = row_of(table_after(base, "## 8."), H1)
    assert h1["Elegible"] == "no" and h1["P6"] == "—" and h1["P11"] == "✓" and h1["P1"] == "✗" and h1["Cumple"] == "1/12"
    assert "ADENDA: protocolo sin adenda válida" in base and "sin COST_ATTESTATION.json" in base
    no_attest = inject(eligible, eligible.trades, eligible.audit, attestation=(False, "sin COST_ATTESTATION.json: los costes reales no están verificados"))
    row = row_of(table_after(R.daily_markdown(no_attest, "2026-12-04"), "## 8."), H1)
    assert row["P12"] == "✗" and row["Cumple"] == "11/12" and row["Elegible"] == "no"


def test_the_eta_section_uses_the_research_pace_and_then_the_observed_pace_when_it_can(world):
    text = R.daily_markdown(world.ctx, "2026-12-04")
    rows = table_after(text, "## 9.")
    assert {(r["Base"], r["Ritmo usado"]) for r in rows} == {("contrato", "research"), ("VALID_FORWARD", "research")}
    assert row_of(rows, H1)["Operaciones/año"] == "186" and row_of(rows, H4)["Operaciones/año"] == "62"                     # 300 y 100 operaciones en 589 días
    assert "ritmo observado aún no concluyente" in text and "esa base no crece" in text
    warm = {"H1": {"remaining": 0, "warm_now": True}, "H4": {"remaining": 0, "warm_now": True}}
    htf = pd.DataFrame({"tf": ["H1", "H4"], "warm": [True, True], "bar_close": ["2026-11-10T00:00:00+00:00"] * 2})
    counts = {H1: {"n_total": 24, "n_valid": 0}, H4: {"n_total": 3, "n_valid": 0}}
    eta = PP.eta_table(world.reg["candidates"], counts, warm, htf, pd.Timestamp("2026-12-20", tz="UTC"))
    text2 = R.daily_markdown(dataclasses.replace(world.ctx, eta=eta), "2026-12-04")
    rows2 = table_after(text2, "## 9.")
    assert next(r for r in rows2 if r["Candidato"] == R._cid(H1) and r["Base"] == "contrato")["Ritmo usado"] == "observed"
    assert next(r for r in rows2 if r["Candidato"] == R._cid(H4) and r["Base"] == "contrato")["Ritmo usado"] == "research"      # < 10 operaciones
    assert re.search(r"ritmo observado \d+/año \(IC80 \d+-\d+\) frente a 186/año en investigación: el ritmo real (no )?cambia la estimación", text2)


def test_reports_never_contain_directional_language_or_profit_promises(world, eligible):
    for c in (world.ctx, eligible):
        for kind, text in all_reports(c).items():
            cleaned = text.replace("compra/venta automática", "")                            # la única mención es la negación explícita
            assert not contains_trade_advice(cleaned), (kind, re.findall(r"\b(compra|venta|buy|sell|long|short|largo|corto|entrar|take\s*profit|stop\s*loss)\b", cleaned, re.IGNORECASE))
            for ln in cleaned.splitlines():
                if "rentab" in ln.lower():
                    assert re.search(r"\b(no|ni|ningún|ninguna|sin)\b", ln.lower()), (kind, ln)
            assert "VALIDATED" not in re.sub(r"RESEARCH_ONLY → VALIDATED|VALIDATED exige|a VALIDATED", "", text), kind


# ---------------------------------------------------------------------------
# Incidentes, huecos y ledger vacío
# ---------------------------------------------------------------------------

def test_incidents_are_listed_by_period_and_a_corrupt_event_line_is_reported_not_fatal(world, tmp_path):
    led = clone(world, tmp_path)
    ev = EventLog(led.root)
    ev.append("MT5_DISCONNECTED", "CRITICAL", "terminal sin conexión", now="2026-11-12 10:00")
    ev.append("SPREAD_ANOMALY", "WARNING", "spread medio de 4.1 pip", now="2026-11-12 14:00")
    ev.append("CODE_DRIFT", "CRITICAL", "hash del código distinto", now="2026-11-12 15:00")
    with open(ev.path, "a", encoding="utf-8") as fh:                                  # línea ilegible justo después del evento de las 15:00: se sitúa donde ocurrió
        fh.write("{esto no es json\n")
    ev.append("SERVICE_STOPPED", "WARNING", "parada ordenada", now="2026-11-20 08:00")
    day = R.daily_markdown(R.build_context(led, world.reg, pd.Timestamp("2026-11-13", tz="UTC"), 100), "2026-11-12")
    kinds = {r["Tipo"]: r["n"] for r in table_after(day, "## 10.")}
    assert kinds == {"CODE_DRIFT": "1", "LEDGER_CORRUPT": "1", "MT5_DISCONNECTED": "1", "SPREAD_ANOMALY": "1"}                    # SERVICE_STOPPED es de otra semana
    assert "Desconexiones de MT5 en el periodo: **1**" in day and "incidentes que invalidan la evidencia (acumulados): **2**" in day
    assert "registro de eventos CON PROBLEMAS" in day and "línea ilegible en EVENTS.jsonl" in day
    assert row_of(table_after(day, "## 8."), H1)["P11"] == "✗"
    week = R.weekly_markdown(R.build_context(led, world.reg, pd.Timestamp("2026-11-22", tz="UTC"), 100), "2026-11-15")
    assert {r["Tipo"] for r in table_after(week, "## 10.")} == {"SERVICE_STOPPED"}                                              # el semanal solo lista los de su semana
    clean = R.daily_markdown(world.ctx, "2026-11-12")
    assert "Sin incidentes ni eventos operativos en el periodo." in clean and "(acumulados):** 0" in clean


def test_missing_candles_are_listed_as_gaps_and_lower_the_coverage(tmp_path):
    bars = fx_m15(FWD, 5, 2)
    hole = pd.date_range("2026-11-10 10:00", periods=6, freq="15min", tz="UTC")
    led = PF.Ledger(tmp_path / "gaps")
    PF.ingest_candles(led, bars.drop(index=hole), "test", now=NOW_END)
    reg = make_registry([RULE_H1, RULE_H4])
    PF.process(led, reg, now=NOW_END, n_boot=50)
    text = R.daily_markdown(R.build_context(led, reg, pd.Timestamp("2026-11-11", tz="UTC"), 50), "2026-11-10")
    cov = {r[""]: r for r in table_after(text, "## 2.")}
    assert cov["Velas M15 esperadas (calendario FX)"]["Periodo"] == "96" and cov["Velas recibidas"]["Periodo"] == "90" and cov["Cobertura"]["Periodo"] == "93.8%"
    assert "**Huecos del periodo** (1 tramos, 6 velas" in text and "- 2026-11-10 10:00 → 2026-11-10 11:15 UTC (6 velas)" in text
    clean = R.daily_markdown(R.build_context(led, reg, pd.Timestamp("2026-11-10", tz="UTC"), 50), "2026-11-09")
    assert "**Huecos del periodo:** ninguno." in clean


def test_an_empty_ledger_still_produces_valid_reports_without_numbers(tmp_path):
    led = PF.Ledger(tmp_path / "empty")
    reg = make_registry([RULE_H1, RULE_H4])
    c = R.build_context(led, reg, None, 50)
    reports = all_reports(c)
    for kind, text in reports.items():
        assert "Aún no hay velas forward en el ledger" in text and "Sin ejecución observada todavía" in text, kind
        assert "ninguno es elegible para revisión" in text and "**Decisión vigente: ABSTAIN.**" in text, kind
        assert not re.search(r"(?<![\w.-])[-+]\d\.\d{3}\b", text), kind                                          # ningún R medio ni IC: no hay operaciones
    assert "Sin velas todavía" in reports["daily"]
    assert "Datos hasta: sin velas" in R.final_markdown(c) and R.refresh_reports(led, reg, "2026-11-10 12:00", tmp_path / "out", 50) == [] and not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Escritura y CLI
# ---------------------------------------------------------------------------

def test_writers_put_each_report_in_its_folder_and_never_rewrite_identical_content(world, tmp_path):
    out = tmp_path / "rep"
    d = R.write_daily(world.led, world.reg, "2026-11-12", out, 100)
    w = R.write_weekly(world.led, world.reg, R.week_start_of("2026-11-12"), out, 100)
    f = R.write_final(world.led, world.reg, out / "FINAL.md", 100)
    assert (d, w, f) == (out / "daily" / "2026-11-12.md", out / "weekly" / "2026-11-08.md", out / "FINAL.md")
    assert d.read_text(encoding="utf-8").startswith("# Informe diario PAPER forward — 2026-11-12") and w.read_text(encoding="utf-8").startswith("# Informe semanal PAPER forward — semana del 2026-11-08")
    content = {p: p.read_bytes() for p in (d, w, f)}
    for p in content:
        os.utime(p, ns=(OLD_NS, OLD_NS))
    R.write_daily(world.led, world.reg, "2026-11-12", out, 100)
    R.write_weekly(world.led, world.reg, "2026-11-08", out, 100)
    R.write_final(world.led, world.reg, out / "FINAL.md", 100)
    assert all(p.stat().st_mtime_ns == OLD_NS and p.read_bytes() == b for p, b in content.items())                              # idénticos: ni se tocan
    assert not list(out.rglob("*.tmp"))


def test_refresh_writes_the_day_in_progress_the_closed_days_and_the_closed_week_and_then_only_what_is_unsealed(world, tmp_path, monkeypatch):
    out = tmp_path / "rep"
    written = R.refresh_reports(world.led, world.reg, "2026-12-07 03:00", out, 100)
    assert written[0] == str(out / "daily" / "LATEST.md")
    closed = [d for d in world.led.dates() if d < "2026-12-07"]
    assert {p.stem for p in (out / "daily").glob("2026-*.md")} == set(closed)
    assert (out / "weekly" / "2026-11-29.md").exists() and not (out / "weekly" / "2026-12-06.md").exists()
    assert (out / "daily" / "LATEST.md").read_text(encoding="utf-8").startswith("# Informe diario PAPER forward — 2026-12-07")
    for p in out.rglob("*.md"):
        os.utime(p, ns=(OLD_NS, OLD_NS))
    calls: list[str] = []
    real = R.write_daily
    monkeypatch.setattr(R, "write_daily", lambda led, reg, d, root=None, n=1000: calls.append(d) or real(led, reg, d, root, n))
    R.refresh_reports(world.led, world.reg, "2026-12-07 03:00", out, 100)
    unsealed = [d for d in closed if d not in world.led.sealed_dates()]
    assert unsealed and sorted(calls) == sorted(unsealed)                                           # los días sellados no se recalculan
    assert all(p.stat().st_mtime_ns == OLD_NS for p in out.rglob("*.md"))                           # y nada cambió de contenido


def test_the_reproducibility_block_pins_the_registry_the_code_the_addendum_and_the_seal_chain(world, tmp_path):
    text = R.final_markdown(world.ctx)
    block = text.split("## 13. Reproducibilidad")[1]
    assert world.reg["registry_sha256"] in block and "Adenda 1: `NO ESCRITA`" in block and PF.sha256_text(PF.canonical(world.reg["code"])) in block
    assert world.led.seals()[-1]["seal_sha256"] in block and "report --final" in block
    led = clone(world, tmp_path)
    added = add_addendum(led, world.reg)
    text2 = R.final_markdown(R.build_context(led, world.reg, None, 100))
    assert f"Adenda 1: `{added['addendum_sha256']}`" in text2 and "ADENDA: protocolo sin adenda válida" not in text2


def test_cli_report_writes_under_the_report_root_and_prints_the_path(world, tmp_path, monkeypatch, capsys):
    class TmpLedger(PF.Ledger):
        def __init__(self, r: Any = None) -> None:
            super().__init__(world.root)

    monkeypatch.setattr(PF, "Ledger", TmpLedger)
    monkeypatch.setattr(PF, "load_registry", lambda path=None: world.reg)
    monkeypatch.setattr(R, "REPORT_ROOT", tmp_path / "rep")
    assert S.cli_report("daily", "2026-11-12", False, None) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "rep" / "daily" / "2026-11-12.md")
    assert S.cli_report("weekly", "2026-11-12", False, None) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "rep" / "weekly" / "2026-11-08.md")
    assert S.cli_report("final", None, False, str(tmp_path / "final" / "F.md")) == 0
    assert (tmp_path / "final" / "F.md").exists() and capsys.readouterr().out.strip() == str(tmp_path / "final" / "F.md")
    assert S.cli_report("daily", None, False, None) == 0                                            # sin fecha: la última partición del ledger
    assert capsys.readouterr().out.strip() == str(tmp_path / "rep" / "daily" / f"{world.led.dates()[-1]}.md")
