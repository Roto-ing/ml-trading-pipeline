# Este archivo: informes diario, semanal y final del paper forward.
"""Informes del paper forward: diario, semanal y final.

Son una función PURA del ledger (crudo y derivado), el registro, la adenda y el registro de eventos: no usan el reloj del sistema ni números aleatorios (el bootstrap tiene semilla fija), así
que el mismo ledger produce exactamente el mismo informe y cualquiera puede regenerarlo (`python -m ml_trading_pipeline.paper_forward report --daily --date AAAA-MM-DD`). Cada informe
cierra con un bloque de reproducibilidad (cabeza de la cadena de sellos, hashes del registro, de la adenda y del código congelado).

Reglas de presentación (adenda 1): con menos de ``MIN_REPORT_N`` operaciones NO se publica ninguna estimación (media, IC, PF...), solo recuentos; la evidencia se separa en tres bloques
(evidencia forward válida / datos informativos no aptos para promoción / órdenes canceladas, tardías o no ejecutables); ningún informe promueve un candidato ni promete rentabilidad.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import paper_forward as PF
from . import paper_promotion as PP
from .execution_monitor import daily_open_vs_fill, observed_vs_assumed, spread_by_hour
from .paper_health import EventLog
from .paper_protocol import (ASSUMED_COSTS, CONTRACT_TOTAL_COST_PIPS, EVIDENCE_CLASS_NOTE, EVIDENCE_CLASSES, MIN_REPORT_N, PROMOTION_GATES, cost_context, expected_m15_bars, load_addendum,
                             load_addendum_2, market_open_mask)

M15 = pd.Timedelta(minutes=15)
PIP = 1e-4
REPORT_ROOT = PF.ROOT / "reports"
MAX_LIST = 25
GATES = PP.GATE_IDS


# ---------------------------------------------------------------------------
# Formato
# ---------------------------------------------------------------------------

def _dt(s: Any) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _f(x: Any, nd: int = 2, pct: bool = False, sign: bool = False) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    return f"{v * 100:.{nd}f}%" if pct else (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def _i(x: Any) -> str:
    try:
        return f"{int(x):d}"
    except (TypeError, ValueError):
        return "—"


def _cid(c: str) -> str:
    return "`" + str(c).replace("|", "\\|") + "`"


def _md(head: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_sin filas_"
    line = lambda r: "| " + " | ".join(str(c) for c in r) + " |"               # noqa: E731
    return "\n".join([line(head), line(["---"] * len(head))] + [line(r) for r in rows])


def _tri(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else ("✓" if bool(v) else "✗")


# ---------------------------------------------------------------------------
# Contexto: todo lo que el informe necesita, filtrado «hasta el final del periodo»
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    reg: dict[str, Any]
    root: Path
    end: pd.Timestamp | None
    bars: pd.DataFrame
    quotes: pd.DataFrame
    htf: pd.DataFrame
    signals: pd.DataFrame
    audit: pd.DataFrame
    trades: pd.DataFrame
    anomalies: list[dict[str, Any]]
    events: list[dict[str, Any]]
    ev: pd.DataFrame
    prom: pd.DataFrame
    eta: pd.DataFrame
    warm: dict[str, Any]
    addendum: dict[str, Any] | None
    attestation: tuple[bool, str]
    ledger_ver: dict[str, Any]
    events_ver: dict[str, Any]
    data_clock: pd.Timestamp | None
    tzc: dict[str, Any]
    seal_head: str
    unsealed_hash: str
    first_bar: pd.Timestamp | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)          # contexto de costes (``paper_protocol.cost_context``) vigente en la fecha de corte; vacío = regla de la adenda 1
    addendum_2: dict[str, Any] | None = None                    # adenda 2 (commission-only) si existía en la fecha de corte


def _attested(c: Ctx) -> bool:
    """Adenda 2: el informe se genera con un atestado commission-only vigente en su fecha de corte."""
    return PP.commission_only_active(c.cost or None)


def _cut(df: pd.DataFrame, col: str, end: pd.Timestamp | None) -> pd.DataFrame:
    if df is None or df.empty or end is None or col not in df.columns:
        return df
    return df[_dt(df[col]) < end].reset_index(drop=True)


def build_context(ledger: PF.Ledger, reg: dict[str, Any], end: pd.Timestamp | None = None, n_boot: int = 2000) -> Ctx:
    """Carga el ledger y recorta todas las tablas a los eventos anteriores a ``end`` (exclusivo; ``None`` = todo)."""
    end = None if end is None else (pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC"))
    bars, quotes = _cut(ledger.read("bars_m15"), "time", end), _cut(ledger.read("quotes"), "time", end)
    htf, sig = _cut(ledger.read("htf_bars"), "bar_close", end), _cut(ledger.read("signals"), "decision_time", end)
    audit, trades = _cut(ledger.read("execution_audit"), "expected_entry_time", end), _cut(ledger.read("trades"), "exit_time", end)
    events_all = EventLog(ledger.root).read()
    ev_cut = [e for e in events_all if end is None or pd.Timestamp(e.get("time_utc", "1970-01-01T00:00:00+00:00")) < end]
    anom = [a for a in ledger.anomalies() if end is None or pd.Timestamp(a.get("time_utc", "1970-01-01T00:00:00+00:00")) < end]
    ver = ledger.verify()
    add = load_addendum(ledger.root)
    try:
        add2 = load_addendum_2(ledger.root)
    except RuntimeError:
        add2 = None
    if add2 is not None and end is not None and pd.Timestamp(add2["created_utc"]) >= end:       # un informe con corte anterior a la adenda 2 se genera como si no existiera
        add2 = None
    cost = cost_context(ledger.root, reg["registry_sha256"], as_of=end)                          # con corte temporal rige el atestado registrado antes de esa fecha
    attestation = (bool(cost["ok"]), str(cost["detail"]))
    inc = sum(1 for r in anom + ev_cut if r.get("kind") in PF.INVALIDATING_EVENTS)
    ev = PF.evidence_table(reg["candidates"], trades, audit, n_boot, cost)
    prom = PP.promotion_table(reg["candidates"], trades, audit, ledger_ok=bool(ver["ok"]), replay_mismatches=int(ver["replay_mismatches"]), invalidating=int(inc), attestation=attestation,
                              addendum_ok=add is not None, n_boot=n_boot, cost_context=cost)
    warm = PF.warmup_status(reg, htf)
    clock = (_dt(bars["time"]).max() + M15) if len(bars) else None
    counts = {str(r["candidate_id"]): {"n_total": int(ev.loc[ev["candidate_id"] == r["candidate_id"], "n"].iloc[0]), "n_valid": int(r["n_valid"])} for _, r in prom.iterrows()}
    eta = PP.eta_table(reg["candidates"], counts, warm, htf, clock, int(PROMOTION_GATES["P1_min_valid_trades"]))
    lim = end.strftime("%Y-%m-%d") if end is not None else "9999-12-31"                  # el bloque de reproducibilidad solo cubre las particiones del periodo y anteriores
    seals = [s for s in ledger.seals() if s["date"] < lim]
    sealed_all = ledger.sealed_dates()
    unsealed = {d: PF.sha256_bytes(b"".join(p.read_bytes() for p in sorted((ledger.root / d).glob("*.csv")))) for d in ledger.dates() if d < lim and d not in sealed_all}
    return Ctx(reg=reg, root=ledger.root, end=end, bars=bars, quotes=quotes, htf=htf, signals=sig, audit=audit, trades=trades, anomalies=anom, events=ev_cut, ev=ev, prom=prom, eta=eta, warm=warm,
               addendum=add, attestation=attestation, ledger_ver=ver, events_ver=EventLog(ledger.root).verify(), data_clock=clock, tzc=PF.weekly_open_check(_bars_frame(bars)),
               seal_head=seals[-1]["seal_sha256"] if seals else "GENESIS", unsealed_hash=PF.sha256_text(PF.canonical(unsealed)), first_bar=_dt(bars["time"]).min() if len(bars) else None,
               cost=cost, addendum_2=add2)


def _bars_frame(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC"))
    d = bars.copy()
    d["time"] = _dt(d["time"])
    return d.sort_values("time").drop_duplicates("time").set_index("time").rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})[["Open", "High", "Low", "Close", "Volume"]].astype(float)


# ---------------------------------------------------------------------------
# Bloques de contenido
# ---------------------------------------------------------------------------

def _gaps(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Huecos (velas M15 esperadas por el calendario FX y ausentes) agrupados en tramos consecutivos."""
    exp = pd.date_range(start.ceil("15min"), end, freq="15min", inclusive="left")
    if not len(exp):
        return []
    exp = exp[market_open_mask(exp)]
    missing = exp.difference(index)
    runs: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for t in missing:
        if runs and t - runs[-1][1] == M15:
            runs[-1] = (runs[-1][0], t, runs[-1][2] + 1)
        else:
            runs.append((t, t, 1))
    return runs


def _section_coverage(c: Ctx, p0: pd.Timestamp, p1: pd.Timestamp) -> str:
    bars = c.bars
    out = ["## 2. Cobertura y calidad de datos", ""]
    if bars.empty:
        return "\n".join(out + ["Aún no hay velas forward en el ledger (`bars_m15`). Sin datos no hay señales ni evidencia.", ""])
    t = _dt(bars["time"])
    idx = pd.DatetimeIndex(t.sort_values().unique())
    first, last_close = idx.min(), idx.max() + M15
    in_p = bars[(t >= p0) & (t < p1)]
    tp = _dt(in_p["time"])
    exp_p = expected_m15_bars(max(p0, first), min(p1, last_close))
    rec_p = int(len(in_p))
    exp_c = expected_m15_bars(first, last_close)
    all_days = sorted({d for d in t.dt.strftime("%Y-%m-%d")})
    exp_days = sorted({d.strftime("%Y-%m-%d") for d in pd.date_range(first.normalize(), (last_close - M15).normalize(), freq="D") if expected_m15_bars(d, d + pd.Timedelta(days=1)) > 0})
    mode = in_p["capture_mode"].value_counts().to_dict() if len(in_p) else {}
    lines = out + [_md(["", "Periodo", "Acumulado"], [
        ["Velas M15 esperadas (calendario FX)", _i(exp_p), _i(exp_c)], ["Velas recibidas", _i(rec_p), _i(len(idx))],
        ["Cobertura", _f(rec_p / exp_p if exp_p else np.nan, 1, pct=True), _f(len(idx) / exp_c if exp_c else np.nan, 1, pct=True)],
        ["Días con datos / días esperados", f"{tp.dt.strftime('%Y-%m-%d').nunique()}", f"{len(all_days)} / {len(exp_days)}"],
        ["Capturadas en vivo / recuperadas del historial", f"{mode.get('live', 0)} / {mode.get('backfill', 0)}", f"{int((bars['capture_mode'] == 'live').sum())} / {int((bars['capture_mode'] == 'backfill').sum())}"],
        ["Primera / última apertura", f"{tp.min():%Y-%m-%d %H:%M}" if len(tp) else "—", f"{first:%Y-%m-%d %H:%M} / {idx.max():%Y-%m-%d %H:%M}"]]), ""]
    gaps = _gaps(idx, max(p0, first), min(p1, last_close))
    if gaps:
        lines += [f"**Huecos del periodo** ({len(gaps)} tramos, {sum(g[2] for g in gaps)} velas; incluyen festivos del broker que el calendario FX estándar no conoce):", ""]
        lines += [f"- {g[0]:%Y-%m-%d %H:%M} → {g[1]:%Y-%m-%d %H:%M} UTC ({g[2]} velas)" for g in gaps[:MAX_LIST]] + ([f"- … y {len(gaps) - MAX_LIST} tramos más"] if len(gaps) > MAX_LIST else [])
    else:
        lines.append("**Huecos del periodo:** ninguno.")
    lines.append("")
    q = c.quotes
    qp = q[(_dt(q["time"]) >= p0) & (_dt(q["time"]) < p1)] if len(q) else q
    if len(qp):
        sp = (qp["ask"].astype(float) - qp["bid"].astype(float)) / PIP
        lat = (_dt(qp["ingested_utc"]) - _dt(qp["time"])).dt.total_seconds() if "ingested_utc" in qp.columns else pd.Series(dtype=float)
        lines += [f"**Quotes del periodo:** {len(qp)} · spread observado media {_f(sp.mean())} / mediana {_f(sp.median())} / p95 {_f(sp.quantile(.95))} / máx {_f(sp.max())} pip · "
                  f"spread ≈ 0 en {_f((sp < PF.ZERO_SPREAD_EPS_PIPS).mean(), 0, pct=True)} · latencia de captura mediana {_f(lat.median(), 1)} s (p95 {_f(lat.quantile(.95), 1)} s)", ""]
    else:
        lines += ["**Quotes del periodo:** ninguno (sin quotes no hay ejecución observada: las operaciones serían INFORMATIVE_NO_OBSERVED_QUOTE).", ""]
    tz = c.tzc
    lines.append(f"**Convención horaria:** {'OK' if tz['ok'] else ('SOSPECHOSA' if tz['ok'] is False else 'aún no evaluable')} — {tz['detail']}")
    return "\n".join(lines + [""])


def _section_activity(c: Ctx, p0: pd.Timestamp, p1: pd.Timestamp) -> str:
    out = ["## 3. Señales y operaciones por candidato", "",
           "Operaciones de CONTRATO: las que el motor cierra con el contrato único (entrada Open[t+1], coste 1.5 pip). Las que no tienen ejecución observada no cuentan para promoción (ver §4).", ""]
    rows = []
    sig, tr = c.signals, c.trades
    for cand in c.reg["candidates"]:
        s = sig[sig["candidate_id"] == cand["id"]] if len(sig) else sig
        sp = s[(_dt(s["decision_time"]) >= p0) & (_dt(s["decision_time"]) < p1)] if len(s) else s
        nz = lambda d: int((pd.to_numeric(d["signal"], errors="coerce").fillna(0) != 0).sum()) if len(d) else 0     # noqa: E731
        tk = lambda d: int((d["taken"].astype(str).str.lower() == "true").sum()) if len(d) else 0                    # noqa: E731
        t1 = tr[(tr["candidate_id"] == cand["id"]) & (tr["cost_mult"] == 1.0)] if len(tr) else tr
        t1p = t1[(_dt(t1["exit_time"]) >= p0) & (_dt(t1["exit_time"]) < p1)] if len(t1) else t1
        rows.append([_cid(cand["id"]) + (" ⚠ post hoc" if cand.get("post_hoc") else ""), _i(len(sp)), _i(nz(sp)), _i(tk(sp)), _i(len(t1p)), _i(len(s)), _i(nz(s)), _i(tk(s)), _i(len(t1))])
    out.append(_md(["Candidato", "Barras (periodo)", "Señales ≠ 0", "Tomadas", "Cerradas", "Barras (acum.)", "Señales ≠ 0", "Tomadas", "Cerradas"], rows))
    out.append("")
    warm = c.warm
    out.append("**Calentamiento forward-only** (las variables solo usan velas forward; sin señales hasta completarlo): " + " · ".join(
        f"{tf}: {w['bars_finalized']}/{w['warmup_bars_required']} barras ({'caliente' if w['warm_now'] else 'calentando'})" for tf, w in warm.items()))
    return "\n".join(out + [""])


def _valid_stats(c: Ctx, cid: str) -> tuple[pd.DataFrame, np.ndarray]:
    t = c.trades[(c.trades["candidate_id"] == cid) & (c.trades["cost_mult"] == 1.0)].sort_values("exit_time") if len(c.trades) else c.trades
    if not len(t):
        return t, np.empty(0)
    valid = t[PP.classify_trades(t, c.cost or None) == "VALID_FORWARD"]
    return valid, valid["r_net"].to_numpy(float)


def _attestation_note(c: Ctx) -> list[str]:
    """Párrafo que explica, cuando rige la adenda 2, por qué hay entradas de spread ≈ 0 contadas como válidas y con qué límites."""
    k = c.cost
    return [f"> **Adenda 2 — cuenta commission-only atestada** (`{k['account_type']}`, periodo {k['period_start']} a {k['period_end']}): spread medio {k['avg_spread_pips']:g} pip + comisión "
            f"{k['commission_usd_per_lot']:g} USD/lote = **{k['total_cost_pips']:.2f} pip** de coste total atestado (≤ {CONTRACT_TOTAL_COST_PIPS:g} pip del contrato). Las entradas observadas con spread ≈ 0 "
            "cuya fecha cae en ese periodo cuentan como VALID_FORWARD *por atestado*; fuera del periodo siguen siendo informativas. El ledger conserva la clase observada "
            "(`INFORMATIVE_ZERO_SPREAD`) y **todas las puertas se siguen calculando con el coste del contrato**, nunca con el atestado. Ni la comisión ni el spread de la cuenta real se "
            "observan en PAPER: la veracidad del atestado es responsabilidad de quien lo firma.", ""]


def _section_evidence(c: Ctx) -> str:
    out = ["## 4. Evidencia forward: tres clases separadas", "",
           f"Ninguna estimación se publica con menos de {MIN_REPORT_N} operaciones. Las clases (adenda 1):", ""]
    out += [f"- **{k}** — {EVIDENCE_CLASS_NOTE[k]}" for k in EVIDENCE_CLASSES] + [""]
    attested = _attested(c)
    if attested:
        out += _attestation_note(c)
    prom = c.prom.set_index("candidate_id")
    rows = [[_cid(cand["id"]), _i(prom.loc[cand["id"], "n_valid_forward"]), _i(prom.loc[cand["id"], "n_informative_no_observed_quote"]), _i(prom.loc[cand["id"], "n_informative_zero_spread"]),
             _i(prom.loc[cand["id"], "n_excluded_not_executable"]), c.ev.set_index("candidate_id").loc[cand["id"], "evidence_status"]] for cand in c.reg["candidates"]]
    head = ["Candidato", "4A VALID_FORWARD", "4B sin quote observado", "4B spread ≈ 0", "4C no ejecutable", "Estado (contrato)"]
    if attested:                                                               # con la adenda 2 se dice cuántas de las válidas lo son por atestado y no por un spread observado
        by_att = prom["n_valid_by_commission_only_attestation"] if "n_valid_by_commission_only_attestation" in prom.columns else pd.Series(0, index=prom.index)
        rows = [r[:2] + [_i(by_att.loc[cand["id"]])] + r[2:] for r, cand in zip(rows, c.reg["candidates"])]
        head = head[:2] + ["de ellas, por atestado (adenda 2)"] + head[2:]
    out += ["### Recuento por clase de evidencia (4A válida · 4B informativa no apta para promoción · 4C excluida: cancelada, tardía o no ejecutable)", "",
            _md(head, rows), ""]
    out += ["### 4A. Resultados netos de la evidencia válida (R por operación, coste 1.5 pip, bootstrap por bloques de ~10 operaciones)", ""]
    rows = []
    for cand in c.reg["candidates"]:
        valid, r = _valid_stats(c, cand["id"])
        if r.size < MIN_REPORT_N:
            rows.append([_cid(cand["id"]), _i(r.size), f"muestra insuficiente (n < {MIN_REPORT_N}): sin estimaciones", "", "", "", "", ""])
            continue
        st = PF.r_stats(r, 2000)
        rows.append([_cid(cand["id"]), _i(r.size), _f(st["mean_r"], 3, sign=True), f"[{_f(st['lcb95'], 3, sign=True)}; {_f(st['ucb95'], 3, sign=True)}]", _f(st["pf"], 2), _f(st["win"], 1, pct=True),
                     _f(st["max_dd"], 1, pct=True), "exploratorio" if r.size < PROMOTION_GATES["P1_min_valid_trades"] else "n ≥ 100"])
    out += [_md(["Candidato", "n", "R medio", "IC95 %", "PF", "Aciertos", "Drawdown", "Muestra"], rows), ""]
    out += ["### 4B. Datos informativos NO aptos para promoción (resultado de contrato con velas; el coste observado no es válido o no existe)", ""]
    rows = []
    for cand in c.reg["candidates"]:
        t = c.trades[(c.trades["candidate_id"] == cand["id"]) & (c.trades["cost_mult"] == 1.0)] if len(c.trades) else c.trades
        cls = PP.classify_trades(t, c.cost or None) if len(t) else pd.Series(dtype=object)
        inf = t[cls.isin(["INFORMATIVE_NO_OBSERVED_QUOTE", "INFORMATIVE_ZERO_SPREAD"])] if len(t) else t
        r = inf["r_net"].to_numpy(float) if len(inf) else np.empty(0)
        rows.append([_cid(cand["id"]), _i(r.size), _f(r.mean(), 3, sign=True) if r.size >= MIN_REPORT_N else f"sin estimaciones (n < {MIN_REPORT_N})"])
    out += [_md(["Candidato", "n informativas", "R medio de contrato"], rows), ""]
    out += ["### 4C. Órdenes canceladas, tardías o no ejecutables (según las tolerancias de ejecución del registro)", ""]
    a = c.audit
    ex = a[a["stage"] == "EXECUTION"] if len(a) else a
    can = ex[ex["status"] != "FILLED"] if len(ex) else ex
    if len(can):
        reasons = can.groupby(["candidate_id", "reason"]).size().reset_index(name="n")
        out += [_md(["Candidato", "Motivo", "n"], [[_cid(r.candidate_id), r.reason, _i(r.n)] for r in reasons.itertuples()]), ""]
    else:
        out += ["Sin órdenes canceladas, tardías ni no ejecutables en el periodo.", ""]
    return "\n".join(out)


def _section_divergence(c: Ctx, p0: pd.Timestamp, p1: pd.Timestamp) -> str:
    out = ["## 5. Discrepancia entre el backtest (contrato) y la ejecución PAPER", "",
           "Solo la ENTRADA se observa (quote real de la vela nueva); la salida se supone simétrica. «Slippage vs contrato» = coste de entrada observado − coste del contrato (positivo = peor).", ""]
    a = c.audit
    if a.empty:
        return "\n".join(out + ["Sin quotes registrados: no hay ejecución observada que comparar (solo contrato).", ""])
    d = daily_open_vs_fill(a)
    d = d[(d["date"] >= f"{p0:%Y-%m-%d}") & (d["date"] < f"{p1:%Y-%m-%d}")]
    rows = [[r.date, _i(r.orders), _i(r.filled), _i(r.cancelled), _f(r.fill_rate, 0, pct=True), r.cancel_reasons, _f(r.mean_entry_slippage_vs_contract_pips, 2, sign=True) if r.reconciled >= 5 else "n < 5",
             _f(r.mean_delay_s, 1), _i(r.candle_mismatches)] for r in d.itertuples()]
    out += [_md(["Fecha", "Órdenes", "Fills", "Canceladas", "Tasa de fills", "Motivos", "Slippage medio (pip)", "Retraso medio (s)", "Velas distintas"], rows), ""]
    rows = []
    for cand in c.reg["candidates"]:
        t1 = c.trades[(c.trades["candidate_id"] == cand["id"]) & (c.trades["cost_mult"] == 1.0)] if len(c.trades) else c.trades
        dv = PF.divergence(t1, a[a["candidate_id"] == cand["id"]] if "candidate_id" in a.columns else a, 2000, c.cost or None)
        enough = dv["trades_with_observed_entry"] >= MIN_REPORT_N
        rows.append([_cid(cand["id"]), _i(dv["orders_observed"]), _i(dv["filled"]), _f(dv["fill_rate"], 0, pct=True), _f(dv["coverage"], 0, pct=True), _f(dv["mean_delta_r"], 3, sign=True) if enough else "n < 30",
                     "—" if dv["divergence_ok"] is None else _tri(dv["divergence_ok"]), dv["cost_observation"], dv["reason"] or "cumple el protocolo del registro"])
    out += ["Acumulado por candidato (ΔR = R con la entrada observada − R de contrato):", "",
            _md(["Candidato", "Órdenes", "Fills", "Tasa", "Cobertura", "ΔR medio", "Divergencia aceptada", "Observación de coste", "Motivo"], rows), ""]
    if _attested(c):
        out += [f"Adenda 2: a ΔR se le resta el exceso de la comisión atestada sobre la asumida ({c.cost['commission_excess_pips']:.2f} pip por operación, en R = pips / stop), para que un spread cero no "
                "compense una comisión mayor sin contarla. `COMMISSION_ONLY_ATTESTED` = fills de spread ≈ 0 cubiertos por el atestado.", ""]
    return "\n".join(out)


def _section_costs(c: Ctx) -> str:
    out = ["## 6. Costes observados frente a los asumidos", "",
           f"Asumido (contrato pre-registrado): spread {ASSUMED_COSTS['spread_pips']} pip + comisión {ASSUMED_COSTS['round_trip_commission_usd_per_lot']:.0f} USD/lote ida y vuelta (= {ASSUMED_COSTS['round_trip_commission_pips']} pip) = 1.5 pip; "
           "×1.5 = 2.25 pip, ×2 = 3.0 pip. **La comisión no es observable en PAPER** (no se envían órdenes): se usa solo como referencia y nunca como sustituto de la ejecución real.", ""]
    attested = _attested(c)
    if attested:
        k = c.cost
        out += [_md(["Coste (pip, ida y vuelta)", "Spread", "Comisión", "Total"],
                    [["Contrato pre-registrado (el que usan las puertas)", _f(ASSUMED_COSTS["spread_pips"]), _f(ASSUMED_COSTS["round_trip_commission_pips"]), _f(CONTRACT_TOTAL_COST_PIPS)],
                     [f"Atestado commission-only ({k['commission_usd_per_lot']:g} USD/lote; no observado)", _f(k["avg_spread_pips"]), _f(k["commission_pips"]), _f(k["total_cost_pips"])]]), "",
                f"El coste atestado es {CONTRACT_TOTAL_COST_PIPS - k['total_cost_pips']:.2f} pip inferior al del contrato: usar el contrato en las puertas es la opción conservadora. La comisión atestada supera en "
                f"{k['commission_excess_pips']:.2f} pip a la asumida (0.7 pip); por eso P12 se evalúa por coste total (adenda 2) y la divergencia descuenta ese exceso.", ""]
    a = c.audit
    if a.empty:
        return "\n".join(out + ["Sin ejecución observada todavía: no hay spread real que comparar.", ""])
    oa = observed_vs_assumed(a)
    zero = a[(a["stage"] == "EXECUTION") & (a["status"] == "FILLED")]["spread_observed_pips"].astype(float)
    share = float((zero < PF.ZERO_SPREAD_EPS_PIPS).mean()) if len(zero) else float("nan")
    out += [_md(["", "Valor"], [["Fills observados", _i(oa["filled"])], ["Spread observado medio (pip)", _f(oa.get("mean_spread_observed"))], ["Spread asumido (pip)", _f(oa.get("mean_spread_assumed"))],
                                ["Fills con spread ≈ 0", _f(share, 0, pct=True)], ["Slippage medio de entrada vs contrato (pip)", _f(oa.get("mean_entry_slippage_vs_contract_pips"), 2, sign=True)],
                                ["Comisión observada", "no observable (referencia 0.7 pip)"]]), ""]
    if attested:                                                               # lo observado frente a lo atestado: el spread SÍ se observa en la entrada (la comisión no)
        fills = a[(a["stage"] == "EXECUTION") & (a["status"] == "FILLED")]
        covered = fills[PP.attested_period_mask(fills["expected_entry_time"], c.cost)] if len(fills) else fills
        if len(covered):
            sp_obs = covered["spread_observed_pips"].astype(float)
            mean_obs, wide = float(sp_obs.mean()), int((sp_obs >= PF.ZERO_SPREAD_EPS_PIPS).sum())
            out += [f"Fills del periodo atestado: {len(covered)} · spread observado medio {mean_obs:.2f} pip · con spread ≥ {PF.ZERO_SPREAD_EPS_PIPS} pip: {wide} ({wide / len(covered):.0%}). "
                    f"Coste real implícito medio = spread observado + comisión atestada = **{mean_obs + c.cost['commission_pips']:.2f} pip** (contrato: {CONTRACT_TOTAL_COST_PIPS:g} pip)."
                    + (f" **El spread observado medio no es coherente con el spread medio atestado ({c.cost['avg_spread_pips']:g} pip): el titular debería revisar el atestado.**" if mean_obs >= PF.ZERO_SPREAD_EPS_PIPS else ""), ""]
    if share >= PF.ZERO_SPREAD_MAX_SHARE and attested:
        out += [f"> **Spread ≈ 0 en ≥ 50 % de los fills:** es el comportamiento declarado de la cuenta commission-only atestada. Los fills del periodo atestado ({c.cost['period_start']} a {c.cost['period_end']}) "
                "cuentan como válidos por atestado; los de fuera de ese periodo siguen siendo INFORMATIVE_ZERO_SPREAD.", ""]
    elif share >= PF.ZERO_SPREAD_MAX_SHARE:
        out += ["> **Spread ≈ 0 en ≥ 50 % de los fills:** típico de una demo. Las observaciones quedan como INFORMATIVE_ZERO_SPREAD, **no aptas para promoción**; el coste pre-registrado es solo una referencia.", ""]
    h = spread_by_hour(a)
    h = h[h["n"] >= 10]
    if len(h):
        out += ["Spread observado por hora UTC (solo horas con ≥ 10 órdenes):", "", _md(["Hora UTC", "n", "Media", "Mediana", "p95", "Máx", "Exceso vs asumido"],
                                                                              [[_i(r.hour_utc), _i(r.n), _f(r.mean_spread), _f(r.median_spread), _f(r.p95_spread), _f(r.max_spread), _f(r.mean_excess_vs_assumed, 2, sign=True)] for r in h.itertuples()]), ""]
    return "\n".join(out)


def _section_sessions(c: Ctx) -> str:
    out = ["## 7. Resultados por sesión (solo evidencia VALID_FORWARD con n ≥ 30)", ""]
    shown = False
    for cand in c.reg["candidates"]:
        valid, r = _valid_stats(c, cand["id"])
        if r.size < MIN_REPORT_N:
            continue
        shown = True
        s = PP.sessions_table(valid)
        pos, share = PP._blocks(r)
        out += [f"**{_cid(cand['id'])}** — bloques cronológicos positivos {_f(pos, 0)}/4 · mejor bloque {_f(share, 0, pct=True)} del R", "",
                _md(["Sesión (hora UTC de entrada)", "n", "R medio", "PF", "Aciertos"], [[x.session, _i(x.n), _f(x.mean_r, 3, sign=True), _f(x.pf), _f(x.win, 0, pct=True)] for x in s.itertuples()]), ""]
    if not shown:
        out += [f"Ningún candidato alcanza n = {MIN_REPORT_N} operaciones válidas: no se publican resultados por sesión ni por bloque (las celdas de menos de 10 operaciones nunca llevan estadísticos).", ""]
    return "\n".join(out)


def _section_gates(c: Ctx) -> str:
    out = [f"## 8. Puertas de promoción RESEARCH_ONLY → VALIDATED ({'adendas 1 y 2' if c.addendum_2 else 'adenda 1'}; nunca automáticas)", "",
           "Todas deben cumplirse a la vez con datos forward válidos; cualquier fallo mantiene ABSTAIN. No se bajan umbrales ni se eliminan candidatos perdedores. «—» = no aplicable o no evaluable.", ""]
    rows = []
    for r in c.prom.itertuples(index=False):
        d = r._asdict()
        rows.append([_cid(d["candidate_id"]) + (" ⚠" if d["post_hoc"] else "")] + [_tri(d[g]) for g in GATES] + [f"{int(d['gates_passed'])}/12", "sí (revisión humana)" if d["eligible_for_review"] else "no"])
    out += [_md(["Candidato"] + list(GATES) + ["Cumple", "Elegible"], rows), "",
            "Leyenda: " + " · ".join(f"**{g}** {PP.GATE_TEXT[g]}" for g in GATES), ""]
    out += ["**Bloqueos por candidato:**", ""] + [f"- {_cid(r.candidate_id)}: {r.promotion_blockers or 'sin bloqueos'}" + (f" · {r.review_note}" if r.review_note else "") for r in c.prom.itertuples()]
    out += ["", f"**P12 (costes reales atestados):** {c.attestation[1]}", ""]
    return "\n".join(out)


def _section_eta(c: Ctx) -> str:
    out = [f"## 9. Plazo para alcanzar {PROMOTION_GATES['P1_min_valid_trades']} operaciones por candidato", "",
           "Ritmo de investigación = operaciones de la ventana de confirmación (589 días). Con ≥ 30 días tras el calentamiento y ≥ 10 operaciones se pasa al ritmo observado (intervalo de Poisson del 80 %); "
           "mientras tanto el plazo usa el de investigación y se etiqueta.", ""]
    rows = []
    for r in c.eta.itertuples():
        rows.append([_cid(r.candidate_id), "contrato" if r.basis == "n_total" else "VALID_FORWARD", _i(r.n), r.pace_source, _f(r.rate_used_per_day * 365.25, 0) if np.isfinite(r.rate_used_per_day) else "—",
                     (_f(r.eta_days / 30.44, 1) + " meses") if np.isfinite(r.eta_days) else "no estimable", r.eta_date or "—"])
    out += [_md(["Candidato", "Base", "n", "Ritmo usado", "Operaciones/año", "Plazo", "Fecha estimada"], rows), ""]
    out += ["**¿Cambia el ritmo real la estimación?**", ""]
    for cand in c.reg["candidates"]:
        e = c.eta[(c.eta["candidate_id"] == cand["id"]) & (c.eta["basis"] == "n_total")]
        if len(e):
            out.append(f"- {_cid(cand['id'])}: {PP.pace_explanation(e.iloc[0].to_dict())}")
    out.append("")
    if _attested(c):
        out.append(f"«VALID_FORWARD» avanza con las entradas de spread ≈ 0 cubiertas por el atestado commission-only (adenda 2) **solo dentro de su periodo ({c.cost['period_start']} a {c.cost['period_end']})**: "
                   "las entradas posteriores vuelven a ser informativas hasta que el titular registre un atestado que cubra el periodo nuevo (`paper_forward attest-costs`).")
    else:
        out.append("«VALID_FORWARD» solo avanza con quotes observados de spread real: con una demo de spread ≈ 0 esa base no crece y el plazo efectivo de la evidencia promocionable es indefinido.")
    return "\n".join(out + [""])


def _section_incidents(c: Ctx, p0: pd.Timestamp, p1: pd.Timestamp) -> str:
    out = ["## 10. Incidentes del periodo (conexión, huecos, spreads, reconexiones, integridad)", ""]
    ev = [e for e in c.events if p0 <= pd.Timestamp(e["time_utc"]) < p1]
    an = [a for a in c.anomalies if p0 <= pd.Timestamp(a["time_utc"]) < p1]
    if not ev and not an:
        out += ["Sin incidentes ni eventos operativos en el periodo.", ""]
    else:
        cnt = Counter(e["kind"] for e in ev) + Counter(f"(ledger) {a['kind']}" for a in an)
        out += [_md(["Tipo", "n"], [[k, v] for k, v in sorted(cnt.items())]), ""]
        rows = [[f"{pd.Timestamp(e['time_utc']):%Y-%m-%d %H:%M}", e["severity"], e["kind"], str(e.get("detail", ""))[:140].replace("|", "/")] for e in ev if e["severity"] != "INFO" or e["kind"].endswith("_RECOVERED")][:MAX_LIST]
        rows += [[f"{pd.Timestamp(a['time_utc']):%Y-%m-%d %H:%M}", "WARNING", f"(ledger) {a['kind']}", str(a.get("detail", ""))[:140].replace("|", "/")] for a in an][:MAX_LIST]
        out += [_md(["UTC", "Severidad", "Evento", "Detalle"], rows[:MAX_LIST]), ""]
    inc = Counter(r.get("kind") for r in c.anomalies + c.events if r.get("kind") in PF.INVALIDATING_EVENTS)
    out += [f"**Incidentes que invalidan la evidencia (acumulados):** {sum(inc.values())}" + (f" — {dict(inc)}" if inc else ""), "",
            f"**Integridad:** ledger {'íntegro' if c.ledger_ver['ok'] else 'CON PROBLEMAS: ' + '; '.join(c.ledger_ver['problems'][:3])} · {c.ledger_ver['n_sealed']} particiones selladas · registro de eventos "
            f"{'íntegro' if c.events_ver['ok'] else 'CON PROBLEMAS'} ({c.events_ver['n']} eventos)", ""]
    return "\n".join(out)


def _section_repro(c: Ctx, command: str, number: int = 11) -> str:
    code = PF.sha256_text(PF.canonical(c.reg["code"]))
    extra: list[str] = []
    if c.addendum_2:                                                            # solo aparece cuando la adenda 2 existía en la fecha de corte
        extra.append(f"- Adenda 2 (commission-only, decisión humana de {str(c.addendum_2['created_utc'])[:10]}; encadenada a la adenda 1): `{c.addendum_2['addendum_sha256']}`")
    if c.cost.get("recorded") and c.cost.get("attestation_sha256"):
        extra.append(f"- Atestado de costes registrado en la cadena (`COST_ATTESTATION_LOG.jsonl`): `{c.cost['attestation_sha256']}`")
    return "\n".join([f"## {number}. Reproducibilidad", "",
                      f"- Registro congelado: `{c.reg['registry_sha256']}` (congelado {c.reg['frozen_utc'][:19]} UTC; `FORWARD_AFTER` {c.reg['forward_after']})",
                      f"- Adenda 1: `{c.addendum['addendum_sha256'] if c.addendum else 'NO ESCRITA'}`", *extra, f"- Código de decisión congelado (hash del conjunto): `{code}`",
                      f"- Cabeza de la cadena de sellos: `{c.seal_head}` · hash de las particiones sin sellar: `{c.unsealed_hash}`",
                      f"- Datos hasta (reloj de datos): {c.data_clock:%Y-%m-%d %H:%M} UTC" if c.data_clock is not None else "- Datos hasta: sin velas", f"- Regenerar: `{command}`", ""])


def _header(title: str, c: Ctx, subtitle: str) -> list[str]:
    return [f"# {title}", "", f"> {subtitle}", ">",
            f"> **Decisión vigente: ABSTAIN.** Los {len(c.reg['candidates'])} candidatos son RESEARCH_ONLY (uno es post hoc y está marcado ⚠). No se abren operaciones reales, no existe modo de operación real y no hay compra/venta "
            "automática. Este informe no promueve ningún candidato ni promete rentabilidad: el holdout histórico sigue sellado y la única evidencia independiente es la forward posterior al congelado.", ""]


def _summary(c: Ctx, p0: pd.Timestamp, p1: pd.Timestamp) -> str:
    n_tr = int(c.ev["n"].sum()) if len(c.ev) else 0
    n_valid = int(c.prom["n_valid"].sum()) if len(c.prom) else 0
    best = int(c.prom["gates_passed"].max()) if len(c.prom) else 0
    sig = c.signals
    sp = sig[(_dt(sig["decision_time"]) >= p0) & (_dt(sig["decision_time"]) < p1)] if len(sig) else sig
    taken = int((sp["taken"].astype(str).str.lower() == "true").sum()) if len(sp) else 0
    ev_p = [e for e in c.events if p0 <= pd.Timestamp(e["time_utc"]) < p1]
    disc = sum(1 for e in ev_p if e["kind"] == "MT5_DISCONNECTED")
    n_bars = len(c.bars)
    lines = ["## 1. Resumen", "",
             f"- Velas forward acumuladas: **{n_bars}**; señales tomadas en el periodo: **{taken}**; operaciones de contrato cerradas (acumulado): **{n_tr}** (VALID_FORWARD: **{n_valid}**).",
             f"- Puertas de promoción: el mejor candidato cumple **{best}/12**; ninguno es elegible para revisión." if not c.prom["eligible_for_review"].any() else
             f"- Puertas de promoción: {int(c.prom['eligible_for_review'].sum())} candidato(s) elegible(s) para REVISIÓN HUMANA (no es una promoción).",
             f"- Desconexiones de MT5 en el periodo: **{disc}**; incidentes que invalidan la evidencia (acumulados): **{sum(1 for r in c.anomalies + c.events if r.get('kind') in PF.INVALIDATING_EVENTS)}**.",
             f"- Con n < {MIN_REPORT_N} operaciones por candidato no se publican estimaciones: **ningún resultado de rentabilidad se declara en esta etapa**." if n_valid < MIN_REPORT_N else
             "- Algún candidato supera el mínimo de muestra para publicar estimaciones exploratorias (§4A); siguen sin ser evidencia suficiente hasta cumplir todas las puertas.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Informes
# ---------------------------------------------------------------------------

def daily_markdown(c: Ctx, date: str) -> str:
    p0 = pd.Timestamp(date, tz="UTC")
    p1 = p0 + pd.Timedelta(days=1)
    parts = _header(f"Informe diario PAPER forward — {date}", c, f"Día UTC {date}. Datos hasta {c.data_clock:%Y-%m-%d %H:%M} UTC." if c.data_clock is not None else f"Día UTC {date}. Sin velas todavía.")
    parts += [_summary(c, p0, p1), _section_coverage(c, p0, p1), _section_activity(c, p0, p1), _section_evidence(c), _section_divergence(c, p0, p1), _section_costs(c), _section_sessions(c),
              _section_gates(c), _section_eta(c), _section_incidents(c, p0, p1), _section_repro(c, f"python -m ml_trading_pipeline.paper_forward report --daily --date {date}")]
    return "\n".join(parts).rstrip() + "\n"


def week_start_of(date: str) -> str:
    d = pd.Timestamp(date)
    return (d - pd.Timedelta(days=(d.dayofweek + 1) % 7)).strftime("%Y-%m-%d")                 # las semanas FX empiezan el domingo (apertura 22:00/21:00 UTC)


def weekly_markdown(c: Ctx, week_start: str) -> str:
    p0 = pd.Timestamp(week_start, tz="UTC")
    p1 = p0 + pd.Timedelta(days=7)
    parts = _header(f"Informe semanal PAPER forward — semana del {week_start}", c, f"Semana FX del domingo {week_start} al sábado {(p1 - pd.Timedelta(days=1)):%Y-%m-%d} (UTC).")
    parts += [_summary(c, p0, p1), _section_coverage(c, p0, p1)]
    days = []
    for k in range(7):
        d0 = p0 + pd.Timedelta(days=k)
        b = c.bars[(_dt(c.bars["time"]) >= d0) & (_dt(c.bars["time"]) < d0 + pd.Timedelta(days=1))] if len(c.bars) else c.bars
        s = c.signals[(_dt(c.signals["decision_time"]) >= d0) & (_dt(c.signals["decision_time"]) < d0 + pd.Timedelta(days=1))] if len(c.signals) else c.signals
        t = c.trades[(c.trades["cost_mult"] == 1.0) & (_dt(c.trades["exit_time"]) >= d0) & (_dt(c.trades["exit_time"]) < d0 + pd.Timedelta(days=1))] if len(c.trades) else c.trades
        exp = expected_m15_bars(d0, d0 + pd.Timedelta(days=1))
        days.append([f"{d0:%a %Y-%m-%d}", _i(exp), _i(len(b)), _f(len(b) / exp if exp else np.nan, 0, pct=True), _i((s["taken"].astype(str).str.lower() == "true").sum() if len(s) else 0), _i(len(t))])
    parts += ["### Desglose diario de la semana", "", _md(["Día", "Velas esperadas", "Recibidas", "Cobertura", "Señales tomadas", "Operaciones cerradas"], days), "",
              _section_activity(c, p0, p1), _section_evidence(c), _section_divergence(c, p0, p1), _section_costs(c), _section_sessions(c), _section_gates(c), _section_eta(c), _section_incidents(c, p0, p1)]
    parts += [_section_repro(c, f"python -m ml_trading_pipeline.paper_forward report --weekly --date {week_start}")]
    return "\n".join(parts).rstrip() + "\n"


def final_markdown(c: Ctx) -> str:
    p0 = c.first_bar if c.first_bar is not None else pd.Timestamp(PF.FORWARD_AFTER)
    p1 = (c.data_clock + pd.Timedelta(seconds=1)) if c.data_clock is not None else p0 + pd.Timedelta(days=1)
    parts = _header("Validación forward PAPER: informe de estado (fase 2)", c, "Informe generado desde el ledger con todos los datos forward disponibles. No es un informe de resultados definitivos.")
    parts += ["## 0. Qué se está validando y qué no", "",
              "Se mide, con velas y quotes **posteriores al congelado del registro** y con costes netos, si alguno de los cinco candidatos congelados (reglas H1/H4 y modelos H2 de la investigación) conserva una expectativa "
              "positiva neta fuera de muestra. **No se reentrena ni se cambia ninguna regla, hiperparámetro, coste, variable, calendario ni umbral**; el candidato post hoc sigue marcado. El holdout histórico no se ha leído.", "",
              "Qué NO se hace: no se envían órdenes (el adaptador MT5 solo puede invocar funciones de lectura de una lista blanca que verifican los tests), no existe modo de operación real, no hay compra/venta "
              "automática y no se promete rentabilidad.", ""]
    parts += [_summary(c, p0, p1), _section_coverage(c, p0, p1), _section_activity(c, p0, p1), _section_evidence(c), _section_divergence(c, p0, p1), _section_costs(c), _section_sessions(c), _section_gates(c),
              _section_eta(c), _section_incidents(c, p0, p1)]
    spread_limit = ("- **Spread de la demo ≈ 0:** si la cuenta demo no refleja el spread real, toda observación queda INFORMATIVE_ZERO_SPREAD (no promocionable). La comisión no es observable sin enviar órdenes "
                    "(P12 exige un atestado humano con costes reales).")
    if _attested(c):
        spread_limit = ("- **Cuenta commission-only atestada (adenda 2):** las entradas de spread ≈ 0 del periodo atestado cuentan como válidas porque el titular declara que ese es el coste real de la cuenta "
                        f"({c.cost['total_cost_pips']:.2f} pip en comisión). Es una relajación de la adenda 1 decidida por una persona, no una observación: el PAPER no mide la comisión ni puede detectar que "
                        "la cuenta real amplíe el spread (noticias, rollover) aunque la demo muestre 0.00. Si el coste real supera 1.5 pip en esos momentos, el contrato sería optimista para esas operaciones.")
    parts += ["## 11. Limitaciones conocidas", "",
              spread_limit,
              "- **Quote observado = último tick al consultar** (≈ 2 s tras la apertura de la vela), no necesariamente el primero; mide la ejecución alcanzable por este sistema, no la del mejor tick.",
              "- **Multiplicidad:** son 5 candidatos (uno post hoc) sobre una familia de 1,388 pruebas de investigación (RC p = 1.000, SPA p = 0.957): la corrección DSR/LCB99 es obligatoria.",
              "- **Calendario FX estándar:** los festivos del broker aparecen como huecos; los datos macro (calendario FRED/consenso) no están integrados en las decisiones congeladas.",
              "- **Disponibilidad:** el servicio depende de que el PC, MT5 y la conexión estén activos; un corte reduce la cobertura de quotes (las velas se recuperan del historial del terminal, los quotes no).", "",
              "## 12. Decisión", "",
              "**ABSTAIN se mantiene.** Pasar un candidato a VALIDATED exige cumplir TODAS las puertas P1–P12 con datos forward válidos, una decisión humana explícita y un registro nuevo. "
              "No se bajan umbrales, no se retiran candidatos perdedores y no se buscan variantes nuevas con los resultados forward actuales.", ""]
    parts += [_section_repro(c, "python -m ml_trading_pipeline.paper_forward report --final", 13)]
    return "\n".join(parts).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Escritura
# ---------------------------------------------------------------------------

def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return path
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def write_daily(ledger: PF.Ledger, reg: dict[str, Any], date: str, out_dir: Path | None = None, n_boot: int = 2000) -> Path:
    c = build_context(ledger, reg, pd.Timestamp(date, tz="UTC") + pd.Timedelta(days=1), n_boot)
    return _write((out_dir or REPORT_ROOT) / "daily" / f"{date}.md", daily_markdown(c, date))


def write_weekly(ledger: PF.Ledger, reg: dict[str, Any], week_start: str, out_dir: Path | None = None, n_boot: int = 2000) -> Path:
    c = build_context(ledger, reg, pd.Timestamp(week_start, tz="UTC") + pd.Timedelta(days=7), n_boot)
    return _write((out_dir or REPORT_ROOT) / "weekly" / f"{week_start}.md", weekly_markdown(c, week_start))


def write_final(ledger: PF.Ledger, reg: dict[str, Any], path: Path | None = None, n_boot: int = 2000) -> Path:
    c = build_context(ledger, reg, None, n_boot)
    return _write(path or (REPORT_ROOT / "FINAL_STATUS.md"), final_markdown(c))


def refresh_reports(ledger: PF.Ledger, reg: dict[str, Any], now: Any, out_dir: Path | None = None, n_boot: int = 1000) -> list[str]:
    """Idempotente. Escribe el informe del día en curso (``daily/LATEST.md``), los de los días cerrados que falten o sigan sin sellar y el semanal de la semana cerrada si falta."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    root = out_dir or REPORT_ROOT
    dates = ledger.dates()
    if not dates:
        return []
    written: list[str] = []
    today = now.strftime("%Y-%m-%d")
    c = build_context(ledger, reg, pd.Timestamp(today, tz="UTC") + pd.Timedelta(days=1), n_boot)
    written.append(str(_write(root / "daily" / "LATEST.md", daily_markdown(c, today))))
    sealed = ledger.sealed_dates()
    for d in dates:
        if d >= today:
            continue
        p = root / "daily" / f"{d}.md"
        if p.exists() and d in sealed:
            continue
        written.append(str(write_daily(ledger, reg, d, root, n_boot)))
    ws = week_start_of(today)
    prev = (pd.Timestamp(ws) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if prev >= week_start_of(dates[0]) and not (root / "weekly" / f"{prev}.md").exists():
        written.append(str(write_weekly(ledger, reg, prev, root, n_boot)))
    return written
