# Este archivo: reglas para decidir si un candidato del paper forward puede pasar de nivel.
"""Clases de evidencia forward, puertas de promoción P1-P12 y ritmo hacia 100 operaciones (todo definido en ``paper_protocol``, adenda 1 al registro).

Nada de lo que hay aquí promueve un candidato: ``eligible_for_review`` solo dice que, con los datos forward, las puertas se cumplen y un humano puede abrir la revisión (nuevo
registro, multiplicidad). El estado de los candidatos solo lo cambia una persona.

Las funciones usan ``paper_forward`` (estadísticos, divergencia) importándolo al llamar, porque ``paper_forward.process`` también las llama.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from .advanced_metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from .paper_protocol import (ETA_MIN_DAYS_FOR_OBSERVED_PACE, ETA_MIN_TRADES_FOR_OBSERVED_PACE, EVIDENCE_CLASSES, MIN_REPORT_N, MIN_SESSION_TRADES, N_TIME_BLOCKS,
                             NOTIONAL_RISK_USD, PROMOTION_GATES, RESEARCH_WINDOW_DAYS, ZERO_SPREAD_EPS_PIPS, session_of)

GATE_IDS = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11", "P12")
GATE_TEXT = {
    "P1": "≥ 100 operaciones VALID_FORWARD", "P2": "expectativa neta > 0", "P3": "LCB95 por bloques > 0", "P4": "PF ≥ 1.10", "P5": "≥ 3 de 4 bloques positivos y ninguno > 50 % del R",
    "P6": "positiva sin la mejor sesión", "P7": "×1.5 positiva (≥ 100 operaciones)", "P8": "drawdown ≤ 15 %", "P9": "PSR ≥ 0.95, DSR ≥ 0.90 (5 pruebas) y LCB99 > 0",
    "P10": "paridad: divergencia live aceptada + ledger íntegro", "P11": "sin incidentes que invaliden", "P12": "costes reales atestados (spread y comisión)"}
TF_HOURS = {"H1": 1, "H4": 4}


def _col(t: pd.DataFrame, name: str) -> pd.Series:
    return t[name] if name in t.columns else pd.Series([np.nan] * len(t), index=t.index)


def commission_only_active(cost_context: dict[str, Any] | None) -> bool:
    """Adenda 2: hay un atestado commission-only válido, registrado y vigente (ver ``paper_protocol.cost_context``)."""
    return bool(cost_context and cost_context.get("ok") and cost_context.get("commission_only") and cost_context.get("period_start") and cost_context.get("period_end"))


def attested_period_mask(times: pd.Series, cost_context: dict[str, Any]) -> np.ndarray:
    """Entradas cuya fecha UTC cae en el periodo atestado ``[period_start, period_end]`` (ambos inclusive). Una hora ilegible no queda cubierta."""
    d = pd.to_datetime(times, utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    return ((d >= str(cost_context["period_start"])) & (d <= str(cost_context["period_end"]))).fillna(False).to_numpy(bool)


def _observed_class(t: pd.DataFrame) -> np.ndarray:
    status = _col(t, "obs_status")
    spread = pd.to_numeric(_col(t, "obs_spread_pips"), errors="coerce")
    match = _col(t, "obs_candle_matches_plan").astype(str).str.lower()
    return np.where(status.isna(), "INFORMATIVE_NO_OBSERVED_QUOTE",
                    np.where((status != "FILLED") | (match == "false"), "EXCLUDED_NOT_EXECUTABLE",
                             np.where(spread < ZERO_SPREAD_EPS_PIPS, "INFORMATIVE_ZERO_SPREAD", "VALID_FORWARD")))


def classify_trades(t: pd.DataFrame, cost_context: dict[str, Any] | None = None) -> pd.Series:
    """Clase de evidencia de cada operación de la cadena ×1 (única con ejecución observada). Ver ``paper_protocol.EVIDENCE_CLASS_NOTE``.

    Sin ``cost_context`` es la clase OBSERVADA de la adenda 1 (la que se guarda en el ledger y nunca se reescribe). Con un atestado commission-only vigente (adenda 2), las entradas
    ejecutables con spread ≈ 0 cuya fecha cae en el periodo atestado cuentan como ``VALID_FORWARD`` para promoción; fuera del periodo siguen siendo ``INFORMATIVE_ZERO_SPREAD``."""
    if t is None or len(t) == 0:
        return pd.Series(dtype=object)
    cls = _observed_class(t)
    if commission_only_active(cost_context):
        cls = np.where((cls == "INFORMATIVE_ZERO_SPREAD") & attested_period_mask(_col(t, "entry_time"), cost_context), "VALID_FORWARD", cls)      # type: ignore[arg-type]
    return pd.Series(cls, index=t.index, dtype=object)


def valid_basis(t: pd.DataFrame, cost_context: dict[str, Any] | None = None) -> pd.Series:
    """Por qué una operación es ``VALID_FORWARD``: ``OBSERVED_SPREAD`` (adenda 1: spread observado realista) o ``COMMISSION_ONLY_ATTESTED`` (adenda 2). Vacío si no es válida."""
    if t is None or len(t) == 0:
        return pd.Series(dtype=object)
    observed, effective = _observed_class(t), classify_trades(t, cost_context).to_numpy()
    return pd.Series(np.where(effective != "VALID_FORWARD", "", np.where(observed == "VALID_FORWARD", "OBSERVED_SPREAD", "COMMISSION_ONLY_ATTESTED")), index=t.index, dtype=object)


def class_counts(t1: pd.DataFrame, cost_context: dict[str, Any] | None = None) -> dict[str, int]:
    c = classify_trades(t1, cost_context)
    return {k: int((c == k).sum()) for k in EVIDENCE_CLASSES}


def _blocks(r: np.ndarray) -> tuple[float, float]:
    """``(bloques_positivos, cuota_del_mejor_bloque)`` con ``N_TIME_BLOCKS`` bloques cronológicos de igual tamaño; NaN si hay menos de 8 operaciones."""
    if r.size < 8:
        return float("nan"), float("nan")
    parts = np.array_split(r, N_TIME_BLOCKS)
    sums = np.array([p.sum() for p in parts])
    total = float(sums.sum())
    return float(sum(1 for p in parts if p.mean() > 0)), (float(sums.max() / total) if total > 0 else float("nan"))


def _session_check(valid: pd.DataFrame) -> tuple[bool | None, dict[str, Any]]:
    """P6: sin la mejor sesión la expectativa debe seguir siendo > 0. ``None`` = no aplicable (menos de 2 sesiones con ≥ ``MIN_SESSION_TRADES`` operaciones)."""
    if valid.empty:
        return None, {}
    hours = pd.to_datetime(valid["entry_time"], utc=True, errors="coerce").dt.hour
    sess = hours.map(session_of)
    r = valid["r_net"].to_numpy(float)
    table = {s: {"n": int((sess == s).sum()), "sum_r": float(r[(sess == s).to_numpy()].sum()), "mean_r": float(r[(sess == s).to_numpy()].mean())} for s in sorted(sess.unique())}
    eligible = {s: v for s, v in table.items() if v["n"] >= MIN_SESSION_TRADES}
    if len(eligible) < 2:
        return None, table
    best = max(eligible, key=lambda s: eligible[s]["sum_r"])
    rest = r[(sess != best).to_numpy()]
    return (bool(rest.size > 0 and rest.mean() > PROMOTION_GATES["P6_leave_best_session_out_mean_r_gt"]), table)


def sessions_table(t1: pd.DataFrame) -> pd.DataFrame:
    """Resultado por sesión (hora UTC de entrada) de las operaciones indicadas; las celdas con n < 10 solo informan el recuento."""
    cols = ["session", "n", "mean_r", "pf", "win"]
    if t1 is None or len(t1) == 0:
        return pd.DataFrame(columns=cols)
    s = pd.to_datetime(t1["entry_time"], utc=True, errors="coerce").dt.hour.map(session_of)
    rows = []
    for name in ("ASIA", "LONDON", "NEWYORK", "LATE"):
        r = t1.loc[s == name, "r_net"].to_numpy(float)
        if not r.size:
            continue
        gain, loss = r[r > 0].sum(), -r[r < 0].sum()
        rows.append({"session": name, "n": int(r.size), "mean_r": float(r.mean()) if r.size >= 10 else float("nan"), "pf": float(gain / loss) if (r.size >= 10 and loss > 0) else float("nan"),
                     "win": float((r > 0).mean()) if r.size >= 10 else float("nan")})
    return pd.DataFrame(rows, columns=cols)


def promotion_table(candidates: list[dict[str, Any]], trades: pd.DataFrame, audit: pd.DataFrame, *, ledger_ok: bool = True, replay_mismatches: int = 0, invalidating: int = 0,
                    attestation: tuple[bool, str] = (False, "sin atestado de costes"), addendum_ok: bool = True, n_boot: int = 2000,
                    cost_context: dict[str, Any] | None = None) -> pd.DataFrame:
    """Puertas P1-P12 por candidato, con datos forward de la clase ``VALID_FORWARD``. Tri-estado: ``True`` / ``False`` / ``None`` (no aplicable o no evaluable).

    ``cost_context`` (``paper_protocol.cost_context``): si se pasa, fija P12 y, con un atestado commission-only vigente (adenda 2), qué entradas de spread ≈ 0 cuentan como válidas.
    Las estadísticas de las puertas usan siempre ``r_net`` al coste del contrato."""
    from . import paper_forward as PF

    G = PROMOTION_GATES
    if cost_context is not None:
        attestation = (bool(cost_context.get("ok")), str(cost_context.get("detail", "")))
    per: dict[str, dict[str, Any]] = {}
    for c in candidates:
        t = trades[trades["candidate_id"] == c["id"]] if len(trades) else trades
        t1 = t[t["cost_mult"] == 1.0].sort_values("exit_time") if len(t) else t
        cls = classify_trades(t1, cost_context)
        valid = t1[cls == "VALID_FORWARD"] if len(t1) else t1
        a = audit[audit["candidate_id"] == c["id"]] if len(audit) and "candidate_id" in audit.columns else audit
        x15 = t[t["cost_mult"] == 1.5]["r_net"].to_numpy(float) if len(t) else np.empty(0)
        per[c["id"]] = {"t1": t1, "valid": valid, "r": valid["r_net"].to_numpy(float) if len(valid) else np.empty(0), "audit": a, "x15": x15, "cls": class_counts(t1, cost_context),
                        "by_attestation": int((valid_basis(t1, cost_context) == "COMMISSION_ONLY_ATTESTED").sum()) if len(t1) else 0}
    srs = [float(v["r"].mean() / v["r"].std(ddof=1)) for v in per.values() if v["r"].size >= 10 and v["r"].std(ddof=1) > 0]
    trials_sr_std = float(np.std(srs, ddof=1)) if len(srs) >= 2 else float("nan")
    rows = []
    for c in candidates:
        v = per[c["id"]]
        r, n = v["r"], int(v["r"].size)
        st = PF.r_stats(r, n_boot) if n >= 10 else PF.r_stats(np.empty(0), n_boot)
        pos_blocks, best_share = _blocks(r)
        p6, sess = _session_check(v["valid"]) if n else (None, {})
        psr = probabilistic_sharpe_ratio(r, 0.0) if n >= 10 else float("nan")
        dsr = deflated_sharpe_ratio(r, int(G["P9_n_trials"]), trials_sr_std) if (n >= 10 and np.isfinite(trials_sr_std)) else float("nan")
        dv = PF.divergence(v["t1"], v["audit"], n_boot, cost_context)
        gates: dict[str, bool | None] = {
            "P1": n >= G["P1_min_valid_trades"],
            "P2": bool(n > 0 and r.mean() > G["P2_mean_r_gt"]),
            "P3": bool(np.isfinite(st["lcb95"]) and st["lcb95"] > G["P3_lcb95_gt"]),
            "P4": bool(np.isfinite(st["pf"]) and st["pf"] >= G["P4_min_profit_factor"]),
            "P5": bool(np.isfinite(pos_blocks) and pos_blocks >= G["P5_min_positive_blocks"] and np.isfinite(best_share) and best_share <= G["P5_max_best_block_share"]),
            "P6": p6,
            "P7": bool(v["x15"].size >= G["P7_x1_5_min_trades"] and v["x15"].mean() > G["P7_x1_5_mean_r_gt"]),
            "P8": bool(np.isfinite(st["max_dd"]) and abs(st["max_dd"]) <= G["P8_max_drawdown_abs"]),
            "P9": bool(np.isfinite(psr) and psr >= G["P9_min_psr"] and np.isfinite(dsr) and dsr >= G["P9_min_dsr"] and np.isfinite(st["lcb99"]) and st["lcb99"] > G["P9_lcb99_gt"]),
            "P10": bool(dv["divergence_ok"] is True and ledger_ok and replay_mismatches == 0),
            "P11": bool(invalidating <= G["P11_max_invalidating_incidents"]),
            "P12": bool(attestation[0]),
        }
        why = {"P1": f"n_valid={n}<{G['P1_min_valid_trades']}", "P6": "no aplicable" if p6 is None else "sin la mejor sesión la expectativa ≤ 0", "P10": str(dv.get("reason") or "divergencia no aceptada"),
               "P12": attestation[1]}
        failed = [g for g in GATE_IDS if gates[g] is False or (gates[g] is None and g != "P6")]
        blockers = "; ".join(f"{g}: {why.get(g, GATE_TEXT[g])}" for g in failed)
        if not addendum_ok:
            blockers = ("ADENDA: protocolo sin adenda válida; " + blockers).strip("; ")
        applicable = all(gates[g] is True for g in GATE_IDS if g != "P6") and gates["P6"] is not False
        rows.append({"candidate_id": c["id"], "post_hoc": bool(c.get("post_hoc")), **{f"n_{k.lower()}": v["cls"][k] for k in EVIDENCE_CLASSES}, "n_valid": n, "n_valid_by_commission_only_attestation": v["by_attestation"],
                     "valid_mean_r": st["mean_r"], "valid_lcb95": st["lcb95"], "valid_lcb99": st["lcb99"], "valid_pf": st["pf"], "valid_max_dd": st["max_dd"], "blocks_positive": pos_blocks, "best_block_share": best_share,
                     "psr": psr, "dsr": dsr, "trials_sr_std": trials_sr_std, "x1_5_n": int(v["x15"].size), "x1_5_mean_r": float(v["x15"].mean()) if v["x15"].size else float("nan"),
                     "sessions": sess, **gates, "gates_passed": int(sum(1 for g in GATE_IDS if gates[g] is True)), "promotion_blockers": blockers, "eligible_for_review": bool(applicable and addendum_ok),
                     "review_note": "POST HOC: elegida tras ver la confirmación de investigación; mantener marcada y exigir revisión humana" if c.get("post_hoc") else "",
                     "cost_observation": dv.get("cost_observation", "NONE")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Presentación: sin resultados con muestras pequeñas
# ---------------------------------------------------------------------------

ESTIMATE_COLUMNS = ("mean_r", "lcb95", "ucb95", "lcb99", "pf", "win", "max_dd", "blocks_positive", "mean_r_x1_5", "mean_r_x2")


def withhold_small_samples(ev: pd.DataFrame, min_n: int = MIN_REPORT_N) -> pd.DataFrame:
    """Copia para publicar: con ``n < min_n`` las estimaciones (media, IC, PF...) se dejan vacías y se marca ``estimates_withheld``. Los recuentos se conservan."""
    out = ev.copy()
    small = out["n"] < min_n
    for col in ESTIMATE_COLUMNS:
        if col in out.columns:
            out.loc[small, col] = np.nan
    out["estimates_withheld"] = small.to_numpy()
    return out


# ---------------------------------------------------------------------------
# Ritmo hacia 100 operaciones
# ---------------------------------------------------------------------------

def research_rate_per_day(candidate: dict[str, Any]) -> float:
    """Operaciones por día natural de la ventana de confirmación de investigación (referencia, no evidencia)."""
    n = (candidate.get("research_stats") or {}).get("conf_n")
    return float(n) / RESEARCH_WINDOW_DAYS if n else float("nan")


def eta_to_target(n_now: int, target: int, days_post_warmup: float, research_rate: float, warmup_remaining_days: float) -> dict[str, Any]:
    """Plazo hasta ``target`` operaciones. Con ≥ 30 días tras el calentamiento y ≥ 10 operaciones se usa el ritmo observado; si no, el de investigación (etiquetado).
    ``pace_modified``: ``True`` si el ritmo de investigación queda fuera del intervalo de Poisson del 80 % del observado (el ritmo real cambia la estimación)."""
    n_now = int(n_now)
    out: dict[str, Any] = {"n": n_now, "target": int(target), "days_post_warmup": float(days_post_warmup), "rate_obs_per_day": float("nan"), "rate_lo80": float("nan"), "rate_hi80": float("nan"),
                           "rate_research_per_day": float(research_rate), "rate_used_per_day": float("nan"), "pace_source": "research", "pace_modified": None, "eta_days": float("nan"),
                           "warmup_remaining_days": float(warmup_remaining_days)}
    if days_post_warmup > 0:
        d = float(days_post_warmup)
        out["rate_obs_per_day"] = n_now / d
        out["rate_lo80"] = float(sps.chi2.ppf(0.10, 2 * n_now) / 2.0 / d) if n_now > 0 else 0.0
        out["rate_hi80"] = float(sps.chi2.ppf(0.90, 2 * (n_now + 1)) / 2.0 / d)
    observed_ok = days_post_warmup >= ETA_MIN_DAYS_FOR_OBSERVED_PACE and n_now >= ETA_MIN_TRADES_FOR_OBSERVED_PACE
    if observed_ok:
        out["pace_source"] = "observed"
        out["rate_used_per_day"] = out["rate_obs_per_day"]
        out["pace_modified"] = bool(np.isfinite(research_rate) and not (out["rate_lo80"] <= research_rate <= out["rate_hi80"]))
    else:
        out["rate_used_per_day"] = research_rate
    remaining = max(0, int(target) - n_now)
    rate = out["rate_used_per_day"]
    out["eta_days"] = float(max(0.0, warmup_remaining_days) + (remaining / rate if rate and np.isfinite(rate) and rate > 0 else float("inf"))) if remaining else float(max(0.0, warmup_remaining_days))
    return out


def pace_explanation(e: dict[str, Any]) -> str:
    if e["pace_source"] == "research":
        return (f"ritmo observado aún no concluyente (< {ETA_MIN_DAYS_FOR_OBSERVED_PACE} días tras el calentamiento o < {ETA_MIN_TRADES_FOR_OBSERVED_PACE} operaciones): "
                f"el plazo usa el ritmo de investigación ({e['rate_research_per_day'] * 365.25:.0f} operaciones/año)")
    word = "cambia" if e["pace_modified"] else "no cambia"
    return (f"ritmo observado {e['rate_obs_per_day'] * 365.25:.0f}/año (IC80 {e['rate_lo80'] * 365.25:.0f}-{e['rate_hi80'] * 365.25:.0f}) frente a {e['rate_research_per_day'] * 365.25:.0f}/año en investigación: "
            f"el ritmo real {word} la estimación")


def eta_table(candidates: list[dict[str, Any]], counts: dict[str, dict[str, int]], warm: dict[str, dict[str, Any]], htf_bars: pd.DataFrame, data_clock: pd.Timestamp | None,
              target: int = PROMOTION_GATES["P1_min_valid_trades"]) -> pd.DataFrame:
    """Una fila por candidato con el plazo hasta ``target`` operaciones de contrato (``n_total``) y VALID_FORWARD (``n_valid``)."""
    rows = []
    for c in candidates:
        tf = c["tf"]
        w = warm.get(tf, {})
        remaining_bars = int(w.get("remaining", 0) or 0)
        warm_now = bool(w.get("warm_now"))
        rem_days = remaining_bars * TF_HOURS.get(tf, 1) / 24.0 * 7.0 / 5.0
        days_post = 0.0
        if warm_now and data_clock is not None and len(htf_bars):
            h = htf_bars[(htf_bars["tf"] == tf) & (htf_bars["warm"] == True)]            # noqa: E712
            if len(h):
                days_post = max(0.0, (pd.Timestamp(data_clock) - pd.Timestamp(h["bar_close"].iloc[0])) / pd.Timedelta(days=1))
        cnt = counts.get(c["id"], {"n_total": 0, "n_valid": 0})
        rr = research_rate_per_day(c)
        for key in ("n_total", "n_valid"):
            e = eta_to_target(int(cnt.get(key, 0)), target, days_post, rr, rem_days)
            eta_date = (pd.Timestamp(data_clock) + pd.Timedelta(days=e["eta_days"])).strftime("%Y-%m-%d") if (data_clock is not None and np.isfinite(e["eta_days"])) else None
            rows.append({"candidate_id": c["id"], "basis": key, **e, "eta_date": eta_date, "explanation": pace_explanation(e)})
    return pd.DataFrame(rows)


def notional_pnl_usd(r_net: np.ndarray | pd.Series) -> np.ndarray:
    return np.asarray(r_net, dtype=float) * NOTIONAL_RISK_USD
