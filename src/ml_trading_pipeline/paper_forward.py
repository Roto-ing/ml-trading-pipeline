# Este archivo: paper forward: registro congelado de candidatos y libro (ledger) sellado por fecha.
"""Paper forward (SIN órdenes reales): registro congelado de candidatos, ledger inmutable por fecha, ingestión de velas/quotes y evidencia forward.

Qué es evidencia independiente: solo las velas M15 de fechas POSTERIORES al 2026-11-06 (apertura > ``FORWARD_AFTER`` = 2026-11-06 23:45 UTC; la última vela del historial exportado
abre a las 21:30 y la de las 21:45 de ese viernes, no exportada, también se descarta por pertenecer a esa fecha). El historial de
desarrollo y el holdout (``HOLDOUT_LOOKS_BEFORE = 1``) NO se leen aquí: ``process`` y ``run`` solo usan el registro congelado y las velas/quotes del ledger (el calentamiento
de variables usa solo velas forward: ≈ 113 barras HTF contiguas, ver ``forward_engine.warmup_bars``).

Diseño (entradas crudas append-only; derivados reproducibles; sellos con hash encadenado):

* ``REGISTRY.json``: candidatos congelados (reglas, barreras, puertas, modelos H2 con parámetros y umbral), hash del preregistro, hashes del código de decisión y política de
  estado. Se escribe una sola vez; cualquier cambio posterior de código de decisión se detecta (``code_drift``) y el procesado se niega.
* ``<fecha UTC>/``: ``bars_m15.csv`` y ``quotes.csv`` (crudos, append-only) y ``htf_bars.csv``, ``signals.csv``, ``execution_audit.csv``, ``trades.csv`` (derivados: función pura de
  crudos + registro). Cada evento va a la partición de su propia hora de evento (nunca modifica una fecha anterior).
* ``SEALS.jsonl``: al pasar ``SEAL_LAG_DAYS`` + 1 días se sella la partición (SHA-256 de cada archivo + hash del sello anterior). ``verify`` detecta cualquier modificación,
  archivo añadido o eliminado, y que un derivado sellado ya no coincida con su re-cálculo.
* Estado: todos los candidatos son ``RESEARCH_ONLY`` (señales y operaciones hipotéticas, jamás posiciones ni órdenes); el estado global es ``ABSTAIN``. La evidencia forward informa,
  pero nunca promueve: pasar a ``VALIDATED`` exige decisión humana y un registro nuevo.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import stat
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import forward_engine as FE
from . import htf_research as H
from .alpha_data import PROJECT_ROOT, Barrier, compute_outcomes, load_market
from .execution_monitor import observed_vs_assumed
from .execution_parity_audit import dev_market
from .multiple_testing import block_bootstrap_ci
from .paper_protocol import (ASSUMED_COSTS, EVIDENCE_CLASSES, INVALIDATING_EVENTS, MIN_REPORT_N, NOTIONAL_RISK_USD, PROMOTION_GATES, ZERO_SPREAD_EPS_PIPS, ZERO_SPREAD_MAX_SHARE, addendum_2_drift,
                             addendum_drift, cost_context, fx_market_open, load_addendum, load_addendum_2, load_cost_attestation, verify_attestation_log, write_addendum)
from .pending_orders import ExecutionTolerance
from .strategy_state import ABSTAIN, RESEARCH_ONLY, may_open_positions
from .strategy_validation import max_drawdown_from_pnl, profit_factor

SCHEMA = "paper-forward-registry-v1"
FORWARD_AFTER = pd.Timestamp("2026-11-06 23:45", tz="UTC")     # última apertura M15 posible del 2026-11-06: solo cuentan velas de fechas POSTERIORES (lectura literal de "posteriores a 2026-11-06")
ROOT = PROJECT_ROOT / "reports" / "paper_forward"
SEAL_LAG_DAYS = 1                                              # una partición se sella cuando han pasado más de 1 día completo desde su fecha
MIN_TRADES = 100                                               # evidencia inicial: ≥ 100 operaciones forward por candidato
MIN_OBSERVED_ORDERS = 20                                       # mínimo de órdenes con quotes para evaluar la divergencia live
DIVERGENCE_PROTOCOL = {"min_coverage": 0.80, "min_fill_rate": 0.90, "min_delta_r_lcb": -0.05, "max_candle_mismatches": 0}
RAW_TABLES = ("bars_m15", "quotes")
DERIVED_TABLES = ("htf_bars", "signals", "execution_audit", "trades")
EVENT_TIME = {"htf_bars": "bar_close", "signals": "decision_time", "execution_audit": "expected_entry_time", "trades": "exit_time"}
SORT_KEYS = {"htf_bars": ["bar_close", "tf"], "signals": ["decision_time", "candidate_id"], "execution_audit": ["expected_entry_time", "order_id", "stage"], "trades": ["exit_time", "trade_id"]}
CODE_FILES = ("forward_engine.py", "htf_research.py", "alpha_data.py", "alpha_features.py", "execution.py", "labeling.py", "pending_orders.py")
BARS_COLUMNS = ["time", "open", "high", "low", "close", "volume", "source", "capture_mode", "ingested_utc"]
QUOTE_COLUMNS = ["time", "bid", "ask", "source", "ingested_utc"]
STATE_POLICY = ("RESEARCH_ONLY: genera señales y operaciones hipotéticas para acumular evidencia; no abre posiciones, no envía órdenes ni habilita --mode real. Promover un candidato a VALIDATED "
                "exige una decisión humana explícita, un registro nuevo y revisar la multiplicidad (5 candidatos).")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def jsonable(o: Any) -> Any:
    """Tipos de numpy/pandas → JSON estricto (NaN/inf → null, bool de numpy → bool; ``H._jsonable`` convertiría ``np.bool_`` en texto)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if o is pd.NaT:
        return None
    return o


def canonical(obj: Any) -> str:
    return json.dumps(jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def day_of(ts: Any) -> str:
    return utc(ts).strftime("%Y-%m-%d")


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Registro congelado
# ---------------------------------------------------------------------------

def code_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    out = {f: sha256_bytes((base / f).read_bytes()) for f in CODE_FILES}
    from .alpha_features import atr_series
    from .features import FeatureEngineer

    out["features.FeatureEngineer.atr"] = sha256_text(inspect.getsource(FeatureEngineer.atr))
    out["alpha_features.atr_series"] = sha256_text(inspect.getsource(atr_series))
    return out


def code_drift(registry: dict[str, Any]) -> list[str]:
    now = code_hashes()
    return sorted(k for k, v in registry["code"].items() if now.get(k) != v)


def _rule_parts(vid: str) -> tuple[str, str, Barrier, float]:
    tf, rule, bkey, g = vid.split("|")
    barrier = next(b for b in H.BARRIERS if b.key == bkey)
    return tf, rule, barrier, float(g[1:])


def _barrier_dict(b: Barrier) -> dict[str, float]:
    return {"horizon": int(b.horizon), "tp": float(b.tp), "sl": float(b.sl)}


def _check_rule_against_research(m15: Any, vid: str, results_row: pd.Series) -> dict[str, Any]:
    """Recalcula la variante con el código ACTUAL y exige que coincida con la fila guardada de la corrida de investigación: si no, el registro no se congela."""
    tf, rule, barrier, gate = _rule_parts(vid)
    mt = H.build_htf_market(m15, tf)
    w = H.make_windows(m15, mt)
    o = compute_outcomes(mt, barrier, H.MULTS)
    v = H.Variant(tf, rule, barrier, gate)
    sig, _ = H.make_signal(mt, v, w.disc[1])
    row, _, _, _ = H.evaluate_variant(mt, w, o, v, sig)
    for k in ("disc_n", "conf_n"):
        if int(row[k]) != int(results_row[k]):
            raise RuntimeError(f"{vid}: {k} recalculado {row[k]} ≠ guardado {results_row[k]}")
    for k in ("disc_mean_r", "conf_mean_r"):
        if not np.isclose(float(row[k]), float(results_row[k]), rtol=1e-9, atol=1e-12):
            raise RuntimeError(f"{vid}: {k} recalculado {row[k]} ≠ guardado {results_row[k]}")
    return {k: (None if not np.isfinite(results_row[k]) else float(results_row[k])) for k in ("disc_n", "disc_mean_r", "conf_n", "conf_mean_r", "conf_ci_lo", "conf_mean_r_x1_5")}


def _rule_candidate(m15: Any, results: pd.DataFrame, vid: str, role: str, why: str, post_hoc: bool) -> dict[str, Any]:
    tf, rule, barrier, gate = _rule_parts(vid)
    stats = _check_rule_against_research(m15, vid, results[results["variant"] == vid].iloc[0])
    return {"id": vid, "kind": "rule", "tf": tf, "rule": rule, "barrier": _barrier_dict(barrier), "gate": gate, "role": role, "post_hoc": post_hoc, "selection": why, "state": RESEARCH_ONLY,
            "research_stats": {**stats, "note": "la confirmación de investigación NO es evidencia independiente"}}


def _h2_candidate(m15: Any, h2_summary: pd.Series, h2_thresholds: pd.DataFrame) -> dict[str, Any]:
    tf, h, th = str(h2_summary["tf"]), int(h2_summary["horizon"]), float(h2_summary["frozen_threshold"])
    mt = H.build_htf_market(m15, tf)
    w = H.make_windows(m15, mt)
    model = FE.fit_h2(mt, w, h)
    sig = FE.batch_h2_signal(mt, model, h, th)
    o = compute_outcomes(mt, H.h2_barrier(h), H.MULTS)
    from .hypotheses import run_signal

    rows, r = run_signal(H.outcomes_with_gate(o, mt, H.VOL_GATES[0]), sig, w.conf[0], w.conf[1], 1.0)
    saved = h2_thresholds[(h2_thresholds["variant"] == h2_summary["variant"]) & np.isclose(h2_thresholds["threshold"], th) & h2_thresholds["is_decision"]].iloc[0]
    if int(saved["conf_n"]) != int(r.size) or not np.isclose(float(saved["conf_mean_r"]), float(r.mean()), rtol=1e-9, atol=1e-12):
        raise RuntimeError(f"{h2_summary['variant']}: el modelo reajustado no reproduce la corrida guardada (n {r.size} vs {saved['conf_n']})")
    model["research_conf_n"], model["research_conf_mean_r"] = int(r.size), float(r.mean())
    return {"id": str(h2_summary["variant"]), "kind": "h2", "tf": tf, "horizon": h, "barrier": _barrier_dict(H.h2_barrier(h)), "gate": float(H.VOL_GATES[0]), "threshold": th, "model": model,
            "role": "h2_accepted_in_validation", "post_hoc": False, "state": RESEARCH_ONLY,
            "selection": "umbral aceptado SOLO con validation (pre-registro H2); modelo ajustado con el 70 % inicial del descubrimiento y congelado",
            "research_stats": {"conf_n": int(r.size), "conf_mean_r": float(r.mean()), "note": "la confirmación de investigación NO es evidencia independiente"}}


def build_registry(htf_dir: Path | None = None) -> dict[str, Any]:
    ptr = PROJECT_ROOT / "reports" / "HTF_LATEST.json"
    run_dir = Path(htf_dir) if htf_dir else Path(json.loads(ptr.read_text(encoding="utf-8"))["path"])
    results = pd.read_csv(run_dir / "results.csv")
    h2s = pd.read_csv(run_dir / "h2_summary.csv")
    h2t = pd.read_csv(run_dir / "h2_thresholds.csv")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    lock = H.check_lock()
    m15 = dev_market(load_market())                       # SOLO desarrollo (holdout recortado), únicamente para congelar y comprobar la reproducción
    cands: list[dict[str, Any]] = []
    for tf, pick in sorted(summary["selected_by_discovery"].items()):
        cands.append(_rule_candidate(m15, results, pick["variant"], "discovery_pick", f"regla pre-registrada: máximo de expectativa neta en descubrimiento entre variantes {tf} con ≥ {H.MIN_SELECT_TRADES} operaciones", False))
    have = {c["id"] for c in cands}
    for vid in results[(results["conf_n"] >= H.MIN_CONF_TRADES) & (results["conf_ci_lo"] > 0)]["variant"]:
        if vid not in have:
            cands.append(_rule_candidate(m15, results, vid, "post_hoc_confirmation_lcb_positive", "POST HOC: único LCB95 > 0 de la confirmación entre variantes con ≥ 100 operaciones; se congela para medirlo con datos nuevos (no se promueve)", True))
    for _, r in h2s[h2s["val_accepted"] == True].iterrows():            # noqa: E712
        cands.append(_h2_candidate(m15, r, h2t))
    reg: dict[str, Any] = {
        "schema": SCHEMA, "engine_version": FE.ENGINE_VERSION, "frozen_utc": pd.Timestamp.now(tz="UTC").isoformat(), "forward_after": FORWARD_AFTER.isoformat(),
        "preregistration": {"version": H.VERSION, "grid_hash": lock["grid_hash"], "doc_sha256_at_freeze": H.file_sha256(H.DOC_PATH), "lock_module_sha256": lock.get("module_sha256_at_lock"),
                            "htf_run_id": run_dir.name, "htf_artifacts_sha256": {f: sha256_bytes((run_dir / f).read_bytes()) for f in ("results.csv", "controls.csv", "h2_summary.csv", "h2_thresholds.csv", "conf_trades.csv")}},
        "code": code_hashes(), "data_fingerprint": {"m15_dev_last_bar": str(m15.index[-1]), "m15_dev_rows": int(m15.n), "raw_manifest_hashes": m15.data_hashes},
        "costs": {"spread_pips": 0.8, "round_trip_commission_usd_per_lot": 7.0, "slippage_pips": 0.0, "stress": list(FE.COST_MULTS), "note": "el coste no se ha cambiado para que ninguna variante pase"},
        "tolerance": {"max_delay_seconds": ExecutionTolerance().max_delay_seconds, "max_mid_deviation_pips": ExecutionTolerance().max_mid_deviation_pips, "max_spread_pips": ExecutionTolerance().max_spread_pips},
        "evidence_protocol": {"min_trades": MIN_TRADES, "ci": "bootstrap por bloques (media de bloque 10 operaciones, 2000 remuestreos, semilla 7)", "divergence": DIVERGENCE_PROTOCOL, "n_candidates": len(cands),
                              "multiplicity": "con varios candidatos se reporta también el LCB al 99 % (Bonferroni aproximado); ningún resultado forward activa nada de forma automática"},
        "warmup": {"policy": "forward_only (no se lee ni una barra de desarrollo/holdout para calentar variables)", "bars": {tf: FE.warmup_bars(tf) for tf in H.TFS}},
        "state_policy": STATE_POLICY, "global_state": ABSTAIN, "candidates": cands,
    }
    reg["registry_sha256"] = sha256_text(canonical({k: v for k, v in reg.items() if k != "registry_sha256"}))
    return reg


def load_registry(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "REGISTRY.json"
    if not p.exists():
        raise FileNotFoundError(f"No existe el registro congelado {p}: ejecute `python -m ml_trading_pipeline.paper_forward freeze` antes de procesar.")
    reg = json.loads(p.read_text(encoding="utf-8"))
    if sha256_text(canonical({k: v for k, v in reg.items() if k != "registry_sha256"})) != reg.get("registry_sha256"):
        raise RuntimeError("REGISTRY.json fue modificado después de congelarse (el hash no coincide).")
    return reg


def freeze(path: Path | None = None, htf_dir: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "REGISTRY.json"
    if p.exists():
        reg = load_registry(p)
        print(f"El registro ya está congelado ({reg['frozen_utc']}, sha256 {reg['registry_sha256'][:16]}); no se sobrescribe.", flush=True)
        return reg
    reg = build_registry(htf_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8") as fh:               # 'x': falla si apareció otro registro entre medias
        fh.write(json.dumps(jsonable(reg), indent=1, ensure_ascii=False))
    return reg


# ---------------------------------------------------------------------------
# Ledger por fecha con sellos encadenados
# ---------------------------------------------------------------------------

class Ledger:
    def __init__(self, root: Path | str = ROOT) -> None:
        self.root = Path(root)

    # -- estructura -------------------------------------------------------
    @property
    def seals_path(self) -> Path:
        return self.root / "SEALS.jsonl"

    @property
    def anomalies_path(self) -> Path:
        return self.root / "ANOMALIES.jsonl"

    def dates(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and len(p.name) == 10 and p.name[4] == "-" and p.name[7] == "-")

    def path(self, date: str, table: str) -> Path:
        return self.root / date / f"{table}.csv"

    def seals(self) -> list[dict[str, Any]]:
        if not self.seals_path.exists():
            return []
        return [json.loads(x) for x in self.seals_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def sealed_dates(self) -> set[str]:
        return {s["date"] for s in self.seals()}

    def anomaly(self, kind: str, detail: str, now: Any = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.anomalies_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time_utc": utc(now if now is not None else pd.Timestamp.now(tz="UTC")).isoformat(), "kind": kind, "detail": detail}, ensure_ascii=False) + "\n")

    def anomalies(self) -> list[dict[str, Any]]:
        """Anomalías registradas. Una línea ilegible (escritura interrumpida, edición manual) no rompe la lectura: se devuelve como ``LEDGER_CORRUPT``, que invalida la evidencia."""
        if not self.anomalies_path.exists():
            return []
        out: list[dict[str, Any]] = []
        last_time = "1970-01-01T00:00:00+00:00"
        for x in self.anomalies_path.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            try:
                rec = json.loads(x)
                if not isinstance(rec, dict) or "kind" not in rec:
                    raise ValueError("no es una anomalía")
                last_time = str(rec.get("time_utc", last_time))
                out.append(rec)
            except ValueError:
                out.append({"time_utc": last_time, "kind": "LEDGER_CORRUPT", "detail": "línea ilegible en ANOMALIES.jsonl"})
        return out

    # -- lectura ------------------------------------------------------------
    def read(self, table: str) -> pd.DataFrame:
        frames = [pd.read_csv(self.path(d, table)) for d in self.dates() if self.path(d, table).exists()]
        frames = [f for f in frames if len(f)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def bars(self) -> pd.DataFrame:
        df = self.read("bars_m15")
        if df.empty:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC"))
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").drop_duplicates("time", keep="first").set_index("time")
        return df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})[["Open", "High", "Low", "Close", "Volume"]].astype(float)

    def quotes(self) -> pd.DataFrame:
        df = self.read("quotes")
        if df.empty:
            return pd.DataFrame(columns=["time", "bid", "ask"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df.sort_values("time").drop_duplicates(["time", "bid", "ask"]).reset_index(drop=True)[["time", "bid", "ask"]]

    # -- escritura ----------------------------------------------------------
    def _write(self, date: str, table: str, df: pd.DataFrame) -> None:
        p = self.path(date, table)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(_csv_bytes(df))
        tmp.replace(p)

    def append_raw(self, table: str, df: pd.DataFrame, time_col: str = "time") -> tuple[int, int]:
        """Añade filas crudas a la partición de su propia hora. Devuelve ``(escritas, rechazadas_por_partición_sellada)``."""
        if df.empty:
            return 0, 0
        sealed = self.sealed_dates()
        written = rejected = 0
        days = pd.to_datetime(df[time_col], utc=True).dt.strftime("%Y-%m-%d")
        for d, g in df.groupby(days):
            if d in sealed:
                rejected += len(g)
                continue
            p = self.path(d, table)
            old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=g.columns)
            new = pd.concat([old, g], ignore_index=True) if len(old) else g.copy()
            self._write(d, table, new.sort_values(time_col, kind="stable").reset_index(drop=True))
            written += len(g)
        return written, rejected

    def sync_derived(self, table: str, df: pd.DataFrame, now: Any = None) -> dict[str, int]:
        """Escribe el derivado re-calculado en la partición de cada evento. Fechas selladas: solo se COMPARA (un cambio se registra como anomalía y no se escribe)."""
        counts = {"written": 0, "unchanged": 0, "sealed_mismatch": 0, "removed": 0}
        sealed = self.sealed_dates()
        tcol = EVENT_TIME[table]
        if len(df):
            df = df.sort_values(SORT_KEYS[table], kind="stable").reset_index(drop=True)
            days = pd.to_datetime(df[tcol], utc=True).dt.strftime("%Y-%m-%d")
            groups = {d: g.reset_index(drop=True) for d, g in df.groupby(days)}
        else:
            groups = {}
        for d, g in groups.items():
            data = _csv_bytes(g)
            p = self.path(d, table)
            if d in sealed:
                if not p.exists() or p.read_bytes() != data:
                    counts["sealed_mismatch"] += 1
                    self.anomaly("replay_mismatch_sealed", f"{d}/{table}: el re-cálculo difiere de la partición sellada", now)
                else:
                    counts["unchanged"] += 1
                continue
            if p.exists() and p.read_bytes() == data:
                counts["unchanged"] += 1
                continue
            self._write(d, table, g)
            counts["written"] += 1
        for d in self.dates():                              # partición sin sellar cuyo derivado ya no existe en el re-cálculo
            p = self.path(d, table)
            if p.exists() and d not in groups:
                if d in sealed:
                    counts["sealed_mismatch"] += 1
                    self.anomaly("replay_mismatch_sealed", f"{d}/{table}: el re-cálculo ya no produce filas", now)
                else:
                    p.unlink()
                    counts["removed"] += 1
        return counts

    # -- sellos -------------------------------------------------------------
    @staticmethod
    def seal_hash(date: str, files: dict[str, str], prev: str) -> str:
        return sha256_text(canonical({"date": date, "files": files, "prev": prev}))

    def seal_due(self, clock: Any) -> list[str]:
        """Sella en orden las particiones con ``fecha + 1 + SEAL_LAG_DAYS ≤ día del reloj de datos``."""
        clock_day = pd.Timestamp(day_of(clock))
        sealed = self.sealed_dates()
        seals = self.seals()
        prev = seals[-1]["seal_sha256"] if seals else "GENESIS"
        done: list[str] = []
        for d in self.dates():
            if d in sealed:
                continue
            if pd.Timestamp(d) + pd.Timedelta(days=1 + SEAL_LAG_DAYS) > clock_day:
                break
            files = {p.name: sha256_bytes(p.read_bytes()) for p in sorted((self.root / d).glob("*.csv"))}
            entry = {"date": d, "files": files, "prev": prev, "sealed_utc": pd.Timestamp.now(tz="UTC").isoformat()}
            entry["seal_sha256"] = self.seal_hash(d, files, prev)
            with open(self.seals_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            for p in sorted((self.root / d).glob("*.csv")):
                os.chmod(p, stat.S_IREAD)                    # solo lectura (barrera contra ediciones accidentales; la protección real es el hash del sello)
            prev = entry["seal_sha256"]
            done.append(d)
        return done

    def verify(self) -> dict[str, Any]:
        problems: list[str] = []
        prev, last = "GENESIS", ""
        for s in self.seals():
            d = s["date"]
            if d <= last:
                problems.append(f"{d}: sellos fuera de orden")
            last = d
            if s["prev"] != prev:
                problems.append(f"{d}: cadena de sellos rota (prev)")
            if s["seal_sha256"] != self.seal_hash(d, s["files"], s["prev"]):
                problems.append(f"{d}: hash del sello alterado")
            prev = s["seal_sha256"]
            folder = self.root / d
            on_disk = {p.name: sha256_bytes(p.read_bytes()) for p in sorted(folder.glob("*.csv"))} if folder.exists() else {}
            for name in sorted(set(s["files"]) | set(on_disk)):
                if name not in on_disk:
                    problems.append(f"{d}/{name}: archivo sellado eliminado")
                elif name not in s["files"]:
                    problems.append(f"{d}/{name}: archivo añadido tras el sello")
                elif on_disk[name] != s["files"][name]:
                    problems.append(f"{d}/{name}: contenido modificado tras el sello")
        for d in self.dates():
            if d <= last and d not in self.sealed_dates():
                problems.append(f"{d}: partición sin sellar anterior al último sello")
        mism = [a for a in self.anomalies() if a["kind"] == "replay_mismatch_sealed"]
        return {"ok": not problems and not mism, "problems": problems, "n_sealed": len(self.seals()), "replay_mismatches": len(mism), "n_anomalies": len(self.anomalies())}


# ---------------------------------------------------------------------------
# Ingestión
# ---------------------------------------------------------------------------

def clean_candles(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Velas M15 válidas (OHLC finito y coherente, rejilla de 15 min, UTC). Devuelve ``(velas, nº_inválidas)``."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC")), 0
    d = df.copy()
    idx = pd.DatetimeIndex(d.index)
    d.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    if "Volume" not in d.columns:
        d["Volume"] = 0.0
    d = d[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    o, h, lo, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    good = (np.isfinite(d[["Open", "High", "Low", "Close"]].to_numpy()).all(axis=1) & (h >= np.maximum(o, c) - 1e-9) & (lo <= np.minimum(o, c) + 1e-9) & (h >= lo)
            & (d.index.minute % 15 == 0) & (d.index.second == 0))
    return d[good], int((~good).sum())


def ingest_candles(ledger: Ledger, candles: pd.DataFrame, source: str, now: Any = None, capture_mode: str = "auto") -> dict[str, int]:
    """Añade velas M15 CERRADAS posteriores a ``FORWARD_AFTER`` que aún no estén. Nunca modifica una vela existente (un conflicto se registra como anomalía)."""
    now = utc(now if now is not None else pd.Timestamp.now(tz="UTC"))
    c, invalid = clean_candles(candles)
    out = {"added": 0, "ignored_pre_forward": 0, "already_present": 0, "conflicts": 0, "rejected_sealed": 0, "invalid": invalid}
    out["ignored_pre_forward"] = int((c.index <= FORWARD_AFTER).sum())
    c = c[c.index > FORWARD_AFTER]
    c = c[c.index + pd.Timedelta(minutes=15) <= now + pd.Timedelta(seconds=5)]           # solo velas ya cerradas
    if c.empty:
        return out
    have = ledger.bars()
    same = c.index.isin(have.index)
    if same.any():
        both = c[same]
        prev = have.loc[both.index, ["Open", "High", "Low", "Close"]]
        diff = ~np.isclose(both[["Open", "High", "Low", "Close"]].to_numpy(), prev.to_numpy(), rtol=0, atol=1e-9).all(axis=1)
        out["conflicts"] = int(diff.sum())
        for t in both.index[diff]:
            ledger.anomaly("bar_conflict", f"{t.isoformat()}: la vela recibida difiere de la almacenada; se conserva la original", now)
        out["already_present"] = int(same.sum() - diff.sum())
    new = c[~same]
    if new.empty:
        return out
    lag = (now - (new.index + pd.Timedelta(minutes=15))) / pd.Timedelta(hours=1)
    mode = np.where(lag <= 1.0, "live", "backfill") if capture_mode == "auto" else np.full(len(new), capture_mode)
    frame = pd.DataFrame({"time": [t.isoformat() for t in new.index], "open": new["Open"].to_numpy(), "high": new["High"].to_numpy(), "low": new["Low"].to_numpy(), "close": new["Close"].to_numpy(),
                          "volume": new["Volume"].to_numpy(), "source": source, "capture_mode": mode, "ingested_utc": now.isoformat()})
    written, rejected = ledger.append_raw("bars_m15", frame)
    out["added"], out["rejected_sealed"] = written, rejected
    if rejected:
        ledger.anomaly("late_bars_rejected", f"{rejected} velas de particiones selladas no se añaden", now)
    return out


def ingest_quote(ledger: Ledger, bid: float, ask: float, time_utc: Any, source: str, now: Any = None) -> bool:
    now = utc(now if now is not None else pd.Timestamp.now(tz="UTC"))
    if not (np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask >= bid):
        return False
    t = utc(time_utc)
    cur = ledger.quotes()
    if len(cur) and ((cur["time"] == t) & (cur["bid"] == bid) & (cur["ask"] == ask)).any():
        return False
    written, _ = ledger.append_raw("quotes", pd.DataFrame([{"time": t.isoformat(), "bid": float(bid), "ask": float(ask), "source": source, "ingested_utc": now.isoformat()}]))
    return bool(written)


# ---------------------------------------------------------------------------
# Evidencia forward
# ---------------------------------------------------------------------------

def _ci(x: np.ndarray, level: float, n_boot: int) -> tuple[float, float]:
    return block_bootstrap_ci(x, level, n_boot, 10.0, seed=7) if x.size >= 10 else (float("nan"), float("nan"))


def r_stats(r: np.ndarray, n_boot: int = 2000) -> dict[str, float]:
    n = int(r.size)
    out = {"n": n, "mean_r": float("nan"), "lcb95": float("nan"), "ucb95": float("nan"), "lcb99": float("nan"), "pf": float("nan"), "win": float("nan"), "max_dd": float("nan"), "blocks_positive": float("nan")}
    if n == 0:
        return out
    lo, hi = _ci(r, 0.95, n_boot)
    lo99, _ = _ci(r, 0.99, n_boot)
    out.update(mean_r=float(r.mean()), lcb95=float(lo), ucb95=float(hi), lcb99=float(lo99), pf=float(profit_factor(r)), win=float((r > 0).mean()), max_dd=float(max_drawdown_from_pnl(r * 100.0, 10_000.0)))
    if n >= 8:
        out["blocks_positive"] = float(sum(1 for b in np.array_split(r, 4) if b.mean() > 0))
    return out


def divergence(t1: pd.DataFrame, audit: pd.DataFrame, n_boot: int = 2000, cost: dict[str, Any] | None = None) -> dict[str, Any]:
    """Divergencia entre el contrato histórico y la ejecución observada (solo la ENTRADA se observa; la salida se supone simétrica).

    ``cost`` (``paper_protocol.cost_context``): con un atestado commission-only vigente (adenda 2) los fills de spread ≈ 0 cubiertos por su periodo no cuentan para la cuota que anula
    la divergencia, y a ΔR se le resta el exceso de la comisión atestada sobre la asumida (en R: pips / stop), de modo que un spread cero no compense una comisión mayor sin contarla."""
    from . import paper_promotion as PP

    proto = DIVERGENCE_PROTOCOL
    attested = PP.commission_only_active(cost)
    ex = audit[audit["stage"] == "EXECUTION"] if len(audit) else audit
    filled = ex[ex["status"] == "FILLED"] if len(ex) else ex
    out: dict[str, Any] = {"orders_observed": int(len(ex)), "filled": int(len(filled)), "fill_rate": float(len(filled) / len(ex)) if len(ex) else float("nan"), "trades_with_observed_entry": 0,
                           "coverage": float("nan"), "mean_spread_observed": float("nan"), "mean_entry_slip_pips": float("nan"), "mean_delta_r": float("nan"), "delta_r_lcb95": float("nan"),
                           "candle_mismatches": 0, "divergence_ok": None, "reason": "órdenes observadas insuficientes (< %d): la divergencia live no se evalúa" % MIN_OBSERVED_ORDERS,
                           "filled_zero_spread": 0, "zero_spread_share": float("nan"), "cost_observation": "NONE", "filled_zero_spread_attested": 0,
                           "commission_excess_pips": float(cost.get("commission_excess_pips", 0.0)) if attested else 0.0}        # type: ignore[union-attr]
    if len(ex) == 0:
        out["reason"] = "sin quotes registrados: coste observado no evaluado (solo contrato)"
        return out
    obs = t1[t1["r_obs_entry"].notna()] if len(t1) else t1
    out["trades_with_observed_entry"] = int(len(obs))
    out["coverage"] = float(len(obs) / len(t1)) if len(t1) else float("nan")
    out["mean_spread_observed"] = float(filled["spread_observed_pips"].astype(float).mean()) if len(filled) else float("nan")
    out["candle_mismatches"] = int((filled["candle_matches_plan"].astype(str).str.lower() == "false").sum()) if len(filled) else 0
    if len(obs):
        dr = (obs["r_obs_entry"] - obs["r_net"]).to_numpy(float)
        if attested and out["commission_excess_pips"] > 0:      # adenda 2: la comisión real que excede la asumida empeora cada operación observada en (exceso en pips) / stop
            dr = dr - out["commission_excess_pips"] / obs["stop_pips"].to_numpy(float)
        out["mean_delta_r"] = float(dr.mean())
        out["delta_r_lcb95"] = float(_ci(dr, 0.95, n_boot)[0])
        out["mean_entry_slip_pips"] = float(obs["entry_slip_vs_contract_pips"].astype(float).mean())
    if len(ex) >= MIN_OBSERVED_ORDERS:
        ok = bool(np.isfinite(out["coverage"]) and out["coverage"] >= proto["min_coverage"] and out["fill_rate"] >= proto["min_fill_rate"] and np.isfinite(out["delta_r_lcb95"])
                  and out["delta_r_lcb95"] > proto["min_delta_r_lcb"] and out["candle_mismatches"] <= proto["max_candle_mismatches"])
        out.update(divergence_ok=ok, reason="" if ok else "la ejecución observada se aleja del contrato (cobertura, tasa de fills, ΔR o vela efectiva)")
    if len(filled):                                         # adenda 1: un spread observado ≈ 0 (demo) no es una observación de coste realista; el coste pre-registrado queda como referencia
        zero = (filled["spread_observed_pips"].astype(float) < ZERO_SPREAD_EPS_PIPS).to_numpy(bool)
        out["filled_zero_spread"], out["zero_spread_share"] = int(zero.sum()), float(zero.mean())
        covered = PP.attested_period_mask(filled["expected_entry_time"], cost) if attested else np.zeros(len(filled), dtype=bool)      # type: ignore[arg-type]
        out["filled_zero_spread_attested"] = int((zero & covered).sum())
        uncovered_share = float((zero & ~covered).mean())      # adenda 2: los fills de spread ≈ 0 cubiertos por el atestado commission-only no cuentan para la cuota del 50 %
        out["cost_observation"] = "NOT_PROMOTABLE_ZERO_SPREAD" if uncovered_share >= ZERO_SPREAD_MAX_SHARE else ("COMMISSION_ONLY_ATTESTED" if (zero & covered).mean() >= ZERO_SPREAD_MAX_SHARE else "OBSERVED")
        if out["cost_observation"] == "NOT_PROMOTABLE_ZERO_SPREAD":
            out.update(divergence_ok=None, reason="spread observado ≈ 0 (típico de una demo): observaciones de coste no aptas para promoción; el coste pre-registrado es solo una referencia")
    return out


def evidence_table(candidates: list[dict[str, Any]], trades: pd.DataFrame, audit: pd.DataFrame, n_boot: int = 2000, cost: dict[str, Any] | None = None) -> pd.DataFrame:
    rows = []
    for c in candidates:
        t = trades[trades["candidate_id"] == c["id"]] if len(trades) else trades
        t1 = t[t["cost_mult"] == 1.0].sort_values("exit_time") if len(t) else t
        r1 = t1["r_net"].to_numpy(float) if len(t1) else np.empty(0)
        x15 = t[t["cost_mult"] == 1.5]["r_net"].to_numpy(float) if len(t) else np.empty(0)
        x2 = t[t["cost_mult"] == 2.0]["r_net"].to_numpy(float) if len(t) else np.empty(0)
        st = r_stats(r1, n_boot)
        a = audit[audit["candidate_id"] == c["id"]] if len(audit) and "candidate_id" in audit.columns else audit
        dv = divergence(t1, a, n_boot, cost)
        f = {"F1_n_ge_100": st["n"] >= MIN_TRADES, "F2_mean_gt_0": bool(st["mean_r"] > 0), "F3_lcb95_gt_0": bool(st["lcb95"] > 0), "F4_x1_5_gt_0": bool(x15.size >= MIN_TRADES and x15.mean() > 0)}
        if st["n"] < MIN_TRADES:
            status = "INSUFFICIENT_DATA"
        elif not (f["F2_mean_gt_0"] and f["F3_lcb95_gt_0"] and f["F4_x1_5_gt_0"]):
            status = "NOT_SUPPORTED"
        elif dv["divergence_ok"] is None:
            status = "PENDING_LIVE_COSTS"
        elif dv["divergence_ok"] is False:
            status = "DIVERGENT"
        else:
            status = "INITIAL_EVIDENCE_MET"
        rows.append({"candidate_id": c["id"], "role": c["role"], "state": c["state"], "evidence_status": status, "reportable": bool(st["n"] >= MIN_REPORT_N), **st, "mean_r_x1_5": float(x15.mean()) if x15.size else float("nan"), "n_x1_5": int(x15.size),
                     "mean_r_x2": float(x2.mean()) if x2.size else float("nan"), "n_x2": int(x2.size), **f, "F5_divergence_ok": dv["divergence_ok"], "multiplicity_lcb99_gt_0": bool(st["lcb99"] > 0),
                     **{f"div_{k}": v for k, v in dv.items() if k not in ("divergence_ok",)}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calidad de datos y deriva del protocolo
# ---------------------------------------------------------------------------

WEEKLY_OPEN_TOLERANCE_HOURS = 0.5
WEEKLY_OPEN_MIN_SHARE = 0.75


def weekly_open_check(bars: pd.DataFrame) -> dict[str, Any]:
    """Convención horaria de las velas capturadas.

    La primera vela de cada semana FX abre el domingo a las 17:00 de Nueva York: 22:00 UTC en invierno y 21:00 UTC en verano (así lo confirma la auditoría de ``data/raw``).
    Un desfase constante (la hora de servidor del broker, +2/+3 h, o un cambio de horario de verano mal aplicado, ±1 h) rompería las reglas de sesión y el calendario de
    operaciones; si menos del 75 % de las aperturas observadas cuadran (± 30 min), el estado es sospechoso y la evidencia forward deja de ser interpretable.
    Solo se evalúan aperturas posteriores a un cierre completo de fin de semana visto en el propio ledger (``ok = None`` mientras no haya ninguna).
    """
    out: dict[str, Any] = {"weeks_checked": 0, "weeks_on_utc_open": 0, "offsets_hours": [], "ok": None,
                           "detail": "aún no se ha observado ninguna apertura semanal posterior a un cierre completo de fin de semana"}
    if len(bars) < 2:
        return out
    idx = bars.index
    gap = pd.Series(idx[1:] - idx[:-1], index=idx[1:])
    offsets: list[float] = []
    for t in gap.index[(gap >= pd.Timedelta(hours=40)).to_numpy()]:
        if t.dayofweek not in (6, 0):                       # cierres de otro tipo (festivos entre semana) no son la apertura semanal
            continue
        sunday = (t - pd.Timedelta(days=(t.dayofweek + 1) % 7)).normalize()
        expected = pd.Timestamp(f"{sunday:%Y-%m-%d} 17:00", tz="America/New_York").tz_convert("UTC")
        offsets.append(float((t - expected) / pd.Timedelta(hours=1)))
    if not offsets:
        return out
    on = sum(1 for x in offsets if abs(x) <= WEEKLY_OPEN_TOLERANCE_HOURS)
    ok = on / len(offsets) >= WEEKLY_OPEN_MIN_SHARE
    out.update(weeks_checked=len(offsets), weeks_on_utc_open=on, offsets_hours=offsets[-8:], ok=bool(ok),
               detail=("convención UTC consistente con la apertura semanal de Nueva York" if ok else
                       f"SOSPECHOSO: solo {on}/{len(offsets)} aperturas semanales cuadran con domingo 17:00 Nueva York (desfases en horas: {[round(x, 2) for x in offsets[-4:]]}); "
                       "revise la zona horaria del proveedor antes de interpretar la evidencia"))
    return out


def protocol_drift(registry: dict[str, Any]) -> list[str]:
    """El protocolo de evidencia congelado debe coincidir con las constantes del módulo; si no, ``process`` se niega a mezclar criterios."""
    p = registry.get("evidence_protocol", {})
    drift = []
    if p.get("min_trades") != MIN_TRADES:
        drift.append("min_trades")
    if p.get("divergence") != DIVERGENCE_PROTOCOL:
        drift.append("divergence")
    return drift


# ---------------------------------------------------------------------------
# Procesado
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"kind": "LEDGER_CORRUPT", "severity": "CRITICAL", "detail": "línea ilegible en un registro de eventos"})
    return out


def invalidating_incidents(ledger: "Ledger") -> dict[str, int]:
    """Incidentes que invalidan la evidencia forward (adenda 1): anomalías del ledger y eventos operativos de la lista ``INVALIDATING_EVENTS``."""
    counts: dict[str, int] = {}
    for rec in ledger.anomalies() + read_jsonl(ledger.root / "EVENTS.jsonl"):
        if rec.get("kind") in INVALIDATING_EVENTS:
            counts[rec["kind"]] = counts.get(rec["kind"], 0) + 1
    return counts


def bars_chain(bars: pd.DataFrame) -> pd.Series:
    """Hash encadenado de las velas M15 (índice = apertura UTC): ``h_i = sha256(h_{i-1} | tiempo | OHLCV)``. El hash en un instante resume TODAS las velas conocidas hasta él, así que
    cada fila derivada queda atada a los datos exactos con los que se calculó (cualquier vela distinta o ausente cambia todos los hashes posteriores)."""
    prev, out = "GENESIS", []
    if len(bars):
        cols = [bars[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume")]
        for t, o, h, lo, c, v in zip(bars.index, *cols):
            prev = sha256_text(f"{prev}|{t.isoformat()}|{o:.6f}|{h:.6f}|{lo:.6f}|{c:.6f}|{v:.0f}")
            out.append(prev)
    return pd.Series(out, index=bars.index, dtype=object)


def chain_at(chain: pd.Series, times: Any) -> list[str]:
    """Hash encadenado de las velas conocidas hasta cada instante de ``times`` (inclusive); vacío si no había ninguna."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), utc=True, errors="coerce")).as_unit("ns")
    if chain.empty or not len(t):
        return [""] * len(t)
    idx = chain.index.as_unit("ns")
    pos = idx.searchsorted(t.fillna(idx[0] - pd.Timedelta(days=1)), side="right") - 1
    vals = chain.to_numpy(dtype=object)
    return ["" if (pd.isna(tt) or p < 0) else str(vals[p]) for tt, p in zip(t, pos)]


def finalize_tables(out: dict[str, Any], reg: dict[str, Any], bars: pd.DataFrame, raw_quotes: pd.DataFrame) -> dict[str, Any]:
    """Campos de auditoría de cada fila derivada (siguen siendo una función pura del ledger crudo y del registro): hash del registro, versión del motor y del código congelado,
    hash de datos (cadena de velas), hash del quote usado, latencia de ingestión, costes asumidos/observados, PnL nocional, bruto/neto y clase de evidencia."""
    from . import paper_promotion as PP

    chain = bars_chain(bars)
    ver = {"registry_sha256": reg["registry_sha256"], "engine_version": reg.get("engine_version", FE.ENGINE_VERSION), "code_bundle_sha256": sha256_text(canonical(reg["code"]))}
    m15 = pd.Timedelta(minutes=15)
    res = dict(out)
    h = out["htf_bars"]
    if len(h):
        h = h.copy()
        h["registry_sha256"] = ver["registry_sha256"]
        h["data_sha256"] = chain_at(chain, pd.to_datetime(h["bar_close"], utc=True) - m15)
        res["htf_bars"] = h
    s = out["signals"]
    if len(s):
        s = s.copy()
        s["engine_version"], s["code_bundle_sha256"] = ver["engine_version"], ver["code_bundle_sha256"]
        s["data_sha256"] = chain_at(chain, pd.to_datetime(s["decision_time"], utc=True) - m15)
        res["signals"] = s
    a = out["execution_audit"]
    if len(a):
        a = a.copy()
        ing: dict[Any, Any] = {}
        if len(raw_quotes):
            rq = raw_quotes.drop_duplicates("time", keep="first")
            ing = dict(zip(pd.to_datetime(rq["time"], utc=True), pd.to_datetime(rq["ingested_utc"], utc=True)))
        qt = pd.to_datetime(a["quote_time"], utc=True, errors="coerce")
        spread = pd.to_numeric(a["spread_observed_pips"], errors="coerce")
        a["registry_sha256"], a["engine_version"], a["code_bundle_sha256"] = ver["registry_sha256"], ver["engine_version"], ver["code_bundle_sha256"]
        a["data_sha256"] = chain_at(chain, pd.to_datetime(a["expected_entry_time"], utc=True) - m15)
        a["quote_sha256"] = [sha256_text(f"{t.isoformat()}|{float(b):.6f}|{float(k):.6f}") if (pd.notna(t) and pd.notna(b) and pd.notna(k)) else "" for t, b, k in zip(qt, a["bid"], a["ask"])]
        a["ingest_latency_s"] = [float((ing[t] - t).total_seconds()) if (pd.notna(t) and t in ing) else float("nan") for t in qt]
        a["spread_zero_flag"] = (spread < ZERO_SPREAD_EPS_PIPS).to_numpy()
        a["cost_basis"] = np.where(spread.isna(), "preregistered_reference", np.where(spread < ZERO_SPREAD_EPS_PIPS, "preregistered_reference_zero_spread", "observed_spread+assumed_commission"))
        a["commission_assumed_pips"] = ASSUMED_COSTS["round_trip_commission_pips"]
        a["commission_observed_usd"] = float("nan")                       # PAPER no envía órdenes: la comisión real no se observa jamás
        res["execution_audit"] = a
    t = out["trades"]
    if len(t):
        t = t.copy()
        t["cost_pips"] = t["cost_r"] * t["stop_pips"]
        t["gross_pips"] = t["net_pips"] + t["cost_pips"]
        t["gross_r"] = t["r_net"] + t["cost_r"]
        t["spread_assumed_pips"] = ASSUMED_COSTS["spread_pips"] * t["cost_mult"]
        t["commission_assumed_pips"] = ASSUMED_COSTS["round_trip_commission_pips"] * t["cost_mult"]
        t["commission_observed_usd"] = float("nan")
        t["pnl_usd_notional"] = PP.notional_pnl_usd(t["r_net"])             # R × 100 USD: nocional, no es el PnL de ninguna cuenta
        t["obs_quote_time"] = pd.Series([None] * len(t), index=t.index, dtype=object)
        t["obs_candle_matches_plan"] = pd.Series([None] * len(t), index=t.index, dtype=object)
        t["obs_bid"] = float("nan")
        t["obs_ask"] = float("nan")
        t["obs_delay_s"] = float("nan")
        first = t["cost_mult"] == 1.0
        if len(a) and first.any():
            ex = a[a["stage"] == "EXECUTION"]
            ex = ex[~ex["order_id"].duplicated()].set_index("order_id")
            oid = "ord|" + t["candidate_id"].astype(str) + "|" + t["signal_bar_open"].astype(str)
            for src, dst in (("quote_time", "obs_quote_time"), ("bid", "obs_bid"), ("ask", "obs_ask"), ("delay_seconds", "obs_delay_s"), ("candle_matches_plan", "obs_candle_matches_plan")):
                vals = oid[first].map(ex[src])
                if dst in ("obs_bid", "obs_ask", "obs_delay_s"):                  # una orden sin quote deja la columna del audit como ``object`` (todo NaN/None): se fuerza a número
                    vals = pd.to_numeric(vals, errors="coerce")
                t.loc[first, dst] = vals.to_numpy()
        t["evidence_class"] = "CONTRACT_STRESS_X"
        if first.any():
            t.loc[first, "evidence_class"] = PP.classify_trades(t[first]).to_numpy()
        t["registry_sha256"], t["engine_version"], t["code_bundle_sha256"] = ver["registry_sha256"], ver["engine_version"], ver["code_bundle_sha256"]
        t["data_sha256"] = chain_at(chain, pd.to_datetime(t["exit_time"], utc=True) - m15)
        res["trades"] = t
    return res


def _stamp(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Columna de hora de evento para el particionado (los motores ya generan los tiempos en ISO UTC)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=[EVENT_TIME[table]])
    return df


def warmup_status(reg: dict[str, Any], htf_bars: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Calentamiento forward-only por temporalidad: barras HTF finalizadas, si ya está caliente y cuántas faltan."""
    warm: dict[str, dict[str, Any]] = {}
    for tf in H.TFS:
        h = htf_bars[htf_bars["tf"] == tf] if len(htf_bars) else htf_bars
        warm[tf] = {"bars_finalized": int(len(h)), "warm_now": bool(h["warm"].iloc[-1]) if len(h) else False, "warmup_bars_required": reg["warmup"]["bars"][tf],
                    "remaining": max(0, int(reg["warmup"]["bars"][tf]) - int(len(h)))}
    return warm


COST_CONTEXT_PUBLIC = ("account_type", "commission_only", "recorded", "period_start", "period_end", "avg_spread_pips", "commission_usd_per_lot", "commission_pips", "total_cost_pips",
                       "commission_excess_pips", "attestation_sha256")


class DriftError(RuntimeError):
    """El código de decisión, el protocolo o la adenda ya no coinciden con lo congelado. ``kind``: ``CODE_DRIFT`` / ``PROTOCOL_DRIFT`` / ``ADDENDUM_DRIFT``."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def process(ledger: Ledger | None = None, registry: dict[str, Any] | None = None, now: Any = None, allow_drift: bool = False, n_boot: int = 2000,
            tol: ExecutionTolerance | None = None) -> dict[str, Any]:
    """Re-calcula (determinista) todo el derivado desde las velas y quotes del ledger, lo escribe en las particiones no selladas, sella lo que toca y devuelve el estado."""
    ledger = ledger or Ledger()
    reg = registry or load_registry()
    drift = code_drift(reg)
    if drift and not allow_drift:
        raise DriftError("CODE_DRIFT", f"El código de decisión congelado cambió después del registro ({', '.join(drift)}). Procesar así mezclaría versiones: restaure el código o cree un registro nuevo.")
    pdrift = protocol_drift(reg)
    if pdrift and not allow_drift:
        raise DriftError("PROTOCOL_DRIFT", f"El protocolo de evidencia del registro ({', '.join(pdrift)}) ya no coincide con el del módulo: procesar así cambiaría los criterios después del congelado.")
    from . import paper_promotion as PP

    addendum = load_addendum(ledger.root)
    adrift = addendum_drift(addendum, reg["registry_sha256"], DIVERGENCE_PROTOCOL, MIN_TRADES)
    if adrift and not allow_drift:
        raise DriftError("ADDENDUM_DRIFT", f"La adenda 1 del protocolo ({', '.join(adrift)}) ya no coincide con las constantes del módulo: procesar así cambiaría los criterios de promoción después de fijarlos.")
    try:
        addendum_2 = load_addendum_2(ledger.root)
        a2drift = addendum_2_drift(addendum_2, addendum, reg["registry_sha256"])
    except RuntimeError as exc:                                              # el archivo de la adenda 2 fue editado: su hash ya no coincide
        addendum_2, a2drift = None, [str(exc)]
    if a2drift and not allow_drift:
        raise DriftError("ADDENDUM_DRIFT", f"La adenda 2 del protocolo ({', '.join(a2drift)}) ya no coincide con el módulo o no encadena con la adenda 1: procesar así cambiaría los criterios después de fijarlos.")
    now = utc(now if now is not None else pd.Timestamp.now(tz="UTC"))
    bars, quotes = ledger.bars(), ledger.quotes()
    tzc = weekly_open_check(bars)
    if tzc["ok"] is False and not any(a["kind"] == "time_convention_suspect" for a in ledger.anomalies()):
        ledger.anomaly("time_convention_suspect", tzc["detail"], now)
    out = FE.run_candidates(bars, reg["candidates"], quotes if len(quotes) else None, reg["registry_sha256"], tol, tables=True)
    out = finalize_tables(out, reg, bars, ledger.read("quotes"))
    sync: dict[str, Any] = {}
    for table in DERIVED_TABLES:
        sync[table] = ledger.sync_derived(table, _stamp(out[table], table), now)
    clock = pd.Timestamp(out["meta"]["data_clock"]) if out["meta"].get("data_clock") else now
    sealed = ledger.seal_due(clock)
    ver = ledger.verify()
    cost = cost_context(ledger.root, reg["registry_sha256"])               # P12 y, con la adenda 2, qué entradas de spread ≈ 0 cubre el atestado commission-only (el ledger no se reescribe)
    attestation = (bool(cost["ok"]), str(cost["detail"]))
    ev = evidence_table(reg["candidates"], out["trades"], out["execution_audit"], n_boot, cost)
    if tzc["ok"] is False:                                                  # con una convención horaria dudosa ningún estado de evidencia es interpretable
        ev["evidence_status"] = "DATA_QUALITY_SUSPECT"
    incidents = invalidating_incidents(ledger)
    prom = PP.promotion_table(reg["candidates"], out["trades"], out["execution_audit"], ledger_ok=bool(ver["ok"]), replay_mismatches=int(ver["replay_mismatches"]), invalidating=int(sum(incidents.values())),
                              attestation=attestation, addendum_ok=bool(addendum is not None and not adrift and not a2drift), n_boot=n_boot, cost_context=cost)
    ev_pub = PP.withhold_small_samples(ev)                                  # con n < 30 solo se publican recuentos: ninguna estimación de una muestra pequeña
    sig = out["signals"]
    cand_rows = []
    for c in reg["candidates"]:
        s = sig[sig["candidate_id"] == c["id"]] if len(sig) else sig
        e = ev_pub[ev_pub["candidate_id"] == c["id"]].iloc[0].to_dict()
        pr = prom[prom["candidate_id"] == c["id"]].iloc[0]
        op = out["open_trades"][out["open_trades"]["candidate_id"] == c["id"]] if len(out["open_trades"]) else out["open_trades"]
        cand_rows.append({"id": c["id"], "role": c["role"], "post_hoc": c["post_hoc"], "state": c["state"], "may_open_positions": may_open_positions(c["state"], 0.5),
                          "bars_evaluated": int(len(s)), "signals_nonzero": int((s["signal"] != 0).sum()) if len(s) else 0, "signals_taken": int(s["taken"].sum()) if len(s) else 0,
                          "open_trade": op.iloc[0].to_dict() if len(op) else None, **{k: e[k] for k in ("evidence_status", "n", "mean_r", "lcb95", "lcb99", "pf", "mean_r_x1_5", "n_x1_5", "F5_divergence_ok")},
                          "estimates_withheld": bool(e["estimates_withheld"]), "evidence_classes": {k: int(pr[f"n_{k.lower()}"]) for k in EVIDENCE_CLASSES}, "n_valid": int(pr["n_valid"]),
                          "n_valid_by_commission_only_attestation": int(pr["n_valid_by_commission_only_attestation"]),
                          "gates_passed": int(pr["gates_passed"]), "eligible_for_review": bool(pr["eligible_for_review"]), "promotion_blockers": str(pr["promotion_blockers"])})
    meta = out["meta"]
    warm = warmup_status(reg, out["htf_bars"])
    counts ={str(r["candidate_id"]): {"n_total": int(ev.loc[ev["candidate_id"] == r["candidate_id"], "n"].iloc[0]), "n_valid": int(r["n_valid"])} for _, r in prom.iterrows()}
    eta = PP.eta_table(reg["candidates"], counts, warm, out["htf_bars"], clock, int(PROMOTION_GATES["P1_min_valid_trades"]))
    status = {"generated_utc": now.isoformat(), "registry_sha256": reg["registry_sha256"], "frozen_utc": reg["frozen_utc"], "global_state": ABSTAIN if not any(c["state"] == "VALIDATED" for c in reg["candidates"]) else "MIXED",
              "forward_after": reg["forward_after"], "code_drift": drift, "protocol_drift": pdrift, "time_convention": tzc, "ledger": ver, "sealed_now": sealed, "sync": sync,
              "data": {"n_m15": meta.get("n_m15", 0), "first_m15": meta.get("first_m15"), "last_m15": meta.get("last_m15"), "data_clock": meta.get("data_clock"), "n_bars": meta.get("n_bars", {}),
                       "n_final": meta.get("n_final", {}), "quotes": int(len(quotes)), "capture": ledger.read("bars_m15")["capture_mode"].value_counts().to_dict() if len(bars) else {}},
              "warmup": warm, "candidates": cand_rows, "observed_vs_assumed": observed_vs_assumed(out["execution_audit"]) if len(out["execution_audit"]) else {"orders": 0, "note": "sin quotes registrados"},
              "evidence_protocol": reg["evidence_protocol"],
              "protocol_addendum": {"present": addendum is not None, "addendum_sha256": addendum.get("addendum_sha256") if addendum else None, "drift": adrift,
                                    "addendum_2": {"present": addendum_2 is not None, "addendum_sha256": addendum_2.get("addendum_sha256") if addendum_2 else None,
                                                   "prev_addendum_sha256": addendum_2.get("prev_addendum_sha256") if addendum_2 else None, "drift": a2drift},
                                    "cost_attestation": {"ok": bool(attestation[0]), "detail": attestation[1], **{k: cost.get(k) for k in COST_CONTEXT_PUBLIC}}},
              "invalidating_incidents": incidents, "promotion": prom.drop(columns=["sessions"]).to_dict("records"), "eta": eta.to_dict("records")}
    ledger.root.mkdir(parents=True, exist_ok=True)
    (ledger.root / "STATUS_LATEST.json").write_text(json.dumps(jsonable(status), indent=1, ensure_ascii=False), encoding="utf-8")
    ev_pub.to_csv(ledger.root / "EVIDENCE_LATEST.csv", index=False)
    prom.drop(columns=["sessions"]).to_csv(ledger.root / "PROMOTION_LATEST.csv", index=False)
    eta.to_csv(ledger.root / "ETA_LATEST.csv", index=False)
    return status


# ---------------------------------------------------------------------------
# Bucle en vivo (solo lectura de mercado; sin órdenes)
# ---------------------------------------------------------------------------

def capture_once(provider: Any, ledger: Ledger, source: str, count: int = 2000, now_fn: Callable[[], pd.Timestamp] | None = None, poll_seconds: float = 1.0, max_polls: int = 25,
                 sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Una iteración: graba quotes del inicio de la vela nueva (hasta obtener uno posterior a la apertura) y luego las velas cerradas nuevas."""
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
    boundary = utc(now_fn()).floor("15min")
    got = 0
    for _ in range(max_polls if fx_market_open(boundary) else 0):       # con el mercado cerrado no llegan quotes nuevos: no se pierden 25 s esperándolos
        try:
            q = provider.get_quote()
        except Exception as exc:                                       # noqa: BLE001 - un quote fallido no detiene la captura de velas
            ledger.anomaly("quote_error", f"{type(exc).__name__}: {exc}", now_fn())
            break
        got += int(ingest_quote(ledger, q.bid, q.ask, q.timestamp, source, now_fn()))
        if utc(q.timestamp) >= boundary:
            break
        sleep(poll_seconds)
    candles = provider.get_closed_candles(count)
    return {"quotes_added": got, **ingest_candles(ledger, candles, source, now_fn())}


def run_loop(provider: Any, ledger: Ledger | None = None, source: str = "mt5", count: int = 2000, grace_seconds: float = 2.0, max_iterations: int | None = None,
             sleep: Callable[[float], None] = time.sleep, now_fn: Callable[[], pd.Timestamp] | None = None) -> None:
    from .live import seconds_until_next_candle

    ledger = ledger or Ledger()
    reg = load_registry()
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
    i = 0
    while max_iterations is None or i < max_iterations:
        sleep(seconds_until_next_candle("M15", now=now_fn(), grace_seconds=grace_seconds))
        res = capture_once(provider, ledger, source, count, now_fn, sleep=sleep)
        st = process(ledger, reg, now=now_fn())
        print(f"[{now_fn().isoformat()}] {res} | velas {st['data']['n_m15']} | candidatos {[(c['id'], c['n'], c['evidence_status']) for c in st['candidates']]}", flush=True)
        i += 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def verify_report(ledger: Ledger | None = None) -> dict[str, Any]:
    """Todo lo verificable sin tocar MT5: registro, código, protocolo, adenda, hora, ledger, cadena de eventos y atestado de costes."""
    from .paper_health import EventLog

    led = ledger or Ledger()
    reg = load_registry()
    problems: list[str] = []
    try:
        add = load_addendum(led.root)
        adrift = addendum_drift(add, reg["registry_sha256"], DIVERGENCE_PROTOCOL, MIN_TRADES)
    except RuntimeError as exc:
        add, adrift = None, [str(exc)]
    try:
        add2 = load_addendum_2(led.root)
        a2drift = addendum_2_drift(add2, add, reg["registry_sha256"])
    except RuntimeError as exc:
        add2, a2drift = None, [str(exc)]
    cost = cost_context(led.root, reg["registry_sha256"])
    log = verify_attestation_log(led.root)
    head = log["head"]
    file_matches_head = None if head is None else bool(cost.get("attestation_sha256") == head.get("attestation_sha256"))
    cdrift, pdrift, ver, evv = code_drift(reg), protocol_drift(reg), led.verify(), EventLog(led.root).verify()
    problems += [f"código de decisión modificado: {x}" for x in cdrift] + [f"protocolo del registro modificado: {x}" for x in pdrift]
    problems += [f"adenda 1: {x}" for x in adrift] + [f"adenda 2: {x}" for x in a2drift] + [f"registro de atestados: {x}" for x in log["problems"]]
    if file_matches_head is False:
        problems.append("COST_ATTESTATION.json no coincide con el último atestado registrado (editado sin registrar, o falta el archivo)")
    if not ver["ok"]:
        problems += [f"ledger: {x}" for x in ver["problems"][:5]] or [f"ledger: {ver['replay_mismatches']} discrepancias de re-cálculo"]
    if not evv["ok"]:
        problems += [f"eventos: {x}" for x in evv.get("problems", [])[:5]] or ["eventos: la cadena no verifica"]
    return jsonable({"ok": not problems, "problems": problems, "registry_ok": True, "registry_sha256": reg["registry_sha256"], "code_drift": cdrift, "protocol_drift": pdrift,
                     "addendum": {"present": add is not None, "addendum_sha256": add.get("addendum_sha256") if add else None, "drift": adrift},
                     "addendum_2": {"present": add2 is not None, "addendum_sha256": add2.get("addendum_sha256") if add2 else None, "prev_addendum_sha256": add2.get("prev_addendum_sha256") if add2 else None,
                                    "chained_to_addendum_1": bool(add2 is not None and add is not None and add2.get("prev_addendum_sha256") == add.get("addendum_sha256")), "drift": a2drift},
                     "cost_attestation": {"ok": bool(cost["ok"]), "detail": cost["detail"], **{k: cost.get(k) for k in COST_CONTEXT_PUBLIC},
                                          "log": {"ok": log["ok"], "n": log["n"], "problems": log["problems"], "head_entry_sha256": head.get("entry_sha256") if head else None,
                                                  "head_recorded_utc": head.get("recorded_utc") if head else None, "file_matches_head": file_matches_head}},
                     "time_convention": weekly_open_check(led.bars()), "ledger": ver, "events": evv, "invalidating_incidents": invalidating_incidents(led)})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper forward sin órdenes reales: registro congelado, ledger por fecha y evidencia forward")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="congela el registro de candidatos (una sola vez)")
    sub.add_parser("verify", help="verifica registro, deriva de código, adenda, sellos del ledger y cadena de eventos")
    p_am = sub.add_parser("amend-protocol", help="escribe UNA vez una adenda del protocolo: la 1 (spread cero de la demo, puertas P1-P12; solo endurece) o la 2 (cuentas commission-only; decisión humana)")
    p_am.add_argument("--addendum", type=int, choices=(1, 2), default=1)
    p_am.add_argument("--decided-by", default=None, help="solo la adenda 2: quién toma la decisión (obligatorio; es una decisión humana que relaja reglas de la adenda 1)")
    p_am.add_argument("--note", default="", help="solo la adenda 2: contexto de la decisión")
    p_att = sub.add_parser("attest-costs", help="valida COST_ATTESTATION.json y lo registra en la cadena de hashes (necesario para cuentas commission-only; repítalo si edita el archivo)")
    p_att.add_argument("--recorded-by", required=True, help="quién registra el atestado (el contenido lo firma `attested_by`)")
    p_att.add_argument("--note", default="")
    p_csv = sub.add_parser("ingest-csv", help="ingiere velas M15 forward desde un export de MT5 (sin quotes)")
    p_csv.add_argument("path")
    p_proc = sub.add_parser("process", help="re-calcula derivados, sella y escribe STATUS_LATEST.json")
    p_proc.add_argument("--allow-drift", action="store_true")
    p_pre = sub.add_parser("preflight", help="comprobación previa de solo lectura: MT5 abierto, cuenta DEMO, símbolo visible, M15, hora/UTC, ledger y protocolo")
    p_pre.add_argument("--symbol", default="EURUSDz")
    p_pre.add_argument("--json", action="store_true")
    p_run = sub.add_parser("run", help="servicio PAPER: captura de solo lectura (sin órdenes), procesado, salud e informes")
    p_run.add_argument("--provider", choices=("mt5",), default="mt5")
    p_run.add_argument("--symbol", default="EURUSDz")
    p_run.add_argument("--once", action="store_true", help="una captura de recuperación y fin")
    p_run.add_argument("--max-iterations", type=int, default=None, help="ciclos de vela a ejecutar y fin (pruebas)")
    p_run.add_argument("--env-file", default=".env")
    p_run.add_argument("--no-telegram", action="store_true")
    p_run.add_argument("--force", action="store_true", help="arrancar aunque haya un latido reciente (solo si está seguro de que no hay otro servicio)")
    p_stop = sub.add_parser("stop", help="pide una parada ordenada del servicio (archivo runtime/STOP)")
    p_stop.add_argument("--wait", type=float, default=0.0, help="segundos a esperar la confirmación del latido")
    p_dog = sub.add_parser("watchdog", help="vigilante en OTRO proceso: avisa si el servicio deja de latir o el ledger se corrompe")
    p_dog.add_argument("--loop", action="store_true")
    p_dog.add_argument("--interval", type=float, default=300.0)
    p_dog.add_argument("--stale-after", type=float, default=600.0)
    p_dog.add_argument("--env-file", default=".env")
    sub.add_parser("health", help="estado de salud: latido, alertas activas, últimos eventos, integridad")
    p_rep = sub.add_parser("report", help="informe diario, semanal o final (reproducible desde el ledger)")
    kind = p_rep.add_mutually_exclusive_group(required=True)
    kind.add_argument("--daily", action="store_true")
    kind.add_argument("--weekly", action="store_true")
    kind.add_argument("--final", action="store_true")
    p_rep.add_argument("--date", default=None, help="AAAA-MM-DD (diario: ese día; semanal: la semana que lo contiene; por defecto, el último día con datos)")
    p_rep.add_argument("--no-process", action="store_true", help="no re-calcular los derivados antes de informar")
    p_rep.add_argument("--path", default=None, help="solo --final: archivo de salida")
    p_tg = sub.add_parser("telegram-test", help="envía UN mensaje neutro de prueba al Telegram configurado (solo si usted lo ejecuta)")
    p_tg.add_argument("--env-file", default=".env")
    sub.add_parser("status", help="imprime STATUS_LATEST.json")
    a = ap.parse_args(argv)
    from .console import make_console_safe

    make_console_safe()                                                    # una consola cp1252 (Windows) no puede romper un comando por un símbolo (⚠, ≈, →…)
    if a.cmd == "freeze":
        reg = freeze()
        print(json.dumps({"registry_sha256": reg["registry_sha256"], "frozen_utc": reg["frozen_utc"], "candidates": [(c["id"], c["role"], c["state"]) for c in reg["candidates"]]}, indent=1, ensure_ascii=False))
    elif a.cmd == "verify":
        rep = verify_report()
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    elif a.cmd == "amend-protocol":
        from . import paper_service as S

        return S.cli_amend_protocol() if a.addendum == 1 else S.cli_amend_protocol_2(a.decided_by, a.note)
    elif a.cmd == "attest-costs":
        from . import paper_service as S

        return S.cli_attest_costs(a.recorded_by, a.note)
    elif a.cmd == "ingest-csv":
        from .data_sources import load_utc

        led = Ledger()
        print(json.dumps(ingest_candles(led, load_utc(a.path), f"csv:{Path(a.path).name}"), indent=1))
    elif a.cmd == "process":
        st = process(allow_drift=a.allow_drift)
        print(json.dumps({k: st[k] for k in ("global_state", "data", "warmup", "ledger")}, indent=1, default=str))
    elif a.cmd == "preflight":
        from . import paper_service as S

        return S.cli_preflight(a.symbol, a.json)
    elif a.cmd == "run":
        from . import paper_service as S

        return S.cli_run(a.symbol, a.once, a.max_iterations, a.env_file, a.no_telegram, a.force)
    elif a.cmd == "stop":
        from . import paper_service as S

        return S.cli_stop(a.wait)
    elif a.cmd == "watchdog":
        from . import paper_service as S

        return S.cli_watchdog(a.loop, a.interval, a.stale_after, a.env_file)
    elif a.cmd == "health":
        from . import paper_service as S

        return S.cli_health()
    elif a.cmd == "report":
        from . import paper_service as S

        return S.cli_report("daily" if a.daily else ("weekly" if a.weekly else "final"), a.date, not a.no_process, a.path)
    elif a.cmd == "telegram-test":
        from . import paper_service as S

        return S.cli_telegram_test(a.env_file)
    elif a.cmd == "status":
        print((ROOT / "STATUS_LATEST.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
