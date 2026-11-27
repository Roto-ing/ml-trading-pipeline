# Este archivo: las 25 hipotesis economicas pre-registradas y su prueba.
"""Hipótesis económicas pre-registradas para EUR/USD M15 (Fase 4) con descubrimiento → confirmación y contabilidad de multiplicidad.

Diseño (fijado ANTES de calcular ningún resultado; ``PREREGISTRATION.json`` guarda variantes, parámetros y hash):

* Cada hipótesis tiene una justificación económica, un número pequeño de variantes y reglas **sin entrenamiento** (señal al cierre de ``t``).
* Mismo contrato de ejecución que todo el proyecto (``compute_outcomes``: entrada en el Open siguiente, spread 0.8 + 7 USD/lote, SL antes que TP, un solo
  trade abierto) y calendario EXACTO bajo costes ×1.5/×2.
* **Descubrimiento** = desarrollo antes del inicio de los tramos OOS (≈ primera mitad: train + validation de todos los folds). **Confirmación** = ventana OOS
  del desarrollo (misma que usan los experimentos de ML, de modo que Reality Check/SPA comparan todo en la misma ventana). **El holdout sellado no se lee.**
* Regla de candidata (solo con descubrimiento): ≥ 100 operaciones, expectativa > 0 con costes ×1 y ×1.5 y límite inferior bootstrap > 0. Las que no la cumplen
  se confirman igual, pero **se reportan todas** (sin elegir la mejor de la confirmación).
* Honestidad sobre el uso previo de los datos: la ventana de confirmación ya fue vista de forma agregada por las 1 170 búsquedas anteriores; por eso todas las
  variantes de este módulo se añaden al Reality Check conjunto y al DSR con el nº total de pruebas.

Hipótesis NO ejecutables sin datos externos (diferenciales de tipos Fed–BCE, calendario macro con ``release_time``/consenso/primera publicación): ver ``BLOCKED``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .advanced_metrics import probabilistic_sharpe_ratio
from .alpha_data import PROJECT_ROOT, Barrier, Market, Outcomes, compute_outcomes, data_fingerprint, load_market, make_bar_folds
from .alpha_research import non_overlap
from .execution_parity_audit import PIP, dev_market
from .multiple_testing import block_bootstrap_ci
from .strategy_validation import max_drawdown_from_pnl

BARRIERS = (Barrier(8, 1.5, 1.0), Barrier(16, 2.0, 2.0))
MULTS = (1.0, 1.5, 2.0)
MIN_CANDIDATE_TRADES = 100
BLOCKED = [
    ("H6_diferencial_tipos_Fed_BCE", "Diferencial de tipos Fed–BCE (nivel y cambio de expectativas)", "Serie de tipos/futuros con fecha de publicación (fuente y licencia a decidir)"),
    ("H7_eventos_macro", "Reacción a publicaciones (NFP, IPC, BCE/Fed) frente a días sin evento", "Calendario con `release_time` UTC, consenso, primera publicación, `available_at` y prueba de join as-of (backward)"),
    ("H8_spread_liquidez_filtro_real", "Spread/liquidez observados como filtro de ejecución", "Histórico de quotes bid/ask de una cuenta real (la demo Zero devuelve spread ≈ 0 salvo en el rollover)"),
]


@dataclass(frozen=True)
class Variant:
    vid: str
    hypothesis: str
    params: tuple[tuple[str, Any], ...]

    @property
    def p(self) -> dict[str, Any]:
        return dict(self.params)


RATIONALE = {
    "H1_apertura_sesion": "Liquidez e información nueva al abrir Londres/Nueva York: la dirección de la primera hora puede continuar (flujo institucional) o revertir (barrido de stops).",
    "H2_expansion_rango": "Una expansión anómala del rango de una vela suele ser un exceso de liquidez de corto plazo: reversión (o continuación si es información).",
    "H3_ruptura_rango_asiatico": "El rango asiático acumula órdenes: su ruptura en Londres puede continuar (breakout) o fallar (falsa ruptura).",
    "H4_EURUSD_vs_DXY": "EUR/USD y DXY son casi la misma apuesta: una desviación del retorno de EUR respecto al implícito por DXY debería converger (o el líder arrastra).",
    "C1_control_filtro_costes": "CONTROL: entradas aleatorias con el mejor filtro de coste (stop ≥ 10 pips, solape NY). Si fuese rentable, el filtro y no una señal crearía el 'edge'.",
}


def build_variants() -> list[Variant]:
    out: list[Variant] = []
    for sess, L, mode in itertools.product(("london", "ny"), (2, 4), ("cont", "fade")):
        out.append(Variant(f"H1_{sess}_L{L}_{mode}", "H1_apertura_sesion", (("session", sess), ("bars_after_open", L), ("mode", mode))))
    for z, mode in itertools.product((2.5, 3.5), ("fade", "cont")):
        out.append(Variant(f"H2_z{z}_{mode}", "H2_expansion_rango", (("z", z), ("mode", mode))))
    for minr, mode in itertools.product((0.0, 12.0), ("cont", "fade")):
        out.append(Variant(f"H3_min{minr:g}_{mode}", "H3_ruptura_rango_asiatico", (("min_range_pips", minr), ("mode", mode))))
    # Revisión del umbral tras una corrida de humo: con |z| ≥ 2–3 había < 40 señales (sin potencia). El umbral pasa a ser un cuantil de |valor| calculado
    # SOLO con la ventana de descubrimiento y SIN mirar retornos de operaciones.
    for k, q, mode in itertools.product((4, 16), (0.95, 0.99), ("conv", "cont")):
        out.append(Variant(f"H4_k{k}_q{q}_{mode}", "H4_EURUSD_vs_DXY", (("k", k), ("q", q), ("mode", mode))))
    out.append(Variant("C1_random_stop10_overlap", "C1_control_filtro_costes", (("min_stop_pips", 10.0), ("hours", (12, 16)), ("prob", 0.05), ("seed", 5))))
    return out


# ---------------------------------------------------------------------------
# Señales: se calculan SOLO con datos hasta el cierre de la barra t (+1 compra/-1 venta)
# ---------------------------------------------------------------------------

def _session_open_bars(m: Market, tz: str) -> np.ndarray:
    local = m.index.tz_convert(tz)
    return np.flatnonzero((local.hour == 8) & (local.minute == 0))        # 08:00 hora local: respeta el cambio horario de cada plaza


def signals_h1(m: Market, session: str, bars_after_open: int, mode: str) -> np.ndarray:
    sig = np.zeros(m.n, np.int8)
    o, c = m.data["Open"].to_numpy(float), m.data["Close"].to_numpy(float)
    for i in _session_open_bars(m, "Europe/London" if session == "london" else "America/New_York"):
        t = i + bars_after_open - 1
        if t >= m.n or m.index[t] != m.index[i] + pd.Timedelta(minutes=15 * (bars_after_open - 1)):
            continue                                                       # hueco de datos dentro de la ventana de apertura
        d = np.sign(c[t] - o[i])
        if d != 0:
            sig[t] = d if mode == "cont" else -d
    return sig


def signals_h2(m: Market, z: float, mode: str) -> np.ndarray:
    h, lo, o, c = (m.data[k] for k in ("High", "Low", "Open", "Close"))
    rng = (h - lo) / PIP
    base = rng.shift(1)
    zs = (rng - base.rolling(96).mean()) / base.rolling(96).std().replace(0, np.nan)      # media/desv. de las 96 barras ANTERIORES
    body = np.sign((c - o).to_numpy(float))
    hit = (zs > z).to_numpy()
    d = np.where(hit, body, 0).astype(np.int8)
    return d if mode == "cont" else -d


def signals_h3(m: Market, min_range_pips: float, mode: str) -> np.ndarray:
    sig = np.zeros(m.n, np.int8)
    h, lo, c = (m.data[k].to_numpy(float) for k in ("High", "Low", "Close"))
    day = m.index.normalize()
    hours = m.index.hour.to_numpy()
    starts = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, m.n]
    for a, b in zip(starts[:-1], starts[1:]):
        asia = np.flatnonzero(hours[a:b] < 7) + a
        if asia.size < 24:
            continue
        hi, low = h[asia].max(), lo[asia].min()
        if (hi - low) / PIP < min_range_pips:
            continue
        for t in np.flatnonzero((hours[a:b] >= 7) & (hours[a:b] < 12)) + a:
            if c[t] > hi or c[t] < low:
                d = 1 if c[t] > hi else -1
                sig[t] = d if mode == "cont" else -d
                break                                                       # una sola señal por día
    return sig


def signals_h4(m: Market, k: int, q: float, mode: str, calib_end: int) -> np.ndarray:
    v = m.feats[f"x_eur_vs_dxy_{k}"].to_numpy(float)
    thr = float(np.nanquantile(np.abs(v[:calib_end]), q))                      # umbral = cuantil de |v| en descubrimiento (sin retornos)
    d = np.where(v > thr, 1, np.where(v < -thr, -1, 0)).astype(np.int8)       # v>0: EUR 'fuerte' frente a lo que implica DXY
    return -d if mode == "conv" else d


def signals_c1(m: Market, min_stop_pips: float, hours: tuple[int, int], prob: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    atr = m.feats["atr"].to_numpy(float)
    ok = (m.index.hour.to_numpy() >= hours[0]) & (m.index.hour.to_numpy() < hours[1]) & (atr / PIP >= min_stop_pips)
    return np.where(ok & (rng.random(m.n) < prob), rng.choice(np.array([-1, 1], np.int8), size=m.n), 0).astype(np.int8)


def make_signal(m: Market, v: Variant, calib_end: int) -> np.ndarray:
    p = v.p
    return {"H1_apertura_sesion": lambda: signals_h1(m, p["session"], p["bars_after_open"], p["mode"]),
            "H2_expansion_rango": lambda: signals_h2(m, p["z"], p["mode"]),
            "H3_ruptura_rango_asiatico": lambda: signals_h3(m, p["min_range_pips"], p["mode"]),
            "H4_EURUSD_vs_DXY": lambda: signals_h4(m, p["k"], p["q"], p["mode"], calib_end),
            "C1_control_filtro_costes": lambda: signals_c1(m, p["min_stop_pips"], p["hours"], p["prob"], p["seed"])}[v.hypothesis]()


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------

def run_signal(o: Outcomes, signal: np.ndarray, lo: int, hi: int, mult: float) -> tuple[np.ndarray, np.ndarray]:
    """Operaciones (índices de señal, R neto) con un solo trade abierto en [lo, hi): la salida también debe caer antes de ``hi``."""
    ex = o.exit_by_mult[mult]
    idx = np.arange(o.exec_ok.size)
    rows = np.flatnonzero((signal != 0) & o.exec_ok & (idx >= lo) & (idx < hi) & np.isfinite(o.r[mult][0]) & np.isfinite(o.r[mult][1]))
    if rows.size == 0:
        return rows, np.empty(0)
    side = np.where(signal[rows] > 0, 0, 1)
    ends = ex[side, rows]
    ok = ends < hi
    rows, side, ends = rows[ok], side[ok], ends[ok]
    keep = non_overlap(rows, ends)
    return rows[keep], o.r[mult][side[keep], rows[keep]]


def window_stats(rows: np.ndarray, r: np.ndarray, rx15: float | None = None, rx2: float | None = None) -> dict[str, float]:
    if r.size == 0:
        return {"n": 0, "mean_r": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "pf": np.nan, "win": np.nan, "max_dd": np.nan, "psr": np.nan}
    lo, hi = block_bootstrap_ci(r, 0.95, 1000, 10.0, seed=7) if r.size >= 10 else (np.nan, np.nan)
    gain, loss = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(r.size), "mean_r": float(r.mean()), "ci_lo": lo, "ci_hi": hi, "pf": float(gain / loss) if loss > 0 else np.inf, "win": float((r > 0).mean()),
            "max_dd": max_drawdown_from_pnl(r * 100.0, 10_000.0), "psr": probabilistic_sharpe_ratio(r, 0.0)}


def evaluate_variant(m: Market, v: Variant, b: Barrier, o: Outcomes, windows: dict[str, tuple[int, int]], folds: list[tuple[int, int]]) -> tuple[dict[str, Any], pd.DataFrame]:
    sig = make_signal(m, v, windows["disc"][1])
    row: dict[str, Any] = {"variant": v.vid, "hypothesis": v.hypothesis, "barrier": b.key, "params": json.dumps(dict(v.params), default=str), "signals": int((sig != 0).sum())}
    conf_trades = pd.DataFrame()
    for name, (lo, hi) in windows.items():
        per = {mm: run_signal(o, sig, lo, hi, mm) for mm in MULTS}
        s1 = window_stats(*per[1.0])
        row.update({f"{name}_{k}": val for k, val in s1.items()})
        row[f"{name}_mean_r_x1_5"] = float(per[1.5][1].mean()) if per[1.5][1].size else np.nan
        row[f"{name}_mean_r_x2"] = float(per[2.0][1].mean()) if per[2.0][1].size else np.nan
        row[f"{name}_n_x1_5"] = int(per[1.5][1].size)
        if name == "conf":
            rows, r = per[1.0]
            conf_trades = pd.DataFrame({"signal_time": m.index[rows], "r_net": r, "r_x1_5": [np.nan] * len(r)})
            # R ×1.5 por señal del calendario ×1.5 (para la serie diaria ×1.5 de la validación)
            conf_trades15 = pd.DataFrame({"signal_time": m.index[per[1.5][0]], "r": per[1.5][1]})
            fold_means, fold_n, fold_sum = [], [], []
            for a, z in folds:
                sel = (rows >= a) & (rows < z)
                fold_n.append(int(sel.sum()))
                fold_means.append(float(r[sel].mean()) if sel.any() else np.nan)
                fold_sum.append(float(r[sel].sum()))
            row["conf_fold_n"] = json.dumps(fold_n)
            row["conf_fold_mean_r"] = json.dumps(fold_means)
            row["conf_positive_folds"] = int(sum(1 for x in fold_means if np.isfinite(x) and x > 0))
            tot = sum(fold_sum)
            row["conf_best_fold_share_of_net_r"] = float(max(fold_sum) / tot) if tot > 0 else np.nan
            row["conf_daily15"] = conf_trades15.groupby(conf_trades15["signal_time"].dt.tz_convert("UTC").dt.normalize())["r"].sum().to_dict() if len(conf_trades15) else {}
    row["candidate_by_discovery"] = bool(row["disc_n"] >= MIN_CANDIDATE_TRADES and row["disc_mean_r"] > 0 and row["disc_mean_r_x1_5"] > 0 and row["disc_ci_lo"] > 0)
    return row, conf_trades


def windows_for(m: Market, horizon: int) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]]]:
    f = make_bar_folds(m.n_dev, 3, 4)
    oos_start = f[0].test[0]
    gap = max(h.horizon for h in BARRIERS) + 2
    folds = [(x.test[0], x.test[1]) for x in f]
    return {"disc": (0, oos_start - gap), "conf": (oos_start, m.n_dev)}, folds


def preregistration(m_full: Market, variants: list[Variant]) -> dict[str, Any]:
    payload = {"variants": [{"id": v.vid, "hypothesis": v.hypothesis, "params": dict(v.params)} for v in variants], "barriers": [b.key for b in BARRIERS],
               "min_candidate_trades": MIN_CANDIDATE_TRADES, "blocked": [b[0] for b in BLOCKED]}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {**payload, "rationale": RATIONALE, "grid_hash": h, "fingerprint": data_fingerprint(m_full), "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "holdout": "sealed_not_read", "protocol": __doc__}


def run(out_dir: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    m_full = load_market()
    m = dev_market(m_full)
    variants = build_variants()
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = preregistration(m_full, variants)
    (out_dir / "PREREGISTRATION.json").write_text(json.dumps(pre, indent=1, default=str, ensure_ascii=False), encoding="utf-8")   # ANTES de calcular nada
    rows, daily = [], {}
    for b in BARRIERS:
        o = compute_outcomes(m, b, MULTS)
        windows, folds = windows_for(m, b.horizon)
        for v in variants:
            row, conf = evaluate_variant(m, v, b, o, windows, folds)
            d15 = row.pop("conf_daily15")
            key = f"{v.vid}|{b.key}"
            row["experiment_id"] = key
            row["config_hash"] = hashlib.sha256((pre["grid_hash"] + key).encode()).hexdigest()[:16]
            rows.append(row)
            if len(conf):
                daily[key] = conf.groupby(conf["signal_time"].dt.tz_convert("UTC").dt.normalize())["r_net"].sum()
            else:
                daily[key] = pd.Series(dtype=float)
            daily[key + "|x1.5"] = pd.Series(d15, dtype=float)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "results.csv", index=False)
    days = pd.DatetimeIndex(m.index[windows["conf"][0]:m.n_dev].normalize().unique())
    x1 = pd.DataFrame({k: v.reindex(days).fillna(0.0) for k, v in daily.items() if not k.endswith("|x1.5")})
    x15 = pd.DataFrame({k[:-5]: v.reindex(days).fillna(0.0) for k, v in daily.items() if k.endswith("|x1.5")})
    x1.index.name = x15.index.name = "date"
    x1.to_csv(out_dir / "oos_daily_r.csv")
    x15.to_csv(out_dir / "oos_daily_r_x1_5.csv")
    with open(PROJECT_ROOT / "reports" / "hypotheses_registry.jsonl", "a", encoding="utf-8") as fh:
        for rec in res.to_dict("records"):
            fh.write(json.dumps({"run_id": out_dir.name, "grid_hash": pre["grid_hash"], **{k: (None if isinstance(x, float) and not np.isfinite(x) else x) for k, x in rec.items()}},
                                default=str, ensure_ascii=False) + "\n")
    summary = {"run_id": out_dir.name, "grid_hash": pre["grid_hash"], "n_variants": len(variants), "n_experiments": len(res), "candidates_by_discovery": int(res["candidate_by_discovery"].sum()),
               "confirmed_positive_x1": int(((res["candidate_by_discovery"]) & (res["conf_mean_r"] > 0)).sum()), "runtime_seconds": round(time.perf_counter() - t0, 1),
               "windows": {k: [str(m.index[a]), str(m.index[min(z, m.n) - 1])] for k, (a, z) in windows.items()}, "holdout_rows_read": 0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "HYPOTHESES_LATEST.json").write_text(json.dumps({"run_id": out_dir.name, "path": str(out_dir)}), encoding="utf-8")
    write_markdown(summary, res, pre, PROJECT_ROOT / "docs" / "AUDITORIA_HIPOTESIS_ECONOMICAS.md")
    return summary


def _md(df: pd.DataFrame, nd: int = 3) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{nd}g}"
        return str(v)
    cols = list(df.columns)
    return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")) + "\n"


def write_markdown(summary: dict[str, Any], res: pd.DataFrame, pre: dict[str, Any], path: Path) -> None:
    L = ["# Hipótesis económicas pre-registradas (descubrimiento → confirmación)", "",
         f"> Generado por `python -m ml_trading_pipeline.hypotheses` (corrida `{summary['run_id']}`, hash de la cuadrícula `{summary['grid_hash']}` escrito **antes** de calcular). "
         f"Descubrimiento: {summary['windows']['disc'][0]} → {summary['windows']['disc'][1]}; confirmación: {summary['windows']['conf'][0]} → {summary['windows']['conf'][1]}. "
         "Holdout sellado: 0 filas leídas.", "",
         "## 1. Resultado global", "",
         f"* {summary['n_variants']} variantes × {len(BARRIERS)} barreras = {summary['n_experiments']} experimentos.",
         f"* Candidatas por descubrimiento (≥ {MIN_CANDIDATE_TRADES} operaciones, expectativa > 0 a ×1 y ×1.5 y límite inferior 95 % > 0): **{summary['candidates_by_discovery']}**.",
         f"* De ellas, con expectativa > 0 en la confirmación: **{summary['confirmed_positive_x1']}**.", "",
         "## 2. Hipótesis y justificación", ""]
    L += [f"* **{h}** — {txt}" for h, txt in RATIONALE.items()]
    L += ["", "## 3. Todas las variantes (se reportan todas; ninguna se omite por su resultado)", ""]
    cols = ["experiment_id", "signals", "disc_n", "disc_mean_r", "disc_mean_r_x1_5", "disc_ci_lo", "candidate_by_discovery", "conf_n", "conf_mean_r", "conf_mean_r_x1_5", "conf_ci_lo",
            "conf_ci_hi", "conf_pf", "conf_positive_folds"]
    L += [_md(res[cols].sort_values("experiment_id")), ""]
    best = res.sort_values("conf_mean_r", ascending=False).head(5)[["experiment_id", "conf_n", "conf_mean_r", "conf_ci_lo", "conf_ci_hi", "disc_mean_r", "candidate_by_discovery"]]
    L += ["## 4. Las cinco mejores en confirmación (solo informativo: elegirlas por esto sería seleccionar con el test)", "", _md(best), "",
          "Con 50 experimentos, el mejor resultado esperado **por azar** es positivo: lo que cuenta es el Reality Check/SPA conjunto (ver `AUDITORIA_MULTIPLICIDAD.md`).", "",
          "## 5. Hipótesis no ejecutables sin datos externos", ""]
    L += [f"* **{k}** — {d}. Falta: {need}." for k, d, need in BLOCKED]
    L += ["", "No se ha descargado ni inventado ningún dato macro: hacerlo requiere fuente, licencia, `release_time` UTC, `available_at`, prueba de join backward y verificación de que no hay revisiones futuras "
          "(ver `macro.py`, listo para consumir el archivo).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else PROJECT_ROOT / "reports" / "hypotheses" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    s = run(out)
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
