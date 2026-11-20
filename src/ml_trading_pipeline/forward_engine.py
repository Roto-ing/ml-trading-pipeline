"""Motor causal del paper forward (sin órdenes reales): velas M15 cerradas → barras H1/H4 → señales de candidatos CONGELADOS → operaciones hipotéticas.

Es una función pura de (velas M15, registro de candidatos, quotes observados): no lee desarrollo ni holdout, no reentrena, no llama a ningún bróker. Reutiliza
exactamente las piezas de la investigación (``htf_research.htf_bars/htf_features/make_signal``, ``execution.check_exit/settle/entry_fill/barriers``, el contrato
de costes de ``labeling.default_costs`` y la capa de órdenes pendientes ``pending_orders``), de modo que el motor forward y el batch de investigación comparten
reglas y costes; ``tests/test_paper_forward.py`` lo demuestra con una prueba de equivalencia sobre barras históricas.

Reglas de causalidad (todas verificadas por pruebas):

* la fila de una barra ``t`` solo usa barras ≤ ``t``; añadir o alterar barras futuras no cambia ninguna señal anterior;
* una barra H1/H4 se *finaliza* cuando está completa (todas sus velas M15) o cuando ya existe una barra posterior (no pueden llegar más velas); solo las barras
  completas con ratio de volatilidad ≥ puerta pueden emitir señal (la barra parcial no);
* la señal nace al cierre de ``t`` y la entrada es el Open de ``t+1`` si esa barra es la contigua (``t + TF``); si no lo es, la orden se cancela
  (``next_bar_not_contiguous``) y no bloquea nada, igual que ``htf_research.exec_mask``;
* un solo trade abierto por candidato: una señal solo se acepta si ``t ≥ salida`` del trade anterior (la salida de la misma barra se procesa antes que la señal);
  un trade aún abierto bloquea las señales siguientes (en el batch esto equivale a ``hypotheses.run_signal`` salvo en la cola de la serie).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.special import expit

from . import htf_research as H
from .alpha_data import Barrier, Market, trade_spec
from .execution import barriers as exec_barriers
from .execution import check_exit, entry_fill, settle
from .labeling import default_costs
from .market import Quote
from .pending_orders import CANCELLED, FILLED, WAIT, ExecutionTolerance, FillDecision, PendingOrder, evaluate_quote, execution_record, fill_price, reconcile_execution

ENGINE_VERSION = "forward-engine-v1"
COST_MULTS = (1.0, 1.5, 2.0)
SYMBOL = "EURUSD"
BIG = 1 << 60                                          # «el trade sigue abierto»: bloquea todas las señales posteriores
FEATURE_COLUMNS = ("atr", "atr_volatility_ratio", "ret_1", "ret_4", "ret_16", "ret_32", "dist_sma50", "tr_ratio", "body_sign")
ASSUMED_SPREAD_PIPS = 0.8
OBSERVABLE_WINDOW = pd.Timedelta(hours=1)               # hay quotes registrados alrededor de la entrada ⇒ el grabador estaba vivo
STALE_LOOKBACK = pd.Timedelta(minutes=5)


# ---------------------------------------------------------------------------
# Candidatos congelados
# ---------------------------------------------------------------------------

def barrier_of(c: Mapping[str, Any]) -> Barrier:
    b = c["barrier"]
    return Barrier(int(b["horizon"]), float(b["tp"]), float(b["sl"]))


def min_vol_ratio() -> float:
    return float(trade_spec(Barrier(16, H.NO_TP, 2.0)).min_volatility_ratio)


def predict_frozen(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    """Probabilidad de subida con los parámetros congelados (``StandardScaler`` + ``LogisticRegression``): ``expit(((x − μ) / σ)·w + b)``."""
    z = ((X - np.asarray(model["mean"], float)) / np.asarray(model["scale"], float)) @ np.asarray(model["coef"], float) + float(model["intercept"])
    return expit(z)


def fit_h2(mt: Market, w: "H.Windows", horizon: int) -> dict[str, Any]:
    """Reajusta el modelo H2 EXACTAMENTE como ``htf_research.run_h2`` (70 % inicial del descubrimiento) y devuelve sus parámetros. Solo se usa al congelar el registro;
    ``paper_forward.freeze`` comprueba que reproduce los resultados guardados de ``run_h2`` antes de aceptarlo."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n, h = mt.n, horizon
    c, op = mt.data["Close"].to_numpy(float), mt.data["Open"].to_numpy(float)
    X = mt.feats[list(H.H2_FEATURES)].to_numpy(float)
    t = np.arange(n)
    y = np.full(n, np.nan)
    y[: n - h] = (c[h:] > op[1: n - h + 1]).astype(float)
    elig = H.exec_mask(mt, 0.0) & np.isfinite(X).all(axis=1) & np.isfinite(y)
    a = int(H.H2_INNER_TRAIN * w.disc[1])
    tr = elig & (t + h < a)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300))
    pipe.fit(X[tr], y[tr])
    sc, lr = pipe.steps[0][1], pipe.steps[1][1]
    model = {"features": list(H.H2_FEATURES), "mean": [float(x) for x in sc.mean_], "scale": [float(x) for x in sc.scale_], "coef": [float(x) for x in lr.coef_[0]],
             "intercept": float(lr.intercept_[0]), "C": 0.05, "train_rows": int(tr.sum()), "inner_train_end": int(a), "horizon": int(h)}
    p_sklearn = pipe.predict_proba(X[elig])[:, 1]
    model["max_abs_diff_vs_sklearn"] = float(np.max(np.abs(predict_frozen(model, X[elig]) - p_sklearn))) if elig.any() else 0.0
    return model


# ---------------------------------------------------------------------------
# Barras y variables
# ---------------------------------------------------------------------------

def batch_h2_signal(mt: Market, model: Mapping[str, Any], horizon: int, threshold: float) -> np.ndarray:
    """Señal H2 EXACTAMENTE como ``htf_research.run_h2`` (probabilidad solo en las filas elegibles del batch, que exigen la etiqueta futura): solo sirve para comprobar que el
    modelo congelado reproduce la investigación; el motor forward usa ``candidate_arrays`` (sin etiqueta)."""
    n, h = mt.n, horizon
    c, op = mt.data["Close"].to_numpy(float), mt.data["Open"].to_numpy(float)
    X = mt.feats[list(model["features"])].to_numpy(float)
    y = np.full(n, np.nan)
    y[: n - h] = (c[h:] > op[1: n - h + 1]).astype(float)
    elig = H.exec_mask(mt, 0.0) & np.isfinite(X).all(axis=1) & np.isfinite(y)
    p = np.full(n, np.nan)
    p[elig] = predict_frozen(model, X[elig])
    return np.where(p >= threshold, 1, np.where(p <= 1 - threshold, -1, 0)).astype(np.int8)


def forward_market(m15: pd.DataFrame) -> Market:
    n = len(m15)
    return Market(data=m15, feats=pd.DataFrame(index=m15.index), data_hashes={}, n=n, n_dev=n, hold_start=n, cut_time=m15.index[-1] if n else pd.NaT, primary=np.zeros(n, np.int8))


@dataclass
class TfView:
    tf: str
    mt: Market                  # barras H1/H4 con variables; la última puede estar aún en formación
    final: np.ndarray           # barra completa, o con barra posterior: no pueden llegar más velas
    n_final: int                # barras [0, n_final) finalizadas

    @property
    def tf_delta(self) -> pd.Timedelta:
        return pd.Timedelta(seconds=H.TF_SECONDS[self.tf])


def tf_view(m15: pd.DataFrame, tf: str) -> TfView:
    mt = H.build_htf_market(forward_market(m15), tf)
    complete = mt.feats["complete"].to_numpy() == 1.0
    final = complete.copy()
    if final.size:
        final[:-1] = True
    return TfView(tf, mt, final, int(final.sum()) if final.size == 0 or final[-1] else int(final.size - 1))


def decision_mask(view: TfView, gate: float) -> np.ndarray:
    """Barra completa con ratio de volatilidad finito ≥ max(puerta, contrato) y ATR válido (equivale a ``exec_mask`` sin la contigüidad, que se resuelve al llenar)."""
    f = view.mt.feats
    ratio, atr = f["atr_volatility_ratio"].to_numpy(float), f["atr"].to_numpy(float)
    return (f["complete"].to_numpy() == 1.0) & np.isfinite(ratio) & (ratio >= max(float(gate), min_vol_ratio())) & np.isfinite(atr) & (atr > 0)


def warm_mask(view: TfView) -> np.ndarray:
    X = view.mt.feats[list(H.H2_FEATURES)].to_numpy(float)
    return np.isfinite(X).all(axis=1)


def candidate_arrays(view: TfView, c: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(señal, decisión_ok, p_up)`` por barra para un candidato congelado."""
    gate = float(c["gate"])
    if c["kind"] == "rule":
        if c["rule"].startswith(("BIAS", "RANDOM")):
            raise ValueError(f"regla no soportada en forward: {c['rule']} (requiere tablas/semillas dependientes del tamaño de la muestra)")
        sig, _ = H.make_signal(view.mt, H.Variant(c["tf"], c["rule"], barrier_of(c), gate), 0)
        return sig.astype(np.int8), decision_mask(view, gate), np.full(len(sig), np.nan)
    if c["kind"] == "h2":
        model = c["model"]
        X = view.mt.feats[list(model["features"])].to_numpy(float)
        finite = np.isfinite(X).all(axis=1)
        p = np.full(len(X), np.nan)
        if finite.any():
            p[finite] = predict_frozen(model, X[finite])
        th = float(c["threshold"])
        sig = np.where(p >= th, 1, np.where(p <= 1 - th, -1, 0)).astype(np.int8)
        return sig, decision_mask(view, gate) & finite, p
    raise ValueError(f"tipo de candidato desconocido: {c['kind']}")


# ---------------------------------------------------------------------------
# Operaciones hipotéticas con el contrato único
# ---------------------------------------------------------------------------

def resolve(d: int, filled: float, atr_sig: float, spec: Any, costs: Any, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, entry_idx: int, limit: int) -> dict[str, Any]:
    """Recorre las barras finalizadas ``[entry_idx, limit)`` con ``check_exit``/``settle`` (las mismas funciones que el kernel de etiquetado). ``open=True`` si aún no hay salida."""
    stop_px, tp_px = exec_barriers(d, filled, atr_sig, spec)
    stop_pips = abs(filled - stop_px) / costs.pip_size
    horizon = spec.max_holding_bars
    for k in range(entry_idx, min(limit, entry_idx + horizon)):
        out = check_exit(d, stop_px, tp_px, hi[k], lo[k], cl[k], k - entry_idx + 1, horizon)
        if out is not None:
            reason, raw_exit = out
            s = settle(d, filled, raw_exit, 1.0, stop_pips, costs)
            return {"open": False, "exit_idx": k, "reason": reason, "bars_held": k - entry_idx + 1, "exit_raw": float(raw_exit), "net_pips": float(s["net_pips"]), "r": float(s["r_multiple"]),
                    "stop": float(stop_px), "take_profit": float(tp_px), "stop_pips": float(stop_pips), "cost_pips": float(s["cost_pips"])}
    return {"open": True, "stop": float(stop_px), "take_profit": float(tp_px), "stop_pips": float(stop_pips)}


def simulate_chain(view: TfView, c: Mapping[str, Any], sig: np.ndarray, ok: np.ndarray, mult: float) -> dict[str, Any]:
    """Cadena secuencial de un candidato con un solo trade abierto y el multiplicador de coste ``mult`` (cada multiplicador tiene su propio calendario, como en la investigación)."""
    mt, n, nf = view.mt, view.mt.n, view.n_final
    spec = trade_spec(barrier_of(c))
    costs = default_costs(spec).scaled(mult)
    start = mt.index
    o, hi, lo, cl = (mt.data[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = mt.feats["atr"].to_numpy(float)
    rows = np.flatnonzero((sig != 0) & ok & (np.arange(n) < nf))
    busy = -1
    decisions: dict[int, tuple[bool, str]] = {}
    orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    open_trade: dict[str, Any] | None = None
    for t in map(int, rows):
        if t < busy:
            decisions[t] = (False, "open_trade")
            continue
        d = 1 if sig[t] > 0 else -1
        expected = start[t] + view.tf_delta
        order: dict[str, Any] = {"t": t, "d": d, "expected": expected, "signal_close": float(cl[t]), "atr": float(atr[t]), "entry_idx": None, "status": "PENDING_NEXT_BAR", "reason": ""}
        decisions[t] = (True, "")
        orders.append(order)
        if t + 1 >= n:                                   # la barra t+1 aún no existe: orden pendiente (no genera evento todavía)
            continue
        if start[t + 1] != expected:                     # la siguiente barra no es la contigua (cierre de mercado/hueco): cancelada, no bloquea
            order.update(status="NOT_EXECUTABLE", reason="next_bar_not_contiguous")
            continue
        e = t + 1
        raw = float(o[e])
        filled = float(entry_fill(d, raw, costs))
        res = resolve(d, filled, float(atr[t]), spec, costs, hi, lo, cl, e, nf)
        order.update(status="ENTERED", entry_idx=e, raw_entry=raw, filled=filled)
        if res["open"]:
            busy = BIG
            open_trade = {"t": t, "d": d, "e": e, "raw_entry": raw, "filled": filled, **res}
            continue
        busy = res["exit_idx"]
        trades.append({"t": t, "d": d, "e": e, "raw_entry": raw, "filled": filled, "mult": mult, "cost_r": float(costs.round_trip_cost_pips / res["stop_pips"]) if res["stop_pips"] > 0 else np.nan,
                       "atr": float(atr[t]), **res})
    return {"decisions": decisions, "orders": orders, "trades": trades, "open_trade": open_trade, "costs": costs, "spec": spec}


# ---------------------------------------------------------------------------
# Ejecución observada (quotes grabados) — mismo contrato que la capa de órdenes pendientes del live
# ---------------------------------------------------------------------------

def _quote_for(quotes: pd.DataFrame | None, expected: pd.Timestamp, tol: ExecutionTolerance) -> tuple[bool, Quote | None]:
    """``(observable, quote)``: el primer quote con ``time ≥ expected`` (o el último previo si solo hay quotes viejos). ``observable`` = había quotes registrados alrededor de la entrada."""
    if quotes is None or quotes.empty:
        return False, None
    t = quotes["time"]
    if not ((t >= expected - OBSERVABLE_WINDOW) & (t <= expected + OBSERVABLE_WINDOW)).any():
        return False, None
    after = quotes[(t >= expected) & (t <= expected + pd.Timedelta(hours=1))]
    if len(after):
        r = after.iloc[0]
        return True, Quote(float(r["bid"]), float(r["ask"]), pd.Timestamp(r["time"]))
    before = quotes[(t < expected) & (t >= expected - STALE_LOOKBACK)]
    if len(before):
        r = before.iloc[-1]
        return True, Quote(float(r["bid"]), float(r["ask"]), pd.Timestamp(r["time"]))
    return True, None


def observe_orders(chain: Mapping[str, Any], c: Mapping[str, Any], view: TfView, quotes: pd.DataFrame | None, data_clock: pd.Timestamp, tol: ExecutionTolerance,
                   registry_sha: str, p_up: np.ndarray) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Filas ``EXECUTION``/``RECONCILED`` (esquema de ``runtime/execution_audit.csv``) por orden y el detalle observado por barra de señal (para enlazarlo a la operación)."""
    mt = view.mt
    start, o = mt.index, mt.data["Open"].to_numpy(float)
    rows: list[dict[str, Any]] = []
    detail: dict[int, dict[str, Any]] = {}
    costs1 = default_costs(chain["spec"])
    for od in chain["orders"]:
        t, d, expected = od["t"], od["d"], od["expected"]
        order = PendingOrder(order_id=f"ord|{c['id']}|{start[t].isoformat()}", symbol=SYMBOL, timeframe=c["tf"], signal_time=start[t].isoformat(), expected_entry_time=expected.isoformat(),
                             direction=d, signal_close=od["signal_close"], atr=od["atr"], probability=float(p_up[t]) if np.isfinite(p_up[t]) else 0.0, model_version=registry_sha,
                             created_utc=expected.isoformat(), extra={"candidate_id": c["id"], "tf": c["tf"]})
        extra = {"candidate_id": c["id"], "tf": c["tf"]}
        if od["status"] == "NOT_EXECUTABLE":
            rows.append({**execution_record(order, FillDecision(CANCELLED, od["reason"]), "EXECUTION", None, ASSUMED_SPREAD_PIPS), **extra})
            detail[t] = {"obs_status": CANCELLED, "obs_reason": od["reason"]}
            continue
        observable, q = _quote_for(quotes, expected, tol)
        if not observable:
            continue                                       # el grabador de quotes no estaba activo: no se inventa ningún fill
        if q is None:
            if data_clock <= tol.deadline(expected):
                continue                                   # todavía dentro de la ventana de ejecución
            dec = FillDecision(CANCELLED, "no_valid_quote_in_window")
        else:
            qt = pd.Timestamp(q.timestamp)
            # un quote de la vela anterior no ejecuta nada: la orden solo caduca cuando el reloj de datos supera su plazo; si ya pasó, queda cancelada
            dec = evaluate_quote(order, q, tol, now=qt if qt >= expected else data_clock, pip_size=costs1.pip_size)
            if dec.status == WAIT:
                continue                                   # todavía dentro de la ventana de ejecución: sin fila hasta que llegue un quote de la nueva vela
        fill = fill_price(order, dec, replace(costs1, spread_pips=dec.spread_pips)) if dec.status == FILLED and dec.spread_pips is not None else None
        rec = {**execution_record(order, dec, "EXECUTION", fill, ASSUMED_SPREAD_PIPS), **extra}
        rows.append(rec)
        info: dict[str, Any] = {"obs_status": dec.status, "obs_reason": dec.reason, "obs_spread_pips": dec.spread_pips, "obs_entry_fill": fill}
        if od["status"] == "ENTERED" and dec.status == FILLED:
            rec2 = {**reconcile_execution(rec, float(o[od["entry_idx"]]), d, ASSUMED_SPREAD_PIPS, costs1.pip_size), **extra}
            rows.append(rec2)
            info["entry_slip_vs_contract_pips"] = rec2["entry_slippage_vs_contract_pips"]
        detail[t] = info
    return rows, detail


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------

def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).isoformat()


def htf_table(view: TfView) -> pd.DataFrame:
    mt, nf = view.mt, view.n_final
    d = mt.data.iloc[:nf]
    f = mt.feats.iloc[:nf]
    out = pd.DataFrame({"tf": view.tf, "bar_open": [_iso(x) for x in d.index], "bar_close": [_iso(x + view.tf_delta) for x in d.index], "open": d["Open"].to_numpy(), "high": d["High"].to_numpy(),
                        "low": d["Low"].to_numpy(), "close": d["Close"].to_numpy(), "n_sub": d["n_sub"].to_numpy(), "complete": f["complete"].to_numpy(), "warm": warm_mask(view)[:nf]})
    for k in FEATURE_COLUMNS:
        out[k] = f[k].to_numpy(float)
    return out


def run_candidates(m15: pd.DataFrame, candidates: list[Mapping[str, Any]], quotes: pd.DataFrame | None = None, registry_sha: str = "", tol: ExecutionTolerance | None = None,
                   tables: bool = True) -> dict[str, Any]:
    """Repite desde cero (determinista) la cadena completa sobre ``m15`` para todos los candidatos. ``quotes``: marco con ``time`` (UTC), ``bid`` y ``ask``."""
    tol = tol or ExecutionTolerance()
    out: dict[str, Any] = {"htf_bars": [], "signals": [], "execution_audit": [], "trades": [], "open_trades": [], "meta": {}}
    if m15.empty:
        return {**out, "htf_bars": pd.DataFrame(), "signals": pd.DataFrame(), "execution_audit": pd.DataFrame(), "trades": pd.DataFrame(), "open_trades": pd.DataFrame(), "chains": {},
                "meta": {"n_m15": 0, "data_clock": None}}
    data_clock = m15.index[-1] + pd.Timedelta(minutes=15)
    if quotes is not None and len(quotes):
        data_clock = max(data_clock, pd.Timestamp(quotes["time"].max()))
    views = {tf: tf_view(m15, tf) for tf in sorted({c["tf"] for c in candidates})}
    chains: dict[str, dict[str, Any]] = {}
    if tables:
        out["htf_bars"] = [htf_table(v) for v in views.values()]
    for c in candidates:
        v = views[c["tf"]]
        sig, ok, p = candidate_arrays(v, c)
        by_mult = {m: simulate_chain(v, c, sig, ok, m) for m in COST_MULTS}
        chains[c["id"]] = {"view": v, "sig": sig, "ok": ok, "p": p, "by_mult": by_mult}
        if not tables:
            continue
        ch1 = by_mult[1.0]
        exec_rows, obs = observe_orders(ch1, c, v, quotes, data_clock, tol, registry_sha, p)
        out["execution_audit"] += exec_rows
        nf, mt = v.n_final, v.mt
        start = mt.index[:nf]
        complete = mt.feats["complete"].to_numpy()[:nf] == 1.0
        warm = warm_mask(v)[:nf]
        s = sig[:nf]
        reason = np.full(nf, "", dtype=object)
        nosig = s == 0
        reason[nosig] = np.where(warm[nosig], "no_signal", "warmup")
        has = ~nosig
        ratio_ok = np.isfinite(mt.feats["atr_volatility_ratio"].to_numpy(float)[:nf])
        reason[has & ~complete] = "incomplete_bar"
        reason[has & complete & ~ok[:nf] & ~ratio_ok] = "warmup"
        reason[has & complete & ~ok[:nf] & ratio_ok] = "volatility_gate"
        taken = np.zeros(nf, bool)
        for t, (tk, why) in ch1["decisions"].items():
            if t < nf:
                taken[t] = tk
                reason[t] = "" if tk else why
        out["signals"].append(pd.DataFrame({"candidate_id": c["id"], "tf": c["tf"], "signal_bar_open": [_iso(x) for x in start], "decision_time": [_iso(x + v.tf_delta) for x in start],
                                            "signal": s.astype(int), "p_up": p[:nf], "decision_ok": ok[:nf], "taken": taken, "reason": reason, "registry_sha256": registry_sha}))
        for m, ch in by_mult.items():
            for tr in ch["trades"]:
                t, e, x = tr["t"], tr["e"], tr["exit_idx"]
                row = {"trade_id": f"{c['id']}|x{m:g}|{_iso(mt.index[t])}", "candidate_id": c["id"], "tf": c["tf"], "cost_mult": m, "side": "LONG" if tr["d"] > 0 else "SHORT",
                       "signal_bar_open": _iso(mt.index[t]), "entry_time": _iso(mt.index[e]), "exit_bar_open": _iso(mt.index[x]), "exit_time": _iso(mt.index[x] + v.tf_delta),
                       "exit_reason": tr["reason"], "bars_held": tr["bars_held"], "entry_raw": tr["raw_entry"], "entry_fill": tr["filled"], "stop": tr["stop"], "take_profit": tr["take_profit"],
                       "atr_signal": tr["atr"], "stop_pips": tr["stop_pips"], "exit_raw": tr["exit_raw"], "net_pips": tr["net_pips"], "r_net": tr["r"], "cost_r": tr["cost_r"],
                       "obs_status": None, "obs_reason": None, "obs_spread_pips": np.nan, "obs_entry_fill": np.nan, "entry_slip_vs_contract_pips": np.nan, "r_obs_entry": np.nan}
                if m == 1.0 and t in obs:
                    ob = obs[t]
                    row.update(obs_status=ob.get("obs_status"), obs_reason=ob.get("obs_reason"), obs_spread_pips=ob.get("obs_spread_pips") if ob.get("obs_spread_pips") is not None else np.nan,
                               obs_entry_fill=ob.get("obs_entry_fill") if ob.get("obs_entry_fill") is not None else np.nan)
                    slip = ob.get("entry_slip_vs_contract_pips")
                    if slip is not None and np.isfinite(slip):
                        row["entry_slip_vs_contract_pips"] = float(slip)
                        row["r_obs_entry"] = float((tr["net_pips"] - slip) / tr["stop_pips"]) if tr["stop_pips"] > 0 else np.nan
                out["trades"].append(row)
        ot = by_mult[1.0]["open_trade"]
        if ot is not None:
            last = float(mt.data["Close"].to_numpy(float)[nf - 1]) if nf else np.nan
            out["open_trades"].append({"candidate_id": c["id"], "tf": c["tf"], "side": "LONG" if ot["d"] > 0 else "SHORT", "signal_bar_open": _iso(mt.index[ot["t"]]), "entry_time": _iso(mt.index[ot["e"]]),
                                       "entry_fill": ot["filled"], "stop": ot["stop"], "take_profit": ot["take_profit"], "bars_held": max(0, nf - ot["e"]), "last_close": last,
                                       "unrealized_r_mid": float(ot["d"] * (last - ot["filled"]) / 0.0001 / ot["stop_pips"]) if ot["stop_pips"] > 0 else np.nan})
    if tables:
        out["htf_bars"] = pd.concat(out["htf_bars"], ignore_index=True) if out["htf_bars"] else pd.DataFrame()
        out["signals"] = pd.concat(out["signals"], ignore_index=True) if out["signals"] else pd.DataFrame()
        out["execution_audit"] = pd.DataFrame(out["execution_audit"])
        out["trades"] = pd.DataFrame(out["trades"])
        out["open_trades"] = pd.DataFrame(out["open_trades"])
    out["chains"] = chains
    out["meta"] = {"n_m15": int(len(m15)), "first_m15": _iso(m15.index[0]), "last_m15": _iso(m15.index[-1]), "data_clock": _iso(data_clock),
                   "n_bars": {tf: int(v.mt.n) for tf, v in views.items()}, "n_final": {tf: int(v.n_final) for tf, v in views.items()}}
    return out


def warmup_bars(tf: str) -> int:
    """Barras HTF contiguas necesarias hasta que TODAS las variables (incluido el ratio de volatilidad con ventana de 100 ATR) son finitas. Se mide, no se supone."""
    rng = np.random.default_rng(0)
    n = 600 * H.TF_SUB[tf]
    idx = pd.date_range("2030-01-07", periods=n, freq="15min", tz="UTC")
    c = 1.1 + np.cumsum(rng.normal(0, 1e-4, n))
    m15 = pd.DataFrame({"Open": c, "High": c + 2e-4, "Low": c - 2e-4, "Close": c, "Volume": 1.0}, index=idx)
    v = tf_view(m15, tf)
    w = warm_mask(v) & np.isfinite(v.mt.feats["atr_volatility_ratio"].to_numpy(float))
    return int(np.argmax(w)) + 1
