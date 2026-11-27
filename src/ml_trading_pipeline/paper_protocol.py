# Este archivo: protocolo del paper forward y sus adendas (reglas fijas).
"""Protocolo operativo y de promoción del paper forward: adenda 1 al registro congelado.

El registro (``REGISTRY.json``) NO se modifica. Esta adenda fija, ANTES de que exista un solo dato forward, tres cosas que el registro no decía con el detalle necesario:

* cómo se clasifica la ejecución observada (spread artificialmente cero de una demo ⇒ observación no apta para promoción; la comisión no es observable sin enviar órdenes,
  así que el coste pre-registrado es solo una referencia y nunca un sustituto de la ejecución real);
* las puertas de promoción P1–P12 (nunca se promueve de forma automática: ``VALIDATED`` exige decisión humana y un registro nuevo);
* los umbrales de presentación (no se declaran resultados con muestras pequeñas).

Todo lo que contiene SOLO endurece los criterios; ningún candidato, regla, hiperparámetro, coste, variable ni umbral del registro cambia. La adenda se escribe una sola vez (modo ``x``,
solo lectura) con su hash; si las constantes de este módulo cambian después, ``paper_forward verify`` y ``process`` lo detectan y se niegan a seguir (``addendum_drift``).

**Adenda 2 (cuentas de spread cero con comisión conocida, «commission-only»).** Es una decisión humana explícita posterior, encadenada por hash a la adenda 1, y a diferencia de esta NO se
limita a endurecer: para una cuenta cuyo coste real es comisión pura (spread ≈ 0) permite que las entradas observadas con spread ≈ 0 cuenten como ``VALID_FORWARD`` *por atestado* y
sustituye el límite por componente de P12 por un límite de coste TOTAL (spread + comisión ≤ coste total del contrato). Nada de ello toca el registro, los candidatos, el coste del contrato
(las puertas se siguen calculando con 1.5 pip) ni los umbrales P1-P11, y exige un atestado de costes registrado en una cadena de hashes (``COST_ATTESTATION_LOG.jsonl``). Las constantes
de la adenda 1 no cambian (su deriva se sigue midiendo igual); las de la adenda 2 viven aparte (``COMMISSION_ONLY_PROTOCOL``) y tienen su propia deriva.

Este módulo no importa nada de ``paper_forward`` (lo importan ``paper_forward``, ``paper_mt5``, ``paper_health``, ``paper_reports`` y ``paper_promotion``).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ADDENDUM_SCHEMA = "paper-forward-protocol-addendum-v1"
ADDENDUM_FILE = "PROTOCOL_ADDENDUM_1.json"
ATTESTATION_FILE = "COST_ATTESTATION.json"

# --- ejecución observada: spread artificialmente cero y comisión no observable -------------------------------------------------------------------
ZERO_SPREAD_EPS_PIPS = 0.05             # un fill observado con spread < 0.05 pip (< 0.5 punto) no se considera una observación de coste realista
ZERO_SPREAD_MAX_SHARE = 0.50            # si ≥ 50 % de los fills observados de un candidato son «spread cero», sus observaciones de coste no son aptas para promoción
ASSUMED_COSTS = {"spread_pips": 0.8, "round_trip_commission_usd_per_lot": 7.0, "round_trip_commission_pips": 0.7}
NOTIONAL_RISK_USD = 100.0               # PnL nocional por 1 R (1 % de 10 000 USD, como en la investigación); NO es PnL de una cuenta

# --- presentación ---------------------------------------------------------------------------------------------------------------------------
MIN_REPORT_N = 30                       # con menos operaciones no se publica ninguna estimación (media, IC, PF...): solo recuentos
MIN_SESSION_TRADES = 20
N_TIME_BLOCKS = 4
RESEARCH_WINDOW_DAYS = 589              # ventana de confirmación de investigación (2024-06-10 → 2026-01-20): referencia de ritmo de operaciones, no evidencia
ETA_MIN_DAYS_FOR_OBSERVED_PACE = 30
ETA_MIN_TRADES_FOR_OBSERVED_PACE = 10

SESSIONS = {"ASIA": (0, 7), "LONDON": (7, 13), "NEWYORK": (13, 21), "LATE": (21, 24)}      # horas UTC de la hora de entrada [inicio, fin)

EVIDENCE_CLASSES = ("VALID_FORWARD", "INFORMATIVE_NO_OBSERVED_QUOTE", "INFORMATIVE_ZERO_SPREAD", "EXCLUDED_NOT_EXECUTABLE")
EVIDENCE_CLASS_NOTE = {
    "VALID_FORWARD": "entrada observada (quote de la vela nueva, dentro de tolerancias, spread no artificial) y conciliada con Open[t+1]: única clase que cuenta para promoción",
    "INFORMATIVE_NO_OBSERVED_QUOTE": "operación de contrato (velas) sin quote observado en la entrada: informa el ritmo y el resultado de contrato, no sirve para promoción",
    "INFORMATIVE_ZERO_SPREAD": "el quote observado tiene spread ≈ 0 (típico de una demo): el coste pre-registrado se usa solo como referencia; no sirve para promoción",
    "EXCLUDED_NOT_EXECUTABLE": "orden cancelada, tardía o no ejecutable según las tolerancias de ejecución: no cuenta como evidencia válida",
}

# --- puertas de promoción (todas simultáneas, solo con datos forward posteriores al congelado) -------------------------------------------------
PROMOTION_GATES: dict[str, Any] = {
    "P1_min_valid_trades": 100,                          # operaciones VALID_FORWARD (ejecutables y auditadas)
    "P2_mean_r_gt": 0.0,                                 # expectativa neta > 0
    "P3_lcb95_gt": 0.0,                                  # límite inferior del IC95 % (bootstrap por bloques) > 0
    "P4_min_profit_factor": 1.10,
    "P5_min_positive_blocks": 3,                         # de 4 bloques cronológicos de igual tamaño
    "P5_max_best_block_share": 0.50,                     # ningún bloque aporta más de la mitad del R total
    "P6_leave_best_session_out_mean_r_gt": 0.0,          # sin la mejor sesión (si ≥ 2 sesiones con ≥ 20 operaciones) la expectativa sigue siendo > 0
    "P7_x1_5_min_trades": 100,
    "P7_x1_5_mean_r_gt": 0.0,                            # robustez con costes ×1.5
    "P8_max_drawdown_abs": 0.15,                         # drawdown de la curva de R con 1 % de riesgo por operación
    "P9_min_psr": 0.95,
    "P9_min_dsr": 0.90,
    "P9_n_trials": 5,                                    # candidatos congelados evaluados en paralelo
    "P9_lcb99_gt": 0.0,                                  # Bonferroni aproximado para 5 candidatos
    "P10_requires": "divergencia live evaluada y aceptada (protocolo del registro) + ledger íntegro + 0 discrepancias de re-cálculo",
    "P11_max_invalidating_incidents": 0,
    "P12_cost_attestation": {"max_avg_spread_pips": 0.8, "max_round_trip_commission_usd_per_lot": 7.0,
                             "note": "atestado humano con costes reales (cuenta real o demo con costes reales); el PAPER sin órdenes no puede observar la comisión"},
}

# incidentes que invalidan la evidencia forward (los cortes de conexión con velas recuperadas NO invalidan: reducen la cobertura de quotes)
INVALIDATING_EVENTS = ("time_convention_suspect", "bar_conflict", "replay_mismatch_sealed", "late_bars_rejected", "CODE_DRIFT", "LEDGER_CORRUPT", "TIME_CONVENTION_SUSPECT", "PROTOCOL_DRIFT",
                       "ADDENDUM_DRIFT")

# --- adenda 2: cuentas de spread cero con comisión conocida (commission-only) -------------------------------------------------------------------
# Ninguna de estas constantes forma parte de ``protocol_dict`` (adenda 1): la adenda 1 y su deriva no cambian. La adenda 2 las fija por separado.
ADDENDUM_2_SCHEMA = "paper-forward-protocol-addendum-v2"
ADDENDUM_2_FILE = "PROTOCOL_ADDENDUM_2.json"
ATTESTATION_LOG_FILE = "COST_ATTESTATION_LOG.jsonl"
COMMISSION_ONLY_ACCOUNT_TYPE = "zero_spread_commission_only"
USD_PER_PIP_PER_LOT = 10.0              # EURUSD: 100 000 unidades × 0.0001 = 10 USD por pip y lote; es la conversión que ya usa el registro (7 USD/lote = 0.7 pip)
CONTRACT_TOTAL_COST_PIPS = round(ASSUMED_COSTS["spread_pips"] + ASSUMED_COSTS["round_trip_commission_pips"], 6)      # 1.5 pip: no se modifica
COMMISSION_ONLY_PROTOCOL: dict[str, Any] = {
    "account_type": COMMISSION_ONLY_ACCOUNT_TYPE,
    "avg_spread_pips_lt": ZERO_SPREAD_EPS_PIPS,                    # la cuenta se declara de spread ≈ 0; con un spread medio ≥ 0.05 pip rigen los tipos de la adenda 1
    "round_trip_commission_usd_per_lot_gt": 0.0,                   # spread cero SIN comisión no es un coste real
    "usd_per_pip_per_lot": USD_PER_PIP_PER_LOT,
    "max_total_cost_pips": CONTRACT_TOTAL_COST_PIPS,               # spread + comisión atestados ≤ coste TOTAL del contrato (sustituye, solo aquí, al límite por componente de P12)
    "declared_total_tolerance_pips": 0.005,                        # si el atestado declara ``total_cost_pips_equivalent`` debe coincidir con el calculado
    "requires_recorded_attestation": True,                         # el atestado debe estar en la cadena de hashes y no haberse editado después
    "trade_entry_must_fall_in_attested_period": True,              # solo las entradas dentro de [period_start, period_end] quedan cubiertas
    "divergence_subtracts_commission_excess": True,                # ΔR observado − (comisión atestada − asumida)/stop: un spread cero no compensa una comisión mayor sin contarla
    "gate_statistics_cost": "contrato pre-registrado (0.8 pip + 7 USD/lote = 1.5 pip): el coste atestado nunca mejora r_net ni ninguna puerta P1-P11",
}
ADDENDUM_2_RELAXES = (
    "Clasificación: una entrada observada con spread < 0.05 pip (INFORMATIVE_ZERO_SPREAD en la adenda 1) cuenta como VALID_FORWARD para promoción SOLO si existe un atestado commission-only "
    "válido y registrado y la entrada cae en su periodo. El ledger no se reescribe: conserva la clase observada.",
    "Observación de coste: los fills de spread ≈ 0 cubiertos por ese atestado no cuentan para la cuota del 50 % que anulaba la divergencia (NOT_PROMOTABLE_ZERO_SPREAD).",
    "P12: para account_type = zero_spread_commission_only el límite por componente (spread ≤ 0.8 pip y comisión ≤ 7 USD/lote) se sustituye por coste total (spread + comisión/10) ≤ 1.5 pip, "
    "con spread medio < 0.05 pip y comisión > 0. Una comisión superior a 7 USD/lote es admisible si el total no supera el del contrato.",
)
ADDENDUM_2_UNCHANGED = (
    "Registro congelado, candidatos, reglas, hiperparámetros, variables, calendario y código de decisión.",
    "Coste del contrato (0.8 pip + 7 USD/lote = 1.5 pip; estrés ×1.5 y ×2): todas las puertas se calculan con él.",
    "Umbrales de las puertas P1-P11 y todas las constantes de la adenda 1 (su deriva se sigue comprobando).",
    "Tipos de cuenta 'real' y 'demo_with_real_costs' de la adenda 1 y su validación.",
    "Nada se promueve de forma automática: VALIDATED exige decisión humana, un registro nuevo y revisar la multiplicidad.",
)
ADDENDUM_2_SAFEGUARDS = (
    "El atestado debe registrarse en COST_ATTESTATION_LOG.jsonl (cadena de hashes); si el archivo se edita sin registrarlo deja de valer (vuelve a regir la adenda 1).",
    "Solo cubre entradas dentro del periodo atestado; fuera de él las observaciones de spread ≈ 0 vuelven a ser informativas hasta renovar el atestado.",
    "La divergencia entre contrato y ejecución observada (P10) resta a ΔR el exceso de la comisión atestada sobre la asumida.",
    "Si el atestado declara un coste total, debe coincidir con spread + comisión/10; un total superior a 1.5 pip se rechaza (el contrato sería optimista).",
)
ADDENDUM_2_LIMITS = (
    "El PAPER no envía órdenes: ni la comisión ni el spread de la cuenta real se observan. La veracidad del atestado es responsabilidad de quien lo firma.",
    "Una demo puede mostrar spread 0.00 de forma constante aunque la cuenta real lo amplíe en noticias o en el rollover: esa diferencia no es detectable aquí.",
    "Esta adenda se escribe después de iniciar la recolección; su campo ledger_state_at_creation deja constancia de cuántas operaciones existían en ese momento.",
)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Calendario FX y sesiones
# ---------------------------------------------------------------------------

def fx_market_open(ts: Any) -> bool:
    """Semana FX estándar: de domingo 17:00 a viernes 17:00 hora de Nueva York (22:00/21:00 UTC en invierno/verano). Ignora festivos y la pausa diaria de 5 minutos."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    ny = t.tz_convert("America/New_York")
    minutes = ny.hour * 60 + ny.minute
    wd = ny.dayofweek                                        # lunes = 0 … domingo = 6
    if wd == 5:
        return False
    if wd == 6:
        return minutes >= 17 * 60
    if wd == 4:
        return minutes < 17 * 60
    return True


def market_open_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """Versión vectorizada de ``fx_market_open`` para un índice UTC."""
    ny = index.tz_convert("America/New_York")
    minutes = ny.hour * 60 + ny.minute
    wd = ny.dayofweek
    return np.where(wd == 5, False, np.where(wd == 6, minutes >= 17 * 60, np.where(wd == 4, minutes < 17 * 60, True))).astype(bool)


def expected_m15_bars(start: Any, end: Any) -> int:
    """Número de velas M15 que el calendario FX estándar espera con apertura en ``[start, end)``."""
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    a = a.tz_localize("UTC") if a.tzinfo is None else a.tz_convert("UTC")
    b = b.tz_localize("UTC") if b.tzinfo is None else b.tz_convert("UTC")
    if b <= a:
        return 0
    idx = pd.date_range(a.ceil("15min"), b, freq="15min", inclusive="left")
    return int(market_open_mask(idx).sum()) if len(idx) else 0


def session_of(hour: int) -> str:
    for name, (lo, hi) in SESSIONS.items():
        if lo <= int(hour) < hi:
            return name
    return "LATE"


# ---------------------------------------------------------------------------
# Adenda: construcción, escritura única, deriva
# ---------------------------------------------------------------------------

def protocol_dict(divergence_protocol: dict[str, Any], min_trades: int) -> dict[str, Any]:
    """Todas las constantes que afectan a cómo se interpreta la evidencia forward (las operativas —alertas, intervalos— no están aquí)."""
    return {
        "min_trades": int(min_trades), "divergence": dict(divergence_protocol), "report_min_n": MIN_REPORT_N,
        "cost_observation": {"zero_spread_eps_pips": ZERO_SPREAD_EPS_PIPS, "zero_spread_max_share": ZERO_SPREAD_MAX_SHARE, "assumed": dict(ASSUMED_COSTS),
                             "commission": "no observable en PAPER (no se envían órdenes): el coste pre-registrado es una referencia, nunca un sustituto de la ejecución real"},
        "sessions_utc_hours": {k: list(v) for k, v in SESSIONS.items()}, "time_blocks": N_TIME_BLOCKS, "min_session_trades": MIN_SESSION_TRADES,
        "evidence_classes": list(EVIDENCE_CLASSES), "promotion_gates": json.loads(_canonical(PROMOTION_GATES)), "invalidating_events": list(INVALIDATING_EVENTS),         # copia: jamás un alias de la constante viva
        "bootstrap": {"mean_block_trades": 10.0, "seed": 7}, "notional_risk_usd": NOTIONAL_RISK_USD,
        "eta": {"min_days_for_observed_pace": ETA_MIN_DAYS_FOR_OBSERVED_PACE, "min_trades_for_observed_pace": ETA_MIN_TRADES_FOR_OBSERVED_PACE, "research_window_days": RESEARCH_WINDOW_DAYS},
        "state_transition": "nunca automática: VALIDATED exige decisión humana explícita, un registro nuevo y revisar la multiplicidad (5 candidatos)",
    }


def build_addendum(registry_sha256: str, divergence_protocol: dict[str, Any], min_trades: int, created_utc: str) -> dict[str, Any]:
    body = {"schema": ADDENDUM_SCHEMA, "registry_sha256": registry_sha256, "created_utc": created_utc,
            "purpose": ("Fijar antes de recibir datos forward el tratamiento del spread cero de las demos, la comisión no observable, las puertas de promoción P1-P12 y los umbrales de presentación. "
                        "Solo endurece: no cambia candidatos, reglas, hiperparámetros, costes, variables ni umbrales del registro."),
            "protocol": protocol_dict(divergence_protocol, min_trades)}
    body["addendum_sha256"] = sha256_text(_canonical({k: v for k, v in body.items() if k != "addendum_sha256"}))
    return body


def write_addendum(root: Path | str, registry_sha256: str, divergence_protocol: dict[str, Any], min_trades: int, created_utc: str) -> dict[str, Any]:
    """Escribe la adenda una sola vez (no sobrescribe) y la deja de solo lectura."""
    p = Path(root) / ADDENDUM_FILE
    if p.exists():
        return load_addendum(root)  # type: ignore[return-value]
    add = build_addendum(registry_sha256, divergence_protocol, min_trades, created_utc)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(add, indent=1, ensure_ascii=False, sort_keys=True))
    os.chmod(p, stat.S_IREAD)
    return add


def load_addendum(root: Path | str) -> dict[str, Any] | None:
    p = Path(root) / ADDENDUM_FILE
    if not p.exists():
        return None
    add = json.loads(p.read_text(encoding="utf-8"))
    if sha256_text(_canonical({k: v for k, v in add.items() if k != "addendum_sha256"})) != add.get("addendum_sha256"):
        raise RuntimeError(f"{ADDENDUM_FILE} fue modificado después de escribirse (el hash no coincide).")
    return add


def addendum_drift(addendum: dict[str, Any] | None, registry_sha256: str, divergence_protocol: dict[str, Any], min_trades: int) -> list[str]:
    """Elementos del protocolo que ya no coinciden con las constantes del módulo (vacío = coincide). Sin adenda no hay deriva que medir (el estado se informa aparte)."""
    if addendum is None:
        return []
    out: list[str] = []
    if addendum.get("registry_sha256") != registry_sha256:
        out.append("registry_sha256")
    now = json.loads(_canonical(protocol_dict(divergence_protocol, min_trades)))          # normaliza tuplas/tipos como al leer el JSON
    for k in sorted(set(now) | set(addendum.get("protocol", {}))):
        if now.get(k) != addendum.get("protocol", {}).get(k):
            out.append(k)
    return out


# ---------------------------------------------------------------------------
# Adenda 2 (commission-only): construcción, escritura única, encadenado y deriva
# ---------------------------------------------------------------------------

def _utc_ts(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def commission_only_protocol_dict() -> dict[str, Any]:
    """Copia normalizada (como al leer el JSON) de las constantes que fija la adenda 2; jamás un alias de la constante viva."""
    return json.loads(_canonical(COMMISSION_ONLY_PROTOCOL))


def build_addendum_2(registry_sha256: str, prev_addendum_sha256: str, created_utc: str, decision: dict[str, Any], ledger_state: dict[str, Any]) -> dict[str, Any]:
    body = {"schema": ADDENDUM_2_SCHEMA, "addendum": 2, "registry_sha256": registry_sha256, "prev_addendum_sha256": prev_addendum_sha256, "created_utc": created_utc,
            "purpose": ("Decisión humana explícita para cuentas de spread cero con comisión conocida (commission-only). A diferencia de la adenda 1, NO se limita a endurecer: relaja las reglas "
                        "listadas en relaxes_addendum_1 y añade las salvaguardas listadas en safeguards. No cambia candidatos, reglas, hiperparámetros, el coste del contrato ni los umbrales P1-P11."),
            "decision": json.loads(_canonical(decision)), "relaxes_addendum_1": list(ADDENDUM_2_RELAXES), "unchanged": list(ADDENDUM_2_UNCHANGED), "safeguards": list(ADDENDUM_2_SAFEGUARDS),
            "known_limits": list(ADDENDUM_2_LIMITS), "ledger_state_at_creation": json.loads(_canonical(ledger_state)), "protocol": commission_only_protocol_dict()}
    body["addendum_sha256"] = sha256_text(_canonical({k: v for k, v in body.items() if k != "addendum_sha256"}))
    return body


def write_addendum_2(root: Path | str, registry_sha256: str, created_utc: str, decision: dict[str, Any], ledger_state: dict[str, Any]) -> dict[str, Any]:
    """Escribe la adenda 2 una sola vez (no sobrescribe), encadenada al hash de la adenda 1, y la deja de solo lectura. Exige la adenda 1 íntegra y un decisor humano identificado."""
    p = Path(root) / ADDENDUM_2_FILE
    if p.exists():
        return load_addendum_2(root)  # type: ignore[return-value]
    add1 = load_addendum(root)
    if add1 is None:
        raise RuntimeError("La adenda 2 se encadena a la adenda 1: escriba primero la adenda 1 (`paper_forward amend-protocol`).")
    if add1.get("registry_sha256") != registry_sha256:
        raise RuntimeError("La adenda 1 corresponde a otro registro: no se puede encadenar la adenda 2.")
    if not str(decision.get("decided_by", "")).strip():
        raise ValueError("La adenda 2 es una decisión humana: falta `decided_by`.")
    add = build_addendum_2(registry_sha256, str(add1["addendum_sha256"]), created_utc, decision, ledger_state)
    with open(p, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(add, indent=1, ensure_ascii=False, sort_keys=True))
    os.chmod(p, stat.S_IREAD)
    return add


def load_addendum_2(root: Path | str) -> dict[str, Any] | None:
    p = Path(root) / ADDENDUM_2_FILE
    if not p.exists():
        return None
    add = json.loads(p.read_text(encoding="utf-8"))
    if sha256_text(_canonical({k: v for k, v in add.items() if k != "addendum_sha256"})) != add.get("addendum_sha256"):
        raise RuntimeError(f"{ADDENDUM_2_FILE} fue modificado después de escribirse (el hash no coincide).")
    return add


def addendum_2_drift(addendum_2: dict[str, Any] | None, addendum_1: dict[str, Any] | None, registry_sha256: str) -> list[str]:
    """Qué ya no coincide entre la adenda 2 escrita y (a) el registro, (b) la adenda 1 a la que se encadena y (c) las constantes commission-only del módulo. Vacío = coincide; sin adenda 2 no hay deriva."""
    if addendum_2 is None:
        return []
    out: list[str] = []
    if addendum_2.get("schema") != ADDENDUM_2_SCHEMA:
        out.append("schema")
    if addendum_2.get("registry_sha256") != registry_sha256:
        out.append("registry_sha256")
    if addendum_1 is None or addendum_2.get("prev_addendum_sha256") != addendum_1.get("addendum_sha256"):
        out.append("prev_addendum_sha256")
    now, stored = commission_only_protocol_dict(), addendum_2.get("protocol", {})
    out += [f"commission_only.{k}" for k in sorted(set(now) | set(stored)) if now.get(k) != stored.get(k)]
    return out


def commission_only_enabled(root: Path | str, registry_sha256: str, as_of: Any = None) -> tuple[bool, str]:
    """``(habilitado, motivo)``: la vía commission-only solo existe con la adenda 2 escrita, íntegra, encadenada a la adenda 1 y sin deriva (y, con ``as_of``, ya escrita en esa fecha)."""
    try:
        add1, add2 = load_addendum(root), load_addendum_2(root)
    except (RuntimeError, ValueError) as exc:
        return False, str(exc)
    if add2 is None:
        return False, "falta la adenda 2 del protocolo (cuentas commission-only)"
    drift = addendum_2_drift(add2, add1, registry_sha256)
    if drift:
        return False, "la adenda 2 no coincide con el módulo o no encadena con la adenda 1 (" + ", ".join(drift) + ")"
    if as_of is not None and _utc_ts(add2["created_utc"]) > _utc_ts(as_of):
        return False, "la adenda 2 aún no existía en esa fecha"
    return True, ""


# ---------------------------------------------------------------------------
# Atestado de costes reales (P12): validación, registro encadenado y contexto de costes
# ---------------------------------------------------------------------------

NO_ATTESTATION = "sin COST_ATTESTATION.json: los costes reales (spread y comisión) no están verificados"
ATTESTATION_FIELDS = ("account_type", "period_start", "period_end", "avg_spread_pips", "round_trip_commission_usd_per_lot", "source", "attested_by")


def attestation_sha256(doc: dict[str, Any]) -> str:
    """Hash del CONTENIDO del atestado (JSON canónico): no depende del formato ni de los espacios del archivo."""
    return sha256_text(_canonical(doc))


def _blank_context(detail: str) -> dict[str, Any]:
    return {"ok": False, "detail": detail, "account_type": None, "commission_only": False, "period_start": None, "period_end": None, "avg_spread_pips": float("nan"),
            "commission_usd_per_lot": float("nan"), "commission_pips": float("nan"), "total_cost_pips": float("nan"), "commission_excess_pips": 0.0, "attestation_sha256": None, "recorded": False}


def validate_attestation(a: dict[str, Any], registry_sha256: str, commission_only_ok: bool = False, commission_only_why: str = "") -> dict[str, Any]:
    """Valida el CONTENIDO de un atestado. Los tipos 'real' y 'demo_with_real_costs' siguen exactamente la regla de la adenda 1 (límite por componente); el tipo
    'zero_spread_commission_only' solo existe con la adenda 2 (``commission_only_ok``) y usa el límite de coste total. Lanza ``ValueError``/``TypeError`` si un número no es legible."""
    out = _blank_context("")
    out["attestation_sha256"] = attestation_sha256(a)

    def fail(why: str) -> dict[str, Any]:
        out.update(ok=False, detail=why)
        return out

    if a.get("registry_sha256") != registry_sha256:
        return fail("el atestado corresponde a otro registro")
    for k in ATTESTATION_FIELDS:
        if a.get(k) in (None, ""):
            return fail(f"al atestado le falta el campo {k}")
    kind = str(a["account_type"]).lower()
    out.update(account_type=kind, period_start=str(a["period_start"]), period_end=str(a["period_end"]))
    if kind == COMMISSION_ONLY_ACCOUNT_TYPE:
        if not commission_only_ok:
            return fail(f"account_type '{COMMISSION_ONLY_ACCOUNT_TYPE}' exige la adenda 2 del protocolo ({commission_only_why or 'no está escrita'}): sin ella un spread cero no cuenta como coste real")
        lim = COMMISSION_ONLY_PROTOCOL
        spread, comm = float(a["avg_spread_pips"]), float(a["round_trip_commission_usd_per_lot"])
        if not (np.isfinite(spread) and np.isfinite(comm)):
            raise ValueError("avg_spread_pips o round_trip_commission_usd_per_lot no son números finitos")
        comm_pips = comm / float(lim["usd_per_pip_per_lot"])
        total = spread + comm_pips
        out.update(avg_spread_pips=spread, commission_usd_per_lot=comm, commission_pips=comm_pips, total_cost_pips=total,
                   commission_excess_pips=max(0.0, comm_pips - float(ASSUMED_COSTS["round_trip_commission_pips"])))
        if spread < 0 or spread >= lim["avg_spread_pips_lt"]:
            return fail(f"en una cuenta commission-only avg_spread_pips debe estar en [0, {lim['avg_spread_pips_lt']}) pip; con un spread medio mayor use account_type 'real' o 'demo_with_real_costs'")
        if comm <= lim["round_trip_commission_usd_per_lot_gt"]:
            return fail("round_trip_commission_usd_per_lot debe ser > 0: spread cero sin comisión no es un coste real")
        declared = a.get("total_cost_pips_equivalent")
        if declared not in (None, "") and abs(float(declared) - total) > lim["declared_total_tolerance_pips"]:
            return fail(f"total_cost_pips_equivalent ({declared}) no coincide con spread + comisión/{lim['usd_per_pip_per_lot']:g} = {total:.3f} pip")
        if total > lim["max_total_cost_pips"] + 1e-9:
            return fail(f"el coste total atestado ({total:.2f} pip = {spread:g} pip + {comm:g} USD/lote) supera el del contrato ({lim['max_total_cost_pips']:g} pip): el coste pre-registrado sería optimista")
        ps, pe = _utc_ts(str(a["period_start"])).strftime("%Y-%m-%d"), _utc_ts(str(a["period_end"])).strftime("%Y-%m-%d")
        if ps > pe:
            return fail("period_start es posterior a period_end")
        out.update(ok=True, commission_only=True, period_start=ps, period_end=pe,
                   detail=f"atestado válido ({kind}, {ps} → {pe}; spread {spread:g} pip + comisión {comm:g} USD/lote = {total:.2f} pip ≤ {lim['max_total_cost_pips']:g} pip del contrato)")
        return out
    if kind not in ("real", "demo_with_real_costs"):
        return fail("account_type debe ser 'real' o 'demo_with_real_costs'" + (f" (o '{COMMISSION_ONLY_ACCOUNT_TYPE}' con la adenda 2)" if commission_only_ok else ""))
    lim1 = PROMOTION_GATES["P12_cost_attestation"]
    spread, comm = float(a["avg_spread_pips"]), float(a["round_trip_commission_usd_per_lot"])
    if not (np.isfinite(spread) and np.isfinite(comm)) or spread <= 0:
        return fail("avg_spread_pips debe ser > 0 (un spread cero no es un coste real)")
    if spread > lim1["max_avg_spread_pips"] or comm > lim1["max_round_trip_commission_usd_per_lot"]:
        return fail(f"los costes reales ({spread} pip, {comm} USD/lote) superan los asumidos: el coste pre-registrado sería optimista")
    comm_pips = comm / USD_PER_PIP_PER_LOT
    out.update(ok=True, avg_spread_pips=spread, commission_usd_per_lot=comm, commission_pips=comm_pips, total_cost_pips=spread + comm_pips,
               detail=f"atestado válido ({a['account_type']}, {a['period_start']} → {a['period_end']})")
    return out


def attestation_log(root: Path | str) -> list[dict[str, Any]]:
    """Entradas de ``COST_ATTESTATION_LOG.jsonl`` (cada una con una copia del atestado registrado). Lanza ``ValueError`` si una línea no es JSON."""
    p = Path(root) / ATTESTATION_LOG_FILE
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_attestation_log(root: Path | str) -> dict[str, Any]:
    """Cadena de hashes de los atestados registrados: cada entrada enlaza con la anterior y lleva el hash de su contenido. ``head`` = última entrada válida leída."""
    problems: list[str] = []
    try:
        entries = attestation_log(root)
    except ValueError as exc:
        return {"ok": False, "n": 0, "problems": [f"{ATTESTATION_LOG_FILE} ilegible: {exc}"], "head": None}
    prev = "GENESIS"
    for i, e in enumerate(entries, 1):
        if e.get("prev") != prev:
            problems.append(f"entrada {i}: la cadena no enlaza con la anterior")
        if sha256_text(_canonical({k: v for k, v in e.items() if k != "entry_sha256"})) != e.get("entry_sha256"):
            problems.append(f"entrada {i}: fue modificada (el hash no coincide)")
        if attestation_sha256(e.get("attestation") or {}) != e.get("attestation_sha256"):
            problems.append(f"entrada {i}: el atestado guardado no coincide con su hash")
        prev = str(e.get("entry_sha256"))
    return {"ok": not problems, "n": len(entries), "problems": problems, "head": entries[-1] if entries else None}


def record_cost_attestation(root: Path | str, registry_sha256: str, recorded_utc: str, recorded_by: str, note: str = "", ledger_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Valida ``COST_ATTESTATION.json`` y lo registra en la cadena (idempotente: el mismo contenido no se registra dos veces). Devuelve la entrada. Lanza ``ValueError`` si el
    atestado no es válido y ``RuntimeError`` si la cadena existente no verifica."""
    p = Path(root) / ATTESTATION_FILE
    if not p.exists():
        raise ValueError(NO_ATTESTATION)
    try:
        a = json.loads(p.read_text(encoding="utf-8"))
        enabled, why = commission_only_enabled(root, registry_sha256)
        v = validate_attestation(a, registry_sha256, enabled, why)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"atestado ilegible: {exc}") from exc
    if not v["ok"]:
        raise ValueError(v["detail"])
    if not str(recorded_by).strip():
        raise ValueError("falta `recorded_by`: quién registra el atestado")
    log = verify_attestation_log(root)
    if not log["ok"]:
        raise RuntimeError(f"{ATTESTATION_LOG_FILE} no verifica: " + "; ".join(log["problems"][:3]))
    head = log["head"]
    if head is not None and head.get("attestation_sha256") == v["attestation_sha256"]:
        return head
    entry = {"n": int(log["n"]) + 1, "recorded_utc": recorded_utc, "recorded_by": str(recorded_by), "note": str(note), "registry_sha256": registry_sha256, "attestation_sha256": v["attestation_sha256"],
             "attestation": a, "validation": v["detail"], "ledger_state": json.loads(_canonical(ledger_state or {})), "prev": head["entry_sha256"] if head else "GENESIS"}
    entry["entry_sha256"] = sha256_text(_canonical(entry))
    with open(Path(root) / ATTESTATION_LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    return entry


def cost_context(root: Path | str, registry_sha256: str, as_of: Any = None) -> dict[str, Any]:
    """Contexto de costes vigente: validez del atestado (P12), tipo de cuenta y, para cuentas commission-only (adenda 2), periodo cubierto, comisión atestada y coste total.

    * Sin ``as_of`` (estado actual) se lee ``COST_ATTESTATION.json``. Un atestado commission-only solo vale si está registrado en la cadena y el archivo no se ha editado después.
    * Con ``as_of`` (informes con corte temporal) rige la última entrada de la cadena registrada antes de esa fecha, para que un informe del pasado no cambie al registrar o renovar
      un atestado más tarde. Si nunca se registró ninguno, se usa el archivo (regla original de la adenda 1).
    Nunca lanza: cualquier problema de lectura deja ``ok = False`` con el motivo."""
    root = Path(root)
    try:
        log = verify_attestation_log(root)
        entries = attestation_log(root) if log["ok"] else []
        source: dict[str, Any] | None = None
        from_log = False
        if as_of is not None and entries:
            past = [e for e in entries if _utc_ts(e["recorded_utc"]) <= _utc_ts(as_of)]
            if not past:
                return _blank_context(NO_ATTESTATION)
            source, from_log = past[-1]["attestation"], True
        else:
            p = root / ATTESTATION_FILE
            if not p.exists():
                return _blank_context(NO_ATTESTATION)
            source = json.loads(p.read_text(encoding="utf-8"))
        enabled, why = commission_only_enabled(root, registry_sha256, as_of)
        ctx = validate_attestation(source, registry_sha256, enabled, why)
        head = log["head"]
        ctx["recorded"] = bool(from_log or (log["ok"] and head is not None and head.get("attestation_sha256") == ctx["attestation_sha256"]))
        if ctx["ok"] and ctx["commission_only"] and not ctx["recorded"]:
            why_not = ("el registro de atestados no verifica (" + "; ".join(log["problems"][:2]) + ")") if not log["ok"] else "no está registrado en la cadena o se editó después de registrarlo"
            ctx.update(ok=False, commission_only=False, detail=f"atestado commission-only sin efecto: {why_not}. Ejecute `paper_forward attest-costs` para registrarlo.")
        return ctx
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        return _blank_context(f"atestado ilegible: {exc}")


def load_cost_attestation(root: Path | str, registry_sha256: str) -> tuple[bool, str]:
    """P12: atestado humano de costes reales. ``(ok, detalle)``; sin archivo = no verificado (lo normal en PAPER). Ver ``cost_context`` para el detalle completo."""
    ctx = cost_context(root, registry_sha256)
    return bool(ctx["ok"]), str(ctx["detail"])
