# Este archivo: descarga y registra datos macro (tasas del BCE y calendario).
"""Descarga trazable de datos macro externos con manifiesto (SHA-256, tamaño, columnas, zona horaria, disponibilidad histórica, licencia).

Alcance autorizado por el usuario (y nada más):

* **Grupo A** — series oficiales de política monetaria: ``ecb_policy_rates.csv`` (BCE, API SDMX pública del ECB Data Portal) y ``fred_policy_rates.csv``
  (FRED/ALFRED, **solo con la API oficial y la clave del propio usuario** en ``.env``; sin clave el módulo NO descarga nada de FRED: los términos de su web
  prohíben extraer datos con scripts y su API exige clave).
* **Grupo B** — calendario macro ``economic_calendar_first_release.csv`` reconstruido desde calendarios **oficiales** (BLS, Reserva Federal; BEA/ECB/Eurostat solo si
  su fuente es verificable). Nunca portales financieros. Sin consenso histórico fiable no se inventa ninguno: ``consensus`` queda vacío y la ruta de sorpresa queda
  desactivada (ver :mod:`ml_trading_pipeline.macro`).

Reglas de higiene (probadas en ``tests/test_macro_data.py``):

* Las claves viven en ``.env`` (ignorado por Git) o en el entorno; **nunca** se escriben en código, logs, manifiestos, CSV ni informes (:func:`redact`).
* Cada descarga cruda se guarda en su **propio directorio nuevo** (``raw/<fuente>/<sello UTC>/``) con un ``meta.json``; los scripts que la leen se ejecutan desde la raíz del
  proyecto, nunca desde el directorio descargado.
* Tamaño máximo por archivo curado: 5 MB (tasas) y 25 MB (calendario); pausa mínima entre peticiones al mismo host; ``User-Agent`` genérico sin datos personales.
* Cada fila lleva ``available_at`` (UTC): el instante **más temprano** en que un operador pudo conocer el valor, calculado de forma conservadora; nunca anterior a la
  publicación real.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MACRO_DIR = PROJECT_ROOT / "data" / "external" / "macro"
RAW_ROOT = MACRO_DIR / "raw"
MANIFEST_PATH = MACRO_DIR / "MANIFEST.json"
USER_AGENT = "ml-trading-pipeline-research/1.0 (academic research; official-source data download)"
MAX_BYTES = {"ecb_policy_rates.csv": 5_000_000, "fred_policy_rates.csv": 5_000_000, "economic_calendar_first_release.csv": 25_000_000}
MIN_INTERVAL_SECONDS = 1.5
START_DATE = "2019-01-01"
SECRET_NAMES = ("FRED_API_KEY", "ALFRED_API_KEY", "BLS_API_KEY", "BEA_API_KEY")
_last_request: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Secretos
# ---------------------------------------------------------------------------

def load_env(path: Path | None = None) -> list[str]:
    """Carga ``.env`` en ``os.environ`` sin pisar variables ya definidas. Devuelve **solo los nombres** cargados, nunca los valores."""
    path = path or PROJECT_ROOT / ".env"
    loaded: list[str] = []
    if not path.exists():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def secret_values() -> list[str]:
    """Valores secretos conocidos (para depuración defensiva de cualquier texto que vaya a un log, manifiesto o informe)."""
    vals = [os.environ.get(n, "") for n in SECRET_NAMES]
    vals += [v for k, v in os.environ.items() if k.endswith(("_API_KEY", "_TOKEN")) and v]
    return sorted({v for v in vals if len(v) >= 8}, key=len, reverse=True)


def redact(text: str) -> str:
    """Quita claves de una URL o texto: parámetros ``api_key=``/``token=`` y cualquier valor secreto conocido del entorno."""
    out = re.sub(r"(?i)\b(api_?key|token|apikey|key)=([^&\s\"']+)", r"\1=REDACTED", str(text))
    for v in secret_values():
        out = out.replace(v, "***")
    return out


# ---------------------------------------------------------------------------
# HTTP con límites
# ---------------------------------------------------------------------------

@dataclass
class Fetched:
    url: str                    # ya sin secretos
    status: int
    content: bytes
    headers: dict[str, str]
    retrieved_utc: str


def fetch(url: str, params: dict[str, Any] | None = None, *, max_bytes: int = 5_000_000, timeout: float = 40.0, accept: str | None = None) -> Fetched:
    """GET educado: pausa mínima por host, reintentos acotados, tope de tamaño y ``User-Agent`` genérico. Nunca devuelve ni registra secretos."""
    import requests

    host = urlparse(url).netloc
    wait = MIN_INTERVAL_SECONDS - (time.monotonic() - _last_request.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)
    headers = {"User-Agent": USER_AGENT, **({"Accept": accept} if accept else {})}
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            _last_request[host] = time.monotonic()
            resp = requests.get(url, params=params, headers=headers, timeout=timeout, stream=True)
            chunks, size = [], 0
            for chunk in resp.iter_content(65536):
                size += len(chunk)
                if size > max_bytes:
                    resp.close()
                    raise ValueError(f"La respuesta supera el tope de {max_bytes:,} bytes: {redact(resp.url)}")
                chunks.append(chunk)
            if resp.status_code in (429, 503) and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            keep = {k: v for k, v in resp.headers.items() if k.lower() in ("content-type", "last-modified", "etag", "date", "content-length")}
            return Fetched(redact(resp.url), resp.status_code, b"".join(chunks), keep, pd.Timestamp.now(tz="UTC").isoformat())
        except (OSError, requests.RequestException) as exc:   # noqa: PERF203
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"No se pudo descargar {redact(url)}: {redact(str(last_exc))}")


def save_raw(source_id: str, fetched: Fetched, ext: str) -> Path:
    """Guarda la respuesta cruda en un directorio NUEVO (``raw/<fuente>/<sello>/payload.<ext>``) con su ``meta.json``."""
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    directory = RAW_ROOT / source_id / stamp
    directory.mkdir(parents=True, exist_ok=False)
    payload = directory / f"payload.{ext}"
    payload.write_bytes(fetched.content)
    meta = {"url": fetched.url, "status": fetched.status, "sha256": hashlib.sha256(fetched.content).hexdigest(), "bytes": len(fetched.content),
            "retrieved_utc": fetched.retrieved_utc, "headers": fetched.headers}
    (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return payload


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Manifiesto
# ---------------------------------------------------------------------------

def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    return {"schema": 1, "entries": []}


def register(entry: dict[str, Any]) -> None:
    """Añade o reemplaza (por ``id``) una entrada del manifiesto; el manifiesto se pasa por :func:`redact` antes de escribirse."""
    manifest = load_manifest()
    manifest["entries"] = [e for e in manifest["entries"] if e["id"] != entry["id"]] + [entry]
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(redact(json.dumps(manifest, indent=1, ensure_ascii=False, default=str)), encoding="utf-8")


def curated_entry(entry_id: str, path: Path, df: pd.DataFrame, **fields: Any) -> dict[str, Any]:
    """Escribe el CSV curado (UTF-8 sin BOM), valida el tope de tamaño y devuelve la entrada del manifiesto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    size = path.stat().st_size
    cap = MAX_BYTES.get(path.name)
    if cap is not None and size > cap:
        raise ValueError(f"{path.name} pesa {size:,} bytes y supera el máximo autorizado ({cap:,})")
    return {"id": entry_id, "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": file_sha256(path), "bytes": size, "rows": int(len(df)),
            "columns": list(df.columns), "downloaded_utc": pd.Timestamp.now(tz="UTC").isoformat(), "status": "obtained", **fields}


# ---------------------------------------------------------------------------
# Grupo A — BCE
# ---------------------------------------------------------------------------

ECB_BASE = "https://data-api.ecb.europa.eu/service/data"
ECB_SERIES = {
    "ECB_DFR": ("FM", "B.U2.EUR.4F.KR.DFR.LEV", "Tipo de la facilidad de depósito del BCE (nivel, % anual)", "policy"),
    "ECB_MRO": ("FM", "B.U2.EUR.4F.KR.MRR_FR.LEV", "Tipo de las operaciones principales de financiación del BCE (subasta a tipo fijo, nivel, % anual)", "policy"),
    "ESTR": ("EST", "B.EU000A2X2A25.WT", "Tipo de interés a corto plazo del euro (€STR, media truncada ponderada por volumen, % anual)", "overnight"),
}
ECB_LICENSE = ("Copyright © Banco Central Europeo. Su web permite el uso libre de la información obtenida directamente de ella citando al BCE como fuente "
               "(https://www.ecb.europa.eu/services/disclaimer/html/index.en.html). El BCE no cobra ni licencia el uso del €STR.")


def ecb_available_at(series_id: str, dates: pd.Series) -> pd.Series:
    """Instante UTC más temprano de conocimiento, **conservador**.

    * Tipos de política (DFR, MRO): la fecha de la serie es la de entrada en vigor (``with effect from``), posterior o igual al anuncio (14:15 CET del día de la reunión).
      Se toma el **final** de esa fecha (00:00 UTC del día siguiente): nunca antes del anuncio real.
    * €STR: la tasa de la fecha de referencia *D* se publica el siguiente día hábil TARGET a las 8:00 CET; se usa la siguiente fecha con observación de la propia serie
      (día hábil TARGET real, incluidos festivos) a las 09:00 UTC; para la última observación, el siguiente día laborable a las 09:00 UTC.
    """
    d = pd.to_datetime(dates).dt.tz_localize("UTC")
    if series_id != "ESTR":
        return d + pd.Timedelta(days=1)
    nxt = d.shift(-1)
    fallback = d + pd.offsets.BDay(1)
    return (nxt.fillna(fallback).dt.normalize() + pd.Timedelta(hours=9)).astype("datetime64[ns, UTC]")


def parse_ecb_csv(raw: bytes, series_id: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    need = {"TIME_PERIOD", "OBS_VALUE"}
    if not need <= set(df.columns):
        raise ValueError(f"Respuesta SDMX inesperada para {series_id}: columnas {list(df.columns)[:12]}")
    out = pd.DataFrame({"observation_date": pd.to_datetime(df["TIME_PERIOD"]).dt.strftime("%Y-%m-%d"), "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce")}).dropna()
    out = out.sort_values("observation_date").drop_duplicates("observation_date", keep="last").reset_index(drop=True)
    out["series_id"] = series_id
    out["available_at"] = ecb_available_at(series_id, out["observation_date"]).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


ANCHOR_FROM = "2015-01-01"


def download_ecb(start: str = START_DATE) -> dict[str, Any]:
    """Descarga DFR, MRO y €STR. Las series de política solo traen una observación por cambio: se pide desde ``ANCHOR_FROM`` y se conserva, además de lo posterior a
    ``start``, **la última observación anterior** (nivel vigente al inicio, ``anchor_pre_window=True``); sin ella el as-of backward daría NaN hasta el primer cambio."""
    frames, sources = [], []
    for series_id, (flow, key, title, kind) in ECB_SERIES.items():
        url = f"{ECB_BASE}/{flow}/{key}"
        res = fetch(url, {"format": "csvdata", "startPeriod": ANCHOR_FROM}, max_bytes=MAX_BYTES["ecb_policy_rates.csv"], accept="text/csv")
        if res.status != 200 or not res.content.strip():
            raise RuntimeError(f"El BCE no devolvió datos para {series_id} (HTTP {res.status}, {len(res.content)} bytes)")
        raw_path = save_raw(f"ecb_sdmx_{series_id.lower()}", res, "csv")
        frame = parse_ecb_csv(res.content, series_id)
        before = frame[frame["observation_date"] < start]
        frame = pd.concat([before.tail(1) if kind == "policy" else before.iloc[0:0], frame[frame["observation_date"] >= start]], ignore_index=True)
        frame["anchor_pre_window"] = frame["observation_date"] < start
        frame["kind"] = kind
        frame["title"] = title
        frames.append(frame)
        sources.append({"series_id": series_id, "url": res.url, "raw": str(raw_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "sha256": hashlib.sha256(res.content).hexdigest(), "bytes": len(res.content)})
    df = pd.concat(frames, ignore_index=True)
    df["unit"] = "percent_per_annum"
    df["slow_regime_only"] = True
    df["vintage_status"] = "not_revised_by_construction"
    df["source"] = "ECB Data Portal (SDMX API)"
    df = df[["series_id", "kind", "observation_date", "value", "unit", "available_at", "anchor_pre_window", "vintage_status", "slow_regime_only", "source", "title"]]
    entry = curated_entry(
        "ecb_policy_rates", MACRO_DIR / "ecb_policy_rates.csv", df, source="BCE — ECB Data Portal (API SDMX pública)", endpoint=f"{ECB_BASE}/<flujo>/<clave>?format=csvdata&startPeriod={ANCHOR_FROM}",
        series={k: f"{v[0]}/{v[1]}" for k, v in ECB_SERIES.items()}, sources=sources, license_terms=ECB_LICENSE, timezone="UTC (observation_date = fecha civil de la serie; available_at en UTC)",
        historical_availability="Serie histórica completa desde la fecha pedida; DFR/MRO fechadas por entrada en vigor; €STR por fecha de referencia.", availability_rule=ecb_available_at.__doc__,
        intended_use="Régimen de tasas (slow_regime_only): solo variables diarias/semanales, nunca decisión intradía alrededor de un anuncio.",
        vintage_status="not_revised_by_construction (decisiones de política; €STR no se revisa salvo correcciones excepcionales: tratada como slow_regime_only)",
        contains_revised_data=False, contains_first_release=True, requires_api_key=False, attribution="Fuente: Banco Central Europeo, ECB Data Portal.")
    register(entry)
    return entry


# ---------------------------------------------------------------------------
# Grupo A — FRED (solo con la API oficial y clave del usuario)
# ---------------------------------------------------------------------------

FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_SERIES = {
    "DFF": "Effective Federal Funds Rate (diaria)", "DFEDTARU": "Federal Funds Target Range — Upper Limit", "DFEDTARL": "Federal Funds Target Range — Lower Limit",
    "SOFR": "Secured Overnight Financing Rate", "DGS3MO": "Treasury constant maturity 3 meses", "DGS2": "Treasury constant maturity 2 años",
    "DGS5": "Treasury constant maturity 5 años", "DGS10": "Treasury constant maturity 10 años",
}
FRED_LICENSE = ("Términos de FRED (https://fred.stlouisfed.org/legal/): su web prohíbe extraer datos con scripts y almacenar contenido sin permiso; la API oficial exige clave propia "
                "y el aviso «This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.». Las series con «Copyright» en sus notas "
                "pertenecen a terceros. Los términos resumidos también restringen el uso del contenido para desarrollar/entrenar software o aprendizaje automático: confirmar el alcance "
                "antes de usar estas series en cualquier modelo.")


def fred_available_at(dates: pd.Series) -> pd.Series:
    """Series diarias de mercado (H.15/NY Fed): sin revisiones; el valor de la fecha *D* se publica el siguiente día hábil. Conservador: 2 días hábiles de EE. UU. después de *D* a 00:00 UTC."""
    from pandas.tseries.holiday import USFederalHolidayCalendar

    d = pd.to_datetime(dates).dt.normalize()
    if d.empty:
        return d.dt.tz_localize("UTC")
    hol = USFederalHolidayCalendar().holidays(start=d.min() - pd.Timedelta(days=10), end=d.max() + pd.Timedelta(days=15)).values.astype("datetime64[D]")
    shifted = np.busday_offset(d.values.astype("datetime64[D]"), 2, roll="forward", holidays=hol)      # roll="forward": ante la duda, la fecha posterior (más conservadora)
    return pd.Series(pd.DatetimeIndex(shifted.astype("datetime64[ns]")).tz_localize("UTC"), index=d.index)


def download_fred(start: str = START_DATE) -> dict[str, Any]:
    """Descarga FRED por la API oficial. Sin ``FRED_API_KEY`` NO se hace ninguna petición a FRED y se registra ``not_obtained`` en el manifiesto."""
    load_env()
    key = os.environ.get("FRED_API_KEY", "")
    if len(key) < 20:
        entry = {"id": "fred_policy_rates", "file": "data/external/macro/fred_policy_rates.csv", "status": "not_obtained", "source": "FRED/ALFRED (St. Louis Fed)",
                 "reason": ("No hay FRED_API_KEY en .env/entorno. La API de FRED exige clave propia (gratuita: https://fredaccount.stlouisfed.org/apikeys) y los términos de su web prohíben "
                            "extraer datos con scripts; por eso no se usó fredgraph.csv. Además sus términos resumidos restringen el uso para ML: pendiente de confirmación del usuario."),
                 "license_terms": FRED_LICENSE, "intended_use": "Régimen de tasas (slow_regime_only)", "requires_api_key": True, "series_planned": list(FRED_SERIES),
                 "downloaded_utc": None, "sha256": None, "bytes": 0, "rows": 0, "columns": []}
        register(entry)
        return entry
    frames, sources = [], []
    for sid, title in FRED_SERIES.items():
        res = fetch(FRED_API, {"series_id": sid, "api_key": key, "file_type": "json", "observation_start": start, "output_type": 4}, max_bytes=MAX_BYTES["fred_policy_rates.csv"])
        if res.status != 200:
            raise RuntimeError(f"FRED devolvió HTTP {res.status} para {sid}")
        raw_path = save_raw(f"fred_{sid.lower()}", res, "json")
        obs = json.loads(res.content)["observations"]
        df = pd.DataFrame(obs)[["date", "value", "realtime_start"]].rename(columns={"date": "observation_date"})
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
        df["series_id"], df["title"] = sid, title
        frames.append(df)
        sources.append({"series_id": sid, "url": res.url, "raw": str(raw_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(res.content).hexdigest()})
    out = pd.concat(frames, ignore_index=True)
    out["available_at"] = fred_available_at(out["observation_date"]).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["first_release_date"] = out.pop("realtime_start")
    out["unit"], out["slow_regime_only"], out["vintage_status"] = "percent", True, "initial_release_output_type_4"
    out["source"] = "FRED API (St. Louis Fed)"
    out = out[["series_id", "observation_date", "value", "unit", "available_at", "first_release_date", "vintage_status", "slow_regime_only", "source", "title"]]
    entry = curated_entry("fred_policy_rates", MACRO_DIR / "fred_policy_rates.csv", out, source="FRED API (Federal Reserve Bank of St. Louis)", endpoint=f"{FRED_API}?series_id=<id>&output_type=4",
                          sources=sources, license_terms=FRED_LICENSE, timezone="UTC", availability_rule=fred_available_at.__doc__, requires_api_key=True,
                          intended_use="Régimen de tasas (slow_regime_only).", contains_revised_data=False, contains_first_release=True,
                          historical_availability="Primera publicación (output_type=4) con la fecha de primera publicación en first_release_date.")
    register(entry)
    return entry


# ---------------------------------------------------------------------------
# Grupo B — calendario (fuentes oficiales)
# ---------------------------------------------------------------------------

FED_MAIN_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_HIST_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
BEA_JSON_URL = "https://apps.bea.gov/API/signup/release_dates.json"
BLS_YEAR_URL = "https://www.bls.gov/schedule/{year}/home.htm"
FED_LICENSE = ("Obra del Gobierno de EE. UU./Reserva Federal; contenido público de federalreserve.gov. Las páginas de calendario no declaran restricciones de acceso automatizado; "
               "se hicieron peticiones puntuales con pausa y User-Agent genérico. Hora del comunicado verificada: «For release at 2:00 p.m. EST/EDT» (comunicados 2024-07-31 y 2026-01-28).")
BEA_LICENSE = "Información pública del Bureau of Economic Analysis (apps.bea.gov, «Machine-Readable Format JSON» enlazado desde https://www.bea.gov/news/schedule). Obra del Gobierno de EE. UU."
FOMC_DECISION_ET = "14:00"
CALENDAR_COLUMNS = ["event_id", "event", "event_group", "country", "release_time", "available_at", "actual", "consensus", "previous", "actual_is_first_release",
                    "first_release_verified", "consensus_available", "surprise_route_eligible", "scheduled", "meeting_kind", "coverage_start", "coverage_end",
                    "schedule_known_lead_days_min", "release_time_basis", "source", "source_url", "license_terms"]
_MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}


def _kind_from_label(label: str) -> str:
    low = label.lower()
    if "cancel" in low:
        return "cancelled"
    if "unscheduled" in low:
        return "unscheduled"
    if "notation" in low:
        return "notation_vote"
    return "scheduled"


def _decision_date_from_label(label: str, year: int) -> str | None:
    """«April/May 30-1» → 1 de mayo; «January 27-28*» → 28 de enero (último día de la reunión = día del comunicado)."""
    m = re.match(r"\s*([A-Za-z]+)(?:/([A-Za-z]+))?\s+(\d{1,2})(?:\s*-\s*(\d{1,2}))?", label)
    if not m:
        return None
    first, second, d1, d2 = m.group(1), m.group(2), int(m.group(3)), m.group(4)
    month = _MONTHS.get(second or first)
    if month is None:
        return None
    day = int(d2) if d2 else d1
    return f"{year:04d}-{month:02d}-{day:02d}"


def parse_fomc_main(html: str | bytes) -> list[dict[str, Any]]:
    """Página «Meeting calendars, statements, and minutes (2021-2027)»: ``div.panel`` por año con filas ``div.fomc-meeting``."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    out: list[dict[str, Any]] = []
    for panel in soup.select("div.panel-default"):
        head = panel.find(["h4", "h5"])
        m = re.match(r"\s*(\d{4}) FOMC Meetings", head.get_text(" ", strip=True)) if head else None
        if not m:
            continue
        year = int(m.group(1))
        for row in panel.select("div.fomc-meeting"):
            month = row.select_one(".fomc-meeting__month").get_text(" ", strip=True)
            dates = row.select_one(".fomc-meeting__date").get_text(" ", strip=True)
            label = f"{month} {dates}"
            link = next((a.get("href", "") for a in row.find_all("a") if re.search(r"/pressreleases/monetary\d{8}a\.htm", a.get("href", ""))), "")
            dm = re.search(r"monetary(\d{4})(\d{2})(\d{2})a\.htm", link)
            kind = _kind_from_label(label)
            decision = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}" if dm and kind == "scheduled" else _decision_date_from_label(label, year)
            minutes = re.search(r"\(Released ([A-Za-z]+ \d{1,2}, \d{4})\)", row.get_text(" ", strip=True))
            out.append({"year": year, "label": label.replace("*", "").strip(), "kind": kind, "decision_date": decision, "has_sep": "*" in label,
                        "statement_link": link or None, "minutes_release": pd.Timestamp(minutes.group(1)).strftime("%Y-%m-%d") if minutes else None})
    return out


def parse_fomc_historical(html: str | bytes, year: int) -> list[dict[str, Any]]:
    """Páginas históricas por año (2019, 2020): ``h5.panel-heading`` «January 29-30 Meeting - 2019»."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    out: list[dict[str, Any]] = []
    for panel in soup.select("div.panel"):
        head = panel.find("h5", class_=re.compile("panel-heading"))
        if not head:
            continue
        label = head.get_text(" ", strip=True)
        if not re.search(rf"-\s*{year}\s*$", label):
            continue
        label = re.sub(rf"\s*(Meeting\s*)?-\s*{year}\s*$", "", label).strip()
        link = next((a.get("href", "") for a in panel.find_all("a") if re.search(r"/pressreleases/monetary\d{8}a\.htm", a.get("href", ""))), "")
        dm = re.search(r"monetary(\d{4})(\d{2})(\d{2})a\.htm", link)
        kind = _kind_from_label(label)
        decision = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}" if dm and kind == "scheduled" else _decision_date_from_label(label, year)
        minutes = re.search(r"Minutes \(Released ([A-Za-z]+ \d{1,2}, \d{4})\)", panel.get_text(" ", strip=True))
        out.append({"year": year, "label": label, "kind": kind, "decision_date": decision, "has_sep": False, "statement_link": link or None,
                    "minutes_release": pd.Timestamp(minutes.group(1)).strftime("%Y-%m-%d") if minutes else None})
    return out


def et_to_utc(date: str, hhmm: str) -> pd.Timestamp:
    """Hora local de Nueva York (con cambio horario) → UTC."""
    return pd.Timestamp(f"{date} {hhmm}").tz_localize("America/New_York", ambiguous="raise", nonexistent="raise").tz_convert("UTC")


def _calendar_row(event: str, group: str, country: str, release: pd.Timestamp, *, source: str, url: str, license_terms: str, basis: str, scheduled: bool = True, kind: str = "scheduled",
                  cov: tuple[str, str] = ("2019-01-01", "2027-12-31")) -> dict[str, Any]:
    rt = release.tz_convert("UTC")
    return {"event_id": hashlib.sha256(f"{event}|{rt.isoformat()}".encode()).hexdigest()[:12], "event": event, "event_group": group, "country": country,
            "release_time": rt.strftime("%Y-%m-%dT%H:%M:%SZ"), "available_at": (rt + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), "actual": None, "consensus": None,
            "previous": None, "actual_is_first_release": None, "first_release_verified": False, "consensus_available": False, "surprise_route_eligible": False,
            "scheduled": scheduled, "meeting_kind": kind, "coverage_start": cov[0], "coverage_end": cov[1], "schedule_known_lead_days_min": 7, "release_time_basis": basis,
            "source": source, "source_url": url, "license_terms": license_terms}


def fomc_events(meetings: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decisiones del FOMC (solo reuniones **programadas** y no canceladas, comunicado a las 14:00 ET). Las no programadas/votos por escrito/canceladas se devuelven aparte
    (``excluded``): un calendario *conocido de antemano* no puede incluir reuniones que solo existieron a posteriori."""
    rows, excluded = [], []
    for mt in meetings:
        if mt["kind"] != "scheduled" or not mt["decision_date"]:
            excluded.append({**mt, "reason": f"kind={mt['kind']}"})
            continue
        rows.append(_calendar_row("US_FOMC_DECISION", "monetary_policy", "US", et_to_utc(mt["decision_date"], FOMC_DECISION_ET), source="Federal Reserve Board — calendario FOMC",
                                  url=FED_MAIN_URL if mt["year"] >= 2021 else FED_HIST_URL.format(year=mt["year"]), license_terms=FED_LICENSE,
                                  basis="official_calendar_date + comunicado a las 14:00 ET (verificado en comunicados)", cov=("2019-01-01", "2027-12-31")))
    df = pd.DataFrame(rows, columns=CALENDAR_COLUMNS).drop_duplicates("event_id")
    return df, pd.DataFrame(excluded)


BEA_EVENTS = {"Gross Domestic Product": ("US_GDP", "activity"), "Personal Income and Outlays": ("US_PCE", "inflation")}


def bea_events(raw: bytes) -> pd.DataFrame:
    """BEA ``release_dates.json``: marcas UTC exactas (PIB y Personal Income and Outlays); **cobertura solo desde 2025** (el archivo no trae más historia)."""
    data = json.loads(raw)
    rows = []
    for name, (event, group) in BEA_EVENTS.items():
        for ts in sorted(set(data.get(name, {}).get("release_dates", []))):
            rows.append(_calendar_row(event, group, "US", pd.Timestamp(ts), source="BEA — release_dates.json", url=BEA_JSON_URL, license_terms=BEA_LICENSE,
                                      basis="official_json_timestamp_utc", cov=("2025-01-01", "2027-12-31")))
    return pd.DataFrame(rows, columns=CALENDAR_COLUMNS).drop_duplicates("event_id")


BLS_EVENTS = (("Employment Situation", "US_NFP", "employment"), ("Consumer Price Index", "US_CPI", "inflation"))


def parse_bls_schedule_html(html: str | bytes) -> pd.DataFrame:
    """Página anual de BLS (``/schedule/AAAA/home.htm``): filas «Friday, January 04, 2019 08:30 AM Employment Situation for December 2018». Hora ET → UTC.

    **No se ha podido ejecutar sobre datos reales**: bls.gov devolvió HTTP 403 al cliente automatizado y la política del proyecto es no eludir esa barrera
    (ver el manifiesto); queda listo para páginas guardadas manualmente o un acceso permitido.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    rows = []
    pat = re.compile(r"^(?:[A-Za-z]+day,\s+)?(?P<d>[A-Z][a-z]+ \d{1,2}, \d{4})\s+(?P<t>\d{1,2}:\d{2}\s*[AP]M)\s+(?P<title>.+)$")
    for tr in soup.find_all("tr"):
        text = " ".join(td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"]))
        m = pat.match(re.sub(r"\s+", " ", text).strip())
        if not m:
            continue
        for prefix, event, group in BLS_EVENTS:
            if m.group("title").startswith(prefix):
                local = pd.Timestamp(f"{m.group('d')} {m.group('t')}")
                rows.append(_calendar_row(event, group, "US", local.tz_localize("America/New_York").tz_convert("UTC"), source="BLS — calendario oficial de publicaciones",
                                          url=BLS_YEAR_URL.format(year=local.year), license_terms="Contenido público del BLS; sus normas prohíben la actividad robótica excesiva (bls.gov/bls/pss.htm).",
                                          basis="official_calendar_date_time_ET"))
    return pd.DataFrame(rows, columns=CALENDAR_COLUMNS).drop_duplicates("event_id")


def build_calendar() -> dict[str, Any]:
    """Descarga las fuentes oficiales permitidas, construye ``economic_calendar_first_release.csv`` y registra todo en el manifiesto."""
    meetings, sources = [], []
    for sid, url, parser in (("fed_fomc_calendar", FED_MAIN_URL, lambda b: parse_fomc_main(b)),
                             ("fed_fomc_hist_2019", FED_HIST_URL.format(year=2019), lambda b: parse_fomc_historical(b, 2019)),
                             ("fed_fomc_hist_2020", FED_HIST_URL.format(year=2020), lambda b: parse_fomc_historical(b, 2020))):
        res = fetch(url, max_bytes=3_000_000)
        if res.status != 200:
            raise RuntimeError(f"{sid}: HTTP {res.status}")
        raw_path = save_raw(sid, res, "html")
        parsed = parser(res.content)
        meetings += parsed
        sources.append({"id": sid, "url": res.url, "raw": str(raw_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(res.content).hexdigest(), "meetings_parsed": len(parsed)})
    fomc, excluded = fomc_events(meetings)
    bea_res = fetch(BEA_JSON_URL, max_bytes=2_000_000)
    if bea_res.status != 200:
        raise RuntimeError(f"BEA: HTTP {bea_res.status}")
    bea_path = save_raw("bea_release_dates_json", bea_res, "json")
    bea = bea_events(bea_res.content)
    sources.append({"id": "bea_release_dates_json", "url": bea_res.url, "raw": str(bea_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(bea_res.content).hexdigest(),
                    "events_parsed": int(len(bea))})
    cal = pd.concat([fomc, bea], ignore_index=True).sort_values("release_time").reset_index(drop=True)
    entry = curated_entry(
        "economic_calendar_first_release", MACRO_DIR / "economic_calendar_first_release.csv", cal, source="Calendarios oficiales: Reserva Federal (FOMC) y BEA", sources=sources,
        endpoint=f"{FED_MAIN_URL} · {FED_HIST_URL} · {BEA_JSON_URL}", license_terms=FED_LICENSE + " | " + BEA_LICENSE, timezone="UTC (release_time y available_at); las horas locales ET se convierten con el cambio horario de Nueva York",
        historical_availability=("FOMC: todas las reuniones programadas 2019–2027 (el calendario se publica con >1 año de antelación). BEA: solo 2025–2027. "
                                 "NO incluye BLS (HTTP 403 a clientes automatizados), BCE, Eurostat, PMI ni comercio minorista (sin fuente oficial verificable y legítima)."),
        availability_rule="available_at = release_time + 1 min (latencia mínima); schedule_known_lead_days_min = 7 días: las variables «horas hasta el próximo evento» se limitan a 7 días.",
        intended_use=("Ruta scheduled_event_features (tipo y hora conocidos de antemano). NO hay consenso ni valor actual: la ruta release_surprise_features queda DESACTIVADA "
                      "(consensus_available=False en todas las filas)."),
        vintage_status="schedule_only (sin valores publicados: no hay revisiones que filtrar)", contains_revised_data=False, contains_first_release=False,
        requires_api_key=False, excluded_meetings=excluded.to_dict("records") if len(excluded) else [])
    register(entry)
    register({"id": "bls_schedule_2019_2026", "file": None, "status": "not_obtained", "source": "BLS — calendario oficial", "endpoint": BLS_YEAR_URL,
              "reason": ("HTTP 403 al cliente automatizado (User-Agent genérico). Política: no eludir la barrera anti-bots ni usar un navegador para esquivarla; "
                         "BLS pide contacto en el User-Agent y no se usa el correo del usuario sin su permiso."), "parser_ready": "parse_bls_schedule_html",
              "intended_use": "NFP, desempleo y CPI de EE. UU. (08:30 ET)", "license_terms": "Contenido público del BLS; actividad robótica excesiva prohibida.", "downloaded_utc": None, "sha256": None, "bytes": 0, "rows": 0, "columns": []})
    for eid, why in (("ecb_meeting_calendar", "El calendario oficial de reuniones del BCE solo lista reuniones futuras; usar solo las fechas con cambio de tipos codificaría el resultado (sesgo de selección)."),
                     ("eurostat_release_calendar", "Sin fuente histórica máquina-legible verificada (el calendario es JS y el .ics solo es prospectivo)."),
                     ("pmi_retail_sales_ez_cpi", "Sin fuente oficial gratuita: PMI (S&P Global/ISM) es comercial; ventas minoristas las publica el Census (no autorizado); IPC/PIB/paro de la zona euro requieren Eurostat.")):
        register({"id": eid, "file": None, "status": "not_obtained", "reason": why, "downloaded_utc": None, "sha256": None, "bytes": 0, "rows": 0, "columns": []})
    return entry


# ---------------------------------------------------------------------------
# Documento del manifiesto
# ---------------------------------------------------------------------------

def raw_downloads() -> pd.DataFrame:
    rows = []
    for meta in sorted(RAW_ROOT.glob("*/*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        rows.append({"fuente": meta.parent.parent.name, "http": m["status"], "bytes": m["bytes"], "sha256": m["sha256"][:16] + "…", "recuperado_utc": m["retrieved_utc"][:19], "url": m["url"]})
    return pd.DataFrame(rows)


def write_manifest_doc(path: Path | None = None) -> Path:
    path = path or PROJECT_ROOT / "docs" / "MANIFIESTO_DATOS_MACRO.md"
    man = load_manifest()
    ok = [e for e in man["entries"] if e.get("status") == "obtained"]
    missing = [e for e in man["entries"] if e.get("status") != "obtained"]

    def table(rows: list[dict[str, Any]], cols: list[str]) -> str:
        return "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" + "\n".join("| " + " | ".join(str(r.get(c, "") if r.get(c) is not None else "—").replace("|", "¦").replace("\n", " ") for c in cols) + " |" for r in rows) + "\n"

    L = ["# Manifiesto de datos macro externos", "",
         f"> Generado por `python -m ml_trading_pipeline.macro_data --doc` a partir de `data/external/macro/MANIFEST.json` ({pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}). "
         "Ninguna clave API aparece en este documento, en el manifiesto, en los CSV ni en los logs (`redact`, probado en `tests/test_macro_data.py`).", "",
         "## 1. Resumen", "",
         f"* **Obtenido:** {len(ok)} archivo(s) curado(s): " + ", ".join(f"`{e['id']}`" for e in ok) + ".",
         f"* **No obtenido:** {len(missing)} fuente(s): " + ", ".join(f"`{e['id']}`" for e in missing) + " (razones en la sección 3).",
         "* Alcance: solo lo autorizado por el usuario (Grupo A: tasas oficiales; Grupo B: calendario de fuentes oficiales). Ningún dato macro se ha usado todavía en un modelo: el uso se limita a "
         "`scheduled_event_features` (tipo/hora de evento conocidos de antemano) y a variables lentas (`slow_regime_only`).", "",
         "### Hallazgo que condiciona el uso", "",
         "* **No hay consenso histórico ni primera publicación de ningún indicador** (BLS devolvió HTTP 403 al cliente automatizado; FRED/ALFRED exige la clave del propio usuario y sus términos prohíben "
         "extraer datos con scripts). Por eso `consensus_available = False` en todas las filas y la ruta `release_surprise_features` está **desactivada**; no se ha inventado ningún consenso.",
         "* **Cobertura desigual del calendario:** FOMC 2019–2027 completo; BEA solo 2025–2027. Cada fila lleva `coverage_start/coverage_end` y las variables de evento devuelven **NaN fuera de la cobertura** "
         "(nunca «no hay evento»), para no confundir ausencia de datos con ausencia de evento.", "",
         "## 2. Archivos obtenidos", ""]
    for e in ok:
        L += [f"### `{e['id']}`", "",
              table([{"campo": k, "valor": v} for k, v in (
                  ("archivo", f"`{e['file']}`"), ("filas", e["rows"]), ("tamaño (bytes)", f"{e['bytes']:,}"), ("SHA-256", f"`{e['sha256']}`"), ("descargado (UTC)", e["downloaded_utc"]),
                  ("fuente", e["source"]), ("URL / endpoint", e.get("endpoint")), ("licencia o términos", e.get("license_terms")), ("columnas", ", ".join(e["columns"])),
                  ("zona horaria", e.get("timezone")), ("disponibilidad histórica", e.get("historical_availability")), ("regla de `available_at`", " ".join(str(e.get("availability_rule", "")).split())),
                  ("uso previsto", e.get("intended_use")), ("estado de vintage", e.get("vintage_status")),
                  ("contiene datos revisados", e.get("contains_revised_data")), ("contiene primera publicación", e.get("contains_first_release")), ("requiere clave API", e.get("requires_api_key")))],
                    ["campo", "valor"]), ""]
        if e.get("attribution"):
            L += [f"**Atribución:** {e['attribution']}", ""]
        if e.get("sources"):
            L += ["Descargas crudas de origen:", "", table(e["sources"], sorted({k for s in e["sources"] for k in s})), ""]
    L += ["## 3. Fuentes NO obtenidas y por qué", "", table([{"id": e["id"], "razón": e.get("reason"), "uso previsto": e.get("intended_use")} for e in missing], ["id", "razón", "uso previsto"]), "",
          "### Lo que desbloquearía cada acción del usuario", "",
          "| Acción del usuario | Qué se desbloquea | Nota |", "|---|---|---|",
          "| Crear `.env` con `FRED_API_KEY` (gratuita) **y** confirmar que sus términos permiten el uso en un pipeline de ML | `fred_policy_rates.csv` (DFF, rango objetivo, SOFR, DGS3MO/2/5/10) y, con `output_type=4`, "
          "primera publicación con fecha de vintage | Los términos resumidos de FRED restringen el uso «para desarrollar o entrenar software o aprendizaje automático»; no se usó FRED sin esa confirmación |",
          "| Autorizar un contacto en el `User-Agent` para BLS o guardar a mano las páginas `/schedule/AAAA/home.htm` | NFP, desempleo y CPI de EE. UU. (08:30 ET) desde 2019; `parse_bls_schedule_html` ya existe | Sin valores publicados ni consenso |",
          "| Proveer una API comercial/académica con licencia explícita y su clave | `actual`/`consensus`/`previous` con primera publicación → activa `release_surprise_features` | Debe traer `release_time` UTC, `available_at` y bandera de primera publicación |", "",
          "## 4. Descargas crudas (evidencia)", "", "Cada descarga está en su propio directorio nuevo `data/external/macro/raw/<fuente>/<sello UTC>/` con `payload.*` y `meta.json`. "
          "La fila `bls_schedule_2019` con HTTP 403 es la evidencia del bloqueo; las páginas `fed_statement_sample_*` verifican la hora de los comunicados del FOMC.", "",
          table(raw_downloads().to_dict("records"), ["fuente", "http", "bytes", "sha256", "recuperado_utc", "url"]), "",
          "## 5. Garantías anti-fuga (cada una con test)", "",
          "* `available_at ≤ decision_time` en todo join; unión **backward** (`merge_asof(..., direction=\"backward\")`); la última observación disponible, nunca la siguiente.",
          "* Modificar publicaciones **futuras** (cambiar valores y borrar filas con `available_at > T`) no altera ninguna característica con `decision_time ≤ T`.",
          "* Series de tasas: `available_at` conservador (BCE: fin del día de entrada en vigor; €STR: siguiente día hábil TARGET 09:00 UTC; FRED: 2 días hábiles de EE. UU.).",
          "* `slow_regime_only`: solo variables diarias/semanales; nunca decisión intradía alrededor de un anuncio.",
          "* Sin datos de BCE/Fed de **resultado** codificados como evento: solo reuniones programadas y conocidas de antemano.", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Descarga trazable de datos macro autorizados (BCE, FRED con clave propia, calendarios oficiales)")
    ap.add_argument("--ecb", action="store_true")
    ap.add_argument("--fred", action="store_true")
    ap.add_argument("--calendar", action="store_true")
    ap.add_argument("--doc", action="store_true", help="solo regenerar docs/MANIFIESTO_DATOS_MACRO.md")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    if a.all or a.ecb:
        print("BCE:", {k: v for k, v in download_ecb().items() if k in ("rows", "bytes", "sha256")})
    if a.all or a.fred:
        print("FRED:", download_fred()["status"])
    if a.all or a.calendar:
        print("Calendario:", {k: v for k, v in build_calendar().items() if k in ("rows", "bytes", "sha256")})
    print("Documento:", write_manifest_doc())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
