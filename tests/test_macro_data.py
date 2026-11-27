# Este archivo: pruebas de los datos macro externos.
"""Datos macro externos: higiene de claves, zona horaria, disponibilidad, join as-of backward y ausencia de fuga (modificar el futuro no cambia el pasado)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline import macro, macro_data as md

ROOT = Path(__file__).resolve().parents[1]
MACRO = ROOT / "data" / "external" / "macro"
FAKE_KEY = "abcd1234efgh5678ijkl9012mnop3456"

FED_MAIN = """<html><body>
<div class="panel panel-default"><h4>2026 FOMC Meetings</h4>
<div class="row fomc-meeting"><div class="fomc-meeting__month"><strong>January</strong></div><div class="fomc-meeting__date">27-28</div>
<div><a href="/newsevents/pressreleases/monetary20260128a.htm">HTML</a></div><div class="fomc-meeting__minutes"><br/> (Released February 18, 2026)</div></div>
<div class="row fomc-meeting"><div class="fomc-meeting__month"><strong>March</strong></div><div class="fomc-meeting__date">17-18*</div>
<div><a href="/newsevents/pressreleases/monetary20260318a.htm">HTML</a></div><div class="fomc-meeting__minutes"><br/> (Released April 08, 2026)</div></div>
<div class="row fomc-meeting"><div class="fomc-meeting__month"><strong>December</strong></div><div class="fomc-meeting__date">8-9*</div><div></div></div>
</div>
<div class="panel panel-default"><h4>2025 FOMC Meetings</h4>
<div class="row fomc-meeting"><div class="fomc-meeting__month"><strong>August</strong></div><div class="fomc-meeting__date">22 (notation vote)</div><div></div></div>
</div></body></html>"""

FED_HIST = """<html><body>
<div class="panel panel-default"><h5 class="panel-heading panel-heading--shaded">April/May 30-1 Meeting - 2019</h5>
<a href="/newsevents/pressreleases/monetary20190501a.htm">Statement</a><p>Minutes (Released May 22, 2019):</p></div>
<div class="panel panel-default"><h5 class="panel-heading panel-heading--shaded">October 4 (unscheduled) - 2019</h5>
<a href="/newsevents/pressreleases/monetary20191011a.htm">Statement</a></div>
<div class="panel panel-default"><h5 class="panel-heading panel-heading--shaded">March 17-18 (cancelled) Meeting - 2019</h5></div>
</body></html>"""

BLS_HTML = """<table><tr><td>Friday, January 04, 2019</td><td>08:30 AM</td><td>Employment Situation for December 2018</td></tr>
<tr><td>Friday, January 11, 2019</td><td>08:30 AM</td><td>Consumer Price Index for December 2018</td></tr>
<tr><td>Tuesday, January 15, 2019</td><td>08:30 AM</td><td>Import and Export Price Indexes for December 2018</td></tr>
<tr><td>Friday, July 05, 2019</td><td>08:30 AM</td><td>Employment Situation for June 2019</td></tr></table>"""


# --- secretos -------------------------------------------------------------------------------------------------------

def test_redact_removes_keys_from_urls_and_known_secrets(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    assert FAKE_KEY not in md.redact(f"https://x/y?series_id=DFF&api_key={FAKE_KEY}&file_type=json")
    assert FAKE_KEY not in md.redact(f"fallo con la clave {FAKE_KEY} en el texto")
    assert "api_key=REDACTED" in md.redact("https://x?api_key=zzzzzzzz")


def test_load_env_returns_only_names_and_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"# comentario\nFRED_API_KEY={FAKE_KEY}\nOTRA=valor\n", encoding="utf-8")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setenv("OTRA", "ya-definida")
    names = md.load_env(env)
    assert names == ["FRED_API_KEY"]                                  # nombres, nunca valores; no pisa OTRA
    assert md.os.environ["OTRA"] == "ya-definida"


def test_gitignore_protects_env_files():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in text and ".env.*" in text and "!.env.example" in text


def test_fred_without_key_makes_no_request_and_records_not_obtained(tmp_path, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(md, "MACRO_DIR", tmp_path)
    monkeypatch.setattr(md, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(md, "load_env", lambda path=None: [])
    monkeypatch.setattr(md, "fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe haber ninguna petición a FRED sin clave")))
    entry = md.download_fred()
    assert entry["status"] == "not_obtained" and not (tmp_path / "fred_policy_rates.csv").exists()


def test_fred_with_key_never_writes_the_key_anywhere(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    monkeypatch.setattr(md, "MACRO_DIR", tmp_path)
    monkeypatch.setattr(md, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(md, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(md, "PROJECT_ROOT", tmp_path)
    calls: list[dict] = []

    def fake_fetch(url, params=None, **kw):
        calls.append(dict(params or {}))
        body = json.dumps({"observations": [{"date": "2024-01-02", "value": "5.33", "realtime_start": "2024-01-03"}, {"date": "2024-01-03", "value": ".", "realtime_start": "2024-01-04"}]}).encode()
        return md.Fetched(md.redact(f"{url}?api_key={params['api_key']}"), 200, body, {}, "2026-11-08T00:00:00+00:00")

    monkeypatch.setattr(md, "fetch", fake_fetch)
    entry = md.download_fred()
    assert entry["status"] == "obtained" and all(c["output_type"] == 4 for c in calls)
    blob = ""
    for p in tmp_path.rglob("*"):
        if p.is_file():
            blob += p.read_text(encoding="utf-8", errors="ignore")
    assert FAKE_KEY not in blob, "la clave API apareció en un archivo generado"
    df = pd.read_csv(tmp_path / "fred_policy_rates.csv")
    assert (pd.to_datetime(df["available_at"], utc=True) >= pd.to_datetime(df["observation_date"], utc=True)).all()


def test_fred_market_series_availability_skips_weekends_and_us_holidays():
    dates = pd.Series(pd.to_datetime(["2024-03-06", "2024-03-08", "2024-05-24", "2024-12-23", "2024-03-09"]))      # mié, vie, vie previo al Memorial Day (27-may), lun, sáb
    got = md.fred_available_at(dates)
    assert got.dt.tz is not None and str(got.dt.tz) == "UTC"
    assert [str(x.date()) for x in got] == ["2024-03-08", "2024-03-12", "2024-05-29", "2024-12-26", "2024-03-13"]      # sábado: avanza al lunes y suma 2 días hábiles (ante la duda, la fecha posterior)
    assert (got >= dates.dt.tz_localize("UTC") + pd.Timedelta(days=2)).all()
    assert md.fred_available_at(pd.Series([], dtype="datetime64[ns]")).empty


# --- BCE -----------------------------------------------------------------------------------------------------------

SDMX = b"KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS\nFM.B.U2.EUR.4F.KR.DFR.LEV,B,2022-07-27,0.00,A\nFM.B.U2.EUR.4F.KR.DFR.LEV,B,2022-09-14,0.75,A\n"


def test_ecb_policy_rate_is_available_only_at_the_end_of_its_effective_date():
    df = md.parse_ecb_csv(SDMX, "ECB_DFR")
    assert list(df["observation_date"]) == ["2022-07-27", "2022-09-14"]
    assert list(df["available_at"]) == ["2022-07-28T00:00:00Z", "2022-09-15T00:00:00Z"]


def test_estr_is_available_on_the_next_target_business_day_at_9_utc():
    raw = b"TIME_PERIOD,OBS_VALUE\n2024-03-28,3.909\n2024-04-02,3.907\n2024-04-03,3.907\n"           # Viernes Santo y Lunes de Pascua: sin publicación
    df = md.parse_ecb_csv(raw, "ESTR")
    assert df["available_at"].iloc[0] == "2024-04-02T09:00:00Z"        # la siguiente fecha con observación de la propia serie, no «+1 día»
    assert df["available_at"].iloc[1] == "2024-04-03T09:00:00Z"


def test_sdmx_with_missing_columns_is_rejected():
    with pytest.raises(ValueError):
        md.parse_ecb_csv(b"A,B\n1,2\n", "ECB_DFR")


# --- calendario oficial -----------------------------------------------------------------------------------------------

def test_fomc_main_page_parsing_and_kinds():
    meetings = md.parse_fomc_main(FED_MAIN)
    by_label = {(m["year"], m["label"]): m for m in meetings}
    assert by_label[(2026, "January 27-28")]["decision_date"] == "2026-01-28" and by_label[(2026, "January 27-28")]["minutes_release"] == "2026-02-18"
    assert by_label[(2026, "March 17-18")]["has_sep"] is True
    assert by_label[(2026, "December 8-9")]["decision_date"] == "2026-12-09"              # sin enlace aún: último día de la reunión
    assert by_label[(2025, "August 22 (notation vote)")]["kind"] == "notation_vote"


def test_fomc_historical_page_parsing_and_cross_month_meeting():
    ms = md.parse_fomc_historical(FED_HIST, 2019)
    kinds = {m["label"]: m["kind"] for m in ms}
    assert kinds["April/May 30-1"] == "scheduled" and kinds["October 4 (unscheduled)"] == "unscheduled" and kinds["March 17-18 (cancelled)"] == "cancelled"
    assert next(m for m in ms if m["label"] == "April/May 30-1")["decision_date"] == "2019-05-01"


def test_only_scheduled_meetings_become_events_and_dst_is_respected():
    meetings = md.parse_fomc_main(FED_MAIN) + md.parse_fomc_historical(FED_HIST, 2019)
    events, excluded = md.fomc_events(meetings)
    assert set(excluded["kind"]) == {"notation_vote", "unscheduled", "cancelled"}
    assert (events["event"] == "US_FOMC_DECISION").all() and events["scheduled"].all() and not events["consensus_available"].any()
    rt = dict(zip(events["release_time"], events["available_at"]))
    assert "2026-01-28T19:00:00Z" in rt                    # EST: 14:00 ET = 19:00 UTC
    assert "2026-03-18T18:00:00Z" in rt                    # EDT (desde el 8-mar-2026): 14:00 ET = 18:00 UTC
    assert "2019-05-01T18:00:00Z" in rt
    assert all(pd.Timestamp(a) - pd.Timestamp(r) == pd.Timedelta(minutes=1) for r, a in rt.items())


def test_et_to_utc_around_both_dst_transitions():
    assert md.et_to_utc("2024-03-08", "08:30").hour == 13        # EST
    assert md.et_to_utc("2024-03-11", "08:30").hour == 12        # EDT
    assert md.et_to_utc("2024-11-01", "08:30").hour == 12        # EDT
    assert md.et_to_utc("2024-11-04", "08:30").hour == 13        # EST


def test_bea_json_keeps_exact_utc_timestamps_deduplicates_and_limits_coverage():
    raw = json.dumps({"Gross Domestic Product": {"release_dates": ["2025-01-30T13:30:00+00:00", "2025-04-30T12:30:00+00:00", "2025-04-30T12:30:00+00:00"]},
                      "Personal Income and Outlays": {"release_dates": ["2025-01-31T13:30:00+00:00"]}, "Otro": {"release_dates": ["2025-01-01T13:30:00+00:00"]}}).encode()
    ev = md.bea_events(raw)
    assert sorted(ev["event"].unique()) == ["US_GDP", "US_PCE"] and len(ev) == 3
    assert (ev["coverage_start"] == "2025-01-01").all()


def test_bls_parser_extracts_only_nfp_and_cpi_with_correct_utc_time():
    ev = md.parse_bls_schedule_html(BLS_HTML)
    got = dict(zip(ev["release_time"], ev["event"]))
    assert got == {"2019-01-04T13:30:00Z": "US_NFP", "2019-01-11T13:30:00Z": "US_CPI", "2019-07-05T12:30:00Z": "US_NFP"}


# --- archivos reales (si existen) ---------------------------------------------------------------------------------------

needs_data = pytest.mark.skipif(not (MACRO / "MANIFEST.json").exists(), reason="no hay datos macro descargados")


@needs_data
def test_manifest_hashes_sizes_and_required_fields_match_the_files():
    man = json.loads((MACRO / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    required = {"id", "status", "source", "license_terms", "downloaded_utc", "sha256", "bytes", "columns", "intended_use"}
    ok = [e for e in man["entries"] if e["status"] == "obtained"]
    assert ok, "debe haber al menos un archivo obtenido"
    for e in ok:
        assert required <= set(e) and {"timezone", "historical_availability", "vintage_status", "contains_revised_data", "contains_first_release"} <= set(e)
        path = ROOT / e["file"]
        assert md.file_sha256(path) == e["sha256"], f"{e['id']}: el hash no coincide"
        assert path.stat().st_size == e["bytes"] <= md.MAX_BYTES[path.name]
    for e in man["entries"]:
        if e["status"] != "obtained":
            assert e.get("reason"), f"{e['id']}: toda fuente no obtenida debe explicar por qué"
    assert FAKE_KEY not in json.dumps(man) and "api_key=" not in json.dumps(man).lower().replace("api_key=redacted", "")


@needs_data
def test_real_calendar_is_schedule_only_with_no_invented_consensus():
    cal = pd.read_csv(MACRO / "economic_calendar_first_release.csv")
    assert not cal["consensus_available"].any() and cal["consensus"].isna().all() and cal["actual"].isna().all() and not cal["surprise_route_eligible"].any()
    assert cal["scheduled"].all()
    sch = macro.validate_schedule(cal)
    assert (sch["available_at"] >= sch["release_time"]).all()
    per_year = cal[cal["event"] == "US_FOMC_DECISION"].assign(y=lambda d: d["release_time"].str[:4]).groupby("y").size()
    assert per_year.loc["2021":"2026"].eq(8).all()
    with pytest.raises(macro.SurpriseUnavailable):
        macro.release_surprise_features(pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC"), cal.assign(release_time=pd.to_datetime(cal["release_time"], utc=True)))


@needs_data
def test_real_ecb_series_is_causal_and_anchored():
    rates = macro.load_rate_series(MACRO / "ecb_policy_rates.csv")
    assert (rates["available_at"] >= rates["observation_date"]).all()
    dfr = rates[rates["series_id"] == "ECB_DFR"].set_index("observation_date")["value"]
    assert dfr.loc["2022-09-14"] == pytest.approx(0.75) and dfr.loc["2023-09-20"] == pytest.approx(4.0)
    idx = pd.date_range("2019-03-01", periods=2, freq="15min", tz="UTC")
    f = macro.asof_series(idx, rates)
    assert f["ECB_DFR_value"].iloc[0] == pytest.approx(-0.40)             # nivel vigente al inicio gracias a la observación ancla


# --- ausencia de fuga (sintético) ---------------------------------------------------------------------------------------

def _schedule() -> pd.DataFrame:
    rel = pd.to_datetime(["2024-01-31 19:00", "2024-03-20 18:00", "2024-05-01 18:00", "2024-06-12 18:00"], utc=True)
    return pd.DataFrame({"event": "US_FOMC_DECISION", "release_time": rel, "available_at": rel + pd.Timedelta(minutes=1), "coverage_start": "2024-01-01", "coverage_end": "2024-12-31",
                         "source": "t", "scheduled": True})


def test_scheduled_features_look_only_at_available_releases_and_known_schedule():
    idx = pd.date_range("2024-03-20 17:30", "2024-03-20 19:30", freq="15min", tz="UTC")
    f = macro.scheduled_event_features(idx, _schedule())
    assert f.loc["2024-03-20 17:30", "US_FOMC_DECISION_hours_to_next"] == pytest.approx(0.25)   # la vela abre 17:30 y cierra (decisión) 17:45; el evento (conocido de antemano) es a las 18:00
    assert np.isnan(f.loc["2024-03-20 17:30", "US_FOMC_DECISION_hours_since"]) or f.loc["2024-03-20 17:30", "US_FOMC_DECISION_hours_since"] > 700
    # La vela 17:45 cierra a las 18:00: la publicación (18:00 + 1 min) aún no está disponible
    assert f.loc["2024-03-20 17:45", "US_FOMC_DECISION_hours_since"] > 700 or np.isnan(f.loc["2024-03-20 17:45", "US_FOMC_DECISION_hours_since"])
    # La vela 18:00 cierra a las 18:15: ya disponible, publicada hace 15 min
    assert f.loc["2024-03-20 18:00", "US_FOMC_DECISION_hours_since"] == pytest.approx(0.25)
    assert (f["US_FOMC_DECISION_event_day"] == 1).all()


def test_scheduled_features_are_nan_outside_coverage_not_zero():
    idx = pd.date_range("2023-06-01", periods=4, freq="15min", tz="UTC")
    f = macro.scheduled_event_features(idx, _schedule())
    assert f.isna().all().all(), "fuera de cobertura debe ser NaN: la ausencia de datos no es ausencia de evento"


def test_lead_cap_hides_events_announced_too_far_ahead():
    idx = pd.date_range("2024-03-01", periods=2, freq="15min", tz="UTC")      # el evento es 19 días después
    f = macro.scheduled_event_features(idx, _schedule(), lead_cap_hours=168.0)
    assert f["US_FOMC_DECISION_hours_to_next"].isna().all()


def test_changing_or_deleting_future_events_cannot_change_past_features():
    idx = pd.date_range("2024-03-01", "2024-03-20 17:00", freq="15min", tz="UTC")
    base = macro.scheduled_event_features(idx, _schedule())
    cut = idx[-1] + pd.Timedelta(minutes=15)
    mutated = _schedule()
    future = mutated["available_at"] > cut + pd.Timedelta(hours=170)                 # eventos fuera del horizonte conocido de la última decisión
    mutated.loc[future, "release_time"] = mutated.loc[future, "release_time"] + pd.Timedelta(days=3)
    mutated.loc[future, "available_at"] = mutated.loc[future, "release_time"] + pd.Timedelta(minutes=1)
    pd.testing.assert_frame_equal(base, macro.scheduled_event_features(idx, mutated))
    pd.testing.assert_frame_equal(base, macro.scheduled_event_features(idx, _schedule()[_schedule()["release_time"] <= "2024-03-20 18:00"]))   # borrar publicaciones posteriores


def test_offsets_count_bars_since_release_and_never_look_ahead():
    idx = pd.date_range("2024-03-20 17:45", "2024-03-20 19:00", freq="15min", tz="UTC")
    off = macro.event_offsets(idx, _schedule(), "US_FOMC_DECISION")
    assert off.loc["2024-03-20 18:00"] == 0 and off.loc["2024-03-20 18:15"] == 1 and off.loc["2024-03-20 19:00"] == 4
    assert off.loc["2024-03-20 17:45"] > 1000                      # todavía es la reunión anterior (no mira el futuro)


def test_asof_series_uses_the_last_available_value_and_ignores_later_revisions():
    s = pd.DataFrame({"series_id": "X", "observation_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True), "value": [1.0, 2.0, 3.0],
                      "available_at": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"], utc=True)})
    idx = pd.date_range("2024-01-03 00:00", periods=3, freq="12h", tz="UTC")
    f = macro.asof_series(idx, s)
    # La vela abre 00:00 y decide a las 00:15: la observación del 3-ene (disponible el 4-ene 00:00) todavía no existe a las 3-ene 12:15
    assert list(f["X_value"]) == [2.0, 2.0, 3.0]
    s2 = s.copy()
    s2.loc[2, "value"] = 999.0                                      # valor futuro (disponible 2024-01-04) alterado
    pd.testing.assert_frame_equal(macro.asof_series(idx[:2], s), macro.asof_series(idx[:2], s2))


def test_asof_series_rejects_naive_index_and_max_age_blanks_stale_values():
    s = pd.DataFrame({"series_id": "X", "observation_date": pd.to_datetime(["2024-01-01"], utc=True), "value": [1.0], "available_at": pd.to_datetime(["2024-01-02"], utc=True)})
    with pytest.raises(ValueError):
        macro.asof_series(pd.date_range("2024-01-05", periods=2, freq="15min"), s)
    f = macro.asof_series(pd.date_range("2024-02-01", periods=2, freq="15min", tz="UTC"), s, max_age_days=10)
    assert f["X_value"].isna().all()


def test_asof_change_uses_values_known_at_each_time():
    s = pd.DataFrame({"series_id": "X", "observation_date": pd.to_datetime(["2024-01-01", "2024-01-10"], utc=True), "value": [1.0, 4.0],
                      "available_at": pd.to_datetime(["2024-01-02", "2024-01-11"], utc=True)})
    idx = pd.DatetimeIndex([pd.Timestamp("2024-01-15", tz="UTC")])
    ch = macro.asof_change(idx, s, days=7)                         # ahora = 4 (disponible 11-ene), hace 7 días (8-ene) = 1
    assert ch["X_chg_7d"].iloc[0] == pytest.approx(3.0)


def test_schedule_validation_rejects_bad_inputs():
    bad = _schedule()
    bad.loc[0, "available_at"] = bad.loc[0, "release_time"] - pd.Timedelta(minutes=5)
    with pytest.raises(ValueError):
        macro.validate_schedule(bad)
    with pytest.raises(ValueError):
        macro.validate_schedule(pd.concat([_schedule(), _schedule().iloc[:1]]))
    unscheduled = _schedule().assign(scheduled=False)
    with pytest.raises(ValueError):
        macro.validate_schedule(unscheduled)


def test_surprise_route_never_invents_consensus():
    idx = pd.date_range("2024-03-08 14:00", periods=2, freq="15min", tz="UTC")
    cal = pd.DataFrame({"event": "US_NFP", "release_time": pd.to_datetime(["2024-03-08 13:30"], utc=True), "actual": [275.0], "consensus": [np.nan], "source": "t",
                        "first_release_verified": [True], "consensus_available": [False]})
    with pytest.raises(macro.SurpriseUnavailable):
        macro.release_surprise_features(idx, cal)
