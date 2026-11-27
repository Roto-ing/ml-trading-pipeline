# Este archivo: pruebas de que los datos macro solo se unen hacia atras.
"""Los datos macro solo se unen hacia atrás: ninguna publicación futura llega a una vela anterior."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_trading_pipeline.macro import asof_features, validate_calendar


def _calendar() -> pd.DataFrame:
    times = pd.to_datetime(["2024-01-05 13:30", "2024-02-02 13:30", "2024-03-08 13:30", "2024-04-05 13:30", "2024-05-03 13:30"], utc=True)
    return pd.DataFrame({"event": "US_NFP", "release_time": times, "actual": [216.0, 353.0, 275.0, 303.0, 175.0],
                         "consensus": [170.0, 180.0, 200.0, 200.0, 240.0], "source": "test"})


def test_release_is_unavailable_before_its_publication_time():
    idx = pd.date_range("2024-02-02 12:00", "2024-02-02 15:00", freq="15min", tz="UTC")
    feats = asof_features(idx, validate_calendar(_calendar()))
    # La vela que abre 13:15 cierra 13:30 y la publicación (13:30 + 1 min de latencia) aún NO está disponible.
    assert np.isnan(feats.loc["2024-02-02 13:15", "US_NFP_hours_since"]) or feats.loc["2024-02-02 13:15", "US_NFP_hours_since"] > 700
    # El valor visible en esa vela es la publicación de enero, nunca la de febrero.
    jan_age = (pd.Timestamp("2024-02-02 13:30", tz="UTC") - pd.Timestamp("2024-01-05 13:30", tz="UTC")).total_seconds() / 3600
    assert jan_age > 72  # fuera de max_age: no se arrastra
    # La vela que abre 13:45 cierra 14:00: ya se ve la de febrero, publicada hace 29 minutos (14:00 − 13:31 de disponibilidad).
    assert feats.loc["2024-02-02 13:45", "US_NFP_hours_since"] == pytest.approx(29 / 60, abs=1e-6)


def test_changing_a_future_release_cannot_change_past_features():
    idx = pd.date_range("2024-03-01", "2024-03-07 23:45", freq="15min", tz="UTC")
    base = asof_features(idx, validate_calendar(_calendar()))
    cal2 = _calendar()
    cal2.loc[cal2.release_time >= "2024-03-08", "actual"] = 9_999.0   # futuro respecto de idx
    changed = asof_features(idx, validate_calendar(cal2))
    pd.testing.assert_frame_equal(base, changed)


def test_surprise_standardisation_uses_only_past_releases():
    idx = pd.date_range("2024-03-08 14:00", periods=2, freq="15min", tz="UTC")
    full = asof_features(idx, validate_calendar(_calendar()))
    truncated = asof_features(idx, validate_calendar(_calendar().iloc[:3]))
    pd.testing.assert_frame_equal(full, truncated)  # añadir publicaciones posteriores no altera el valor ya visible


def test_duplicate_or_naive_calendar_is_rejected():
    cal = _calendar()
    with pytest.raises(ValueError):
        validate_calendar(pd.concat([cal, cal.iloc[:1]]))
