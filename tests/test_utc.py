# Este archivo: pruebas de la conversion de horas a UTC.
import pandas as pd

from ml_trading_pipeline.data import OHLCVDataLoader


def test_mt5_csv_naive_broker_time_is_converted_to_utc(tmp_path):
    csv_path = tmp_path / "mt5.csv"
    csv_path.write_text(
        "\t".join(["<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<TICKVOL>"])
        + "\n"
        + "2024.01.01\t10:00:00\t1.1000\t1.1010\t1.0990\t1.1005\t100\n",
        encoding="utf-8",
    )

    data = OHLCVDataLoader.load_mt5_csv(
        csv_path,
        source_timezone="EET",
        drop_incomplete=False,
    )

    assert data.index[0] == pd.Timestamp("2024-01-01T08:00:00+00:00")
    assert str(data.index.tz) == "UTC"


def test_incomplete_and_future_candles_are_discarded():
    index = pd.date_range("2024-01-01T12:00:00Z", periods=3, freq="15min")
    data = pd.DataFrame(
        {
            "Open": [1.0, 1.0, 1.0],
            "High": [1.1, 1.1, 1.1],
            "Low": [0.9, 0.9, 0.9],
            "Close": [1.0, 1.0, 1.0],
            "Volume": [100, 100, 100],
        },
        index=index,
    )

    filtered = OHLCVDataLoader.discard_incomplete_candles(
        data,
        "M15",
        current_utc_time=pd.Timestamp("2024-01-01T12:30:00Z"),
    )

    assert list(filtered.index) == [pd.Timestamp("2024-01-01T12:00:00Z")]
