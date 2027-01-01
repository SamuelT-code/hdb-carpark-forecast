"""The dashboard opens with a small made-up forecast, without the network."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]


def publish(folder, info):
    """Write the three files the daily run publishes."""
    hours = pd.date_range("2027-01-01", periods=240, freq="h")
    wave = 0.5 + 0.3 * np.sin(np.arange(240) / 24 * 2 * np.pi)
    pd.DataFrame({cp: wave for cp in info["carpark_number"]}, index=hours).to_parquet(folder / "history.parquet")
    info.to_parquet(folder / "carpark_info.parquet")
    pd.DataFrame([(cp, h, 0.4) for cp in info["carpark_number"] for h in (1, 3, 6, 24)],
                 columns=["carpark", "horizon", "forecast"]).to_parquet(folder / "latest_forecast.parquet")


def test_new_car_park_without_a_location(tmp_path, monkeypatch):
    # KTHM and TH25 appeared in the feed before they had coordinates, and the map refused to draw
    publish(tmp_path, pd.DataFrame({"carpark_number": ["A10", "TH25"], "address": ["BLK 201", "BLK 210"],
                                    "lat": [1.36, np.nan], "lon": [103.85, np.nan]}))
    monkeypatch.setenv("HDB_FORECAST", str(tmp_path))
    monkeypatch.chdir(ROOT)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert any("1 car parks with a known location" in c.value for c in app.caption)
