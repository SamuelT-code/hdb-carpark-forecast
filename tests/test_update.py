import gzip
from datetime import datetime, timedelta

import pandas as pd
import pytest

from hdb_carpark_forecast import model, update
from test_model import panel

NOW = datetime(2025, 2, 11, 6, 7)
LAST = pd.Timestamp("2025-02-11 06:00")


def fake_fetch(wide):
    """API payloads built from `wide`, empty for hours it doesn't have."""
    def fetch(when):
        hour = pd.Timestamp(when).floor("h")
        if hour not in wide.index:
            return {"items": []}
        stamp = when.strftime("%Y-%m-%dT%H:%M:%S")
        return {"items": [{"carpark_data": [
            {"carpark_number": cp, "update_datetime": stamp,
             "carpark_info": [{"lot_type": "C", "lots_available": str(round(100 * (1 - v))), "total_lots": "100"}]}
            for cp, v in wide.loc[hour].items()
        ]}]}
    return fetch


def test_update_writes_forecasts_history_and_info(tmp_path):
    wide = panel(24 * 42)
    for h in update.HORIZONS:
        text = model.train(wide, h, sample=1.0, holidays=[]).model_to_string()
        (tmp_path / f"lgbm_{h}h.txt.gz").write_bytes(gzip.compress(text.encode()))
    info = pd.DataFrame({"carpark_number": ["A", "B"], "lat": [1.30, 1.35], "lon": [103.80, 103.90]})
    out = tmp_path / "out"

    update.update(out, model_dir=tmp_path, now=NOW, fetch=fake_fetch(wide), pause=0, info=lambda: info)

    fc = pd.read_parquet(out / "latest_forecast.parquet")
    assert len(fc) == 2 * 4
    assert (fc["hour"] == LAST + pd.to_timedelta(fc["horizon"], unit="h")).all()
    assert fc["forecast"].between(0, 1).all()

    history = pd.read_parquet(out / "history.parquet")
    assert history.index[0] == LAST - pd.Timedelta("7D")
    assert history.index[-1] == LAST
    # lots are whole numbers out of 100
    assert (history - wide.loc[history.index, history.columns]).abs().max().max() <= 0.005

    pd.testing.assert_frame_equal(pd.read_parquet(out / "carpark_info.parquet"), info)


def test_update_fails_and_writes_nothing_when_readings_are_old(tmp_path):
    wide = panel(24 * 42)
    with pytest.raises(AssertionError, match="latest reading"):
        update.update(tmp_path / "out", model_dir=tmp_path, now=NOW + timedelta(days=2),
                      fetch=fake_fetch(wide), pause=0, info=lambda: None)
    assert not (tmp_path / "out").exists()
