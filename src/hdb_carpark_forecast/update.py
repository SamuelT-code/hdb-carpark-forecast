"""Daily refresh for the public dashboard: fetch the last 15 days from the API and forecast with the saved models.

    uv run python -m hdb_carpark_forecast.update out
"""

import gzip
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import pandas as pd

from hdb_carpark_forecast.collect import backfill, fetch_carpark_info, fetch_snapshot
from hdb_carpark_forecast.evaluate import load_occupancy
from hdb_carpark_forecast.model import latest

HORIZONS = [1, 3, 6, 24]


def update(out_dir, model_dir="models", days=15, now=None, fetch=fetch_snapshot, pause=2, info=fetch_carpark_info):
    # stored hours are Singapore time, the GitHub runner clock is UTC
    now = now or datetime.now(ZoneInfo("Asia/Singapore")).replace(tzinfo=None)
    # the hour's snapshot is fetched at HH:01, so give it a minute or two
    end = (now - timedelta(minutes=2)).replace(minute=0, second=0, microsecond=0)
    # 15 days covers the longest lag feature, two weeks back
    hours = [end - timedelta(hours=h) for h in range(days * 24, -1, -1)]
    with tempfile.TemporaryDirectory() as raw:
        backfill(hours, raw, fetch, pause)
        wide = load_occupancy(raw)

    # fail before writing anything, so the last good forecast stays up
    assert end - wide.index[-1] <= pd.Timedelta("3h"), f"latest reading is {wide.index[-1]}, expected near {end}"
    models = {h: lgb.Booster(model_str=gzip.decompress((Path(model_dir) / f"lgbm_{h}h.txt.gz").read_bytes()).decode())
              for h in HORIZONS}
    fc = latest(wide, models)
    assert fc["forecast"].notna().any(), "no forecasts"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(out / "latest_forecast.parquet", index=False)
    wide.loc[wide.index[-1] - pd.Timedelta("7D"):].to_parquet(out / "history.parquet")
    info().to_parquet(out / "carpark_info.parquet", index=False)
    print(f"{fc['carpark'].nunique()} car parks, forecasts from {wide.index[-1]}")


if __name__ == "__main__":
    update(sys.argv[1] if len(sys.argv) > 1 else "out")
