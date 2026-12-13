"""Fetch HDB car park availability snapshots and store them as daily Parquet files.

Backfill the last N days, one snapshot per hour:
    uv run python -m hdb_carpark_forecast.collect --days 730

Car park addresses and locations for the dashboard map:
    uv run python -m hdb_carpark_forecast.collect --info
"""

import argparse
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from pyproj import Transformer

URL = "https://api.data.gov.sg/v1/transport/carpark-availability"
COLUMNS = ["snapshot_hour", "carpark_number", "lot_type", "update_datetime", "lots_available", "total_lots"]
KEY = ["snapshot_hour", "carpark_number", "lot_type"]
INFO_URL = "https://data.gov.sg/api/action/datastore_search"
INFO_ID = "d_23f946fa557947f93a8043bbef41dd09"  # HDB Carpark Information


def fetch_snapshot(when=None, session=requests, retries=5, backoff=5):
    # the API reads date_time as Singapore local time, so all times here stay naive SGT
    params = {"date_time": when.strftime("%Y-%m-%dT%H:%M:%S")} if when else None
    for attempt in range(retries):
        try:
            r = session.get(URL, params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1:
                raise
        else:
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r.json()
        if attempt < retries - 1:
            time.sleep(backoff * 2**attempt)
    r.raise_for_status()


def fetch_carpark_info(session=requests):
    """Address, type and latitude/longitude of every HDB car park."""
    r = session.get(INFO_URL, params={"resource_id": INFO_ID, "limit": 10000}, timeout=30)
    r.raise_for_status()
    result = r.json()["result"]
    assert len(result["records"]) == result["total"], "car park list came back incomplete"
    df = pd.DataFrame(result["records"], columns=["car_park_no", "address", "x_coord", "y_coord",
                                                  "car_park_type", "type_of_parking_system"])
    # coordinates are SVY21 metres (EPSG:3414)
    to_wgs84 = Transformer.from_crs("EPSG:3414", "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(df["x_coord"].astype(float).to_numpy(), df["y_coord"].astype(float).to_numpy())
    return (df.drop(columns=["x_coord", "y_coord"]).rename(columns={"car_park_no": "carpark_number"})
            .assign(lat=lat, lon=lon))


def to_long(payload, snapshot_hour):
    rows = [
        (snapshot_hour, cp["carpark_number"], info["lot_type"], cp["update_datetime"],
         info["lots_available"], info["total_lots"])
        for item in payload["items"]
        for cp in item.get("carpark_data", [])
        for info in cp["carpark_info"]
    ]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["snapshot_hour"] = pd.to_datetime(df["snapshot_hour"])
    df["update_datetime"] = pd.to_datetime(df["update_datetime"])
    # counts arrive as strings
    df[["lots_available", "total_lots"]] = df[["lots_available", "total_lots"]].astype(int)
    return df


def validate(df):
    """Drop impossible rows. Lot types are kept separate, never summed."""
    ok = (df["total_lots"] > 0) & (df["lots_available"] >= 0) & (df["lots_available"] <= df["total_lots"])
    clean = df[ok].drop_duplicates(KEY)
    return clean, len(df) - len(clean)


def day_path(data_dir, day):
    return Path(data_dir) / f"{day:%Y-%m-%d}.parquet"


def existing_hours(data_dir, day):
    path = day_path(data_dir, day)
    if not path.exists():
        return set()
    hours = pd.read_parquet(path, columns=["snapshot_hour"])["snapshot_hour"]
    return set(hours.dt.to_pydatetime())


def save_hour(df, data_dir):
    path = day_path(data_dir, df["snapshot_hour"].iloc[0].date())
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df]).drop_duplicates(KEY)
    assert not df.duplicated(KEY).any()
    # write then rename, so a crash mid-write can't corrupt the hours already saved
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def backfill(hours, data_dir, fetch=fetch_snapshot, pause=2):
    done = {}
    for hour in hours:
        if hour.date() not in done:
            done[hour.date()] = existing_hours(data_dir, hour.date())
        if hour in done[hour.date()]:
            continue
        try:
            # the API returns the last snapshot of the same day before date_time, and the day's
            # first one lands around 00:00:36, so HH:00:00 is empty at midnight; HH:01 works for every hour
            clean, dropped = validate(to_long(fetch(hour + timedelta(minutes=1)), hour))
            if clean.empty:
                print(f"{hour:%Y-%m-%d %H:%M} empty response", flush=True)
            else:
                save_hour(clean, data_dir)
                print(f"{hour:%Y-%m-%d %H:%M} kept {len(clean)} dropped {dropped}", flush=True)
        except Exception as e:
            # a skipped hour is fetched again on the next run
            print(f"{hour:%Y-%m-%d %H:%M} failed: {e!r}", flush=True)
        time.sleep(pause)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, help="number of full days to fetch, ending yesterday")
    parser.add_argument("--info", action="store_true", help="save car park addresses and locations instead")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    if args.info:
        info = fetch_carpark_info()
        info.to_parquet(Path(args.data_dir) / "carpark_info.parquet", index=False)
        print(f"{len(info)} car parks saved")
        return
    if args.days is None:
        parser.error("--days or --info is required")

    end = datetime.combine(date.today(), datetime.min.time())
    start = end - timedelta(days=args.days)
    hours = [start + timedelta(hours=h) for h in range(args.days * 24)]
    backfill(hours, args.data_dir)


if __name__ == "__main__":
    main()
