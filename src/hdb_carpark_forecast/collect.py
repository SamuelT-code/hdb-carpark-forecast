"""Fetch HDB car park availability snapshots and store them as daily Parquet files.

Backfill the last N days, one snapshot per hour:
    uv run python -m hdb_carpark_forecast.collect --days 730
"""

import argparse
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.data.gov.sg/v1/transport/carpark-availability"
COLUMNS = ["snapshot_hour", "carpark_number", "lot_type", "update_datetime", "lots_available", "total_lots"]
KEY = ["snapshot_hour", "carpark_number", "lot_type"]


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
    parser.add_argument("--days", type=int, required=True, help="number of full days to fetch, ending yesterday")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    end = datetime.combine(date.today(), datetime.min.time())
    start = end - timedelta(days=args.days)
    hours = [start + timedelta(hours=h) for h in range(args.days * 24)]
    backfill(hours, args.data_dir)


if __name__ == "__main__":
    main()
