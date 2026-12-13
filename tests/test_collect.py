import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import requests

from hdb_carpark_forecast import collect

FIXTURE = Path(__file__).parent / "fixtures" / "snapshot_small.json"
HOUR = datetime(2026, 12, 11, 9)


@pytest.fixture
def payload():
    return json.loads(FIXTURE.read_text())


def make_response(status, body=None):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(body or {}).encode()
    return r


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)


def test_fetch_sends_date_time_param(payload):
    session = FakeSession([make_response(200, payload)])
    assert collect.fetch_snapshot(HOUR, session=session) == payload
    assert session.calls == [{"date_time": "2026-12-11T09:00:00"}]


def test_fetch_without_time_sends_no_param(payload):
    session = FakeSession([make_response(200, payload)])
    collect.fetch_snapshot(session=session)
    assert session.calls == [None]


def test_fetch_retries_429_and_5xx(payload):
    session = FakeSession([make_response(429), make_response(503), make_response(200, payload)])
    assert collect.fetch_snapshot(HOUR, session=session) == payload
    assert len(session.calls) == 3


def test_fetch_gives_up_after_retries():
    session = FakeSession([make_response(500)] * 5)
    with pytest.raises(requests.HTTPError):
        collect.fetch_snapshot(HOUR, session=session, retries=5)


def test_fetch_does_not_retry_404():
    session = FakeSession([make_response(404)])
    with pytest.raises(requests.HTTPError):
        collect.fetch_snapshot(HOUR, session=session)
    assert len(session.calls) == 1


def test_to_long_one_row_per_carpark_and_lot_type(payload):
    df = collect.to_long(payload, HOUR)
    assert len(df) == 13
    assert list(df.columns) == collect.COLUMNS
    a88 = df[df.carpark_number == "A88"].set_index("lot_type")
    assert a88.loc["Y", "lots_available"] == 64
    assert a88.loc["Y", "total_lots"] == 46
    assert (df.snapshot_hour == HOUR).all()


def test_to_long_keeps_update_datetime_per_entry(payload):
    df = collect.to_long(payload, HOUR)
    jb3 = df[df.carpark_number == "JB3"].set_index("lot_type").update_datetime
    assert jb3["C"] == pd.Timestamp("2026-12-11 08:54:46")
    assert jb3["Y"] == pd.Timestamp("2026-12-11 08:48:46")


def test_validate_drops_impossible_rows_and_keeps_all_lot_types(payload):
    clean, dropped = collect.validate(collect.to_long(payload, HOUR))
    assert dropped == 3
    assert len(clean) == 10
    assert not ((clean.carpark_number == "TEST").any())
    assert set(clean.lot_type) == {"C", "H", "Y"}
    assert (clean.lots_available <= clean.total_lots).all()


def test_save_and_existing_hours(tmp_path, payload):
    clean, _ = collect.validate(collect.to_long(payload, HOUR))
    collect.save_hour(clean, tmp_path)
    collect.save_hour(clean, tmp_path)  # saving twice must not duplicate
    df = pd.read_parquet(tmp_path / "2026-12-11.parquet")
    assert len(df) == 10
    assert collect.existing_hours(tmp_path, HOUR.date()) == {HOUR}


def test_backfill_skips_hours_already_saved(tmp_path, payload):
    first = datetime(2026, 12, 11, 8)
    clean, _ = collect.validate(collect.to_long(payload, first))
    collect.save_hour(clean, tmp_path)

    fetched = []

    def fake_fetch(when):
        fetched.append(when)
        return payload

    hours = [datetime(2026, 12, 11, h) for h in (8, 9, 10)]
    collect.backfill(hours, tmp_path, fetch=fake_fetch, pause=0)

    # asks one minute past the hour, see backfill()
    assert fetched == [h + timedelta(minutes=1) for h in hours[1:]]
    assert collect.existing_hours(tmp_path, first.date()) == set(hours)


def test_fetch_carpark_info_converts_svy21_to_lat_lon():
    body = {"result": {"total": 2, "records": [
        # SVY21 false origin, defined at 1 deg 22' N, 103 deg 50' E
        {"car_park_no": "AA", "address": "BLK 1", "x_coord": "28001.642", "y_coord": "38744.572",
         "car_park_type": "SURFACE CAR PARK", "type_of_parking_system": "ELECTRONIC PARKING"},
        {"car_park_no": "BB", "address": "BLK 2", "x_coord": "30314.7936", "y_coord": "31490.4942",
         "car_park_type": "BASEMENT CAR PARK", "type_of_parking_system": "ELECTRONIC PARKING"},
    ]}}
    info = collect.fetch_carpark_info(session=FakeSession([make_response(200, body)]))

    assert list(info["carpark_number"]) == ["AA", "BB"]
    assert info.loc[0, "lat"] == pytest.approx(1 + 22 / 60, abs=1e-6)
    assert info.loc[0, "lon"] == pytest.approx(103 + 50 / 60, abs=1e-6)
    assert info.loc[1, "lat"] < info.loc[0, "lat"]  # smaller northing is further south


def test_fetch_carpark_info_refuses_a_partial_list():
    body = {"result": {"total": 3, "records": []}}
    with pytest.raises(AssertionError):
        collect.fetch_carpark_info(session=FakeSession([make_response(200, body)]))
