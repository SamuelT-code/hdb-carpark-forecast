import numpy as np
import pandas as pd
import pytest

from hdb_carpark_forecast import evaluate

T0 = pd.Timestamp("2025-01-01 00:00")


def write_rows(data_dir, rows):
    cols = ["snapshot_hour", "carpark_number", "lot_type", "update_datetime", "lots_available", "total_lots"]
    df = pd.DataFrame(rows, columns=cols)
    for day, part in df.groupby(df["snapshot_hour"].dt.date):
        part.to_parquet(data_dir / f"{day}.parquet", index=False)


def test_load_occupancy_cleans_and_fills_the_hour_grid(tmp_path):
    h = lambda n: T0 + pd.Timedelta(hours=n)
    write_rows(tmp_path, [
        (h(0), "A", "C", h(0), 25, 100),
        (h(0), "A", "H", h(0), 1, 10),  # other lot types are ignored
        (h(2), "A", "C", h(2) - pd.Timedelta("2h"), 50, 100),  # stale
        (h(3), "A", "C", h(3), 0, 100),
        (h(0), "B", "C", pd.Timestamp("2019-01-01"), 5, 10),  # dead car park
        (h(3), "B", "C", pd.Timestamp("2019-01-01"), 5, 10),
    ])
    (tmp_path / "backfill.log").write_text("not parquet")

    wide = evaluate.load_occupancy(tmp_path)

    assert list(wide.columns) == ["A"]
    assert list(wide.index) == [h(0), h(1), h(2), h(3)]
    assert wide["A"].iloc[0] == pytest.approx(0.75)
    assert np.isnan(wide["A"].iloc[1])  # hour missing from the data
    assert np.isnan(wide["A"].iloc[2])  # stale reading
    assert wide["A"].iloc[3] == 1.0


def hourly(columns, start=T0):
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.date_range(start, periods=n, freq="h"), dtype=float)


def test_naive_shifts_by_whole_seasons():
    wide = hourly({"A": range(60)})
    assert evaluate.naive(wide, 1)["A"].iloc[10] == 9  # persistence
    assert evaluate.naive(wide, 3, season=24)["A"].iloc[30] == 6
    assert evaluate.naive(wide, 24, season=24)["A"].iloc[30] == 6
    assert evaluate.naive(wide, 30, season=24)["A"].iloc[50] == 2


def test_folds_are_back_to_back_and_end_at_the_last_hour():
    idx = pd.date_range(T0, periods=100, freq="h")
    folds = evaluate.folds(idx, n_folds=3, test_len="10h")
    assert folds == [
        (idx[70], idx[79]),
        (idx[80], idx[89]),
        (idx[90], idx[99]),
    ]


def test_backtest_scores_on_the_same_cells_for_every_method():
    # period-3 pattern: a season-3 naive forecast is perfect
    wide = hourly({"A": [0, 1, 2] * 10})
    wide.iloc[28, 0] = np.nan
    methods = {
        "persistence": lambda w, h, *_: evaluate.naive(w, h),
        "seasonal": lambda w, h, *_: evaluate.naive(w, h, season=3),
    }
    res = evaluate.backtest(wide, methods, horizons=[1], folds=[(wide.index[20], wide.index[28])],
                            reference="seasonal", mase_season=2).set_index("method")

    # 9 test hours, the last actual is missing
    assert (res["n"] == 8).all()
    assert res.loc["seasonal", "mae"] == 0
    # persistence errors over hours 20-27: 1, 2, 1, 1, 2, 1, 1, 2
    assert res.loc["persistence", "mae"] == pytest.approx(100 * 11 / 8)
    # training is hours 0-19; its season-2 naive errors cycle 2, 1, 1, mean 4/3
    assert res.loc["persistence", "mase"] == pytest.approx((11 / 8) / (4 / 3))
    assert np.isinf(res.loc["persistence", "rel_mae"])
