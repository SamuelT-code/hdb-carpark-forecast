"""Load clean hourly occupancy, make baseline forecasts and score them with a rolling-origin backtest."""

import glob
import math

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def load_occupancy(data_dir, max_age="1h", dead_age="30D", dead_share=0.9):
    """Hourly car-lot occupancy (0-1), one column per car park, NaN where missing or stale."""
    files = sorted(glob.glob(f"{data_dir}/2*.parquet"))
    cols = ["snapshot_hour", "carpark_number", "update_datetime", "lots_available", "total_lots"]
    df = ds.dataset(files).to_table(filter=ds.field("lot_type") == "C", columns=cols).to_pandas()

    # requests were sent at HH:01
    age = df["snapshot_hour"] + pd.Timedelta("1min") - df["update_datetime"]
    # dead car parks keep repeating a reading that is years old
    dead_rows = (age > pd.Timedelta(dead_age)).groupby(df["carpark_number"]).transform("mean") > dead_share
    keep = ~dead_rows & (age <= pd.Timedelta(max_age))
    df = df[keep]

    occ = 1 - df["lots_available"] / df["total_lots"]
    wide = occ.set_axis(pd.MultiIndex.from_frame(df[["snapshot_hour", "carpark_number"]])).unstack()
    hours = pd.date_range(wide.index.min(), wide.index.max(), freq="h")
    # a full hourly index lets shift(n) mean "n hours earlier"
    return wide.reindex(hours).rename_axis(index=None, columns=None)


def naive(wide, horizon, season=1):
    """Value one season back, or as many whole seasons as the horizon needs. season=1 is persistence."""
    return wide.shift(season * math.ceil(horizon / season))


def folds(index, n_folds=6, test_len="28D"):
    """Back-to-back test windows (start, end) ending at the last hour; training is everything before start."""
    step = pd.Timedelta(test_len)
    end = index[-1]
    return [(end - step * k + pd.Timedelta("1h"), end - step * (k - 1)) for k in range(n_folds, 0, -1)]


def backtest(wide, methods, horizons, folds, reference, mase_season=168):
    """MAE (percentage points), MASE and MAE relative to `reference`, per fold, horizon and method.

    Each method is called as f(wide, horizon, start, end) and may train only on data before start.
    Every method is scored on the same cells: those where the actual and all forecasts exist.
    """
    rows = []
    for h in horizons:
        for k, (start, end) in enumerate(folds):
            train = wide.loc[: start - pd.Timedelta("1h")]
            scale = (train - train.shift(mase_season)).abs().mean()
            # a constant series has no scale
            scale = scale.where(scale > 0)

            actual = wide.loc[start:end]
            fc = {name: f(wide, h, start, end).loc[start:end] for name, f in methods.items()}
            mask = actual.notna()
            for f in fc.values():
                mask &= f.notna()
            errors = {name: (f - actual).abs().where(mask) for name, f in fc.items()}
            ref = np.nanmean(errors[reference].to_numpy())

            for name, e in errors.items():
                mae = np.nanmean(e.to_numpy())
                rows.append({
                    "fold": k, "horizon": h, "method": name,
                    "mae": 100 * mae,
                    "mase": (e.mean() / scale).mean(),
                    "rel_mae": np.divide(mae, ref) if ref else np.inf,
                    "n": int(mask.to_numpy().sum()),
                })
    return pd.DataFrame(rows)
