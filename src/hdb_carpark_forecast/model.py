"""Global LightGBM forecaster, one model per horizon (direct strategy).

Train the final models on all of the history and save them for the daily update:
    uv run python -m hdb_carpark_forecast.model data models
"""

import holidays as holiday_calendars
import lightgbm as lgb
import numpy as np
import pandas as pd

from hdb_carpark_forecast.evaluate import naive

SG_HOLIDAYS = list(holiday_calendars.Singapore(years=range(2018, 2031)))

PARAMS = {
    "objective": "l1",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.9,
    "deterministic": True,
    "force_row_wise": True,
    "seed": 0,
    "verbose": -1,
}


def features(wide, horizon, holidays=SG_HOLIDAYS):
    """One row per (target hour, car park), hour-major. Every input is known at the origin, target - horizon."""
    h = horizon
    week = naive(wide, h, season=168)
    lagged = {
        "lag_0": wide.shift(h),
        "lag_1": wide.shift(h + 1),
        "lag_2": wide.shift(h + 2),
        "lag_3": wide.shift(h + 3),
        "mean_24": wide.rolling(24, min_periods=12).mean().shift(h),
        "day_lag": naive(wide, h, season=24),
        "week_lag": week,
        "week_lag_2": week.shift(168),
    }
    n_cp = wide.shape[1]
    X = pd.DataFrame({name: f.to_numpy(np.float32).ravel() for name, f in lagged.items()})
    hours = wide.index
    X["hour"] = np.repeat(hours.hour, n_cp).astype(np.int8)
    X["dow"] = np.repeat(hours.day_of_week, n_cp).astype(np.int8)
    X["holiday"] = np.repeat(hours.normalize().isin(pd.to_datetime(list(holidays))), n_cp).astype(np.int8)
    X["carpark"] = pd.Categorical.from_codes(np.tile(np.arange(n_cp), len(hours)), categories=wide.columns)
    y = wide.to_numpy(np.float32).ravel()
    t = np.repeat(hours.to_numpy(), n_cp)
    return X, y, t


def fit(X, y, t, before, sample=0.1, valid_len="14D", params=PARAMS):
    """Booster trained on the targets before `before`."""
    rows = np.flatnonzero((t < before) & ~np.isnan(y))
    rng = np.random.default_rng(params["seed"])
    rows = np.sort(rng.choice(rows, size=int(len(rows) * sample), replace=False))
    # early stopping picks the tree count on the last weeks before the test window, never on the window
    valid = t[rows] >= before - pd.Timedelta(valid_len).to_timedelta64()
    fit, val = rows[~valid], rows[valid]

    return lgb.train(
        params,
        lgb.Dataset(X.iloc[fit], y[fit]),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(X.iloc[val], y[val])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def train(wide, horizon, sample=0.1, valid_len="14D", holidays=SG_HOLIDAYS, params=PARAMS):
    """Final model for one horizon, trained on every hour in `wide`."""
    X, y, t = features(wide, horizon, holidays)
    return fit(X, y, t, t[-1] + np.timedelta64(1, "h"), sample, valid_len, params)


def forecast(wide, horizon, start, end, sample=0.1, valid_len="14D", holidays=SG_HOLIDAYS, params=PARAMS):
    """Train on targets before `start`, forecast every hour in [start, end]; NaN elsewhere."""
    X, y, t = features(wide, horizon, holidays)
    start, end = np.datetime64(start), np.datetime64(end)
    booster = fit(X, y, t, start, sample, valid_len, params)

    test = np.flatnonzero((t >= start) & (t <= end))
    out = np.full(len(y), np.nan, dtype=np.float32)
    # occupancy is a share, so keep forecasts inside 0-1
    out[test] = np.clip(booster.predict(X.iloc[test], num_iteration=booster.best_iteration), 0, 1)
    fc = pd.DataFrame(out.reshape(wide.shape), index=wide.index, columns=wide.columns)
    fc.attrs["best_iteration"] = booster.best_iteration
    fc.attrs["importance"] = dict(zip(booster.feature_name(), booster.feature_importance("gain")))
    return fc


def latest(wide, models, holidays=SG_HOLIDAYS):
    """Long table (hour, carpark, horizon, forecast) from the last hour in `wide`, one saved model per horizon."""
    last = wide.index[-1]
    # empty future rows give the target hours a place in the feature table
    future = pd.date_range(last, periods=max(models) + 1, freq="h")[1:]
    ext = wide.reindex(wide.index.append(future))
    parts = []
    for h, booster in models.items():
        target = last + pd.Timedelta(hours=h)
        X, _, t = features(ext, h, holidays)
        rows = t == target.to_datetime64()
        # LightGBM maps the car park categories by name to the ones it was trained on
        fc = np.clip(booster.predict(X[rows]), 0, 1)
        parts.append(pd.DataFrame({"hour": target, "carpark": X.loc[rows, "carpark"].astype(str).to_numpy(),
                                   "horizon": h, "forecast": fc}))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    import gzip
    import sys
    from pathlib import Path

    from hdb_carpark_forecast.evaluate import load_occupancy

    data_dir, model_dir = sys.argv[1], Path(sys.argv[2])
    wide = load_occupancy(data_dir)
    model_dir.mkdir(exist_ok=True)
    for h in (1, 3, 6, 24):
        booster = train(wide, h)
        # the text format is ~45 MB a model and gzips to under a third
        text = booster.model_to_string(num_iteration=booster.best_iteration)
        (model_dir / f"lgbm_{h}h.txt.gz").write_bytes(gzip.compress(text.encode()))
        print(f"{h} h: {booster.best_iteration} trees, trained up to {wide.index[-1]}", flush=True)
