import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from hdb_carpark_forecast import model

T0 = pd.Timestamp("2025-01-01 00:00")


def panel(n_hours, seed=0):
    idx = pd.date_range(T0, periods=n_hours, freq="h")
    rng = np.random.default_rng(seed)
    day = 0.5 + 0.3 * np.sin(2 * np.pi * idx.hour / 24)
    return pd.DataFrame({
        "A": day + rng.normal(0, 0.01, n_hours),
        "B": day / 2 + rng.normal(0, 0.01, n_hours),
    }, index=idx)


def test_features_line_up_with_the_target_hour():
    wide = panel(400)
    X, y, t = model.features(wide, horizon=3, holidays=[T0.date() + pd.Timedelta(days=10)])

    row = 2 * 300 + 1  # hour 300, car park B
    target = wide.index[300]
    assert t[row] == target
    assert X["carpark"].iloc[row] == "B"
    assert y[row] == pytest.approx(wide["B"].iloc[300])
    assert X["lag_0"].iloc[row] == pytest.approx(wide["B"].iloc[297])
    assert X["lag_2"].iloc[row] == pytest.approx(wide["B"].iloc[295])
    assert X["day_lag"].iloc[row] == pytest.approx(wide["B"].iloc[276])
    assert X["week_lag"].iloc[row] == pytest.approx(wide["B"].iloc[132])
    assert X["mean_24"].iloc[row] == pytest.approx(wide["B"].iloc[274:298].mean())
    assert X["hour"].iloc[row] == target.hour
    assert X["dow"].iloc[row] == target.day_of_week
    assert X["holiday"].iloc[row] == 0
    assert X["holiday"].iloc[2 * 240] == 1  # day 10 starts at hour 240
    assert np.isnan(X["week_lag_2"].iloc[row])  # 336 hours back is before the data


def test_forecast_learns_the_pattern_without_looking_ahead():
    wide = panel(24 * 42)
    start, end = wide.index[-48], wide.index[-1]

    fc = model.forecast(wide, 3, start, end, sample=1.0, holidays=[])
    assert fc.loc[: start - pd.Timedelta("1h")].isna().all().all()
    err = (fc.loc[start:end] - wide.loc[start:end]).abs().to_numpy().mean()
    assert err < 0.05

    # the last hour is never an input for a forecast inside the window
    changed = wide.copy()
    changed.iloc[-1] = 0.99
    again = model.forecast(changed, 3, start, end, sample=1.0, holidays=[])
    pd.testing.assert_frame_equal(fc, again)


def test_saved_models_forecast_from_the_last_hour(tmp_path):
    wide = panel(24 * 42)
    last = wide.index[-1]
    for h in [1, 24]:
        model.train(wide, h, sample=1.0, holidays=[]).save_model(tmp_path / f"{h}.txt")
    models = {h: lgb.Booster(model_file=tmp_path / f"{h}.txt") for h in [1, 24]}

    # columns in another order: car parks must be matched by name, not position
    out = model.latest(wide[["B", "A"]], models, holidays=[])

    assert sorted(out.columns) == ["carpark", "forecast", "horizon", "hour"]
    assert len(out) == 2 * 2
    for h in [1, 24]:
        part = out[out["horizon"] == h]
        assert (part["hour"] == last + pd.Timedelta(hours=h)).all()
        expected = wide.loc[last + pd.Timedelta(hours=h) - pd.Timedelta("7D")]  # same hour last week, close for this panel
        got = part.set_index("carpark")["forecast"]
        assert (got - expected[got.index]).abs().max() < 0.05
