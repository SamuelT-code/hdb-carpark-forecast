import numpy as np
import pandas as pd

from hdb_carpark_forecast import evaluate, zero_shot
from test_model import panel


def test_forecast_uses_only_hours_up_to_each_origin():
    wide = panel(200)
    start, end = wide.index[30], wide.index[-1]
    lengths = set()

    def last_value(ctx, length):
        lengths.add(ctx.shape[1])
        return np.repeat(ctx[:, -1:], length, axis=1)

    # context longer than the history before the first origin, and a batch that splits origins unevenly
    fc = zero_shot.forecast(wide, start, end, last_value, horizons=[1, 3, 24], context=100, batch=7)

    assert lengths == {100}
    for h in [1, 3, 24]:
        # repeating the last seen value is persistence, so any look-ahead would show up here
        expected = evaluate.naive(wide, h).loc[start:end].astype(np.float32)
        pd.testing.assert_frame_equal(fc[h].loc[start:end], expected)
        assert fc[h].loc[: start - pd.Timedelta("1h")].isna().all().all()
