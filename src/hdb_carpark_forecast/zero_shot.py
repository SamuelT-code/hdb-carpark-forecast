"""Zero-shot forecasts from a pretrained Chronos model, no training.

Run this apart from LightGBM: torch and LightGBM each load their own OpenMP runtime on macOS,
and a process that uses both aborts. `python -m hdb_carpark_forecast.zero_shot` writes the
backtest forecasts to a Parquet file that the notebook scores next to the other methods.
Needs the optional torch dependencies: `uv run --extra chronos python -m hdb_carpark_forecast.zero_shot ...`.
"""

import sys
import time

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

HORIZONS = [1, 3, 6, 24]


def chronos_median(model="amazon/chronos-bolt-small", device="cpu"):
    """predict(context, length) -> median forecast, both numpy arrays of shape (series, hours)."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(model, device_map=device, dtype=torch.float32)

    def predict(ctx, length):
        # for Chronos-Bolt the second output is the 0.5 quantile, the right point forecast for MAE
        _, median = pipeline.predict_quantiles(torch.from_numpy(ctx), prediction_length=length, quantile_levels=[0.5])
        return median.float().numpy()

    return predict


def forecast(wide, start, end, predict, horizons=HORIZONS, context=2048, batch=8192):
    """{horizon: frame} with forecasts for every hour in [start, end]; NaN elsewhere.

    The forecast for hour t at horizon h sees only hours up to t - h, so one pass covers every horizon.
    """
    arr = wide.to_numpy(np.float32)
    n_cp, max_h = arr.shape[1], max(horizons)
    lo, hi = wide.index.get_loc(start), wide.index.get_loc(end)
    origins = np.arange(lo - max_h, hi - min(horizons) + 1)
    assert origins[0] >= 0, "not enough history before start"

    # left-pad with NaN so early origins still get a full window; Chronos masks NaN itself
    padded = np.vstack([np.full((context - 1, n_cp), np.nan, np.float32), arr])
    windows = sliding_window_view(padded, context, axis=0)  # window i ends at row i of arr

    pred = np.empty((len(origins), n_cp, max_h), np.float32)
    step = max(1, batch // n_cp)
    for i in range(0, len(origins), step):
        ctx = windows[origins[i : i + step]].reshape(-1, context)
        pred[i : i + step] = predict(ctx, max_h).reshape(-1, n_cp, max_h)

    out = {}
    for h in horizons:
        targets = origins + h
        keep = (targets >= lo) & (targets <= hi)
        fc = np.full(arr.shape, np.nan, np.float32)
        # occupancy is a share, so keep forecasts inside 0-1
        fc[targets[keep]] = np.clip(pred[keep, :, h - 1], 0, 1)
        out[h] = pd.DataFrame(fc, index=wide.index, columns=wide.columns)
    return out


if __name__ == "__main__":
    from hdb_carpark_forecast import evaluate

    data_dir, out_path, share = sys.argv[1], sys.argv[2], float(sys.argv[3])
    wide = evaluate.load_occupancy(data_dir)
    # a random share of car parks keeps CPU time manageable; every origin hour is still covered
    wide = wide[wide.columns.to_series().sample(frac=share, random_state=0).sort_values()]
    # the Mac GPU is about 2x faster than CPU here and matched it to 1e-6 on real data
    predict = chronos_median(device="mps")

    parts = []
    for k, (start, end) in enumerate(evaluate.folds(wide.index, n_folds=6, test_len="28D")):
        t0 = time.time()
        # 8192 series per call ran the Mac GPU out of memory; 1024 fits
        for h, fc in forecast(wide, start, end, predict, batch=1024).items():
            long = fc.loc[start:end].rename_axis(index="hour", columns="carpark").stack().dropna()
            parts.append(long.rename("forecast").reset_index().assign(horizon=h))
        print(f"fold {k}: {wide.shape[1]} car parks, {time.time() - t0:.0f} s", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(out_path, index=False)
