# HDB Carpark Forecast

Work in progress. There are no results yet.

This project forecasts how full each HDB car park in Singapore will be 1, 3, 6 and 24 hours ahead, using public carpark availability data.

The plan:

- Collect hourly availability for every car park, clean it and keep it up to date.
- Start with a seasonal naive baseline, then train one LightGBM model across all car parks, and compare both with Chronos-Bolt run zero-shot. Every model goes through the same rolling-origin backtest and is scored on MAE and MASE.
- Build a Streamlit dashboard where you pick a car park and see its history and forecast.

## Data

Source: the carpark availability API on [data.gov.sg](https://data.gov.sg), which needs no API key and accepts past timestamps.

I keep the raw data on my own machine, so it isn't in this repository.

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Status

- [x] Part 0: project setup
- [ ] Part 1: data collection and backfill
- [ ] Part 2: exploratory analysis
- [ ] Part 3: baseline and evaluation framework
- [ ] Part 4: LightGBM
- [ ] Part 5: Chronos-Bolt (optional)
- [ ] Part 6: dashboard
- [ ] Part 7: automation and publishing
