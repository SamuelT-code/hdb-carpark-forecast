# HDB Carpark Forecast

How full will an HDB car park in Singapore be in 1, 3, 6 and 24 hours? This project forecasts the share of car lots taken for about 2,000 car parks, from two years of hourly availability data.

**[Open the live dashboard](https://hdb-carpark-forecast.streamlit.app/)**. It goes to sleep after 12 hours without visitors, so you may have to click once to wake it up.

![Dashboard: one car park's last week and its forecasts, and a map of all car parks](docs/dashboard.png)

## Results

Each model was scored with a rolling-origin backtest: six back-to-back 4-week test windows (28 Jun to 12 Dec 2026), retraining before each window on the data before it only. The error is the mean absolute error in percentage points of occupancy, averaged over the six windows and all 2,012 car parks.

| Horizon | Best simple baseline | LightGBM | Lower error |
| --- | --- | --- | --- |
| 1 hour | 3.47 (last reading) | **2.24** | 35% |
| 3 hours | 4.57 (same hour last week) | **2.82** | 38% |
| 6 hours | 4.57 (same hour last week) | **3.06** | 33% |
| 24 hours | 4.57 (same hour last week) | **3.25** | 29% |

LightGBM beat the best baseline in all six windows at every horizon. Its MASE (scaled by the in-sample error of the weekly naive forecast) is 0.44 at 1 hour and 0.68 at 24 hours.

I also ran Chronos-Bolt (small), a pretrained time series model, with no training on this data. It is slow on a laptop, so it was scored on a random 10% of car parks (201) in the same windows:

| Horizon | LightGBM | Chronos-Bolt |
| --- | --- | --- |
| 1 hour | 2.20 | **2.12** |
| 3 hours | 2.80 | **2.62** |
| 6 hours | 3.06 | **2.88** |
| 24 hours | **3.24** | 3.27 |

Chronos-Bolt was more accurate up to 6 hours ahead in all six windows, without seeing any of this data, holidays or car park IDs. At 24 hours the two are level. The dashboard uses LightGBM because it is lighter to run every day on a free CI machine, while Chronos needs PyTorch. I have not checked whether Chronos's pretraining data included HDB car park series.

What the data showed along the way:

- Occupancy peaks at night (about 55% at 4 am) and is lowest on weekday afternoons (about 40% at 3 pm), the pattern of residential car parks.
- 54 car parks are "dead": they keep repeating a reading that is years old. They are removed, and any reading older than an hour counts as missing (about 3% of rows).
- In the last test window, the most useful input at 1 hour was the latest reading, and at 24 hours the same hour last week. The car park ID came second in both. Public holidays were barely used.
- The window with National Day (9 Aug) was the hardest for both the baselines and LightGBM.

## How it works

1. An hourly snapshot of every car park comes from the public availability API, gets validated and goes into daily Parquet files (`collect.py`).
2. Occupancy is `1 - lots_available / total_lots`, for car lots only. Stale readings and dead car parks become missing values (`evaluate.py`).
3. The baselines are persistence and seasonal naive at 24 and 168 hours, scored with the rolling-origin backtest on MAE and MASE (`evaluate.py`, `notebooks/02_baseline.ipynb`).
4. The main model is one global LightGBM model per horizon across all car parks. Its features are recent readings, the same hour a day, a week and two weeks earlier, a 24-hour mean, hour of day, day of week, Singapore public holidays and the car park ID (`model.py`, `notebooks/03_lightgbm.ipynb`).
5. Chronos-Bolt runs zero-shot on the same backtest for comparison (`zero_shot.py`, `notebooks/04_chronos.ipynb`).
6. A GitHub Actions workflow runs every day at 06:00 Singapore time. It fetches the last 15 days from the API, forecasts with the saved models in `models/` and pushes the results to the `forecast` branch, where the Streamlit dashboard (`app.py`) reads them.

The models in `models/` were trained on 12 Dec 2024 to 12 Dec 2026 and are not retrained automatically.

## Data

Carpark availability and HDB Carpark Information from [data.gov.sg](https://data.gov.sg), used under the Singapore Open Data Licence. The two-year history I collected stays on my machine. The repo holds the code, the saved models and the backtest scores, and the `forecast` branch holds the latest forecasts with the last 7 days of readings.

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Make a fresh forecast and open the dashboard on it:

```bash
uv run python -m hdb_carpark_forecast.update out
HDB_FORECAST=out uv run streamlit run app.py
```

Chronos needs PyTorch, which is an optional extra: `uv sync --extra chronos`.

## Limitations

- The dashboard is refreshed once a day, so "in 1 hour" means one hour after the latest reading shown, not one hour from now.
- The models know only the history of each car park, not events, roadworks or changes to season parking.
- Car parks that often report zero free lots are kept, since their numbers still move.

## License

The code is under the [MIT License](LICENSE). The car park data is not covered by it and stays under the Singapore Open Data Licence.
