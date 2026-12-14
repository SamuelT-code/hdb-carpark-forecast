"""Dashboard: pick a car park, see its last week and the forecast for the next 24 hours.

Reads the files the daily GitHub Actions run publishes on the `forecast` branch. To use local files instead:
    uv run python -m hdb_carpark_forecast.update out
    HDB_FORECAST=out uv run streamlit run app.py
"""

import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

SOURCE = os.environ.get("HDB_FORECAST", "https://raw.githubusercontent.com/SamuelT-code/hdb-carpark-forecast/forecast")
HORIZONS = [1, 3, 6, 24]

st.set_page_config(page_title="HDB car park forecast", layout="wide")


@st.cache_data(ttl="1h", show_spinner="Loading the latest forecasts...")
def load():
    occ = pd.read_parquet(f"{SOURCE}/history.parquet")
    info = pd.read_parquet(f"{SOURCE}/carpark_info.parquet").set_index("carpark_number")
    fc = pd.read_parquet(f"{SOURCE}/latest_forecast.parquet")
    scores = pd.read_csv("results/backtest_lgbm.csv")
    # Chronos was scored on a 10% sample of car parks only, so it gets its own table
    sample = pd.read_csv("results/backtest_chronos.csv")
    return occ, info, fc, scores, sample


occ, info, fc, scores, sample = load()
now = occ.index[-1]
fc_wide = fc.pivot(index="carpark", columns="horizon", values="forecast")
latest = occ.ffill(limit=3).iloc[-1]  # short gaps only, a stale reading is not "now"

st.title("HDB car park occupancy forecast")
st.caption(f"Share of car lots taken, per HDB car park. Latest reading {now:%d %b %Y %H:%M}. "
           "Forecasts from one global LightGBM model per horizon, trained on two years of hourly data. "
           "Refreshed once a day, around 06:00 Singapore time.")

names = info["address"].reindex(occ.columns).fillna("address unknown")
cp = st.selectbox("Car park", occ.columns, format_func=lambda c: f"{c}  ·  {names[c].title()}")

cols = st.columns(5)
cols[0].metric(f"Now ({now:%H:%M})", f"{latest[cp]:.0%}" if pd.notna(latest[cp]) else "no reading")
for col, h in zip(cols[1:], HORIZONS):
    value = fc_wide.at[cp, h] if cp in fc_wide.index else np.nan
    delta = f"{100 * (value - latest[cp]):+.0f} pts" if pd.notna(value) and pd.notna(latest[cp]) else None
    col.metric(f"In {h} h ({now + pd.Timedelta(hours=h):%a %H:%M})",
               f"{value:.0%}" if pd.notna(value) else "n/a", delta, delta_color="off")

history = occ[cp].loc[now - pd.Timedelta("7D"):].rename("occupancy").rename_axis("hour").reset_index()
history["series"] = "actual"
ahead = pd.DataFrame({"hour": [now] + [now + pd.Timedelta(hours=h) for h in HORIZONS],
                      "occupancy": [latest[cp]] + [fc_wide.at[cp, h] if cp in fc_wide.index else np.nan for h in HORIZONS],
                      "series": "forecast"})
line = alt.Chart(pd.concat([history, ahead])).encode(
    x=alt.X("hour:T", title=None),
    y=alt.Y("occupancy:Q", title="occupancy", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("hour:T", format="%a %d %b %H:%M"), alt.Tooltip("occupancy:Q", format=".0%"), "series:N"],
)
st.altair_chart(line.mark_line() + line.transform_filter("datum.series == 'forecast'").mark_point(filled=True),
                width="stretch")
st.caption("The last 7 days of readings, then the forecasts for 1, 3, 6 and 24 hours ahead (dots). "
           "The line between the dots only guides the eye; there is no forecast in between.")

st.subheader("Across Singapore")
h = st.radio("Forecast horizon", HORIZONS, horizontal=True, format_func=lambda x: f"{x} h", index=0)
where = info.join(fc_wide[h].rename("forecast"), how="inner").dropna(subset=["forecast"])
# light blue when empty, deep orange when full
low, high = np.array([158, 202, 225]), np.array([217, 72, 1])
rgb = (low + np.outer(where["forecast"].to_numpy(), high - low)).round().astype(int)
where["color"] = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]
where["size"] = np.where(where.index == cp, 250, 60)
st.map(where, latitude="lat", longitude="lon", color="color", size="size", zoom=10.5)
st.caption(f"{len(where):,} car parks with a known location. Light blue is nearly empty, orange nearly full. "
           "The selected car park is the large dot.")

st.subheader("How accurate is it?")
NAMES = {"persistence": "last reading", "seasonal_168": "same hour last week",
         "lightgbm": "LightGBM", "chronos": "Chronos-Bolt (no training)"}


def mae_table(res, methods):
    mae = res.groupby(["horizon", "method"])["mae"].mean().unstack()[methods]
    return mae.rename(columns=NAMES).rename(index=lambda x: f"{x} h ahead").rename_axis(index=None, columns=None).style.format("{:.2f}")


st.dataframe(mae_table(scores, ["persistence", "seasonal_168", "lightgbm"]), width="stretch")
st.caption("Mean absolute error in percentage points of occupancy over all 2,012 car parks, averaged over six "
           "4-week test windows (28 Jun to 12 Dec 2026). The model was retrained before each window and never saw it.")
st.markdown("**Against a pretrained foundation model**")
st.dataframe(mae_table(sample, ["lightgbm", "chronos"]), width="stretch")
st.caption("Same test windows, on a random 10% of car parks (201). Chronos-Bolt forecasts each car park from "
           "its own last 2,048 hours without any training on this data.")
