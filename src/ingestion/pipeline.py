"""Hourly feature pipeline: fetch, fuse, impute, build features and store them."""
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "training"))
import backfill
import features
import fetch
import store

DAYS_BACK = 10  # enough history for the 24-hour lags, and fills any missed runs
LIVE = ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv", "aqi", "pm25", "pm10"]
TEXT = ["timestamp", "city", "aqicn_station", "aqicn_time"]


def recent_hours():
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=DAYS_BACK)
    weather = backfill.hourly(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        {"temperature_2m": "temp", "relative_humidity_2m": "humidity",
         "precipitation": "precip", "wind_speed_10m": "wind_speed",
         "wind_direction_10m": "wind_dir"},
        start, end, wind_speed_unit="ms")
    air = backfill.hourly(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {"us_aqi": "aqi", "pm2_5": "pm25", "pm10": "pm10", "uv_index": "uv"},
        start, end)
    df = weather.merge(air, on="timestamp", how="outer").sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.insert(1, "city", fetch.CITY)
    # the API also returns the rest of today, which has not happened yet
    return df[df["timestamp"] <= pd.Timestamp.now(tz="UTC")].reset_index(drop=True)


def run():
    record = fetch.run()  # OpenWeather, AQICN and Open-Meteo for the current hour
    df = recent_hours()
    df[LIVE] = df[LIVE].astype("float64")
    current = df["timestamp"] == pd.Timestamp(record["timestamp"])
    for column in LIVE:
        if pd.notna(record.get(column)):
            df.loc[current, column] = record[column]

    table = features.add_targets(features.add_features(features.impute(df)))
    table = table.iloc[24:].reset_index()

    observation = pd.DataFrame([record], columns=fetch.COLUMNS)
    numbers = [c for c in observation.columns if c not in TEXT]
    observation[numbers] = observation[numbers].apply(pd.to_numeric, errors="coerce")

    os.makedirs("data", exist_ok=True)
    table.to_csv("data/live_features.csv", index=False)
    observation.to_csv("data/live_observation.csv", index=False)

    project = store.connect()
    files = project.get_dataset_api()
    for name in ["live_features", "live_observation"]:
        files.upload(f"data/{name}.csv", "Resources", overwrite=True)
    print(f"Storing {len(table)} feature rows up to {table['timestamp'].iloc[-1]}...")
    store.run_job(project, "agentweather_insert", os.path.join(HERE, "insert_live.py"))
    print("Feature pipeline finished.")


if __name__ == "__main__":
    run()
