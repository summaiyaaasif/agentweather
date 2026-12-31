"""Pichle 1 saal ka hourly data (Open-Meteo, free) data/history.csv mein."""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from fetch import CITY, LAT, LON, get_json

DAYS = 365


def hourly(url, variables, start, end, **extra):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
        **extra,
    }
    df = pd.DataFrame(get_json(url, params)["hourly"])
    return df.rename(columns={"time": "timestamp", **variables})


def run():
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=DAYS - 1)

    weather = hourly(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        {"temperature_2m": "temp", "relative_humidity_2m": "humidity",
         "precipitation": "precip", "wind_speed_10m": "wind_speed",
         "wind_direction_10m": "wind_dir"},
        start, end, wind_speed_unit="ms",
    )
    air = hourly(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {"us_aqi": "aqi", "pm2_5": "pm25", "pm10": "pm10", "uv_index": "uv"},
        start, end,
    )

    df = weather.merge(air, on="timestamp", how="outer").sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.insert(1, "city", CITY)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/history.csv", index=False)
    print(f"Rows: {len(df)}  ({start} se {end})")
    print("Missing values:")
    print(df.isna().sum())


if __name__ == "__main__":
    run()
