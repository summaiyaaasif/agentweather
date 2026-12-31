"""Upload raw observations and features to the Hopsworks Feature Store."""
import os

import hopsworks
import pandas as pd
from dotenv import load_dotenv

RAW_COLUMNS = ["timestamp", "city", "temp", "humidity", "precip", "wind_speed",
               "wind_dir", "aqi", "pm25", "pm10", "uv"]


def get_feature_store():
    # connection settings come from the .env file
    load_dotenv()
    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
        engine="python",
    )
    return project.get_feature_store(os.getenv("HOPSWORKS_FEATURE_STORE"))


def load_data():
    df = pd.read_csv("data/features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # one numeric type everywhere, so later hourly inserts match the schema
    numbers = df.select_dtypes("number").columns
    df[numbers] = df[numbers].astype("float64")
    return df


def upload(fs, name, description, df):
    group = fs.get_or_create_feature_group(
        name=name,
        version=2, time_travel_format="HUDI",
        description=description,
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=False,
    )
    print(f"Uploading {len(df)} rows to {name}...")
    group.insert(df, write_options={"wait_for_job": True})


def run():
    df = load_data()
    fs = get_feature_store()
    upload(fs, "raw_observations", "Hourly weather and air quality observations",
           df[RAW_COLUMNS])
    upload(fs, "weather_features", "Engineered features and 24-hour-ahead targets", df)
    print("Upload finished.")


if __name__ == "__main__":
    run()
