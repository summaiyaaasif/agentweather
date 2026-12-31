"""history.csv se missing values bharna, features aur 24h aage ke targets banana."""
import numpy as np
import pandas as pd

METRICS = ["aqi", "temp", "precip", "humidity", "uv", "wind_speed"]
HORIZON = 24


def impute(df):
    """1) har ghante ki row  2) 3 ghante tak forward-fill  3) pichle din ka same hour.
    Sirf purani values use hoti hain, taake future ka data leak na ho."""
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")].asfreq("h")
    cols = df.select_dtypes("number").columns
    df[cols] = df[cols].ffill(limit=3)
    for _ in range(7):  # lamba gap ho to 7 din tak peeche dekho
        df[cols] = df[cols].fillna(df[cols].shift(24))
    df["city"] = df["city"].ffill()
    return df


def add_features(df):
    hour, month = df.index.hour, df.index.month
    df["hour"] = hour
    df["day_of_week"] = df.index.day_of_week
    df["month"] = month
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["wind_dir_sin"] = np.sin(np.radians(df["wind_dir"]))
    df["wind_dir_cos"] = np.cos(np.radians(df["wind_dir"]))
    for m in METRICS:
        df[f"{m}_lag24"] = df[m].shift(24)
        df[f"{m}_change1h"] = df[m].diff()
        df[f"{m}_roll6"] = df[m].rolling(6).mean()
        df[f"{m}_roll24"] = df[m].rolling(24).mean()
    return df


def add_targets(df):
    for m in METRICS:
        df[f"target_{m}"] = df[m].shift(-HORIZON)
    return df


def run():
    df = pd.read_csv("data/history.csv", parse_dates=["timestamp"])
    df = add_targets(add_features(impute(df)))
    df = df.iloc[24:]  # pehle 24 ghanton ke lag nahi hote
    df.to_csv("data/features.csv")
    trainable = df.dropna(subset=[f"target_{m}" for m in METRICS])
    print(f"Rows: {len(df)}, columns: {df.shape[1]}")
    print(f"Training ke liye rows: {len(trainable)}")


if __name__ == "__main__":
    run()
