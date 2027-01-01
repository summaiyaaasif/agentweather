"""Runs inside Hopsworks: inserts the newest features and observation into the Feature Store."""
import time

import hopsworks
import pandas as pd

project = hopsworks.login()
fs = project.get_feature_store()
files = project.get_dataset_api()


def when_free(action):
    # the free project has little memory, so wait if another Spark job is using it
    for _ in range(20):
        try:
            return action()
        except Exception as error:
            if "quota" not in str(error).lower():
                raise
            print("Hopsworks is busy, trying again in 60 seconds...", flush=True)
            time.sleep(60)
    raise RuntimeError("Hopsworks stayed busy for 20 minutes")


def store_rows(group, df):
    # send the rows first, then write them with one Spark job at a time and wait for it
    when_free(lambda: group.insert(
        df, write_options={"start_offline_materialization": False, "wait_for_job": True}))
    try:
        job = group.materialization_job
    except Exception as error:
        if "No materialization job" in str(error):
            return  # this table is written directly, so there is nothing else to run
        raise
    when_free(lambda: job.run(await_termination=True))


def read(name):
    return pd.read_csv(files.download(f"Resources/{name}.csv", overwrite=True))


group = max(fs.get_feature_groups(name="weather_features"), key=lambda g: g.version)
schema = {f.name: f.type for f in group.features}
df = read("live_features")
missing = [c for c in schema if c not in df.columns]
if missing:
    raise ValueError(f"Columns missing from the new data: {missing}")
df = df[list(schema)]
# give every column the type the feature group already has
for column, kind in schema.items():
    if kind == "timestamp":
        df[column] = pd.to_datetime(df[column], utc=True)
    elif kind in ("bigint", "int"):
        df[column] = df[column].round().astype("Int64")
    elif kind in ("double", "float"):
        df[column] = df[column].astype("float64")
    else:
        df[column] = df[column].astype(str)
print(f"primary key: {group.primary_key}")
store_rows(group, df)
print(f"weather_features: {len(df)} rows")

raw = read("live_observation")
for column in ["timestamp", "city", "aqicn_station", "aqicn_time"]:
    raw[column] = raw[column].fillna("").astype(str)
for column in raw.columns.difference(["timestamp", "city", "aqicn_station", "aqicn_time"]):
    raw[column] = raw[column].astype("float64")
live = fs.get_or_create_feature_group(
    name="agentweather_live_observations", version=1, primary_key=["timestamp"],
    time_travel_format="HUDI", description="Fused hourly readings from all sources")
store_rows(live, raw)
print("live observation stored")
