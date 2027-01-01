"""Runs inside Hopsworks: copies the agent logs from Resources into the Feature Store."""
import hashlib
import time

import hopsworks
import pandas as pd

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


LOGS = ["forecast_ledger", "agent_calls", "failures", "drift_log"]

project = hopsworks.login()
fs = project.get_feature_store()
files = project.get_dataset_api()

for name in LOGS:
    remote = f"Resources/log_{name}.csv"
    if not files.exists(remote):
        print(f"{name}: nothing to upload")
        continue
    df = pd.read_csv(files.download(remote, overwrite=True)).fillna("")
    df = df.rename(columns={"time": "logged_at"})
    # the id comes from the row itself, so uploading a row twice does not duplicate it
    df.insert(0, "id", [hashlib.sha1("|".join(map(str, row)).encode()).hexdigest()
                        for row in df.itertuples(index=False)])
    group = fs.get_or_create_feature_group(
        name=f"agentweather_{name}", version=1, primary_key=["id"],
        time_travel_format="HUDI", description=f"AgentWeather {name}")
    store_rows(group, df)
    print(f"{name}: {len(df)} rows stored")
