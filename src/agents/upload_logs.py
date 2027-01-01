"""Runs inside Hopsworks: copies the agent logs from Resources into the Feature Store."""
import hashlib

import hopsworks
import pandas as pd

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
    group.insert(df, write_options={"wait_for_job": True})
    print(f"{name}: {len(df)} rows stored")
