"""Load data into the Feature Store with a job that runs inside Hopsworks.

On the laptop: uploads the CSV and this script over HTTPS, then starts the job.
Inside Hopsworks (--inside): reads the CSV and writes the feature groups.
"""
import os
import sys

import hopsworks
import pandas as pd

JOB_NAME = "agentweather_upload"
RAW_COLUMNS = ["timestamp", "city", "temp", "humidity", "precip", "wind_speed",
               "wind_dir", "aqi", "pm25", "pm10", "uv"]


def insert_data(store_name):
    project = hopsworks.login()
    fs = project.get_feature_store(store_name)
    path = project.get_dataset_api().download("Resources/features.csv", overwrite=True)

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    numbers = df.select_dtypes("number").columns
    df[numbers] = df[numbers].astype("float64")

    tables = [
        ("raw_observations", "Hourly weather and air quality observations",
         df[RAW_COLUMNS]),
        ("weather_features", "Engineered features and 24-hour-ahead targets", df),
    ]
    for name, description, data in tables:
        group = fs.get_or_create_feature_group(
            name=name, version=3, description=description,
            primary_key=["city", "timestamp"], event_time="timestamp",
            online_enabled=False)
        print(f"Writing {len(data)} rows to {name}...", flush=True)
        group.insert(data, write_options={"wait_for_job": True})
    print("Upload finished.")


def start_job():
    from dotenv import load_dotenv
    load_dotenv()
    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
        engine="python",
    )
    files = project.get_dataset_api()
    files.upload("data/features.csv", "Resources", overwrite=True)
    script = files.upload(os.path.abspath(__file__), "Resources", overwrite=True)

    jobs = project.get_job_api()
    config = jobs.get_configuration("PYTHON")
    config["appPath"] = "hdfs:///Projects/4pa271xi90hb/Resources/upload_job.py"
    job = jobs.create_job(JOB_NAME, config)

    print("Job started, waiting for it to finish...")
    store = os.getenv("HOPSWORKS_FEATURE_STORE")
    execution = job.run(args=f"--inside {store}", await_termination=True)
    print("Job succeeded:", execution.success)
    out_log, err_log = execution.download_logs()
    for path in (out_log, err_log):
        if path:
            with open(path, encoding="utf-8", errors="replace") as log:
                print(f"--- {os.path.basename(path)} (last 25 lines) ---")
                print("".join(log.readlines()[-25:]))


if __name__ == "__main__":
    if "--inside" in sys.argv:
        insert_data(sys.argv[sys.argv.index("--inside") + 1])
    else:
        start_job()
