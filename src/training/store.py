"""Hopsworks helpers: read training data and keep the best models in the Model Registry."""
import os
import tempfile

import hopsworks
import joblib
import pandas as pd
from dotenv import load_dotenv
from hopsworks_common import client
from hsml.core import model_api

EXPORT_JOB = "agentweather_export"
UPLOAD_JOB = "agentweather_upload"
PREFIX = "agentweather_"


def server_folder():
    # the project's folder on the server is not named after the project
    return os.getenv("HOPSWORKS_FEATURE_STORE").removesuffix("_featurestore")


_original_put = model_api.ModelApi._put


def _put_with_project_name(self, model_instance, *args, **kwargs):
    # files live under the folder name, but registering needs the project name
    model_instance._project_name = os.getenv("HOPSWORKS_PROJECT")
    return _original_put(self, model_instance, *args, **kwargs)


model_api.ModelApi._put = _put_with_project_name


def connect():
    load_dotenv()
    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
        engine="python",
    )
    # the library builds Model Registry paths from the project name, so give it
    # the folder name, otherwise saving fails with "DataSet not found"
    client._get_instance()._project_name = server_folder()
    return project


def run_job(project, name, script):
    """Upload a script and run it as a job inside Hopsworks."""
    project.get_dataset_api().upload(script, "Resources", overwrite=True)
    jobs = project.get_job_api()
    job = jobs.get_job(name)
    if job is None:
        # copy the settings of the upload job, which already runs successfully
        config = dict(jobs.get_job(UPLOAD_JOB).config)
        config["appPath"] = (f"hdfs:///Projects/{server_folder()}/Resources/"
                             f"{os.path.basename(script)}")
        config["appName"] = name
        job = jobs.create_job(name, config)
    try:
        job.run(await_termination=True)
    except Exception:
        # show why it failed, so there is no need to open the website
        latest = job.get_executions()[0]  # sorted newest first
        for path in latest.download_logs():
            if path:
                with open(path, encoding="utf-8", errors="replace") as log:
                    print("".join(log.readlines()[-15:]))
        raise


def run_export(project):
    # the laptop cannot reach the query service, so a job inside Hopsworks reads the data
    here = os.path.dirname(os.path.abspath(__file__))
    print("Reading the Feature Store through a Hopsworks job, please wait...")
    run_job(project, EXPORT_JOB, os.path.join(here, "export_features.py"))


def load_features(project):
    run_export(project)
    with tempfile.TemporaryDirectory() as folder:
        target = os.path.join(folder, "features_export.csv")
        project.get_dataset_api().download("Resources/features_export.csv",
                                           local_path=target, overwrite=True)
        df = pd.read_csv(target)
    print(f"Read {len(df)} rows")
    # the store does not keep row order, and the split depends on time order
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp", keep="last")
    return df.sort_values("timestamp").reset_index(drop=True)


def load_current(registry, metric):
    # the newest version is the current model, because only better models are saved
    versions = registry.get_models(PREFIX + metric)
    if not versions:
        return None
    latest = max(versions, key=lambda m: m.version)
    latest._project_name = server_folder()
    return joblib.load(os.path.join(latest.download(), f"{metric}.joblib"))


def usual_error(registry, metric):
    # validation RMSE that was recorded when the current model was registered
    latest = max(registry.get_models(PREFIX + metric), key=lambda m: m.version)
    return float(latest.training_metrics["val_rmse"])


def model_scores(registry, metric):
    latest = max(registry.get_models(PREFIX + metric), key=lambda m: m.version)
    scores = {k: round(float(v), 3) for k, v in latest.training_metrics.items()}
    return {"version": latest.version, **scores}


def register(registry, metric, saved, val_rmse, test_rmse):
    with tempfile.TemporaryDirectory() as folder:
        joblib.dump(saved, os.path.join(folder, f"{metric}.joblib"), compress=3)
        model = registry.python.create_model(
            name=PREFIX + metric,
            metrics={"val_rmse": float(val_rmse), "test_rmse": float(test_rmse)},
            description=f"{saved['name']} model for {metric}, 24 hours ahead",
        )
        model.save(folder)


def keep_best(registry, metric, saved, val_rmse, test_rmse, current_rmse, current):
    """Register the new model only if it beats the current one on validation."""
    if current is None or val_rmse < current_rmse:
        register(registry, metric, saved, val_rmse, test_rmse)
        print(f"{metric}: new model saved to the Model Registry (validation RMSE {val_rmse:.3f})")
        chosen = saved
    else:
        print(f"{metric}: kept the current model (current {current_rmse:.3f}, new {val_rmse:.3f})")
        chosen = current
    joblib.dump(chosen, f"models/{metric}.joblib")
