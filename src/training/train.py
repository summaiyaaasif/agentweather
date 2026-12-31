"""Train a naive baseline, Ridge and Random Forest for each metric using a time-based split."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS = ["aqi", "temp", "precip", "humidity", "uv", "wind_speed"]
GAP = 24  # gap between splits so that targets do not leak


def scores(y, pred):
    # error and accuracy measures for one set of predictions
    return {
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
    }


def run():
    df = pd.read_csv("data/features.csv").dropna()
    targets = [f"target_{m}" for m in METRICS]
    # only numeric columns are used as features
    features = [c for c in df.select_dtypes("number").columns if c not in targets]

    # split by time: 70% train, 15% validation, 15% test
    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    train, val, test = df.iloc[:a - GAP], df.iloc[a:b - GAP], df.iloc[b:]

    os.makedirs("models", exist_ok=True)
    results = []
    for m in METRICS:
        y = f"target_{m}"
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=100, max_depth=12, min_samples_leaf=5,
                n_jobs=-1, random_state=42),
        }
        # naive baseline: the value 24 hours ahead equals the current value
        val_rmse = {"naive": scores(val[y], val[m])["RMSE"]}
        results.append({"metric": m, "model": "naive", **scores(test[y], test[m])})
        for name, model in models.items():
            model.fit(train[features], train[y])
            val_rmse[name] = scores(val[y], model.predict(val[features]))["RMSE"]
            results.append({"metric": m, "model": name,
                            **scores(test[y], model.predict(test[features]))})
        # pick the best model on validation data; test data is only for reporting
        best = min(models, key=val_rmse.get)
        joblib.dump({"model": models[best], "features": features, "name": best},
                    f"models/{m}.joblib")
        note = "" if val_rmse[best] < val_rmse["naive"] else " (not better than naive)"
        print(f"{m}: best = {best}{note}")

    # save and display the test results
    table = pd.DataFrame(results)
    table.to_csv("models/results.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
