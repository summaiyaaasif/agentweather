"""Forecast rain probability and wind direction 24 hours ahead."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 24
GAP = 24
RAIN_MM = 0.1  # an hour counts as rainy from this amount


def rain_scores(y, prob):
    # errors of the predicted probability against what happened (1 = rain)
    return {"RMSE": np.sqrt(mean_squared_error(y, prob)),
            "MAE": mean_absolute_error(y, prob),
            "R2": r2_score(y, prob) if np.ptp(y) > 0 else np.nan}


def to_parts(degrees):
    radians = np.deg2rad(degrees)
    return np.column_stack([np.sin(radians), np.cos(radians)])


def direction_scores(true_deg, parts):
    pred_deg = np.rad2deg(np.arctan2(parts[:, 0], parts[:, 1])) % 360
    # shortest angle between two directions, so 350 and 10 are 20 degrees apart
    error = (pred_deg - true_deg + 180) % 360 - 180
    return {"RMSE": np.sqrt(np.mean(error ** 2)),
            "MAE": np.mean(np.abs(error)),
            "R2": r2_score(to_parts(true_deg), parts)}


def evaluate(metric, models, preds, y, scorer, a, val_end, b, features, results):
    val = {n: scorer(y[a:val_end], p[a:val_end])["RMSE"] for n, p in preds.items()}
    for name, p in preds.items():
        results.append({"metric": metric, "model": name, **scorer(y[b:], p[b:])})
    # choose on validation data, report on test data
    best = min(models, key=val.get)
    joblib.dump({"name": best, "model": models[best], "features": features},
                f"models/{metric}.joblib")
    note = "" if val[best] < val["naive"] else " (not better than naive)"
    print(f"{metric}: best = {best}{note}")


def run():
    df = pd.read_csv("data/features.csv")
    df["future_precip"] = df["precip"].shift(-HORIZON)
    df["future_dir"] = df["wind_dir"].shift(-HORIZON)
    df = df.dropna().reset_index(drop=True)
    skip = ("target_", "future_")
    features = [c for c in df.select_dtypes("number").columns
                if not c.startswith(skip)]

    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    train_end, val_end = a - GAP, b - GAP
    x, x_train = df[features], df[features].iloc[:train_end]
    os.makedirs("models", exist_ok=True)
    results = []

    # rain probability
    rain = (df["future_precip"] >= RAIN_MM).astype(int).to_numpy()
    print(f"Rainy hours - train: {rain[:train_end].sum()}, "
          f"validation: {rain[a:val_end].sum()}, test: {rain[b:].sum()}")
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            n_jobs=-1, random_state=42),
    }
    preds = {}
    for name, model in models.items():
        model.fit(x_train, rain[:train_end])
        preds[name] = model.predict_proba(x)[:, 1]
    preds["naive"] = (df["precip"] >= RAIN_MM).astype(float).to_numpy()
    evaluate("rain_probability", models, preds, rain, rain_scores,
             a, val_end, b, features, results)

    # wind direction, predicted as sine and cosine because angles wrap around
    direction = df["future_dir"].to_numpy()
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=5,
            n_jobs=-1, random_state=42),
    }
    preds = {}
    for name, model in models.items():
        model.fit(x_train, to_parts(direction[:train_end]))
        preds[name] = model.predict(x)
    preds["naive"] = to_parts(df["wind_dir"].to_numpy())
    evaluate("wind_dir", models, preds, direction, direction_scores,
             a, val_end, b, features, results)

    table = pd.DataFrame(results)
    table.to_csv("models/results_extra.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
