"""EDA for every metric, and explanations of the models (SHAP and permutation importance)."""
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
import train

METRICS = train.METRICS
UNITS = {"aqi": "US AQI", "temp": "°C", "precip": "mm", "humidity": "%",
         "uv": "UV index", "wind_speed": "m/s"}
EDA, EXPLAIN = "reports/eda", "reports/explain"


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def eda(df):
    local = df["timestamp"].dt.tz_convert("Asia/Karachi")
    hour, month = local.dt.hour, local.dt.strftime("%Y-%m")
    rows, notes = [], ["# EDA findings (times are Karachi time)", ""]
    for m in METRICS:
        values = df[m]
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
        ax[0, 0].plot(values.groupby(local.dt.date).mean())
        ax[0, 0].set_title(f"{m}: daily average")
        ax[0, 0].tick_params(axis="x", rotation=30)
        ax[0, 1].hist(values.dropna(), bins=40)
        ax[0, 1].set_title("distribution")
        by_hour = values.groupby(hour).mean()
        ax[1, 0].plot(by_hour)
        ax[1, 0].set_title("average by hour of day")
        by_month = values.groupby(month).mean()
        ax[1, 1].bar(by_month.index, by_month.values)
        ax[1, 1].set_title("average by month")
        ax[1, 1].tick_params(axis="x", rotation=60)
        for a in ax.flat:
            a.set_ylabel(UNITS[m] if a is not ax[0, 1] else "hours")
        save(fig, f"{EDA}/{m}.png")

        same_hour_yesterday = values.corr(values.shift(24))
        rows.append({"metric": m, "mean": values.mean(), "std": values.std(),
                     "min": values.min(), "median": values.median(), "max": values.max(),
                     "missing": int(values.isna().sum()), "corr_24h": same_hour_yesterday})
        notes.append(f"- **{m}**: average {values.mean():.2f} {UNITS[m]}, range "
                     f"{values.min():.2f} to {values.max():.2f}. Highest around "
                     f"{by_hour.idxmax()}:00, lowest around {by_hour.idxmin()}:00. Highest month "
                     f"{by_month.idxmax()}. Correlation with 24 hours earlier: {same_hour_yesterday:.2f}.")

    rainy = (df["precip"] >= 0.1).mean() * 100
    notes.append(f"- **rain**: only {rainy:.1f}% of hours had rain, so rain is hard to predict.")
    pd.DataFrame(rows).round(2).to_csv(f"{EDA}/summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
    counts, edges = np.histogram(df["wind_dir"].dropna(), bins=16, range=(0, 360))
    ax.bar(np.deg2rad(edges[:-1]), counts, width=2 * np.pi / 16, align="edge")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("wind direction (hours)")
    save(fig, f"{EDA}/wind_dir.png")

    corr = df[METRICS].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=45)
    ax.set_yticks(range(len(METRICS)), METRICS)
    for i in range(len(METRICS)):
        for j in range(len(METRICS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image)
    ax.set_title("correlation between metrics")
    save(fig, f"{EDA}/correlation.png")
    with open(f"{EDA}/findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(notes) + "\n")


def explain_random_forest(df):
    targets = [f"target_{m}" for m in METRICS]
    features = [c for c in df.select_dtypes("number").columns if c not in targets]
    end = int(len(df) * 0.70) - train.GAP
    sample = df.iloc[int(len(df) * 0.85):][features].sample(300, random_state=42)
    for m in METRICS:
        print(f"SHAP for {m}...")
        model = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                      n_jobs=-1, random_state=42)
        model.fit(df.iloc[:end][features], df.iloc[:end][f"target_{m}"])
        values = shap.TreeExplainer(model).shap_values(sample)
        shap.summary_plot(values, sample, max_display=10, show=False)
        plt.title(f"SHAP: Random Forest, {m} in 24 hours")
        save(plt.gcf(), f"{EXPLAIN}/shap_{m}.png")


def explain_lstm(df):
    # for metrics served by the LSTM: how much worse it gets when one input is shuffled
    rng = np.random.default_rng(42)
    start = int(len(df) * 0.85)
    part = df.iloc[start - train.SEQ_LEN:].reset_index(drop=True)
    for i, m in enumerate(METRICS):
        path = f"models/{m}.joblib"
        if not os.path.exists(path):
            continue
        saved = joblib.load(path)
        if saved["name"] != "lstm":
            continue
        print(f"Permutation importance of the LSTM for {m}...")
        actual = part[f"target_{m}"].to_numpy()[train.SEQ_LEN:]

        def error(data):
            pred = train.lstm_predict(data, saved)[train.SEQ_LEN:, i]
            return np.sqrt(np.mean((actual - pred) ** 2))

        base = error(part)
        scores = {}
        for column in METRICS + ["hour"]:
            shuffled = part.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            scores[column] = error(shuffled) - base
        scores = pd.Series(scores).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(scores.index, scores.values)
        ax.set_title(f"LSTM for {m}: increase in RMSE when an input is shuffled")
        save(fig, f"{EXPLAIN}/lstm_{m}.png")


def run():
    os.makedirs(EDA, exist_ok=True)
    os.makedirs(EXPLAIN, exist_ok=True)
    df = pd.read_csv("data/features.csv", parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    print("EDA charts...")
    eda(df)
    df = df.dropna().reset_index(drop=True)
    explain_random_forest(df)
    explain_lstm(df)
    print("Done. Charts are in the reports folder.")


if __name__ == "__main__":
    run()
