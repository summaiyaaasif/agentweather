"""Compare a naive baseline, Ridge, Random Forest, SARIMAX and LSTM using a time-based split."""
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

import store

warnings.filterwarnings("ignore")

METRICS = ["aqi", "temp", "precip", "humidity", "uv", "wind_speed"]
HORIZON = 24
GAP = 24          # gap between splits so that targets do not leak
SEQ_LEN = 48      # hours of history given to the LSTM
ORDER = (2, 0, 0)
SEASONAL_ORDER = (0, 1, 1, 24)


def scores(y, pred):
    # error and accuracy measures for one set of predictions
    return {
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
    }


def sarimax_predict(series, params, order=ORDER, seasonal_order=SEASONAL_ORDER):
    # filter the full series with fixed parameters
    full = SARIMAX(series, order=order, seasonal_order=seasonal_order).filter(params)
    # 24-step-ahead forecast from every hour, using only data up to that hour
    ahead = np.linalg.matrix_power(full.model.ssm["transition"], HORIZON)
    pred = full.model.ssm["design"] @ ahead @ full.filtered_state
    return np.ravel(pred)


def sarimax_forecast(series, train_end):
    # fit on the training period only
    model = SARIMAX(series[:train_end], order=ORDER, seasonal_order=SEASONAL_ORDER)
    params = np.asarray(model.fit(disp=False, maxiter=50).params)
    return sarimax_predict(series, params), params


class LSTMNet(nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, 32, batch_first=True)
        self.out = nn.Linear(32, n_outputs)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


def lstm_inputs(df):
    inputs = df[METRICS].copy()
    inputs["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    inputs["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return inputs


def lstm_predict(df, saved):
    # rebuild a trained network and predict every hour that has enough history
    net = LSTMNet(len(saved["inputs"]), len(METRICS))
    net.load_state_dict(saved["state"])
    net.eval()
    x = lstm_inputs(df)[saved["inputs"]].to_numpy(dtype="float32")
    xs = torch.tensor((x - saved["x_mean"]) / saved["x_std"])
    seq = saved["seq_len"]
    ends = np.arange(seq - 1, len(df))
    windows = torch.stack([xs[i - seq + 1:i + 1] for i in ends])
    pred = np.full((len(df), len(METRICS)), np.nan, dtype="float32")
    with torch.no_grad():
        change = net(windows).numpy() * saved["y_std"] + saved["y_mean"]
    pred[ends] = change + df[METRICS].to_numpy(dtype="float32")[ends]
    return pred


def predict(saved, df, metric):
    # predictions of any stored model, used to re-score the current one
    if saved["name"] == "sarimax":
        return sarimax_predict(df[metric].to_numpy(), saved["params"],
                               saved["order"], saved["seasonal_order"])
    if saved["name"] == "lstm":
        return lstm_predict(df, saved)[:, METRICS.index(metric)]
    return saved["model"].predict(df[saved["features"]])


def lstm_forecast(df, train_end, val_start, val_end):
    # one network predicts the 24-hour change for all six metrics
    torch.manual_seed(42)
    inputs = lstm_inputs(df)
    x = inputs.to_numpy(dtype="float32")
    now = df[METRICS].to_numpy(dtype="float32")
    change = df[[f"target_{m}" for m in METRICS]].to_numpy(dtype="float32") - now

    # scaling uses training rows only
    x_mean, x_std = x[:train_end].mean(0), x[:train_end].std(0) + 1e-6
    y_mean, y_std = change[:train_end].mean(0), change[:train_end].std(0) + 1e-6
    xs = torch.tensor((x - x_mean) / x_std)
    ys = torch.tensor((change - y_mean) / y_std)

    def batch(ends):
        return torch.stack([xs[i - SEQ_LEN + 1:i + 1] for i in ends])

    train_ids = np.arange(SEQ_LEN - 1, train_end)
    val_ids = np.arange(val_start, val_end)
    val_x = batch(val_ids)

    net = LSTMNet(x.shape[1], len(METRICS))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(42)
    best_loss, best_state, waited = float("inf"), None, 0

    for epoch in range(20):
        net.train()
        ids = rng.permutation(train_ids)
        for start in range(0, len(ids), 128):
            part = ids[start:start + 128]
            optimiser.zero_grad()
            loss_fn(net(batch(part)), ys[part]).backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(val_x), ys[val_ids]).item()
        print(f"LSTM epoch {epoch + 1}: validation loss {val_loss:.3f}")
        if val_loss < best_loss:
            best_loss, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited == 4:  # early stopping
                break

    saved = {"state": best_state, "x_mean": x_mean, "x_std": x_std,
             "y_mean": y_mean, "y_std": y_std, "seq_len": SEQ_LEN,
             "inputs": list(inputs.columns)}
    return lstm_predict(df, saved), saved


def run():
    project = store.connect()
    registry = project.get_model_registry()
    df = store.load_features(project).dropna().reset_index(drop=True)
    targets = [f"target_{m}" for m in METRICS]
    # only numeric columns are used as features
    features = [c for c in df.select_dtypes("number").columns if c not in targets]

    # split by time: 70% train, 15% validation, 15% test
    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    train_end, val_end = a - GAP, b - GAP
    train, val, test = df.iloc[:train_end], df.iloc[a:val_end], df.iloc[b:]

    print("Training LSTM...")
    lstm_pred, lstm_saved = lstm_forecast(df, train_end, a, val_end)

    os.makedirs("models", exist_ok=True)
    results, summary = [], []
    for i, m in enumerate(METRICS):
        y = f"target_{m}"
        print(f"Training models for {m}...")
        preds, saved = {}, {}

        sk_models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=100, max_depth=12, min_samples_leaf=5,
                n_jobs=-1, random_state=42),
        }
        for name, model in sk_models.items():
            model.fit(train[features], train[y])
            preds[name] = model.predict(df[features])
            saved[name] = {"model": model, "features": features}

        preds["sarimax"], params = sarimax_forecast(df[m].to_numpy(), train_end)
        saved["sarimax"] = {"params": params, "order": ORDER,
                            "seasonal_order": SEASONAL_ORDER}
        preds["lstm"] = lstm_pred[:, i]
        saved["lstm"] = lstm_saved

        # naive baseline: the value 24 hours ahead equals the current value
        preds["naive"] = df[m].to_numpy()

        val_rmse = {n: scores(val[y], p[a:val_end])["RMSE"] for n, p in preds.items()}
        for name, p in preds.items():
            results.append({"metric": m, "model": name, **scores(test[y], p[b:])})

        # pick the best model on validation data; test data is only for reporting
        best = min(saved, key=val_rmse.get)
        # compare with the current registry model on the same validation rows
        current = store.load_current(registry, m)
        current_rmse = None
        if current is not None:
            current_rmse = scores(val[y], predict(current, df, m)[a:val_end])["RMSE"]
        store.keep_best(registry, m, {"name": best, **saved[best]}, val_rmse[best],
                        scores(test[y], preds[best][b:])["RMSE"], current_rmse, current)
        note = "" if val_rmse[best] < val_rmse["naive"] else " (not better than naive)"
        summary.append(f"{m}: best = {best}{note}")

    # save and display the test results
    table = pd.DataFrame(results)
    table.to_csv("models/results.csv", index=False)
    print("\n".join(summary))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    run()