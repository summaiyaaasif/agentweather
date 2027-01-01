"""Forecast, Alert, Drift and Weather Report agents as nodes of one LangGraph graph."""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import TypedDict

import numpy as np
import pandas as pd
from groq import Groq
from langgraph.graph import END, START, StateGraph

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.join(HERE, "..", "training")
sys.path.insert(0, TRAINING)
import store
import train
import train_extra

# tried in order; if all fail, a fixed template is used instead
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

RECENT_HOURS = 168     # the last 7 days count as live data
DATA_LIMIT = 1.0       # data drift: mean moved by more than 1 training standard deviation
MODEL_LIMIT = 1.5      # model drift: recent error is 1.5 times the validation error

# fixed hazard rules: metric, level that triggers, message
RULES = [
    ("aqi", lambda v: v > 150, "Unhealthy air quality"),
    ("aqi", lambda v: 100 < v <= 150, "Air unhealthy for sensitive groups"),
    ("temp", lambda v: v >= 40, "Extreme heat"),
    ("temp", lambda v: v <= 10, "Cold conditions"),
    ("precip", lambda v: v >= 7.6, "Heavy rain"),
    ("rain_probability", lambda v: v >= 0.6, "Rain likely"),
    ("humidity", lambda v: v >= 85, "Very high humidity"),
    ("uv", lambda v: v >= 8, "Very high UV"),
    ("wind_speed", lambda v: v >= 10, "Strong wind"),  # metres per second
]


class State(TypedDict, total=False):
    data_time: str
    forecast_time: str
    forecast: dict
    hazards: list
    alert: str
    report: str
    drift: list
    retrain: bool


def log(name, row):
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"{name}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_time(iso):
    # stored times are UTC, but readers are in Karachi
    stamp = pd.Timestamp(iso).tz_convert("Asia/Karachi")
    return stamp.strftime("%A %d %B %Y, %I:%M %p (Karachi time)")


def ask_llm(agent, prompt, fallback):
    for model in MODELS:
        start, reply, status = time.time(), "", "ok"
        try:
            client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=30, max_retries=1)
            answer = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                reasoning_effort="low", max_completion_tokens=2000)
            reply = (answer.choices[0].message.content or "").strip()
            if not reply:
                status = "failed: empty reply"
        except Exception as error:
            status = f"failed: {type(error).__name__}: {error}"
        row = {"time": now(), "agent": agent, "model": model, "prompt": prompt,
               "response": reply, "latency_s": round(time.time() - start, 2),
               "status": status}
        log("agent_calls", row)
        if status == "ok":
            return reply
        log("failures", row)
        print(f"{agent}: {model} {status[:150]}")
    print(f"{agent}: using the fallback template")
    return fallback


def forecast_agent(state):
    project = store.connect()
    registry = project.get_model_registry()
    df = store.load_features(project)
    # targets of the newest rows are still unknown, so they are ignored here
    df = df.drop(columns=[c for c in df.columns if c.startswith("target_")])
    df = df.dropna().reset_index(drop=True)
    forecast = {}
    for metric in train.METRICS:
        saved = store.load_current(registry, metric)
        value = float(train.predict(saved, df, metric)[-1])
        if metric != "temp":
            value = max(value, 0.0)
        if metric == "humidity":
            value = min(value, 100.0)
        forecast[metric] = round(value, 2)
    for metric in ["rain_probability", "wind_dir"]:
        saved = store.load_current(registry, metric)
        pred = train_extra.predict(saved["model"], df[saved["features"]].tail(1), metric)
        if metric == "wind_dir":
            value = np.rad2deg(np.arctan2(pred[0][0], pred[0][1])) % 360
        else:
            value = pred[0]
        forecast[metric] = round(float(value), 2)
    data_time = df["timestamp"].iloc[-1]
    forecast_time = data_time + pd.Timedelta(hours=24)
    for metric, value in forecast.items():
        log("forecast_ledger", {"made_at": now(), "forecast_for": forecast_time.isoformat(),
                                "metric": metric, "forecast": value})
    return {"data_time": data_time.isoformat(), "forecast_time": forecast_time.isoformat(),
            "forecast": forecast}


def retrained_recently():
    path = os.path.join("logs", "drift_log.csv")
    if not os.path.exists(path):
        return False
    events = pd.read_csv(path)
    started = events[events["action"] == "retraining started"]
    if started.empty:
        return False
    age = pd.Timestamp.now(tz="UTC") - pd.to_datetime(started["time"], utc=True).max()
    return age < pd.Timedelta(hours=24)


def drift_agent(state):
    project = store.connect()
    registry = project.get_model_registry()
    df = store.load_features(project)
    df = df.drop(columns=[c for c in df.columns if c.startswith("target_")])
    df = df.dropna().reset_index(drop=True)
    # the same training period as train.py uses
    training = df.iloc[:int(len(df) * 0.70) - train.GAP]
    checks = []
    for metric in train.METRICS:
        # data drift: live values against training values
        shift = abs(df[metric].tail(RECENT_HOURS).mean() - training[metric].mean())
        checks.append((metric, "data", shift / (training[metric].std() + 1e-9), DATA_LIMIT))
        # model drift: recent forecasts against what happened 24 hours later
        saved = store.load_current(registry, metric)
        pred = pd.Series(train.predict(saved, df, metric))
        actual = df[metric].shift(-train.HORIZON)
        error = (pred - actual).dropna().tail(RECENT_HOURS)
        ratio = np.sqrt((error ** 2).mean()) / (store.usual_error(registry, metric) + 1e-9)
        checks.append((metric, "model", ratio, MODEL_LIMIT))

    events = [c for c in checks if c[2] > c[3]]
    retrain = bool(events) and not retrained_recently()
    action = "retraining started" if retrain else "team alerted"
    for metric, kind, score, limit in events:
        log("drift_log", {"time": now(), "metric": metric, "drift_type": kind,
                          "score": round(float(score), 3), "threshold": limit,
                          "action": action})
    found = [f"{metric}: {kind} drift {score:.2f} (limit {limit})"
             for metric, kind, score, limit in events]
    return {"drift": found, "retrain": retrain}


def alert_agent(state):
    hazards = [f"{text} ({metric} = {state['forecast'][metric]})"
               for metric, rule, text in RULES if rule(state["forecast"][metric])]
    if not hazards:
        return {"hazards": [], "alert": "No hazards forecast."}
    listed = "; ".join(hazards)
    prompt = (f"Weather hazards forecast for Karachi on {local_time(state['forecast_time'])}: {listed}. "
              "Write a short alert in plain English with three labelled parts: General public, "
              "Sensitive groups, Outdoor workers. Use only these facts.")
    fallback = (f"Alert for {local_time(state['forecast_time'])}: {listed}.\n"
                "General public: limit time outdoors and follow official advice.\n"
                "Sensitive groups: stay indoors where possible.\n"
                "Outdoor workers: take regular breaks, drink water and use protection.")
    return {"hazards": hazards, "alert": ask_llm("alert", prompt, fallback)}


def report_agent(state):
    # written once a day, and again when a new kind of alert appears
    today = pd.Timestamp.now(tz="Asia/Karachi").date().isoformat()
    kinds = sorted(h.split(" (")[0] for h in state["hazards"])
    memory = os.path.join("logs", "report_state.json")
    if os.path.exists(memory):
        with open(memory, encoding="utf-8") as f:
            last = json.load(f)
        if last["date"] == today and set(kinds) <= set(last["hazards"]):
            return {"report": last["report"]}
    f = state["forecast"]
    facts = (f"AQI {f['aqi']}, temperature {f['temp']} C, precipitation {f['precip']} mm, "
             f"rain probability {round(f['rain_probability'] * 100)}%, humidity {f['humidity']}%, "
             f"UV index {f['uv']}, wind {f['wind_speed']} m/s from {f['wind_dir']} degrees")
    prompt = (f"Write a news-style weather report for Karachi, under 150 words, for "
              f"{local_time(state['forecast_time'])}. Forecast: {facts}. Alerts: {state['alert']} "
              "This is a model forecast, not an observation. Use only these facts. "
              "Do not mention authorities, officials, quotes, events, clouds or the sky.")
    fallback = f"Karachi forecast for {local_time(state['forecast_time'])}: {facts}. {state['alert']}"
    report = ask_llm("weather_report", prompt, fallback)
    os.makedirs("logs", exist_ok=True)
    with open(memory, "w", encoding="utf-8") as f:
        json.dump({"date": today, "hazards": kinds, "report": report}, f)
    return {"report": report}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("forecast_agent", forecast_agent)
    graph.add_node("alert_agent", alert_agent)
    graph.add_node("drift_agent", drift_agent)
    graph.add_node("report_agent", report_agent)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_edge("drift_agent", "report_agent")
    graph.add_edge("report_agent", END)
    return graph.compile()


def upload_logs():
    project = store.connect()
    files = project.get_dataset_api()
    for name in ["forecast_ledger", "agent_calls", "failures", "drift_log"]:
        path = os.path.join("logs", f"{name}.csv")
        if os.path.exists(path):
            copy = os.path.join("logs", f"log_{name}.csv")
            shutil.copyfile(path, copy)
            files.upload(copy, "Resources", overwrite=True)
    print("Saving the logs to the Feature Store, please wait...")
    store.run_job(project, "agentweather_logs", os.path.join(HERE, "upload_logs.py"))
    print("Logs saved.")


if __name__ == "__main__":
    result = build_graph().invoke({})
    print(f"\nData up to: {result['data_time']}\nForecast for: {result['forecast_time']}")
    for metric, value in result["forecast"].items():
        print(f"  {metric}: {value}")
    print(f"\nHAZARDS: {result['hazards'] or 'none'}\n\nALERT:\n{result['alert']}")
    print(f"\nWEATHER REPORT:\n{result['report']}")
    print("\nDRIFT:")
    for line in result["drift"] or ["no drift found"]:
        print(f"  {line}")
    if result["retrain"]:
        print("\nTEAM ALERT: drift crossed the limit, starting an extra training run")
        for script in ["train.py", "train_extra.py"]:
            subprocess.run([sys.executable, os.path.join(TRAINING, script)], check=True)
    upload_logs()
