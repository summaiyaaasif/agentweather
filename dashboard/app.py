"""AgentWeather dashboard. It shows the data that the hourly GitHub Actions run publishes."""
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

URL = "https://raw.githubusercontent.com/summaiyaaasif/agentweather/live-data/snapshot.json"
REPORTS = Path(__file__).resolve().parent.parent / "reports"
NAMES = {"aqi": ("Air quality", "US AQI"), "temp": ("Temperature", "°C"),
         "precip": ("Precipitation", "mm"), "rain_probability": ("Rain chance", "%"),
         "humidity": ("Humidity", "%"), "uv": ("UV index", ""),
         "wind_speed": ("Wind speed", "m/s"), "wind_dir": ("Wind direction", "°")}

st.set_page_config(page_title="AgentWeather Karachi", layout="wide")


@st.cache_data(ttl=600)
def load():
    local = os.getenv("SNAPSHOT_FILE")  # for testing on a laptop
    if local:
        with open(local, encoding="utf-8") as f:
            return json.load(f)
    response = requests.get(URL, timeout=20)
    response.raise_for_status()
    return response.json()


def karachi(values):
    return pd.to_datetime(list(values), utc=True).tz_convert("Asia/Karachi").tz_localize(None)


def table(rows, empty):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info(empty)


st.title("AgentWeather: Karachi")
try:
    data = load()
except Exception as error:
    st.error(f"No data yet. Run the hourly workflow once, then refresh. ({type(error).__name__})")
    st.stop()

hourly = pd.DataFrame(data["hourly"])
hourly.index = karachi(hourly.pop("time"))
hourly["rain_probability"] = hourly["rain_probability"] * 100
newest = pd.Timestamp(data["data_time"]).tz_convert("Asia/Karachi")
st.caption(f"Newest data: {newest:%d %b %Y, %I:%M %p} (Karachi time). Updated every hour.")
age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(data["data_time"])).total_seconds() / 3600
if age > 6:
    st.warning(f"This data is {age:.0f} hours old, so the hourly pipeline may have stopped.")

weather, activity, drift, eda, explain = st.tabs(
    ["Weather report", "Agent Activity", "Drift and models", "EDA", "Explanations"])

with weather:
    st.subheader("Today's report")
    st.markdown(data["report"])
    if data["hazards"]:
        st.error("Hazards: " + "; ".join(data["hazards"]))
    else:
        st.success("No hazards forecast for the next 24 hours.")
    st.subheader("Next 24 hours")
    last = hourly.iloc[-1]
    for row in [list(NAMES)[:4], list(NAMES)[4:]]:
        for column, metric in zip(st.columns(4), row):
            name, unit = NAMES[metric]
            column.metric(f"{name} in 24h", f"{last[metric]:.1f} {unit}")
    columns = st.columns(2)
    for i, (metric, (name, unit)) in enumerate(NAMES.items()):
        with columns[i % 2]:
            st.write(f"**{name}** {unit}")
            st.line_chart(hourly[metric], height=200)

with activity:
    st.subheader("Latest alert")
    st.markdown(data["alert"])
    st.subheader("Alert history")
    table(data["alerts"], "No alerts have been raised.")
    st.subheader("LLM calls")
    one, two, three = st.columns(3)
    one.metric("Calls", data["llm"]["calls"])
    two.metric("Failed", data["llm"]["failed"])
    three.metric("Average latency", f"{data['llm']['average_latency_s']} s")
    st.subheader("Failed calls")
    table(data["failures"], "No failed calls.")

with drift:
    st.subheader("Drift found in the latest run")
    if data["drift_now"]:
        for line in data["drift_now"]:
            st.warning(line)
    else:
        st.success("No drift.")
    st.subheader("Drift events")
    table(data["drift_events"], "No drift events yet.")
    st.subheader("Models in use")
    table(data["models"], "No model details.")
    st.subheader("What actually happened, last 72 hours")
    observed = pd.DataFrame(data["observed"])
    observed.index = karachi(observed.pop("time"))
    choice = st.selectbox("Metric", list(observed.columns))
    st.line_chart(observed[choice])

with eda:
    findings = REPORTS / "eda" / "findings.md"
    if findings.exists():
        st.markdown(findings.read_text(encoding="utf-8"))
    for picture in sorted((REPORTS / "eda").glob("*.png")):
        st.image(str(picture))

with explain:
    st.write("SHAP charts explain a Random Forest trained for each metric. The LSTM charts show how "
             "much the error grows when one input is shuffled.")
    for picture in sorted((REPORTS / "explain").glob("*.png")):
        st.image(str(picture))
