"""AgentWeather dashboard. It shows the data that the hourly GitHub Actions run publishes."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

URL = "https://raw.githubusercontent.com/summaiyaaasif/agentweather/live-data/snapshot.json"
REPORTS = Path(__file__).resolve().parent.parent / "reports"
# name, unit, chart colour
METRICS = {"aqi": ("🌫️ Air quality", "AQI", "#7c6f9f"), "temp": ("🌡️ Temperature", "°C", "#e0663a"),
           "humidity": ("💧 Humidity", "%", "#1f8a9c"), "precip": ("🌧️ Precipitation", "mm", "#2f6fd0"),
           "rain_probability": ("☔ Rain chance", "%", "#4a8fe7"), "uv": ("☀️ UV index", "", "#d99a00"),
           "wind_speed": ("🍃 Wind speed", "m/s", "#3d9970"), "wind_dir": ("🧭 Wind direction", "°", "#8a8f98")}
LEVELS = [(50, "Good", "#2e9e5b"), (100, "Moderate", "#d9a400"),
          (150, "Unhealthy for sensitive groups", "#e8772e"), (200, "Unhealthy", "#d64541"),
          (300, "Very unhealthy", "#8e44ad"), (9999, "Hazardous", "#7b1e3a")]

st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Nunito:wght@400;700&display=swap');
.stApp{background:linear-gradient(180deg,#dfe9ff 0,#f3e8fb 320px,#fff6f0 760px,#faf8ff 100%)}
[data-testid="stHeader"]{background:transparent}
html,body,.stApp p,.stApp label{font-family:'Nunito',sans-serif}
.stApp h1,.stApp h2,.stApp h3{font-family:'Fraunces',serif;color:#332b5c}
.hero{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:20px;
background:linear-gradient(135deg,#5b6ee1,#9b6fd0 55%,#f2a08a);color:#fff;border-radius:32px;padding:32px 40px}
.hero h1,.hero p{color:#fff;margin:0;padding:0}
.big{font-family:'Fraunces',serif;font-size:4.5rem;line-height:1.1}
.ring{width:160px;height:160px;border-radius:50%;display:grid;place-items:center}
.ring div{width:132px;height:132px;border-radius:50%;background:#fff;color:#332b5c;display:grid;
place-content:center;text-align:center}.ring b{font-size:2.4rem;font-family:'Fraunces',serif}
[data-testid="stMetric"]{background:#ffffffc0;border:1px solid #fff;border-radius:22px;
box-shadow:0 8px 24px #6a5acd1f}
.strip{display:flex;gap:5px;margin:10px 0 4px;overflow-x:auto;padding-bottom:6px}
.cell{flex:1;min-width:42px;text-align:center;color:#fff;border-radius:22px;padding:14px 0;font-size:.72rem}
.cell b{display:block;font-size:1rem}
</style>""", unsafe_allow_html=True)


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


def level(aqi):
    return next((name, colour) for limit, name, colour in LEVELS if aqi <= limit)


def compass(degrees):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((degrees + 22.5) // 45) % 8]


def chart(series, metric, height=280):
    name, unit, colour = METRICS[metric]
    figure = go.Figure(go.Scatter(
        x=series.index, y=series.values, mode="lines", fill="tozeroy",
        line=dict(color=colour, width=3, shape="spline"),
        hovertemplate="%{x|%d %b, %I %p}<br>%{y:.1f} " + unit + "<extra></extra>"))
    figure.update_layout(title=f"{name} {unit}".strip(), height=height,
                         margin=dict(l=10, r=10, t=45, b=10),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure, key=f"{metric}-{height}-{series.index[0]}")


def table(rows, empty):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info(empty)


try:
    data = load()
except Exception as error:
    st.error(f"No data yet. Run the hourly workflow once, then refresh. ({type(error).__name__})")
    st.stop()

hourly = pd.DataFrame(data["hourly"])
hourly.index = karachi(hourly.pop("time"))
hourly["rain_probability"] *= 100
observed = pd.DataFrame(data["observed"])
observed.index = karachi(observed.pop("time"))
now = observed.iloc[-1]
newest = pd.Timestamp(data["data_time"]).tz_convert("Asia/Karachi")
label, colour = level(now["aqi"])

st.markdown(f"""<div class="hero"><div><h1>Karachi</h1>
<p>{newest:%A %d %B, %I:%M %p}</p><div class="big">{now['temp']:.0f}°C</div>
<p>Humidity {now['humidity']:.0f}%, wind {now['wind_speed']:.1f} m/s</p></div>
<div class="ring" style="background:conic-gradient({colour} {min(now['aqi'] / 300, 1):.0%},#ffffff70 0)">
<div><b>{now['aqi']:.0f}</b>AQI</div></div>
<p style="max-width:260px;font-size:1.2rem">Air right now: {label}</p></div>""", unsafe_allow_html=True)

age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(data["data_time"])).total_seconds() / 3600
if age > 6:
    st.warning(f"This data is {age:.0f} hours old, so the hourly pipeline may have stopped.")

weather, activity, drift, eda, explain = st.tabs(
    ["Forecast", "Agent Activity", "Drift and models", "EDA", "Explanations"])

with weather:
    if data["hazards"]:
        st.error("Hazards in the next 24 hours: " + "; ".join(data["hazards"]))
    else:
        st.success("No hazards forecast for the next 24 hours.")
    st.subheader("Air quality, hour by hour")
    cells = "".join(
        f'<div class="cell" style="background:{level(v)[1]}" title="{level(v)[0]}">'
        f'<b>{v:.0f}</b>{t:%I%p}</div>' for t, v in hourly["aqi"].items())
    st.markdown(f'<div class="strip">{cells}</div>', unsafe_allow_html=True)
    st.caption("Green is good, yellow moderate, orange unhealthy for sensitive groups, red unhealthy.")

    st.subheader("24 hours from now")
    last = hourly.iloc[-1]
    for row in [["aqi", "temp", "humidity", "precip"], ["rain_probability", "uv", "wind_speed", "wind_dir"]]:
        for column, metric in zip(st.columns(4), row):
            name, unit, _ = METRICS[metric]
            if metric == "wind_dir":
                column.metric(name, f"{compass(last[metric])} ({last[metric]:.0f}°)", border=True)
                continue
            change = f"{last[metric] - now[metric]:+.1f} from now" if metric in observed else None
            column.metric(name, f"{last[metric]:.1f} {unit}", change, delta_color="off", border=True)

    choice = st.segmented_control("Hourly chart", list(METRICS), default="temp",
                                  format_func=lambda m: METRICS[m][0]) or "temp"
    chart(hourly[choice], choice, 360)
    with st.container(border=True):
        st.subheader("News report")
        st.markdown(data["report"])

with activity:
    one, two, three = st.columns(3)
    one.metric("LLM calls", data["llm"]["calls"], border=True)
    two.metric("Failed calls", data["llm"]["failed"], border=True)
    three.metric("Average latency", f"{data['llm']['average_latency_s']} s", border=True)
    with st.container(border=True):
        st.subheader("Latest alert")
        st.markdown(data["alert"])
    st.subheader("Alert history")
    table(data["alerts"], "No alerts have been raised.")
    st.subheader("Failed calls")
    table(data["failures"], "No failed calls.")

with drift:
    st.subheader("Drift found in the latest run")
    for line in data["drift_now"]:
        st.warning(line)
    if not data["drift_now"]:
        st.success("No drift.")
    st.subheader("Models in use")
    table(data["models"], "No model details.")
    st.subheader("Drift events")
    table(data["drift_events"], "No drift events yet.")
    st.subheader("What actually happened, last 72 hours")
    past = st.selectbox("Metric", list(observed.columns), format_func=lambda m: METRICS[m][0])
    chart(observed[past], past)

with eda:
    findings = REPORTS / "eda" / "findings.md"
    if findings.exists():
        with st.expander("Main findings", expanded=True):
            st.markdown(findings.read_text(encoding="utf-8"))
    for i, picture in enumerate(sorted((REPORTS / "eda").glob("*.png"))):
        if i % 2 == 0:
            columns = st.columns(2)
        columns[i % 2].image(str(picture))

with explain:
    st.write("SHAP charts explain a Random Forest trained for each metric. The LSTM charts show how "
             "much the error grows when one input is shuffled.")
    for i, picture in enumerate(sorted((REPORTS / "explain").glob("*.png"))):
        if i % 2 == 0:
            columns = st.columns(2)
        columns[i % 2].image(str(picture))
