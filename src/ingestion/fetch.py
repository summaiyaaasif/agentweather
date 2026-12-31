import os
from datetime import datetime, timedelta, timezone
from math import asin, cos, radians, sin, sqrt

import pandas as pd
import requests
from dotenv import load_dotenv

# utf-8-sig: PowerShell se bani .env file ke shuru mein BOM ho to bhi parh le
load_dotenv(encoding="utf-8-sig")

CITY = "Karachi"
LAT, LON = 24.8607, 67.0011
TIMEOUT = 15
MAX_KM = 100
MAX_AGE_HOURS = 3


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


def get_json(url, params):
    r = requests.get(url, params=params, timeout=TIMEOUT)
    # raise_for_status() URL (key ke saath) print karta hai, is liye sirf code dikhate hain
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}")
    return r.json()


def fetch_openweather():
    params = {"lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY"), "units": "metric"}
    base = "https://api.openweathermap.org/data/2.5"
    w = get_json(f"{base}/weather", params)
    comp = get_json(f"{base}/air_pollution", params)["list"][0]["components"]
    return {
        "ow_temp": w["main"]["temp"],
        "ow_humidity": w["main"]["humidity"],
        "ow_wind_speed": w["wind"]["speed"],  # m/s
        "ow_wind_dir": w["wind"].get("deg"),
        "ow_precip": w.get("rain", {}).get("1h", 0.0),
        "ow_pm25": comp.get("pm2_5"),
        "ow_pm10": comp.get("pm10"),
        "ow_no2": comp.get("no2"),
        "ow_o3": comp.get("o3"),
    }


def fetch_aqicn():
    url = f"https://api.waqi.info/feed/geo:{LAT};{LON}/"
    r = get_json(url, {"token": os.getenv("AQICN_API_KEY")})
    if r.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {r.get('data')}")
    d = r["data"]
    # AQICN kabhi door ka station de deta hai (jaise Delhi), aur purana data bhi
    geo = d.get("city", {}).get("geo")
    if not geo or distance_km(LAT, LON, float(geo[0]), float(geo[1])) > MAX_KM:
        raise RuntimeError(f"station {CITY} se door hai, skip: {d.get('city', {}).get('name')}")
    seen = datetime.fromisoformat(d["time"]["iso"])
    if datetime.now(timezone.utc) - seen > timedelta(hours=MAX_AGE_HOURS):
        raise RuntimeError(f"station ka data purana hai, skip: {d['time']['s']}")
    iaqi = d.get("iaqi", {})
    aqi = d.get("aqi")
    # pm25/pm10 yahan AQI sub-index hain, ug/m3 nahi, is liye alag naam
    return {
        "aqicn_aqi": float(aqi) if isinstance(aqi, (int, float)) else None,
        "aqicn_pm25_index": iaqi.get("pm25", {}).get("v"),
        "aqicn_pm10_index": iaqi.get("pm10", {}).get("v"),
        "aqicn_station": d.get("city", {}).get("name"),
        "aqicn_time": d.get("time", {}).get("s"),
    }


def fetch_openmeteo():
    params = {
        "latitude": LAT,
        "longitude": LON,
        "current": "temperature_2m,relative_humidity_2m,precipitation,"
                   "wind_speed_10m,wind_direction_10m,uv_index",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    c = get_json("https://api.open-meteo.com/v1/forecast", params)["current"]
    return {
        "om_temp": c["temperature_2m"],
        "om_humidity": c["relative_humidity_2m"],
        "om_precip": c["precipitation"],
        "om_wind_speed": c["wind_speed_10m"],
        "om_wind_dir": c["wind_direction_10m"],
        "om_uv": c["uv_index"],
    }


def fetch_openmeteo_air():
    params = {"latitude": LAT, "longitude": LON, "current": "us_aqi,pm2_5,pm10", "timezone": "UTC"}
    c = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", params)["current"]
    return {"om_aqi": c["us_aqi"], "om_pm25": c["pm2_5"], "om_pm10": c["pm10"]}


def safe_fetch(fn):
    """API down ho to crash nahi, khali dict (baad mein imputation handle karegi)."""
    try:
        return fn()
    except requests.RequestException as e:
        print(f"[WARN] {fn.__name__} failed: {type(e).__name__}")
    except Exception as e:
        print(f"[WARN] {fn.__name__} failed: {e}")
    return {}


def fuse(rec):
    """Sources ko ek record mein milana: average ya source priority."""
    def avg(*keys):
        vals = [rec[k] for k in keys if rec.get(k) is not None]
        return sum(vals) / len(vals) if vals else None

    def first(*keys):
        for k in keys:
            if rec.get(k) is not None:
                return rec[k]
        return None

    rec["temp"] = avg("ow_temp", "om_temp")
    rec["humidity"] = avg("ow_humidity", "om_humidity")
    rec["wind_speed"] = avg("ow_wind_speed", "om_wind_speed")
    rec["wind_dir"] = first("ow_wind_dir", "om_wind_dir")
    rec["precip"] = first("om_precip", "ow_precip")
    rec["uv"] = first("om_uv")
    rec["aqi"] = first("aqicn_aqi", "om_aqi")
    rec["pm25"] = first("ow_pm25", "om_pm25")
    rec["pm10"] = first("ow_pm10", "om_pm10")
    return rec


# Har row mein same columns, chahe koi source fail ho
COLUMNS = [
    "timestamp", "city",
    "ow_temp", "ow_humidity", "ow_wind_speed", "ow_wind_dir", "ow_precip",
    "ow_pm25", "ow_pm10", "ow_no2", "ow_o3",
    "aqicn_aqi", "aqicn_pm25_index", "aqicn_pm10_index", "aqicn_station", "aqicn_time",
    "om_temp", "om_humidity", "om_precip", "om_wind_speed", "om_wind_dir", "om_uv",
    "om_aqi", "om_pm25", "om_pm10",
    "temp", "humidity", "wind_speed", "wind_dir", "precip", "uv", "aqi", "pm25", "pm10",
]


def run():
    ts = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    rec = {"timestamp": ts.isoformat(), "city": CITY}
    for fn in (fetch_openweather, fetch_aqicn, fetch_openmeteo, fetch_openmeteo_air):
        rec.update(safe_fetch(fn))
    rec = fuse(rec)

    df = pd.DataFrame([rec], columns=COLUMNS)
    os.makedirs("data", exist_ok=True)
    path = "data/raw_observations.csv"
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(df.T)
    return rec


if __name__ == "__main__":
    run()
