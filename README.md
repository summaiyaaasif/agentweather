# AgentWeather: Karachi

24-hour forecasts of air quality, temperature, precipitation (amount and rain probability), humidity, UV index and wind (speed and direction) for Karachi, with a LangGraph agent layer that writes alerts and a weather report and watches for drift.

**Live dashboard:** https://agentweather-ymehfp5fdtnkug49gogfmd.streamlit.app/

## How it works

1. **Every hour** (GitHub Actions), data is fetched from OpenWeather, AQICN and Open-Meteo, fused into one record, turned into features and stored in the Hopsworks Feature Store.
2. **Four agents** run as one LangGraph graph: Forecast, Alert, Drift and Weather Report.
3. **Every day**, and when drift crosses a threshold, the models are retrained. A new model replaces the current one only if it has a lower validation RMSE.
4. The hourly run publishes `snapshot.json` to the `live-data` branch, which the Streamlit dashboard reads.

Models compared: naive baseline (value 24 hours ago), Ridge, Random Forest, SARIMAX and LSTM (PyTorch). Rain probability and wind direction have their own models.

## Project layout

| Path | Contents |
|---|---|
| `src/ingestion` | Fetching, backfill, features and Feature Store upload |
| `src/training` | Model training and Model Registry helpers |
| `src/agents` | The four agents and log upload |
| `src/analysis` | EDA and model explanations |
| `dashboard` | Streamlit app |
| `reports` | EDA and explanation charts |
| `.github/workflows` | Hourly and daily jobs |

## Setup

Needs Python 3.12 and a Hopsworks project.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with these values:

```
OPENWEATHER_API_KEY=
AQICN_API_KEY=
GROQ_API_KEY=
HOPSWORKS_API_KEY=
HOPSWORKS_HOST=
HOPSWORKS_PROJECT=
HOPSWORKS_FEATURE_STORE=
```

The workflow files and `src/ingestion/upload_job.py` contain this project's Hopsworks names. Change them to use another project.

## Run

First load of one year of history:

```
python src/ingestion/backfill.py
python src/ingestion/features.py
python src/ingestion/upload_job.py
```

Then:

```
python src/training/train.py
python src/training/train_extra.py
python src/ingestion/pipeline.py
python src/agents/run_agents.py
```

EDA and explanations:

```
pip install matplotlib shap
python src/analysis/eda.py
```

Dashboard:

```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
