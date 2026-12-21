# India electricity demand forecasting

Work in progress. Goal: forecast daily electricity demand for India's regional grids using calendar effects, COVID-19 policy levels, economic indicators and weather.

## Status
- **Report:** `notebooks/00_report.ipynb` sets out the data, the design decisions made so far and the evidence for each (with outputs saved).
- Data exploration notebook: `notebooks/01_data_exploration.ipynb` (coverage, seasonality, weekly pattern, COVID periods, naive baselines).
- **Models (version 1):** `notebooks/02_models.ipynb` logs every model tried and its back-test result. The final model forecasts each region's daily energy a day ahead with a regression on lags, day of week and previous-day weather plus an AR(1) correction: mean error 2.26% against 2.89% for "yesterday's demand". Code is in `src/`.
- Next: weather forecasts as inputs, weekly and monthly horizons, state-level models.

## Data
Raw data is not included. See [`data/README.md`](data/README.md) for sources, citations and download instructions. COVID lockdown date sources are collected in [`docs/lockdown_date_sources.md`](docs/lockdown_date_sources.md).

## Running the notebooks
Put the three CSV files in `data/` (see `data/README.md`), then open the notebooks in Jupyter (install with `pip install -r requirements.txt`: pandas, numpy, matplotlib, statsmodels).


For the models, copy `.env.example` to `.env`, fill in the paths to `POSOCO_data.csv`, `weather_features_daily.csv` (built by the report), the OxCGRT file and (optionally) the monthly economic series, then run `02_models.ipynb` from the `notebooks/` folder. `ECON_DATA` is not used yet.
