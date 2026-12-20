# India electricity demand forecasting

Work in progress. Goal: forecast daily electricity demand for India's regional grids using calendar effects, COVID-19 policy levels, economic indicators and weather.

## Status
- **Report:** `notebooks/00_report.ipynb` sets out the data, the design decisions made so far and the evidence for each (with outputs saved).
- Data exploration notebook: `notebooks/01_data_exploration.ipynb` (coverage, seasonality, weekly pattern, COVID periods, naive baselines).
- Next: baseline models, calendar/exogenous features, then economic drivers and temperature.

## Data
Raw data is not included. See [`data/README.md`](data/README.md) for sources, citations and download instructions. COVID lockdown date sources are collected in [`docs/lockdown_date_sources.md`](docs/lockdown_date_sources.md).

## Running the notebook
Put the three CSV files in `data/` (see `data/README.md`), then open the notebooks in Jupyter (install with `pip install -r requirements.txt`: pandas, numpy, matplotlib, statsmodels).
