# India electricity demand forecasting

Forecasts daily electricity demand for India's five regional grids (NR, WR, SR, ER, NER) and the country total, and uses the forecast errors to study weather-normalised demand growth and heat sensitivity. Data: Grid-India daily power supply position reports (compiled by Robbie Andrew) and Open-Meteo weather.

## Results (2026 test year, next-day forecast)
| Model | Mean absolute percentage error |
|---|---|
| Naive (demand two days earlier) | 4.21% (same days as the models) |
| Regression (OLS: lags, calendar, festival flags, weather forecast) | 2.75% |
| OLS + LSTM on the OLS residuals | 2.65% |
| LSTM alone | 3.06% |

Summed over the five regions the all-India forecast has a 1.53% error. Details, checks and the analysis built on the forecast errors are in the notebooks below, starting with `notebooks/report.ipynb`.

## Notebooks (`notebooks/`)
| Notebook | Content |
|---|---|
| `report.ipynb` | Short report with the key results and plots |
| `01_report.ipynb` | Data and design report: data checks, COVID policy levels, economic drivers, weather design, the models |
| `eda.ipynb`, `eda_weekly.ipynb` | Exploratory data analysis (daily, weekly) |
| `02_models.ipynb` | Models, version 1 (day-ahead regression) |
| `03_models_v2.ipynb`, `analysis_v2.ipynb` | Daily regression with forecast weather and festival flags; the Table 5 horizons (daily, weekly, monthly, yearly); forecast-weather checks |
| `04_lstm.ipynb`, `checks_lstm.ipynb` | LSTM on the regression residuals, tuning and tests |
| `residuals.ipynb` | Residual analysis: bootstrap, bias, regression assumptions, prediction intervals, MAE, missing holidays, weather and storm features |
| `weather_normalised_growth.ipynb` | Demand growth with weather removed |
| `heat_sensitivity.ipynb` | Extra demand per cooling degree by year |

The saved notebooks hide outputs that would show actual daily Grid-India values (the data has no stated licence for redistribution); `tools/make_public_notebooks.py` makes these copies from the working notebooks. Code is in `src/`; `tools/` has the helper scripts, including `tools/build_dashboard_csvs.py` for the Tableau data in `dashboard/`.

## Data
Raw data is not included. See [`data/README.md`](data/README.md) for sources, citations and download instructions. COVID lockdown date sources are collected in [`docs/lockdown_date_sources.md`](docs/lockdown_date_sources.md).

## Running the notebooks
Install with `pip install -r requirements.txt`, copy `.env.example` to `.env` and fill in the paths. Most notebooks are run from the `notebooks/` folder and read the data and generated files (`POSOCO_data.csv`, `weather_features_daily.csv`, `residuals_v2.csv`, the OxCGRT file, the monthly series) from the repository root, one level above `notebooks/`; these files are not committed. Cells that print actual daily values are hidden in the saved copies, and rerunning a notebook shows them again on your machine. `04_lstm.ipynb` needs PyTorch and Optuna in addition to `requirements.txt`.
