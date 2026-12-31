# Dashboard data (Tableau Public)

Everything in this folder is a percentage or an index, so it can go into a public workbook. Rebuild with `py tools/build_dashboard_csvs.py` from the repository root.

## Setup

1. Install **Tableau Desktop Public Edition**. The "Free Edition" can't publish to Tableau Public.
2. Connect with *Text file* and open `forecast_weekly_2026.csv` first. Add each other CSV as its own data source (*Data > New Data Source*), without joining them.
3. Put `region_name` on Filters in one chart, show it as a single-value list, and set *Apply to Worksheets > All Using Related Data Sources*. If a data source isn't picked up, link its `region_name` in the *Data* menu, under the edit relationships option.

| File | Chart | Notes |
|---|---|---|
| `forecast_weekly_2026.csv` | 2026 forecast with intervals | Weekly means, 100 = that region's 2026 average. OLS + LSTM. `lo/hi80` and `lo/hi95` are the intervals |
| `model_error.csv` | Error by model | MAPE and bias (positive = over-forecast), 322 days of 2026. Sort `model` by `model_order` |
| `model_error_by_month.csv` | Error heatmap | Filter to one model. December has only 2 days, so leave it out |
| `demand_by_temperature.csv` | Demand against temperature | 1 degree C bins with at least 10 days, 2017 on, COVID months left out. India uses regional temperatures weighted by demand |
| `demand_by_month.csv` | Seasonal pattern | 100 = the 2018 to 2025 average. Sort `month_name` by `month` |
| `festival_effect.csv` | Festival dips | Festival day against the same weekday one and two weeks either side, averaged over `years` years |
| `growth_by_fiscal_year.csv` | Raw against weather-normalised growth | %. `weather_effect_pp` = raw minus normalised. `normalised_lo/hi` is the 95% interval; India has none |
| `heat_sensitivity_by_fiscal_year.csv` | Heat sensitivity by year | % extra demand per +1 cooling degree, with 95% interval. 2020-21 left out (lockdown) |
| `regions.csv` | Region order | Optional: `sort_order` for the region list |

**Years.** Growth and heat sensitivity use fiscal years (April to March). 2026-27 covers 1 April to 2 December only, and its growth is against the same dates in 2025.

**Forecast gap.** 13 to 26 April 2026 has no forecast because the weather archive is missing. Only full weeks are kept: 45 per region.

**Weekly intervals.** Quantiles of the weekly errors of the OLS model, 2022 to 2025 (208 weeks per region). OLS + LSTM has only 51 weeks of its own errors before 2026, too few for a 95% interval. In 2026 the 80% interval held 82% of weeks across the regions and 78% for India; the 95% interval held 97% and 100%. The same method tested on 2025, with 2022 to 2024 errors, held 72% and 91% across the regions, so the intervals can be too narrow in some years.

**What stays out.** Never load anything from `private/` (daily demand), `POSOCO_data.csv` or the `preds_*.csv` files into Tableau, and don't type actual demand totals into a caption: one total is enough to turn the index back into real demand. Credit Grid-India, Robbie Andrew's compilation and Open-Meteo on the dashboard.
