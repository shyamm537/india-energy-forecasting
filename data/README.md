# Data

The raw data files are **not** stored in this repository. Download them into this folder.

## Daily electricity data: `POSOCO_data.csv`
- Compiled by Robbie Andrew, *Indian Energy and Emissions Data*: https://robbieandrew.github.io/india/ (files `POSOCO_data.csv` and `POSOCO_metadata.json`).
- Underlying source: the Daily Power Supply Position reports published by Grid-India (formerly POSOCO), Table A (regional), C (states) and G (generation by source).
- The page states no licence. Please cite both Robbie Andrew and Grid-India, and do not redistribute the file.

## COVID-19 policy levels: `OxCGRT_fullwithnotes_IND_v1.csv`
- Oxford COVID-19 Government Response Tracker, file `data/subnat_fullwithnotes/OxCGRT_fullwithnotes_IND_v1.csv` in https://github.com/OxCGRT/covid-policy-dataset (about 23 MB). Licence CC BY 4.0.
- Cite: Hale et al. (2021), "A global panel database of pandemic policies (Oxford COVID-19 Government Response Tracker)", Nature Human Behaviour.

## Monthly economic series: `India_monthly_data.csv`
- Same compilation by Robbie Andrew (`India_monthly_data.csv`, metadata in `India_monthly_metadata.json`), same no-licence caveat: cite and do not redistribute.
- Series used: Eight Core Industries index (Office of the Economic Advisor, Ministry of Commerce and Industry) and petroleum product consumption (Petroleum Planning & Analysis Cell, Ministry of Petroleum and Natural Gas).

## Hourly weather: `data/weather/<city>.csv`
- Source: Open-Meteo Historical Weather API (ERA5 reanalysis, Copernicus / ECMWF), CC BY 4.0, free for non-commercial use. Attribution: Open-Meteo.com.
- Variables: temperature (2 m), relative humidity (2 m), precipitation, cloud cover. Timestamps are in Indian Standard Time.
- Cities and weights: `config/cities.csv`.
- Download with `python scripts/fetch_weather.py` (standard library only). Try `--test` first: one city, one month.
