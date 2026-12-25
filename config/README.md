# City selection for weather features

`cities.csv` lists the cities used to build one weather series per region (NR, WR, SR, ER, NER).

- **Coordinates and population:** Open-Meteo geocoding API (GeoNames data, CC BY 4.0), retrieved 17 Dec 2026.
- **Selection:** the highest-energy states of each region, and the main load centre(s) of each. Larger states get more cities (Maharashtra three, Uttar Pradesh two). Mountain, island and very small states are left out.
- **Weights:** each state's share of its region's energy (mean daily `EnergyMet`, 2023 onward, from the Grid-India series), split equally among that state's cities, then rescaled to sum to 1 within each region.
- Weights are a first draft and meant to be reviewed.

# Festival dates

`festivals.csv` lists the dates of Diwali, Dussehra, Holi, Pongal and Baisakhi for 2018-2026 (central government holiday list, checked against drikpanchang.com). The daily model uses the first four, each on the day and the day after (`src/festivals.py`). Dates for 2027 must be added before 2027 data is used.
