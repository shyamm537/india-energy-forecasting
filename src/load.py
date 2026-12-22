"""Load the raw files and merge them into one feature table (one row per region and day).

Paths come from .env (see .env.example): ENERGY_DATA (POSOCO_data.csv, daily demand), WEATHER_DATA
(weather_features_daily.csv), COVID_DATA (OxCGRT India file), ECON_DATA (monthly series, not used yet).

No model logic lives here. Usage:
    from load import build_features
    df = build_features()          # index: (region, date)
"""
import os

import pandas as pd

REGIONS = ["NR", "WR", "SR", "ER", "NER"]

# OxCGRT state name -> POSOCO EnergyMet column, same mapping as report section 6.
REGION_STATES = {
    "NR": {"Punjab": "Punjab", "Haryana": "Haryana", "Rajasthan": "Rajasthan", "Delhi": "Delhi",
           "Uttar Pradesh": "UP", "Uttarakhand": "Uttarakhand", "Himachal Pradesh": "HP",
           "Jammu and Kashmir": "J&K(UT) & Ladakh(UT)", "Ladakh": "J&K(UT) & Ladakh(UT)",
           "Chandigarh": "Chandigarh"},
    "WR": {"Chhattisgarh": "Chhattisgarh", "Gujarat": "Gujarat", "Madhya Pradesh": "MP",
           "Maharashtra": "Maharashtra", "Goa": "Goa"},
    "SR": {"Andhra Pradesh": "Andhra Pradesh", "Karnataka": "Karnataka", "Kerala": "Kerala",
           "Tamil Nadu": "Tamil Nadu", "Puducherry": "Puducherry", "Telangana": "Telangana"},
    "ER": {"Bihar": "Bihar", "Jharkhand": "Jharkhand", "Odisha": "Odisha", "West Bengal": "West Bengal",
           "Sikkim": "Sikkim"},
    "NER": {n: n for n in ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
                           "Tripura"]},
}
SHARED = {"J&K(UT) & Ladakh(UT)": 2}  # J&K and Ladakh share one demand column, so split its weight


def get_paths():
    """Read file paths from .env (falls back to real environment variables)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    keys = ["ENERGY_DATA", "WEATHER_DATA", "COVID_DATA", "ECON_DATA"]
    paths = {k: os.environ.get(k, "") for k in keys}
    for k in ["ENERGY_DATA", "WEATHER_DATA", "COVID_DATA"]:
        if not paths[k] or not os.path.exists(paths[k]):
            raise FileNotFoundError(f"{k} is not set or the file does not exist: {paths[k]!r}")
    return paths


def load_energy(path):
    """All EnergyMet columns (MU per day), indexed by date. Zeros are late starts / early ends, so -> NaN."""
    raw = pd.read_csv(path)
    raw.index = pd.to_datetime(raw.pop("yyyymmdd").astype(str), format="%Y%m%d")
    raw.index.name = "date"
    raw = raw.apply(pd.to_numeric, errors="coerce")
    em = raw[[c for c in raw.columns if c.endswith(": EnergyMet")]]
    em.columns = [c.replace(": EnergyMet", "") for c in em.columns]
    return em.mask(em <= 0)


def load_weather(path):
    """Daily weather features, columns like NR_t_mean_w. Index = date."""
    w = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return w


def load_covid_levels(path, energy):
    """Regional stay-at-home (C6) and workplace-closing (C2) levels, 0-3.

    Weighted average of the states' OxCGRT levels; weights = each state's mean daily energy in the
    previous calendar month (known on any forecast day). Level is 0 outside 2020-01-01..2022-12-31.
    """
    ox = pd.read_csv(path, usecols=["RegionName", "Jurisdiction", "Date",
                                    "C6M_Stay at home requirements", "C2M_Workplace closing"])
    ox["date"] = pd.to_datetime(ox["Date"].astype(str), format="%Y%m%d")
    ox = ox.rename(columns={"C6M_Stay at home requirements": "C6", "C2M_Workplace closing": "C2"})
    st = ox[ox.Jurisdiction == "STATE_TOTAL"]
    month_mean = energy.resample("MS").mean()
    out = {}
    for var in ("C6", "C2"):
        wide = st.pivot_table(index="date", columns="RegionName", values=var, aggfunc="first").astype(float)
        for reg, mapping in REGION_STATES.items():
            W = pd.DataFrame({s: month_mean[col].shift(1) / SHARED.get(col, 1) for s, col in mapping.items()})
            W = W.reindex(wide.index.to_period("M").to_timestamp()).set_axis(wide.index)
            out[f"{reg}_{var}"] = (wide[W.columns] * W).sum(axis=1) / W.sum(axis=1)
    lv = pd.DataFrame(out)
    full = pd.date_range(energy.index.min(), energy.index.max(), freq="D")
    return lv.reindex(full).fillna(0.0).rename_axis("date")


def build_features(start="2016-01-01", weather_path=None):
    """Long table indexed by (region, date) with energy, calendar, COVID level and weather features.

    Columns: energy (MU), dow (0=Mon), doy, covid_c6, covid_c2, then the 11 weather features
    (t_mean_w ... cloud_w) for the region. `weather_path` overrides WEATHER_DATA (e.g. a forecast-based file). Weather columns are same-day observed values, so a live
    day-ahead forecast would need weather *forecasts* in their place.
    """
    p = get_paths()
    energy = load_energy(p["ENERGY_DATA"])
    weather = load_weather(weather_path or p["WEATHER_DATA"])
    covid = load_covid_levels(p["COVID_DATA"], energy)

    days = pd.date_range(start, energy.index.max(), freq="D")  # explicit daily grid: gaps stay NaN
    frames = []
    for reg in REGIONS:
        df = pd.DataFrame(index=days)
        df.index.name = "date"
        df["energy"] = energy[reg].reindex(days)
        df["dow"] = days.dayofweek
        df["doy"] = days.dayofyear
        df["covid_c6"] = covid[f"{reg}_C6"].reindex(days).fillna(0.0)
        df["covid_c2"] = covid[f"{reg}_C2"].reindex(days).fillna(0.0)
        wcols = [c for c in weather.columns if c.startswith(reg + "_")]
        w = weather[wcols].rename(columns=lambda c: c[len(reg) + 1:])
        df = df.join(w)
        df.insert(0, "region", reg)
        frames.append(df.reset_index())
    return pd.concat(frames).set_index(["region", "date"]).sort_index()


if __name__ == "__main__":
    f = build_features()
    print(f.shape)
    print(f.groupby("region").energy.agg(["count", "min", "max"]))
    print("missing energy days since 2017:",
          f.xs("NR", level="region").loc["2017":, "energy"].isna().sum())
