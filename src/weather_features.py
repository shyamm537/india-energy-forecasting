"""Regional daily weather features from per-city hourly files (same steps as report sections 8 and 9).

    from weather_features import build_weather_features
    F = build_weather_features("weather", "config/cities.csv")                     # ERA5 observed
    F = build_weather_features("weather_forecast_lead2", "config/cities.csv")      # 2-day-lead forecasts

Hourly city files have columns time, temperature_2m, relative_humidity_2m, precipitation, cloud_cover (Indian
time). Output columns look like NR_cdd_w, one row per day, written the same way as weather_features_daily.csv.
Base temperatures (cooling, heating) per region are the locked values from the report (section 8).
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASES = {"NR": (22, 19), "WR": (27, 27), "SR": (22, 22), "ER": (22, 20), "NER": (25, 15)}


def wet_bulb_stull(t, rh):
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def city_daily(path):
    """Hourly city file -> one row per complete day (partial days dropped)."""
    h = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    h["wet_bulb"] = wet_bulb_stull(h["temperature_2m"], h["relative_humidity_2m"].clip(5, 99))
    g = h.resample("D")
    d = pd.DataFrame({"t_mean": g["temperature_2m"].mean(), "t_max": g["temperature_2m"].max(),
                      "rh_mean": g["relative_humidity_2m"].mean(), "wb_mean": g["wet_bulb"].mean(),
                      "precip": g["precipitation"].sum(min_count=24),  # a day with a missing hour stays missing
                      "cloud_mean": g["cloud_cover"].mean()})
    return d[g["temperature_2m"].count() == 24]


def wmean(df, w):
    v, wv = df.values, w.reindex(df.columns).values
    ok = ~np.isnan(v)
    return pd.Series(np.nansum(v * wv, axis=1) / (ok * wv).sum(axis=1), index=df.index)


def wstd(df, w):
    m = wmean(df, w).values[:, None]
    v, wv = df.values, w.reindex(df.columns).values
    ok = ~np.isnan(v)
    return pd.Series(np.sqrt(np.nansum(wv * (v - m) ** 2, axis=1) / (ok * wv).sum(axis=1)), index=df.index)


def region_features(daily, cities, region, cool_base, heat_base):
    c = cities[cities.region == region].set_index("city")
    w = c.weight / c.weight.sum()
    col = lambda name: pd.DataFrame({k: daily[k][name] for k in c.index})
    T, TX, P = col("t_mean"), col("t_max"), col("precip")
    f = pd.DataFrame(index=T.index)
    f["t_mean_w"], f["t_max_w"], f["t_spread"] = wmean(T, w), wmean(TX, w), wstd(T, w)
    f["cdd_w"] = wmean((T - cool_base).clip(lower=0), w)
    f["hdd_w"] = wmean((heat_base - T).clip(lower=0), w)
    f["cdd_3d"] = f["cdd_w"].rolling(3, min_periods=3).mean()
    f["wb_w"], f["rh_w"] = wmean(col("wb_mean"), w), wmean(col("rh_mean"), w)
    f["precip_w"], f["rain_share"] = wmean(P, w), wmean((P >= 1).astype(float).where(P.notna()), w)
    f["cloud_w"] = wmean(col("cloud_mean"), w)
    return f


def build_weather_features(weather_dir, cities_csv, bases=BASES):
    cities = pd.read_csv(cities_csv)
    daily = {c: city_daily(Path(weather_dir) / f"{c}.csv") for c in cities.city}
    parts = {}
    for reg, (cb, hb) in bases.items():
        f = region_features(daily, cities, reg, cb, hb)
        for k in f.columns:
            parts[f"{reg}_{k}"] = f[k]
    out = pd.DataFrame(parts)
    out.index.name = "date"
    return out


if __name__ == "__main__":
    import sys
    wdir, cities, out = sys.argv[1], sys.argv[2], sys.argv[3]
    F = build_weather_features(wdir, cities)
    F.to_csv(out)
    print("wrote", out, F.shape, F.index.min().date(), "to", F.index.max().date())
