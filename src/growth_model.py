"""Weather-normalised demand: a descriptive (not predictive) regression per region.

log(daily energy) = fiscal-year level + month-of-year + day-of-week + weather terms + holiday / festival / storm flags
Weather-normalised demand = actual demand with the fitted weather effect replaced by what that day of the year
sees on average (a smooth climatology), so year-to-year differences in heat, humidity and rain drop out.
Same-day observed information is used on purpose: the model describes the past, it does not forecast.
"""
import numpy as np
import pandas as pd

REGIONS = ["NR", "WR", "SR", "ER", "NER"]
LOCKDOWN = ("2020-03-15", "2020-12-31")          # excluded when estimating the weather response

# Storm events checked against IMD / MoES documents (landfall date, region). Effect window: day 0 to +3.
STORMS = [("2019-05-03", "ER"), ("2020-05-20", "ER"), ("2020-06-03", "WR"), ("2021-05-17", "WR"), ("2021-05-26", "ER"),
          ("2022-05-11", "SR"), ("2022-12-09", "SR"), ("2023-06-15", "WR"), ("2023-12-05", "SR"), ("2024-05-26", "NER"),
          ("2025-10-28", "SR")]

WEATHER_SETS = {
    "base": ["cdd", "hdd", "rh", "precip", "cloud"],
    "plus_cdd2": ["cdd", "hdd", "rh", "precip", "cloud", "cdd2"],
    "plus_cdd2_wb": ["cdd", "hdd", "rh", "precip", "cloud", "cdd2", "wb"],
    "heat_only": ["cdd", "hdd", "cdd2"],
    "plus_hinge": ["cdd", "hdd", "rh", "precip", "cloud", "cdd2", "hot28"],
}
FLAG_SETS = {"none": [], "festivals": ["festival"], "festivals+holidays": ["festival", "holiday"],
             "all": ["festival", "holiday", "regional", "storm", "rain"]}


def load_demand(posoco_csv):
    d = pd.read_csv(posoco_csv)
    d["date"] = pd.to_datetime(d.yyyymmdd.astype(str), format="%Y%m%d")
    return d.set_index("date")[[f"{r}: EnergyMet" for r in REGIONS]].rename(columns=lambda c: c.split(":")[0])


def fiscal_year(dates):
    """Fiscal year label = the year it starts in, so 2024 means April 2024 to March 2025."""
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= 4, d.year, d.year - 1)


def weather_frame(wx, region):
    w = pd.DataFrame(index=wx.index)
    g = lambda s: wx[f"{region}_{s}"]
    w["cdd"], w["hdd"], w["rh"], w["precip"], w["cloud"], w["wb"] = g("cdd_w"), g("hdd_w"), g("rh_w"), g("precip_w"), g("cloud_w"), g("wb_w")
    w["cdd2"] = w.cdd ** 2 / 10          # scaled so coefficients are of similar size
    w["t_mean"] = g("t_mean_w")
    w["hot28"] = (w.t_mean - 28).clip(lower=0)       # extra heat above 28 C, region-weighted mean temperature
    return w


def flag_frame(index, region, festivals, regional, hol_fixed, storms=STORMS, precip=None):
    f = pd.DataFrame(index=index)
    # festival flags: day, day after, and the eve (the eve flag is the new one)
    for name, g in festivals.groupby("festival"):
        if name == "baisakhi": continue
        days = set(g.date)
        f[name] = index.isin(days).astype(int)
        f[name + "_after"] = index.isin({d + pd.Timedelta(days=1) for d in days}).astype(int)
        f[name + "_eve"] = index.isin({d - pd.Timedelta(days=1) for d in days}).astype(int)
    f = f.add_prefix("festival:")
    # fixed national holidays
    for name, dates in hol_fixed.items():
        s = set(dates)
        f["holiday:" + name] = index.isin(s).astype(int)
        if name in ("republic_day", "may_day"): f["holiday:" + name + "_after"] = index.isin({d + pd.Timedelta(days=1) for d in s}).astype(int)
    # regional festivals observed mainly in this region
    own = {"ER": ["durga_puja_days"], "WR": ["ganesh_chaturthi"], "NR": ["raksha_bandhan"], "NER": ["bahag_bihu"]}.get(region, [])
    for name in own:
        days = set(regional[regional.festival == name].date)
        f["regional:" + name] = index.isin(days).astype(int)
        if name == "durga_puja_days":
            firsts = {min(d for d in days if d.year == y) for y in sorted({d.year for d in days})}
            f["regional:" + name + "_eve"] = index.isin({d - pd.Timedelta(days=1) for d in firsts}).astype(int)
    # storms: day 0 to +3 after the checked landfall in this region
    st = set()
    for d, r in storms:
        if r == region: st |= {pd.Timestamp(d) + pd.Timedelta(days=k) for k in range(4)}
    f["storm"] = index.isin(st).astype(int)
    # heavy rain: top 1% regional precipitation day and the next day
    if precip is not None:
        thr = precip.quantile(0.99); wet = precip.index[precip >= thr]
        f["rain:heavy"] = index.isin(set(wet) | {d + pd.Timedelta(days=1) for d in wet}).astype(int)
    return f


def select_flags(f, groups):
    keep = []
    for c in f.columns:
        k = c.split(":")[0]
        if (k == "festival" and "festival" in groups) or (k == "holiday" and "holiday" in groups) or \
           (k == "regional" and "regional" in groups) or (c == "storm" and "storm" in groups) or (k == "rain" and "rain" in groups):
            keep.append(c)
    return f[keep]


def design(region, demand, wx, festivals, regional, hol_fixed, weather_set="plus_cdd2", flag_set="all", start="2017-04-01"):
    idx = demand.index[(demand.index >= start)]
    w = weather_frame(wx, region).reindex(idx)
    X = pd.DataFrame(index=idx)
    for c in WEATHER_SETS[weather_set]: X[c] = w[c]
    fl = select_flags(flag_frame(idx, region, festivals, regional, hol_fixed, precip=w.precip), FLAG_SETS[flag_set])
    X = X.join(fl)
    dow = pd.get_dummies(idx.dayofweek, prefix="dow", drop_first=True).astype(float); dow.index = idx
    mon = pd.get_dummies(idx.month, prefix="month", drop_first=True).astype(float); mon.index = idx
    fy = pd.get_dummies(fiscal_year(idx), prefix="fy").astype(float); fy.index = idx
    X = pd.concat([X.astype(float), dow, mon, fy], axis=1)
    y = np.log(demand.loc[idx, region])
    return X, y, w


def fit(X, y, exclude=LOCKDOWN):
    """OLS by least squares on all non-lockdown days. Columns with no variation in the sample are dropped."""
    ok = y.notna() & X.notna().all(axis=1) & ~((X.index >= exclude[0]) & (X.index <= exclude[1]))
    Xv = X[ok]
    keep = [c for c in X.columns if Xv[c].std() > 0 or (c.startswith("fy_") and Xv[c].sum() > 0)]
    beta, *_ = np.linalg.lstsq(Xv[keep].values, y[ok].values, rcond=None)
    return pd.Series(beta, index=keep), ok


def climatology(w, cols, years_window=7):
    """Average value of each weather column for the same day of the year across all years, smoothed over +-7 days."""
    doy = w.index.dayofyear.where(w.index.dayofyear <= 365, 365)
    base = w[cols].groupby(doy).mean()
    ext = pd.concat([base.iloc[-years_window:], base, base.iloc[:years_window]])
    sm = ext.rolling(2 * years_window + 1, center=True).mean().iloc[years_window:-years_window]
    sm.index = base.index
    return pd.DataFrame(sm.loc[doy].values, index=w.index, columns=cols)


def normalise(demand_r, w, beta, weather_cols):
    """Weather-normalised demand: actual * exp(-sum beta_k (x_k - clim_k))."""
    cols = [c for c in weather_cols if c in beta.index]
    clim = climatology(w, cols)
    adj = sum(beta[c] * (w[c] - clim[c]) for c in cols)
    return demand_r * np.exp(-adj), adj


def fy_table(series, last_date):
    """Total per fiscal year; a partial last year is compared with the same dates of the year before."""
    fy = pd.Series(fiscal_year(series.index), index=series.index)
    out = series.groupby(fy).sum(min_count=1)
    return out
