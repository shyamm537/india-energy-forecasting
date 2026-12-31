"""Holiday flags beyond the festival flags in festivals.py: fixed-date national holidays and Good Friday.

Fixed dates are exact. Good Friday is computed from Easter (Western, Gregorian) with the anonymous Gregorian algorithm.
Regional and lunar holidays (Eid, Onam, Durga Puja, Chhath, Bihu, Ganesh Chaturthi, Raksha Bandhan) need a dated
list from an official source and are NOT here yet.
"""
import datetime as dt
import pandas as pd

FIXED = {"republic_day": (1, 26), "may_day": (5, 1), "independence_day": (8, 15), "gandhi_jayanti": (10, 2),
         "ambedkar_jayanti": (4, 14), "christmas": (12, 25)}


def easter(year):
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def holiday_dates(years):
    """dict name -> list of Timestamps."""
    out = {k: [pd.Timestamp(y, m, d) for y in years] for k, (m, d) in FIXED.items()}
    out["good_friday"] = [pd.Timestamp(easter(y)) - pd.Timedelta(days=2) for y in years]
    return out


def add_holiday_flags(df, names=None, after=True):
    """df has a datetime 'date' column. Adds <name> (the day) and, with after=True, <name>_after (day after) 0/1 columns."""
    years = sorted(df.date.dt.year.unique())
    hd = holiday_dates(range(years[0] - 1, years[-1] + 2))
    out = df.copy()
    for k, v in hd.items():
        if names and k not in names:
            continue
        s = set(v)
        out[k] = out.date.isin(s).astype(int)
        if after:
            out[k + "_after"] = out.date.isin({x + pd.Timedelta(days=1) for x in s}).astype(int)
    return out
