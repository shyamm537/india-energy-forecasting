"""Festival flags for the daily model: 1 on the day of Diwali, Dussehra, Holi and Pongal, and separate flags for the day after.

Dates: config/festivals.csv. `date` is the Government of India list (DoPT holiday memorandum, Delhi offices), used here;
`drikpanchang_date` is the drikpanchang.com calendar, used as a check. The dates are published well before the deadline. All
regions get the same flags, and the per-region OLS learns a separate effect for each region. Baisakhi is in the date table but
not in the model, because its flag did not lower the error (festival_test.py).

    df = add_flags(df, model_dates())
    make_daily(gap=2, weather=WEATHER + O2 + FLAGS)
"""
import os

import pandas as pd

DATES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "festivals.csv")
MODEL_FESTIVALS = ["diwali", "dussehra", "holi", "pongal"]
FLAGS = MODEL_FESTIVALS + [f"{f}_after" for f in MODEL_FESTIVALS]


def festival_dates(column="date"):
    """{festival: dates}, from the government list (column="date") or drikpanchang.com (column="drikpanchang_date")."""
    t = pd.read_csv(DATES_CSV, parse_dates=["date", "drikpanchang_date"])
    return {f: pd.DatetimeIndex(g[column]) for f, g in t.groupby("festival", sort=False)}


def model_dates(column="date"):
    """{flag: dates} for the flags in the final model (FLAGS): the festival day and the day after."""
    dates = festival_dates(column)
    day = {f: dates[f] for f in MODEL_FESTIVALS}
    return day | {f"{f}_after": when + pd.Timedelta(days=1) for f, when in day.items()}


def add_flags(df, dates):
    """Copy of df with one 0/1 column per entry of `dates`."""
    days = df.index.get_level_values("date")
    for f, when in dates.items():
        if days.max().year > when.max().year:
            raise ValueError(f"{f}: no date for {days.max().year}; add it to config/festivals.csv")
    out = df.copy()
    for f, when in dates.items():
        out[f] = days.isin(when).astype(float)
    return out
