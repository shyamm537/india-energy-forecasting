"""Experiment: do day-of festival flags improve the v2 daily OLS? (daily_v2.py and evaluate.py untouched)

One 0/1 column per festival (Diwali, Dussehra, Holi, Pongal, Baisakhi), equal to 1 on the festival day. All regions get the
same flags, and the per-region OLS learns a separate effect for each region. The dates are known years ahead, so the flags
respect the deadline. They start in 2018, the first training year, so that the first fits already see one of each festival.

Outcome: the final model uses four festivals (no Baisakhi) with a flag for the day and one for the day after (festivals.py, which
also describes the dates). The day after was added once the first results showed large misses there.

Run from the energy-demand folder:  py src/festival_test.py
"""
import pandas as pd

import daily_v2 as d2
import evaluate as ev
import refit_test as rt
from festivals import add_flags, festival_dates, model_dates
from load import REGIONS

FESTIVALS = ["diwali", "dussehra", "holi", "pongal", "baisakhi"]


def run(df, flags=()):
    """Back-test of the final daily model with extra columns `flags`, refitted every REFIT_DAYS days."""
    X = d2.features(df, gap=2, weather=rt.WEATHER + list(flags))
    return rt.backtest_refit(df, X, d2.REFIT_DAYS)


def on_days(res, days):
    return res[res.index.get_level_values("date").isin(days)]


def bias(res):
    """Mean of (actual - forecast) / actual in %, by region: negative = demand was below the forecast."""
    return (100 * (res["actual"] - res["forecast"]) / res["actual"]).groupby(level="region").mean().reindex(REGIONS)


def main():
    dates = festival_dates()
    df = add_flags(rt.load_data(), dates)
    all_days = pd.DatetimeIndex(sorted(set().union(*dates.values())))

    runs = {"no flags": run(df), "all five flags": run(df, FESTIVALS)}
    runs |= {f"{f} only": run(df, [f]) for f in FESTIVALS}
    four = [f for f in FESTIVALS if f != "baisakhi"]
    runs["four, no baisakhi"] = run(df, four)
    runs["four, day and day after"] = run(add_flags(df, model_dates()), list(model_dates()))
    runs["all five, drikpanchang dates"] = run(add_flags(df, festival_dates("drikpanchang_date")), FESTIVALS)
    base, full = runs["no flags"], runs["all five flags"]

    print("MAPE (%) by period, mean of regions")
    print(pd.DataFrame({n: rt.period_mapes(r) for n, r in runs.items()}).T.round(3).to_string())
    print("\nMAPE (%) by region")
    print(pd.DataFrame({n: rt.region_mapes(r) for n, r in runs.items()}).T.round(3).to_string())

    print("\nPaired block bootstrap: error without flags minus error with them (positive = flags are better)")
    rows = {n: ev.paired_diff(base, r) for n, r in runs.items() if n != "no flags"}
    print(pd.DataFrame(rows, index=["gap", "low", "high", "share_flags_better"]).T.to_string())

    print("\nFestival days only: MAPE (%) without and with all five flags, and the mean miss without flags by region (%)")
    rows = {}
    for f, when in {**dates, "all festival days": all_days}.items():
        b, w = on_days(base, when), on_days(full, when)
        rows[f] = {"days": b.dropna().index.get_level_values("date").nunique(), "without": rt.region_mapes(b).mean(),
                   "with": rt.region_mapes(w).mean(), **bias(b).to_dict()}
    print(pd.DataFrame(rows).T.round(2).to_string())

    print("\nAll other days: MAPE (%) without and with flags")
    other = base.index.get_level_values("date").unique().difference(all_days)
    print(round(rt.region_mapes(on_days(base, other)).mean(), 3), round(rt.region_mapes(on_days(full, other)).mean(), 3))

    print("\nMean miss without flags around each festival (%, mean of regions, days from the festival)")
    print(pd.DataFrame({f: {k: bias(on_days(base, when + pd.Timedelta(days=k))).mean() for k in range(-2, 5)}
                        for f, when in dates.items()}).T.round(2).to_string())


if __name__ == "__main__":
    main()
