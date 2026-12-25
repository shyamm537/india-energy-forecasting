"""Experiment: how often should the v2 daily OLS be refitted? (daily_v2.py and evaluate.py untouched)

evaluate.backtest rebuilds every feature at each refit, which is slow for short intervals. The features of day D use only
demand up to D-2, so they do not depend on when the model is refitted. Here they are built once and only the OLS is
refitted. main() checks that this gives the same weekly forecasts as evaluate.backtest.

Run from the energy-demand folder:  py src/refit_test.py
"""
import numpy as np
import pandas as pd

import daily_v2 as d2
import evaluate as ev
from load import REGIONS, build_features

START = "2019-01-01"
INTERVALS = [1, 7, 15, 30, 60, 90, 180, 365]
WEATHER = d2.WEATHER + [f"o2_{f}" for f in d2.WEATHER]


def load_data():
    """Feature table of the final model: forecast weather for day D plus observed weather of D-2."""
    fc = build_features(weather_path="weather_features_forecast_lead2.csv")
    return d2.add_lagged_weather(fc, build_features(), 2)


def backtest_refit(df, X, step, start=START, offset=0, embargo=1):
    """Same output as evaluate.backtest for the no-AR model, refitted every `step` days.

    offset: days by which the refit dates are moved earlier; the scored days stay the same.
    embargo: number of newest training days to leave out (1 = drop D-1, whose demand is unknown at the deadline, as in
    daily_v2.make_daily; 0 = train on every day before the block)."""
    start = pd.Timestamp(start)
    out = []
    for reg in REGIONS:
        Xr, energy = X.xs(reg, level="region"), df["energy"].xs(reg, level="region")
        y, has_x = np.log(energy), Xr.notna().all(axis=1)
        pred = pd.Series(np.nan, index=Xr.index)
        for b in pd.date_range(start - pd.Timedelta(days=offset), Xr.index.max(), freq=f"{step}D"):
            tr = has_x & y.notna() & (Xr.index < b - pd.Timedelta(days=embargo))
            te = has_x & (Xr.index >= b) & (Xr.index < b + pd.Timedelta(days=step))
            if tr.sum() < 300 or not te.any():
                continue
            pred[te] = np.exp(d2._predict(Xr[te], *d2._fit(Xr[tr], y[tr], 0.0)))
        res = pd.DataFrame({"actual": energy, "forecast": pred}).loc[start:]
        out.append(pd.concat({reg: res}, names=["region", "date"]))
    return pd.concat(out)


def region_mapes(res):
    return pd.Series({reg: ev.mape(res.xs(reg, level="region")) for reg in REGIONS})


def period_mapes(res):
    """Mean-of-regions MAPE for each period in evaluate.PERIODS."""
    dates = res.index.get_level_values("date")
    return pd.Series({name: region_mapes(res[(dates >= a) & (dates <= (b or dates.max()))]).mean()
                      for name, (a, b) in ev.PERIODS.items()})


def paired_table(runs, base):
    """Error of each interval minus the error at `base` days, with a paired block bootstrap (positive = base is better)."""
    rows = {s: ev.paired_diff(r, runs[base]) for s, r in runs.items() if s != base}
    return pd.DataFrame(rows, index=["gap", "low", "high", f"share_{base}_better"]).T.rename_axis("refit every (days)")


def main():
    df = load_data()
    X = d2.features(df, gap=2, weather=WEATHER)
    runs = {s: backtest_refit(df, X, s) for s in INTERVALS}
    base = d2.REFIT_DAYS

    harness = ev.backtest(d2.make_daily(gap=2, weather=WEATHER), df, START, base).sort_index()["forecast"]
    fast = runs[base].sort_index()["forecast"]
    print(f"check against evaluate.backtest, {base} days: largest relative difference {(harness / fast - 1).abs().max():.1e}, "
          f"same days: {harness.isna().equals(fast.isna())}")
    print("scored region-days per interval:", {s: len(r.dropna()) for s, r in runs.items()})

    print("\nMAPE (%) by period, mean of regions")
    print(pd.DataFrame({s: period_mapes(r) for s, r in runs.items()}).T.round(3).to_string())
    print("\nMAPE (%) by region")
    print(pd.DataFrame({s: region_mapes(r) for s, r in runs.items()}).T.round(3).to_string())
    print(f"\nPaired block bootstrap: this interval's error minus the {base}-day error (positive = {base} days is better)")
    print(paired_table(runs, base).to_string())

    print("\nSame interval, refit dates moved earlier (up to 6 offsets): spread of the mean MAPE")
    for s in INTERVALS[1:]:
        m = [region_mapes(backtest_refit(df, X, s, offset=o)).mean() for o in sorted({round(k * s / 6) for k in range(6)})]
        print(f"  {s:>3} days: min {min(m):.3f}  mean {np.mean(m):.3f}  max {max(m):.3f}")

    print("\nTraining also on D-1 (its demand is unknown at the deadline)")
    for s in [1, 7, 30]:
        print(f"  {s:>3} days: {region_mapes(backtest_refit(df, X, s, embargo=0)).mean():.3f}")


if __name__ == "__main__":
    main()
