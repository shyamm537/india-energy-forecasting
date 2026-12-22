"""Rolling-origin, day-ahead back-test harness. No model logic lives here.

A model is any function  fit_predict(train, test) -> pd.Series  where
  train : feature table (index = region, date) for all dates BEFORE the test block, energy known
  test  : feature table for the test block (up to `step` days). Its `energy` column is included so
          lag features can be built, but a day-ahead model may only use energy from dates BEFORE
          the day it predicts (yesterday or earlier). Same-day weather/covid/calendar columns are fine.
  returns the forecast of energy (MU) with the same (region, date) index as `test`.

Usage:
    from evaluate import evaluate, check_no_leak, yesterday
    res = evaluate(yesterday)            # per-region MAPE for several periods
    check_no_leak(yesterday)             # raises if the model peeks at same-day energy
"""
import numpy as np
import pandas as pd

from load import REGIONS, build_features

PERIODS = {
    "all": ("2018-01-01", None),
    "pre_covid": ("2018-01-01", "2020-02-29"),
    "covid": ("2020-03-01", "2021-12-31"),
    "post_covid": ("2022-01-01", None),
    "recent": ("2022-07-01", "2025-12-31"),  # the window used for the baselines in the report
}


def yesterday(train, test):
    """Benchmark: tomorrow = today. Uses train + test energy, shifted by one day within each region."""
    full = pd.concat([train, test])["energy"]
    lagged = full.groupby(level="region").shift(1)
    return lagged.loc[test.index]


def backtest(fit_predict, df=None, start="2018-01-01", step=30, cache=None, budget=None):
    """Return a frame with columns actual, forecast over (region, date), from `start` onwards.

    cache: path of a pickle that stores finished blocks, so a long run can be resumed after an interruption.
    budget: stop after this many seconds (the cache keeps what is done; call again to continue); returns None
    until every block is finished."""
    import os, pickle, time
    df = build_features() if df is None else df
    dates = df.index.get_level_values("date")
    block_starts = pd.date_range(start, dates.max(), freq=f"{step}D")
    done = pickle.load(open(cache, "rb")) if cache and os.path.exists(cache) else {}
    t0 = time.time()
    out = []
    for b in block_starts:
        if b in done:
            out.append(done[b])
            continue
        if budget is not None and time.time() - t0 > budget:
            return None
        in_train = dates < b
        in_test = (dates >= b) & (dates < b + pd.Timedelta(days=step))
        train, test = df[in_train], df[in_test]
        if test.empty:
            continue
        pred = fit_predict(train, test).reindex(test.index)
        block = pd.DataFrame({"actual": test["energy"], "forecast": pred})
        out.append(block)
        if cache:
            done[b] = block
            pickle.dump(done, open(cache, "wb"))
    return pd.concat(out)


def mape(res):
    """Mean absolute percentage error, in %, over rows where both actual and forecast exist."""
    r = res.dropna()
    return float((100 * (r.forecast - r.actual).abs() / r.actual).mean())


def evaluate(fit_predict, df=None, start="2018-01-01", step=30, cache=None, budget=None):
    """MAPE (%) per region (rows) and period (columns), plus the number of missing forecasts.
    With cache and budget (see backtest) it returns None until the run has finished."""
    res = backtest(fit_predict, df, start, step, cache, budget)
    if res is None:
        return None
    dates = res.index.get_level_values("date")
    table = {}
    for name, (a, b) in PERIODS.items():
        m = dates >= a
        if b is not None:
            m &= dates <= b
        sub = res[m]
        table[name] = {reg: mape(sub.xs(reg, level="region")) for reg in REGIONS}
    out = pd.DataFrame(table)
    out.loc["mean_of_regions"] = out.mean()
    out["n_missing_forecasts"] = pd.Series(
        {reg: int(res.xs(reg, level="region").forecast.isna().sum()) for reg in REGIONS})
    return out.round(2)


def paired_diff(res_a, res_b, block=30, n_boot=2000, seed=0):
    """Is model B really better than model A, or is the gap noise?

    res_a, res_b: outputs of backtest(). For every region-day take the absolute % error of each model,
    average over regions per day, and look at the daily gap (A minus B; positive = B better). The 95%
    interval is a block bootstrap (30-day blocks, since errors on nearby days are correlated).
    Returns (mean gap in MAPE points, low, high, share of bootstrap draws where B is better).
    """
    def ape(r):
        return (100 * (r.forecast - r.actual).abs() / r.actual).unstack("region").mean(axis=1)
    d = (ape(res_a) - ape(res_b)).dropna().values
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(d) / block))
    starts = np.arange(0, len(d) - block + 1)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(starts, nb)
        means[i] = np.concatenate([d[s:s + block] for s in idx])[:len(d)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3), round(float((means > 0).mean()), 3)


def check_no_leak(fit_predict, df=None, probe="2023-06-15", step=30, gap=1):
    """Leakage test: change energy on one day to a huge value; forecasts for that day and the next gap-1 days
    must not move (gap=1: day-ahead with yesterday known; gap=2: demand known only through D-2)."""
    df = build_features() if df is None else df
    d = pd.Timestamp(probe)
    b = d - pd.Timedelta(days=5)
    dates = df.index.get_level_values("date")
    train = df[dates < b]
    test = df[(dates >= b) & (dates < b + pd.Timedelta(days=step))]
    base = fit_predict(train, test)
    test2 = test.copy()
    test2.loc[test2.index.get_level_values("date") == d, "energy"] = 1e9
    changed = fit_predict(train, test2)
    upto = base.index.get_level_values("date") <= d + pd.Timedelta(days=gap - 1)
    diff = (base[upto] - changed[upto]).abs().max()
    if pd.notna(diff) and diff > 1e-6:
        raise AssertionError(f"Leak: forecasts for dates <= {(d + pd.Timedelta(days=gap - 1)).date()} changed by up to {diff:.3g} "
                             "when that day's energy was altered.")
    print("no leak detected")


if __name__ == "__main__":
    check_no_leak(yesterday)
    print(evaluate(yesterday))
