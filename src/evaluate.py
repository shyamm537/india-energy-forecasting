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
import hashlib
import os
import pickle
import sys
import time
import types

import numpy as np
import pandas as pd

from load import REGIONS, build_features

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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


def _is_project_code(fn):
    """True for functions written in this project or a notebook, False for library functions (pandas, numpy, ...)."""
    path = getattr(sys.modules.get(fn.__module__), "__file__", None)
    return path is None or (os.path.abspath(path).startswith(PROJECT_ROOT) and "site-packages" not in path)


def _names(code):
    """Every global and attribute name a code object uses, including the functions defined inside it."""
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _names(c)
    return names


def _hash_into(h, obj, seen):
    """Add obj to the hash h. For a function that means its code, its settings and the project functions it calls."""
    if isinstance(obj, types.FunctionType):
        h.update(f"function {obj.__module__}.{obj.__qualname__}".encode())
        if id(obj) in seen or not _is_project_code(obj):
            return
        seen.add(id(obj))
        cells = [c.cell_contents for c in obj.__closure__ or ()]
        for part in (obj.__code__, obj.__defaults__, obj.__kwdefaults__, cells):
            _hash_into(h, part, seen)
        names = sorted(_names(obj.__code__))
        for n in names:
            value = obj.__globals__.get(n)
            if isinstance(value, types.ModuleType):  # called as module.function
                for m in names:
                    f = getattr(value, m, None)
                    if isinstance(f, types.FunctionType) and _is_project_code(f):
                        _hash_into(h, f, seen)
            elif n in obj.__globals__:
                h.update(n.encode())
                _hash_into(h, value, seen)
    elif isinstance(obj, types.CodeType):
        h.update(obj.co_code)
        _hash_into(h, [obj.co_names, obj.co_varnames, obj.co_consts], seen)
    elif isinstance(obj, (pd.DataFrame, pd.Series)):
        columns = obj.columns if isinstance(obj, pd.DataFrame) else [obj.name]
        h.update(repr(list(columns)).encode())
        h.update(pd.util.hash_pandas_object(obj, index=True).values.tobytes())
    elif isinstance(obj, dict):
        _hash_into(h, list(obj.items()), seen)
    elif isinstance(obj, (set, frozenset)):
        _hash_into(h, sorted(obj, key=repr), seen)
    elif isinstance(obj, (list, tuple)):
        h.update(f"{type(obj).__name__} {len(obj)}".encode())
        for x in obj:
            _hash_into(h, x, seen)
    elif obj is None or isinstance(obj, (str, bytes, bool, int, float)):
        h.update(f"{type(obj).__name__} {obj!r}".encode())
    else:
        try:
            h.update(pickle.dumps(obj))
        except Exception as e:
            raise TypeError(f"cannot identify a model that uses {type(obj).__name__}; run it without a cache") from e


def run_key(fit_predict, df, start, step):
    """Identifies one back-test: changes when the model's code or settings, the data, the start or the step change."""
    h = hashlib.sha256()
    _hash_into(h, [fit_predict, df, str(pd.Timestamp(start)), step], set())
    return h.hexdigest()


def _load_cache(cache, key):
    """Finished blocks stored in `cache`, or none if the file comes from another model, data set, start or step."""
    if not os.path.exists(cache):
        return {}
    with open(cache, "rb") as f:
        saved = pickle.load(f)
    if saved.get("key") == key:
        return saved["blocks"]
    print(f"cache {cache} is from a different model, data or refit interval: starting again")
    return {}


def backtest(fit_predict, df=None, start="2018-01-01", step=30, cache=None, budget=None):
    """Return a frame with columns actual, forecast over (region, date), from `start` onwards.

    cache: path of a pickle that stores finished blocks, so a long run can be resumed after an interruption. The
    blocks are only reused for the same model, data, start and step (see run_key); otherwise the run starts again.
    budget: stop after this many seconds (the cache keeps what is done; call again to continue); returns None
    until every block is finished."""
    df = build_features() if df is None else df
    dates = df.index.get_level_values("date")
    block_starts = pd.date_range(start, dates.max(), freq=f"{step}D")
    key = run_key(fit_predict, df, start, step) if cache else None
    done = _load_cache(cache, key) if cache else {}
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
            with open(cache, "wb") as f:
                pickle.dump({"key": key, "blocks": done}, f)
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
    must not move (gap=1: day-ahead with yesterday known; gap=2: demand known only through D-2). Two parts:
    a day inside the test block, then each training day that is still unknown at the block's first deadline."""
    df = build_features() if df is None else df
    d = pd.Timestamp(probe)
    b = d - pd.Timedelta(days=5)
    dates = df.index.get_level_values("date")
    train = df[dates < b]
    test = df[(dates >= b) & (dates < b + pd.Timedelta(days=step))]
    base = fit_predict(train, test)

    def altered(part, day):
        out = part.copy()
        out.loc[out.index.get_level_values("date") == day, "energy"] = 1e9
        return out

    unknown_train_days = [b - pd.Timedelta(days=i) for i in range(1, gap)]
    for day in [d] + unknown_train_days:
        changed = fit_predict(altered(train, day), altered(test, day))
        last = day + pd.Timedelta(days=gap - 1)
        upto = base.index.get_level_values("date") <= last
        before, after = base[upto], changed[upto]
        moved = (before - after).abs() > 1e-6
        moved |= before.isna() != after.isna()  # a forecast that disappears or appears has moved too
        if moved.any():
            raise AssertionError(f"Leak: {int(moved.sum())} forecasts for dates <= {last.date()} changed when the energy "
                                 f"of {day.date()} was altered.")
    print("no leak detected")


if __name__ == "__main__":
    check_no_leak(yesterday)
    print(evaluate(yesterday))
