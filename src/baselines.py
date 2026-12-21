"""Baseline day-ahead forecasts (no fitted parameters). Plug straight into evaluate.py."""
import pandas as pd


def _wide(train, test):
    """Daily energy, one column per region, on a gap-free daily index (gaps become NaN)."""
    full = pd.concat([train, test])["energy"].unstack("region")
    return full.reindex(pd.date_range(full.index.min(), full.index.max(), freq="D"))


def _to_long(wide_pred, test):
    s = wide_pred.stack(future_stack=True).rename("energy")
    s.index = s.index.set_names(["date", "region"])
    return s.swaplevel().reindex(test.index)


def seasonal_naive_yoy(train, test, lags=(357, 364, 371), window=28):
    """Average of the same weekday one year ago (+-7 days), scaled by year-on-year growth.

    forecast(t) = mean(E[t-357], E[t-364], E[t-371]) * G(t)
    G(t) = mean(E[t-window .. t-1]) / mean(E[t-window-364 .. t-1-364])   (growth over the last `window`
    days, known the day before; aligned by 364 days so weekdays match). Uses only energy from before t.
    """
    w = _wide(train, test)
    avg = sum(w.shift(l) for l in lags) / len(lags)
    recent = w.shift(1).rolling(window, min_periods=int(window * 0.7)).mean()
    growth = recent / recent.shift(364)
    return _to_long(avg * growth, test)


def seasonal_naive_364(train, test):
    """Plain same-weekday-last-year (lag 364), no growth adjustment."""
    w = _wide(train, test)
    return _to_long(w.shift(364), test)
