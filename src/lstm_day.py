"""Target-day inputs for the LSTM: everything known at the 10:00 D-1 deadline about day D that is not in the 60-day history window.

    day = build_day_features(meta, obs_final, K_DOW=2, K_DOY=3)        # DataFrame, one row per row of meta, same order
    X_day = day.to_numpy(np.float32)

Groups (column names): calendar of D (dow_sin_h*, dow_cos_h*, doy_sin_h*, doy_cos_h*), region one-hot (reg_*), year-ago demand
(lag357, lag364, lag371 = scaled log demand 357/364/371 days before D, with single missing days filled), their mean (lag_mean)
and recent growth (growth28 = scaled log of the last 28 known days against the same 28 days a year earlier), festival flags
(diwali, dussehra, holi, pongal and *_after; src/festivals.py), and the forecast weather for D (fcw_<feature>: the 2-day-lead
forecast, already scaled in the notebook's fc_ri; NaN where the forecast archive has a gap, so drop those rows with the others).
"""
import numpy as np
import pandas as pd

import festivals

REGIONS = ["ER", "WR", "NR", "SR", "NER"]     # same order as the window builder


def _sincos(t, period, K, name):
    a = 2 * np.pi * np.outer(np.asarray(t, dtype=float), np.arange(1, K + 1)) / period
    cols = [f"{name}_sin_h{i}" for i in range(1, K + 1)] + [f"{name}_cos_h{i}" for i in range(1, K + 1)]
    return pd.DataFrame(np.concatenate([np.sin(a), np.cos(a)], axis=1), columns=cols)


def build_day_features(meta, obs_final, K_DOW=2, K_DOY=3, lags=(357, 364, 371), gap=2, growth_window=28,
                       calendar=True, onehot=True, lag_cols=True, flags=True, fc_ri=None, weather_cols=None):
    """meta: DataFrame with columns region, date (the target day D). obs_final: per-day table with region, date and the
    scaled log demand with single gaps filled, `energy_h`. Returns a DataFrame aligned to meta (same row order)."""
    meta = meta.reset_index(drop=True)
    d = pd.to_datetime(meta["date"])
    parts = []

    if calendar:
        # pandas dayofweek: Monday=0; dayofyear: 1..366 (the same definitions as the history columns)
        parts += [_sincos(d.dt.dayofweek, 7, K_DOW, "dow"), _sincos(d.dt.dayofyear, 365.25, K_DOY, "doy")]

    if onehot:
        parts.append(pd.DataFrame({f"reg_{r}": (meta["region"] == r).astype(float) for r in REGIONS}))

    if lag_cols:
        s = obs_final.set_index(["region", "date"])["energy_h"].sort_index()
        out = {}
        for L in lags:
            idx = pd.MultiIndex.from_arrays([meta["region"], d - pd.Timedelta(days=L)])
            out[f"lag{L}"] = s.reindex(idx).to_numpy()
        out["lag_mean"] = np.nanmean(np.vstack(list(out.values())), axis=0)
        # growth: mean of the last `growth_window` known days (ending D-gap) minus the same window 364 days earlier
        rolled = {}
        for r, g in obs_final.sort_values("date").groupby("region"):
            g = g.set_index("date")["energy_h"]
            assert (g.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all(), f"{r}: dates not daily"
            rolled[r] = g.rolling(growth_window).mean()
        roll = pd.concat(rolled, names=["region", "date"])
        last = d - pd.Timedelta(days=gap)
        now = roll.reindex(pd.MultiIndex.from_arrays([meta["region"], last])).to_numpy()
        before = roll.reindex(pd.MultiIndex.from_arrays([meta["region"], last - pd.Timedelta(days=364)])).to_numpy()
        out["growth28"] = now - before
        parts.append(pd.DataFrame(out))

    if flags:
        tmp = pd.DataFrame(index=pd.MultiIndex.from_arrays([meta["region"], d], names=["region", "date"]))
        f = festivals.add_flags(tmp, festivals.model_dates())
        parts.append(f.reset_index(drop=True)[festivals.FLAGS])

    if fc_ri is not None:
        cols = list(weather_cols)
        w = fc_ri.set_index(["region", "date"])[cols]
        got = w.reindex(pd.MultiIndex.from_arrays([meta["region"], d])).reset_index(drop=True)
        got.columns = [f"fcw_{c}" for c in cols]
        parts.append(got)

    return pd.concat(parts, axis=1)
