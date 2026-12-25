"""Version 2 daily model: realistic information timing, forecast weather, and cross-validation inside training.

Timing (IEGC 2023, Regulation 32(2)(h), Table 5): the daily estimate for day D is due at 10:00 on D-1, so the newest
complete day of demand is D-2 (`gap=2`). Weather comes from the feature table passed to the back-test
(observed, or archived forecasts built with weather_features.py), used as-is for day D.

    from daily_v2 import make_daily
    evaluate(make_daily(), df=df_forecast_weather, start="2019-01-01", step=REFIT_DAYS)
    check_no_leak(make_daily(), gap=2)

Per region: OLS on log demand with lags {gap, 7, 357, 364, 371}, the 357/364/371 mean x growth, day-of-week dummies and the
pruned weather inputs, then an AR correction on residuals at lag `gap`. With cv=True the growth window and ridge alpha are
chosen inside every refit by blocked forward cross-validation on the training rows only.

The model is refitted every REFIT_DAYS days (interval comparison: refit_test.py). The harness passes every day before a block
as training data, but at the deadline of the block's first day the demand of D-1 is still unknown, so with drop_unknown=True
the fit leaves out the newest gap-1 training days.
"""
import numpy as np
import pandas as pd

from load import REGIONS

WEATHER = ["t_max_w", "cdd_w", "cdd_3d", "precip_w", "rain_share"]
REFIT_DAYS = 7


def _wide(series_long):
    w = series_long.unstack("region")
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))


def _stack(wide, name):
    s = wide.stack(future_stack=True).rename(name)
    s.index = s.index.set_names(["date", "region"])
    return s.swaplevel()


def features(full, gap=2, window=28, weather=WEATHER):
    """Design matrix (region, date) from the combined frame; every lag is >= gap days, so nothing newer is used."""
    w = _wide(full["energy"])
    lags = sorted({gap, 7, 357, 364, 371})
    cols = {f"lag{l}": _stack(np.log(w.shift(l)), f"lag{l}") for l in lags}
    avg = (w.shift(357) + w.shift(364) + w.shift(371)) / 3
    recent = w.shift(gap).rolling(window, min_periods=int(window * 0.7)).mean()
    cols["yoy_avg"] = _stack(np.log(avg * recent / recent.shift(364)), "yoy_avg")
    X = pd.concat(cols.values(), axis=1).reindex(full.index)
    for d in range(1, 7):
        X[f"dow{d}"] = (full["dow"] == d).astype(float)
    missing = [c for c in weather if c not in full.columns]
    if missing:
        raise KeyError(f"model inputs missing from the feature table: {missing}")
    for c in weather:
        X[c] = full[c]
    return X


def _fit(Xtr, ytr, alpha):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    Z1 = np.column_stack([np.ones(len(Xtr)), ((Xtr - mu) / sd).values])
    pen = alpha * np.eye(Z1.shape[1])
    pen[0, 0] = 0
    beta = np.linalg.lstsq(Z1.T @ Z1 + pen, Z1.T @ ytr.values, rcond=None)[0]
    return mu, sd, beta


def _predict(Xte, mu, sd, beta):
    return np.column_stack([np.ones(len(Xte)), ((Xte - mu) / sd).values]) @ beta


def _cv_score(Xr, yr, tr_idx, alpha, folds=4, block=90):
    """Blocked forward CV on the newest folds*block training days: fit on everything before each block."""
    ok = Xr.loc[tr_idx].notna().all(axis=1) & yr.loc[tr_idx].notna()
    idx = tr_idx[ok.values]
    if len(idx) < 400 + folds * block:
        return np.inf
    errs = []
    for f in range(folds, 0, -1):
        te = idx[len(idx) - f * block: len(idx) - (f - 1) * block]
        tr = idx[: len(idx) - f * block]
        mu, sd, beta = _fit(Xr.loc[tr], yr.loc[tr], alpha)
        p = _predict(Xr.loc[te], mu, sd, beta)
        errs.append(np.mean(np.abs(np.exp(p) - np.exp(yr.loc[te].values)) / np.exp(yr.loc[te].values)))
    return float(np.mean(errs))


def make_daily(gap=2, windows=(28,), alphas=(0.0,), cv=False, ar=False, weather=WEATHER, regions=REGIONS,
               drop_unknown=True):
    """Returns fit_predict(train, test) for evaluate.py. `windows` and `alphas` are the CV candidates (first = default).
    drop_unknown=False also trains on the days between the newest known demand and the block (the earlier behaviour)."""
    def fit_predict(train, test):
        full = pd.concat([train, test])
        y = np.log(full["energy"])
        Xs = {w: features(full, gap, w, weather) for w in (windows if cv else windows[:1])}
        out = pd.Series(np.nan, index=test.index)
        for reg in regions:
            tr_idx = train.xs(reg, level="region").index
            te_idx = test.xs(reg, level="region").index
            if drop_unknown:
                tr_idx = tr_idx[tr_idx <= te_idx.min() - pd.Timedelta(days=gap)]
            yr = y.xs(reg, level="region")
            best = (windows[0], alphas[0])
            if cv:
                scores = {(w, a): _cv_score(Xs[w].xs(reg, level="region"), yr, tr_idx, a)
                          for w in windows for a in alphas}
                best = min(scores, key=scores.get)
            Xr = Xs[best[0]].xs(reg, level="region")
            Xtr, ytr = Xr.loc[tr_idx], yr.loc[tr_idx]
            ok = Xtr.notna().all(axis=1) & ytr.notna()
            if ok.sum() < 300:
                continue
            mu, sd, beta = _fit(Xtr[ok], ytr[ok], best[1])
            okall = Xr.notna().all(axis=1)
            fit = pd.Series(np.nan, index=Xr.index)
            fit[okall] = _predict(Xr[okall], mu, sd, beta)
            corr = pd.Series(0.0, index=te_idx)
            if ar:
                resid = (yr - fit).reindex(pd.date_range(Xr.index.min(), Xr.index.max(), freq="D"))
                e_tr = resid.loc[tr_idx]
                lagged_tr = resid.shift(gap).loc[tr_idx]
                g = lagged_tr.notna() & e_tr.notna()
                phi = (lagged_tr[g] * e_tr[g]).sum() / (lagged_tr[g] ** 2).sum()
                lt = resid.shift(gap).reindex(te_idx)
                corr = (phi * lt).fillna(0.0)
            pred = np.exp(fit.reindex(te_idx) + corr)
            good = fit.reindex(te_idx).notna()
            out.loc[[(reg, d) for d in te_idx[good]]] = pred[good].values
        return out
    fit_predict.__name__ = f"daily_v2_gap{gap}_cv{int(cv)}"
    return fit_predict


def add_lagged_weather(df, df_obs, lag=2, feats=WEATHER, prefix="o"):
    """Copy of `df` with extra columns `<prefix><lag>_<feat>` = the OBSERVED feature `lag` days earlier (known at the
    10:00 D-1 deadline when lag >= 2). Used to test observed weather alongside, or instead of, forecast weather."""
    out = df.copy()
    for f in feats:
        w = _wide(df_obs[f]).shift(lag)
        out[f"{prefix}{lag}_{f}"] = _stack(w, f).reindex(out.index)
    return out
