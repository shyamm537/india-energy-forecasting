"""Experiment: Box-Cox transform in place of log in daily_v2 (copy of make_daily; daily_v2.py untouched)."""
import numpy as np
import pandas as pd
from load import REGIONS
from daily_v2 import WEATHER, _wide, _stack, _fit, _predict


def bc(x, lam):
    return np.log(x) if lam == 0 else (x ** lam - 1) / lam


def bc_inv(z, lam):
    if lam == 0:
        return np.exp(z)
    base = lam * z + 1
    base = base.clip(lower=1e-9) if hasattr(base, "clip") else np.maximum(base, 1e-9)
    return base ** (1 / lam)


def features_bc(full, lam, gap=2, window=28, weather=WEATHER):
    w = _wide(full["energy"])
    lags = sorted({gap, 7, 357, 364, 371})
    cols = {f"lag{l}": _stack(bc(w.shift(l), lam), f"lag{l}") for l in lags}
    avg = (w.shift(357) + w.shift(364) + w.shift(371)) / 3
    recent = w.shift(gap).rolling(window, min_periods=int(window * 0.7)).mean()
    cols["yoy_avg"] = _stack(bc(avg * recent / recent.shift(364), lam), "yoy_avg")
    X = pd.concat(cols.values(), axis=1).reindex(full.index)
    for d in range(1, 7):
        X[f"dow{d}"] = (full["dow"] == d).astype(float)
    missing = [c for c in weather if c not in full.columns]
    if missing:
        raise KeyError(f"model inputs missing from the feature table: {missing}")
    for c in weather:
        X[c] = full[c]
    return X


def make_daily_bc(lam, gap=2, window=28, alpha=0.0, ar=False, weather=WEATHER, regions=REGIONS, drop_unknown=True):
    def fit_predict(train, test):
        full = pd.concat([train, test])
        y = bc(full["energy"], lam)
        Xall = features_bc(full, lam, gap, window, weather)
        out = pd.Series(np.nan, index=test.index)
        for reg in regions:
            tr_idx = train.xs(reg, level="region").index
            te_idx = test.xs(reg, level="region").index
            if drop_unknown:  # as in daily_v2.make_daily
                tr_idx = tr_idx[tr_idx <= te_idx.min() - pd.Timedelta(days=gap)]
            yr = y.xs(reg, level="region")
            Xr = Xall.xs(reg, level="region")
            Xtr, ytr = Xr.loc[tr_idx], yr.loc[tr_idx]
            ok = Xtr.notna().all(axis=1) & ytr.notna()
            if ok.sum() < 300:
                continue
            mu, sd, beta = _fit(Xtr[ok], ytr[ok], alpha)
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
            pred = bc_inv(fit.reindex(te_idx) + corr, lam)
            good = fit.reindex(te_idx).notna()
            out.loc[[(reg, d) for d in te_idx[good]]] = pred[good].values
        return out
    fit_predict.__name__ = f"daily_v2_bc{lam}_gap{gap}"
    return fit_predict
