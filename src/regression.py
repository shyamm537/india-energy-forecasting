"""Per-region regression on log demand: lags + day of week + COVID level + weather.

fit_predict-compatible factories for evaluate.py:
    from regression import make_regression
    evaluate(make_regression(alpha=0))      # OLS
    evaluate(make_regression(alpha=10))     # ridge (features standardised, alpha on standardised scale)

Inputs (all known the day before, except same-day weather, which a live forecast would take from a weather forecast):
  log energy at lags 1, 7, 357, 364, 371; log of mean(357,364,371) x YoY growth; day-of-week dummies;
  covid_c6; every weather column in the feature table.
"""
import numpy as np
import pandas as pd

from load import REGIONS

LAGS = (1, 7, 357, 364, 371)
NON_WEATHER = {"energy", "dow", "doy", "covid_c6", "covid_c2"}


def _lag_features(full, lags=LAGS, window=28):
    """full: long frame (region, date). Returns frame of log-lag features on the same index."""
    w = full["energy"].unstack("region")
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))
    feats = {f"lag{l}": np.log(w.shift(l)) for l in lags}
    avg = (w.shift(357) + w.shift(364) + w.shift(371)) / 3
    recent = w.shift(1).rolling(window, min_periods=int(window * 0.7)).mean()
    feats["yoy_avg"] = np.log(avg * recent / recent.shift(364))
    out = []
    for name, f in feats.items():
        s = f.stack(future_stack=True).rename(name)
        s.index = s.index.set_names(["date", "region"])
        out.append(s.swaplevel())
    return pd.concat(out, axis=1)


def _design(full, weather_cols, weather_shift=0, covid_hinge=False):
    X = _lag_features(full).reindex(full.index)
    for d in range(1, 7):  # Monday is the reference day
        X[f"dow{d}"] = (full["dow"] == d).astype(float)
    X["covid_c6"] = full["covid_c6"]
    if covid_hinge:  # only the part of the stay-at-home level above 2 (the near-lockdown regime), 0..1
        X["covid_hinge"] = (full["covid_c6"] - 2).clip(lower=0)
    for c in weather_cols:
        # weather_shift=1 -> yesterday's weather (known at forecast time); 0 -> same-day observed weather
        X[c] = full[c] if weather_shift == 0 else full[c].groupby(level="region").shift(weather_shift)
    return X


def make_regression(alpha=0.0, regions=REGIONS, weather_shift=0, weather=True, drop=(), covid_hinge=False):
    def fit_predict(train, test):
        full = pd.concat([train, test])
        weather_cols = [c for c in full.columns if c not in NON_WEATHER and c != "region"]
        weather_cols = weather_cols if weather else []
        X = _design(full, weather_cols, weather_shift, covid_hinge).drop(columns=list(drop))
        y = np.log(full["energy"])
        out = pd.Series(np.nan, index=test.index)
        for reg in regions:
            Xr, yr = X.xs(reg, level="region"), y.xs(reg, level="region")
            tr_idx = train.xs(reg, level="region").index
            te_idx = test.xs(reg, level="region").index
            Xtr, ytr = Xr.loc[tr_idx], yr.loc[tr_idx]
            ok = Xtr.notna().all(axis=1) & ytr.notna()
            Xtr, ytr = Xtr[ok], ytr[ok]
            if len(Xtr) < 300:  # too little history to fit (first year of the back-test)
                continue
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
            Z = ((Xtr - mu) / sd).values
            Z1 = np.column_stack([np.ones(len(Z)), Z])
            pen = alpha * np.eye(Z1.shape[1])
            pen[0, 0] = 0  # intercept not penalised
            beta = np.linalg.lstsq(Z1.T @ Z1 + pen, Z1.T @ ytr.values, rcond=None)[0]
            Xte = Xr.loc[te_idx]
            good = Xte.notna().all(axis=1)
            Zte = np.column_stack([np.ones(good.sum()), ((Xte[good] - mu) / sd).values])
            pred = pd.Series(np.exp(Zte @ beta), index=Xte.index[good])
            out.loc[[(reg, d) for d in pred.index]] = pred.values
        return out
    fit_predict.__name__ = f"regression_alpha{alpha}_wshift{weather_shift}_drop{len(drop)}"
    return fit_predict


def fit_coefficients(df=None, weather_shift=1, since="2019-01-01", drop=()):
    """Fit one OLS per region on all data from `since` and return standardised coefficients and t-values.

    Standardised = effect on log demand of a one-standard-deviation rise in the input, so sizes are comparable.
    t-values use ordinary standard errors; daily errors are autocorrelated, so they overstate precision
    (read them as a rough ranking, not as exact significance).
    """
    from load import build_features
    df = build_features() if df is None else df
    weather_cols = [c for c in df.columns if c not in NON_WEATHER]
    X = _design(df, weather_cols, weather_shift).drop(columns=list(drop))
    y = np.log(df["energy"])
    coef, tval = {}, {}
    for reg in REGIONS:
        Xr, yr = X.xs(reg, level="region"), y.xs(reg, level="region")
        ok = Xr.notna().all(axis=1) & yr.notna() & (Xr.index >= pd.Timestamp(since))
        Xr, yr = Xr[ok], yr[ok]
        Z = (Xr - Xr.mean()) / Xr.std().replace(0, 1)
        Z1 = np.column_stack([np.ones(len(Z)), Z.values])
        beta = np.linalg.lstsq(Z1, yr.values, rcond=None)[0]
        resid = yr.values - Z1 @ beta
        sigma2 = resid @ resid / (len(yr) - Z1.shape[1])
        se = np.sqrt(np.diag(sigma2 * np.linalg.inv(Z1.T @ Z1)))
        coef[reg] = pd.Series(beta[1:], index=Xr.columns)
        tval[reg] = pd.Series(beta[1:] / se[1:], index=Xr.columns)
    return pd.DataFrame(coef).round(4), pd.DataFrame(tval).round(1)


def make_regression_ar(p=2, alpha=0.0, regions=REGIONS, weather_shift=1, weather=True, drop=(), q=0, long_ar=20):
    """OLS (as make_regression) plus an AR(p) model on its log residuals.

    Step 1: fit OLS on the training rows. Step 2: fit AR(p) (by least squares, no constant) on the training
    residuals e_t = log(actual) - log(OLS fit). Forecast for day t = OLS prediction * exp(sum_k phi_k * e_{t-k}),
    where e_{t-k} for test days is computed with the already-fitted OLS and the actual energy of days before t,
    so it is known at forecast time.

    q > 0 adds MA terms with the Hannan-Rissanen two-step method (no maximum likelihood needed): (1) fit a long
    AR(`long_ar`) to the residuals and take its errors as estimates of the innovations; (2) regress the residual
    on its p own lags and q lagged innovation estimates. It is a consistent but not fully efficient ARMA fit.
    """
    def fit_predict(train, test):
        full = pd.concat([train, test])
        weather_cols = [c for c in full.columns if c not in NON_WEATHER and c != "region"]
        weather_cols = weather_cols if weather else []
        X = _design(full, weather_cols, weather_shift).drop(columns=list(drop))
        y = np.log(full["energy"])
        out = pd.Series(np.nan, index=test.index)
        for reg in regions:
            Xr, yr = X.xs(reg, level="region"), y.xs(reg, level="region")
            tr_idx = train.xs(reg, level="region").index
            te_idx = test.xs(reg, level="region").index
            Xtr, ytr = Xr.loc[tr_idx], yr.loc[tr_idx]
            ok = Xtr.notna().all(axis=1) & ytr.notna()
            Xtr, ytr = Xtr[ok], ytr[ok]
            if len(Xtr) < 300:
                continue
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
            Z1 = np.column_stack([np.ones(len(Xtr)), ((Xtr - mu) / sd).values])
            pen = alpha * np.eye(Z1.shape[1]); pen[0, 0] = 0
            beta = np.linalg.lstsq(Z1.T @ Z1 + pen, Z1.T @ ytr.values, rcond=None)[0]
            # OLS fitted value for every row with complete inputs (train and test)
            okall = Xr.notna().all(axis=1)
            fit = pd.Series(np.nan, index=Xr.index)
            fit[okall] = np.column_stack([np.ones(okall.sum()), ((Xr[okall] - mu) / sd).values]) @ beta
            resid = (yr - fit).reindex(pd.date_range(Xr.index.min(), Xr.index.max(), freq="D"))
            e_tr = resid.loc[tr_idx]
            # AR(p) on training residuals
            if q > 0:
                L = pd.concat([resid.shift(k) for k in range(1, long_ar + 1)], axis=1)
                gl = L.loc[tr_idx].notna().all(axis=1) & e_tr.notna()
                pi = np.linalg.lstsq(L.loc[tr_idx][gl].values, e_tr[gl].values, rcond=None)[0]
                eps = resid - (L.fillna(0.0).values @ pi)   # innovation estimates, known up to day t-1
                eps[L.isna().any(axis=1) | resid.isna()] = np.nan
                regs = [resid.shift(k) for k in range(1, p + 1)] + [eps.shift(k) for k in range(1, q + 1)]
            else:
                regs = [resid.shift(k) for k in range(1, p + 1)]
            R = pd.concat(regs, axis=1)
            Etr = R.loc[tr_idx]
            good = Etr.notna().all(axis=1) & e_tr.notna()
            phi = np.linalg.lstsq(Etr[good].values, e_tr[good].values, rcond=None)[0]
            lagged = R.reindex(te_idx)
            corr = pd.Series(0.0, index=te_idx)
            have = lagged.notna().all(axis=1)
            corr[have] = lagged[have].values @ phi
            pred = np.exp(fit.reindex(te_idx) + corr)
            good_te = fit.reindex(te_idx).notna()
            out.loc[[(reg, d) for d in te_idx[good_te]]] = pred[good_te].values
        return out
    fit_predict.__name__ = f"regression_arma{p}_{q}"
    return fit_predict


def fit_coefficients_hac(df=None, weather_shift=1, since="2019-01-01", drop=(), hac_lags=7):
    """Like fit_coefficients, but also returns Newey-West (HAC) t-values and p-values.

    Ordinary OLS standard errors assume independent errors; daily demand errors are not, so they are too small.
    Newey-West standard errors allow for autocorrelation up to `hac_lags` days (default 7 = one week).
    p-values use the normal distribution (about 2,900 rows per region, so it equals Student-t to 3 decimals).
    Returns (coefficients, t ordinary, t HAC, p HAC), each regions x inputs.
    """
    from math import erfc, sqrt
    from load import build_features
    df = build_features() if df is None else df
    weather_cols = [c for c in df.columns if c not in NON_WEATHER]
    X = _design(df, weather_cols, weather_shift).drop(columns=list(drop))
    y = np.log(df["energy"])
    coef, t_ols, t_hac, p_hac = {}, {}, {}, {}
    for reg in REGIONS:
        Xr, yr = X.xs(reg, level="region"), y.xs(reg, level="region")
        ok = Xr.notna().all(axis=1) & yr.notna() & (Xr.index >= pd.Timestamp(since))
        Xr, yr = Xr[ok], yr[ok]
        Z = (Xr - Xr.mean()) / Xr.std().replace(0, 1)
        Z1 = np.column_stack([np.ones(len(Z)), Z.values])
        n, k = Z1.shape
        bread = np.linalg.pinv(Z1.T @ Z1)
        beta = bread @ Z1.T @ yr.values
        e = yr.values - Z1 @ beta
        se_ols = np.sqrt(np.diag(bread) * (e @ e / (n - k)))
        U = Z1 * e[:, None]
        S = U.T @ U
        for l in range(1, hac_lags + 1):
            G = U[l:].T @ U[:-l]
            S += (1 - l / (hac_lags + 1)) * (G + G.T)
        se_hac = np.sqrt(np.diag(bread @ S @ bread))
        t = beta / se_hac
        cols = Xr.columns
        coef[reg] = pd.Series(beta[1:], index=cols)
        t_ols[reg] = pd.Series(beta[1:] / se_ols[1:], index=cols)
        t_hac[reg] = pd.Series(t[1:], index=cols)
        p_hac[reg] = pd.Series([erfc(abs(v) / sqrt(2)) for v in t[1:]], index=cols)
    return (pd.DataFrame(coef).round(4), pd.DataFrame(t_ols).round(1),
            pd.DataFrame(t_hac).round(1), pd.DataFrame(p_hac).round(3))
