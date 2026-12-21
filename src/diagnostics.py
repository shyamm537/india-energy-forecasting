"""Stationarity tests in plain numpy (statsmodels is not available everywhere). Match statsmodels adfuller /
kpss for the constant-only case to the usual precision; critical values are the standard asymptotic ones."""
import numpy as np

ADF_CRIT = {"1%": -3.43, "5%": -2.86, "10%": -2.57}      # constant, no trend
KPSS_CRIT = {"10%": 0.347, "5%": 0.463, "1%": 0.739}     # level stationarity


def adf(x, max_lag=14):
    """Augmented Dickey-Fuller test (constant). Null: unit root (non-stationary). Lag chosen by AIC.
    Returns (t-statistic, lags used). Reject the null (stationary) if t < ADF_CRIT['5%']."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    best = None
    for k in range(max_lag + 1):
        y = dx[k:]
        cols = [np.ones(len(y)), x[k:-1][: len(y)]]
        for i in range(1, k + 1):
            cols.append(dx[k - i: len(dx) - i])
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        n = len(y)
        best = best or []
        best.append((k, X, y, beta, e))
    # compare lags on a common sample (the one for max_lag) so AICs are comparable
    n_common = len(dx) - max_lag
    scores = []
    for k, *_ in best:
        y = dx[max_lag:]
        cols = [np.ones(len(y)), x[max_lag:-1][: len(y)]]
        for i in range(1, k + 1):
            cols.append(dx[max_lag - i: len(dx) - i])
        X = np.column_stack(cols)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        scores.append(n_common * np.log(e @ e / n_common) + 2 * X.shape[1])
    k = int(np.argmin(scores))
    _, X, y, beta, e = best[k]
    s2 = e @ e / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
    return float(beta[1] / se[1]), k


def kpss(x, lags=None):
    """KPSS test (level). Null: stationary. Reject (non-stationary) if the statistic > KPSS_CRIT['5%'].
    Uses a Newey-West long-run variance with `lags` (default 12 * (n/100)^0.25... legacy rule: int(12*(n/100)**0.25))."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    lags = int(12 * (n / 100) ** 0.25) if lags is None else lags
    s = np.cumsum(e)
    lrv = e @ e / n
    for l in range(1, lags + 1):
        lrv += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float((s @ s) / (n ** 2 * lrv))
