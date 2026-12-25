"""Weekly, monthly and yearly demand estimates (IEGC 2023, Regulation 32(2)(h), Table 5).

Each estimate is due at a fixed time before the period it covers, so every target day D has a "last known day" L(D):
    weekly : first working day of the previous week  -> L = the Sunday before that Monday  (gap 8 to 14 days)
    monthly: fifth day of the previous month          -> L = 4th of the previous month      (gap about 27 to 58 days)
    yearly : 30 September of the previous year        -> L = 29 September of the previous year (gap 94 to 458 days)
Only demand up to L(D) is used. No weather forecasts reach that far, so the model is built on demand history:

    anchor(D) = mean of demand on D-364k-7, D-364k, D-364k+7   (same weekday, k years back; k is the smallest that is known by L)
    growth    = mean demand over the 28 days to L / the same 28 days 364k days earlier
    log E_D   = a + b * log(anchor * growth) + weekday dummies [+ economic growth] [+ COVID state of the history]

fit per region on all earlier days whose own estimate would have been known at the time. Totals over the period (week,
month, year) are what Table 5 asks for, so the error is computed on period totals.
"""
import numpy as np
import pandas as pd

from load import REGIONS

KINDS = ("weekly", "monthly", "yearly")
OFFS = (-7, 0, 7)


def last_known(dates, kind):
    d = pd.DatetimeIndex(dates)
    if kind == "daily":
        return d - pd.Timedelta(days=2)
    if kind == "weekly":
        return d - pd.to_timedelta(d.dayofweek + 8, unit="D")
    if kind == "monthly":
        return d.to_period("M").to_timestamp() - pd.DateOffset(months=1) + pd.Timedelta(days=3)
    if kind == "yearly":
        return pd.DatetimeIndex([pd.Timestamp(int(y) - 1, 9, 29) for y in d.year])
    raise ValueError(kind)


def unit_of(dates, kind):
    d = pd.DatetimeIndex(dates)
    if kind == "weekly":
        return d - pd.to_timedelta(d.dayofweek, unit="D")
    if kind == "monthly":
        return d.to_period("M").to_timestamp()
    if kind == "yearly":
        return pd.DatetimeIndex([pd.Timestamp(int(y), 1, 1) for y in d.year])
    raise ValueError(kind)


def _take(arr, pos):
    pos = np.asarray(pos)
    ok = (pos >= 0) & (pos < len(arr))
    out = np.full(len(pos), np.nan)
    out[ok] = arr[pos[ok]]
    return out


def wide_energy(energy):
    """Daily table (one column per region) on a gap-free index; zeros and gaps are NaN."""
    W = energy[REGIONS].copy()
    return W.reindex(pd.date_range(W.index.min(), W.index.max(), freq="D"))


def anchors(W, kind, window=28, n_years=1, mask=None):
    """For every day D: log of the seasonal anchor scaled by growth, using data up to L(D) only.

    One estimate per year back j = 0..n_years-1: same weekday (+-7 days) at age k+j years, times recent level / level a
    year-multiple earlier. The estimates are averaged. `mask` (bool frame like W; True = ignore that day, e.g.
    lockdown days) removes distorted years: an estimate is dropped if its anchor or growth window is masked."""
    idx = W.index
    L = last_known(idx, kind)
    posD = np.arange(len(idx))
    posL = idx.get_indexer(L)
    posL = np.where(posL < 0, -10**9, posL)
    k = np.maximum(1, np.ceil((posD + 7 - posL) / 364)).astype(int)
    Wm = W.mask(mask) if mask is not None else W
    R = Wm.rolling(window, min_periods=int(window * 0.7)).mean()
    R0 = W.rolling(window, min_periods=int(window * 0.7)).mean()      # recent level always uses real data
    out, info = {}, {}
    for r in W.columns:
        w, Rv, R0v = Wm[r].values, R[r].values, R0[r].values
        ests = []
        for j in range(n_years):
            kk = k + j
            vals = np.stack([_take(w, posD - 364 * kk + o) for o in OFFS])
            n = np.sum(~np.isnan(vals), axis=0)
            with np.errstate(all="ignore"):
                yoy = np.where(n >= 2, np.nanmean(vals, axis=0), np.nan)
                ests.append(yoy * _take(R0v, posL) / _take(Rv, posL - 364 * kk))
        E = np.stack(ests)
        with np.errstate(all="ignore"):
            est = np.where(np.sum(~np.isnan(E), axis=0) >= 1, np.nanmean(E, axis=0), np.nan)
            out[r] = np.log(est)
            info[r] = np.log(_take(R0v, posL))
    return pd.DataFrame(out, index=idx), pd.DataFrame(info, index=idx), k, L


def covid_features(levels, W, kind, k, L, window=28):
    """COVID state of the history the forecast leans on (hinge: only the part of the level above 2), per region:
    in the anchor window, in the recent window at L, and in the growth reference window."""
    h = {r: (levels[f"{r}_C6"] - 2).clip(lower=0).reindex(W.index).fillna(0.0) for r in REGIONS}
    idx = W.index
    posD = np.arange(len(idx))
    posL = idx.get_indexer(L)
    posL = np.where(posL < 0, -10**9, posL)
    out = {}
    for r in REGIONS:
        R = h[r].rolling(window, min_periods=1).mean().values
        R15 = h[r].rolling(15, center=True, min_periods=1).mean().values
        out[r] = pd.DataFrame({"c_anchor": _take(R15, posD - 364 * k), "c_recent": _take(R, posL),
                               "c_ref": _take(R, posL - 364 * k)}, index=idx)
    return out


ECON = ["IDY.PRD.OEA.CEM", "IDY.PRD.OEA.STL", "PET.HSD.CON"]


def econ_features(path, L, lag_months=2):
    """Growth of 3-month average of cement, steel and diesel at the newest month assumed published at L
    (publication lag assumed to be `lag_months`; not verified against release calendars)."""
    mon = pd.read_csv(path)
    mon.index = pd.to_datetime(mon.pop("yyyymm").astype(int).astype(str), format="%Y%m")
    g = {}
    for c in ECON:
        s = mon[c]
        m3 = s.rolling(3, min_periods=3).mean()
        g[c] = np.log(m3 / m3.shift(12))
    G = pd.DataFrame(g)
    avail = (pd.DatetimeIndex(L).to_period("M") - lag_months).to_timestamp()
    out = G.reindex(avail)
    out.columns = ["econ_cem", "econ_stl", "econ_hsd"]
    return out


def _design(logpred, dates, extra=None):
    X = pd.DataFrame({"logpred": logpred.values}, index=dates)
    for d in range(1, 7):
        X[f"dow{d}"] = (dates.dayofweek == d).astype(float)
    if extra is not None:
        for c in extra.columns:
            X[c] = extra[c].values
    return X


def _ols(X, y):
    A = np.column_stack([np.ones(len(X)), X.values])
    return np.linalg.lstsq(A, y.values, rcond=None)[0]


def _pred(X, beta):
    return np.column_stack([np.ones(len(X)), X.values]) @ beta


def _cv_mape(X, y, folds=3, block=120):
    ok = X.notna().all(axis=1) & y.notna()
    idx = X.index[ok.values]
    if len(idx) < 300 + folds * block:
        return np.inf
    errs = []
    for f in range(folds, 0, -1):
        te = idx[len(idx) - f * block: len(idx) - (f - 1) * block]
        tr = idx[: len(idx) - f * block]
        beta = _ols(X.loc[tr], y.loc[tr])
        p = np.exp(_pred(X.loc[te], beta))
        a = np.exp(y.loc[te].values)
        errs.append(np.mean(np.abs(p - a) / a))
    return float(np.mean(errs))


def _mask(levels, W, threshold=1.0):
    """True on days with a strong stay-at-home level (smoothed over 15 days), per region; None if no levels given."""
    if levels is None:
        return None
    m = {}
    for r in W.columns:
        lv = levels[f"{r}_C6"].reindex(W.index).fillna(0.0).rolling(15, center=True, min_periods=1).mean()
        m[r] = lv >= threshold
    return pd.DataFrame(m, index=W.index)


def run_horizon(kind, energy, start="2019-01-01", windows=(28,), cv=False, econ_path=None,
                covid_levels=None, train_start="2016-01-01", n_years=1, mask_covid=None, use_covid_features=True):
    """Rolling-origin estimate for one Table 5 horizon. Returns (units, base) where `units` has one row per
    (period, region) with actual and forecast totals, and `base` has the same for the two baselines."""
    W = wide_energy(energy)
    idx = W.index
    anc, lev, k, L = {}, {}, None, None
    for w in windows:
        anc[w], lev[w], k, L = anchors(W, kind, w, n_years, _mask(mask_covid, W))
    Lidx = pd.DatetimeIndex(L)
    units_of_day = unit_of(idx, kind)
    ext = {}
    if econ_path:
        e = econ_features(econ_path, Lidx)
        e.index = idx
        ext["econ"] = e
    cov = covid_features(covid_levels, W, kind, k, L) if (covid_levels is not None and use_covid_features) else None
    rows, base_rows = [], []
    for u in pd.DatetimeIndex(sorted(set(units_of_day))):
        if u < pd.Timestamp(start):
            continue
        in_u = units_of_day == u
        days = idx[in_u]
        if days.max() > idx.max() or len(days) < {"weekly": 7, "monthly": 28, "yearly": 365}[kind]:
            continue
        L_u = Lidx[in_u][0]
        for r in REGIONS:
            y = np.log(W[r])
            actual = W[r][in_u]
            if actual.isna().any():
                continue
            extra_cols = []
            if "econ" in ext:
                extra_cols.append(ext["econ"])
            if cov is not None:
                extra_cols.append(cov[r])
            extra = pd.concat(extra_cols, axis=1) if extra_cols else None
            best_w = windows[0]
            train_mask = (idx <= L_u) & (idx >= pd.Timestamp(train_start))
            if cv and len(windows) > 1:
                sc = {}
                for w in windows:
                    Xw = _design(anc[w][r], idx, extra)[train_mask]
                    sc[w] = _cv_mape(Xw, y[train_mask])
                best_w = min(sc, key=sc.get)
            X = _design(anc[best_w][r], idx, extra)
            Xtr, ytr = X[train_mask], y[train_mask]
            ok = Xtr.notna().all(axis=1) & ytr.notna()
            if ok.sum() < 300:
                continue
            beta = _ols(Xtr[ok], ytr[ok])
            Xte = X[in_u]
            if Xte.isna().any().any():
                continue
            fc = np.exp(_pred(Xte, beta)).sum()
            raw = np.exp(anc[best_w][r][in_u]).sum()
            pers = np.exp(lev[best_w][r][in_u]).sum()
            rows.append({"unit": u, "region": r, "actual": actual.sum(), "forecast": fc, "window": best_w})
            base_rows.append({"unit": u, "region": r, "actual": actual.sum(), "anchor_x_growth": raw,
                              "persistence": pers})
    return pd.DataFrame(rows), pd.DataFrame(base_rows)


def mape_table(units, col="forecast", exclude_covid=False):
    """MAPE (%) of the period totals by region. exclude_covid drops the weeks and months that start between
    March 2020 and December 2021; for yearly totals it drops 2020 and 2021."""
    d = units.copy()
    if exclude_covid:
        yearly = (d.unit.dt.dayofyear == 1).all()  # a year is dated 1 January, so 2020 starts before March
        first = "2020-01-01" if yearly else "2020-03-01"
        d = d[~((d.unit >= first) & (d.unit <= "2021-12-31"))]
    d["ape"] = 100 * (d[col] - d["actual"]).abs() / d["actual"]
    t = d.groupby("region").ape.mean().reindex(REGIONS)
    t["mean_of_regions"] = t.mean()
    return t.round(2)
