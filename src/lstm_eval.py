"""Helpers for scoring the LSTM in original units (MU) and MAPE. Written for notebooks/04_lstm.ipynb.

Usage (after training):
    pred_s = predict(model, X_val, device)                      # scaled log demand, shape (N,)
    mape_report(pred_s, meta_val, obs_ri, scalers)              # MAPE per region and mean of regions
"""
import numpy as np
import pandas as pd

REGION_ORDER = ["NR", "WR", "SR", "ER", "NER"]


def predict(model, X, device, X_day=None, batch_size=512):
    """Model output for every row of X (window array) and X_day (target-day vector; None = no day features), as a 1-D numpy
    array. No gradients, eval mode. Old call predict(model, X, device) still works for a model without day features."""
    import torch
    X = torch.as_tensor(X, dtype=torch.float32)
    X_day = torch.zeros((len(X), 0)) if X_day is None else torch.as_tensor(X_day, dtype=torch.float32)
    was_training = model.training
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(X[i:i + batch_size].to(device), X_day[i:i + batch_size].to(device)).cpu().numpy().ravel())
    model.train(was_training)
    return np.concatenate(out)


def to_mu(pred_s, meta, scalers):
    """Scaled log demand -> demand in MU, region by region (each region has its own scaler)."""
    pred_s = np.asarray(pred_s, dtype=float).ravel()
    out = np.empty(len(pred_s))
    for r in meta["region"].unique():
        m = (meta["region"] == r).to_numpy()
        out[m] = np.exp(scalers[(r, "energy")].inverse_transform(pred_s[m].reshape(-1, 1)).ravel())
    return out


def actual_mu(meta, obs_ri):
    """Observed demand (MU) for each (region, date) row of meta, in the same order."""
    lookup = obs_ri.set_index(["region", "date"])["energy"]
    return lookup.reindex(pd.MultiIndex.from_frame(meta[["region", "date"]])).to_numpy()


def mape_report(pred_s, meta, obs_ri, scalers):
    """MAPE (%) per region and the mean of regions, plus the number of days and the mean absolute error in MU."""
    pred = to_mu(pred_s, meta, scalers)
    act = actual_mu(meta, obs_ri)
    d = pd.DataFrame({"region": meta["region"].to_numpy(), "pred": pred, "actual": act}).dropna()
    d["ape"] = 100 * (d.pred - d.actual).abs() / d.actual
    d["ae"] = (d.pred - d.actual).abs()
    t = d.groupby("region").agg(MAPE=("ape", "mean"), MAE_MU=("ae", "mean"), days=("ape", "size"))
    t = t.reindex([r for r in REGION_ORDER if r in t.index])
    t.loc["mean_of_regions"] = [t["MAPE"].mean(), t["MAE_MU"].mean(), t["days"].sum()]
    return t.round(2)


# ---- OLS + LSTM: the LSTM predicts the OLS residual (log units) --------------------------------------------------
def residual_table(path, col="resid_ols", pred_col="pred_ols"):
    """residuals_v2.csv as a (region, date) table with the OLS prediction (MU) and the residual log(actual) - log(pred)."""
    r = pd.read_csv(path, parse_dates=["date"])
    return r.set_index(["region", "date"])[[pred_col, col]].rename(columns={pred_col: "pred_ols", col: "resid"})


def align_to_meta(table, meta):
    """Rows of table in the order of meta (region, date); NaN where the table has no row (e.g. before 2019-01-01)."""
    return table.reindex(pd.MultiIndex.from_frame(meta[["region", "date"]])).reset_index(drop=True)


def resid_report(resid_hat, meta, obs_ri, table, resid_sd=1.0):
    """MAPE (%) of  pred_ols * exp(resid_hat * resid_sd)  against actual demand, per region and mean of regions.
    resid_hat is the model output in the scaled residual units (residual / resid_sd). resid_hat = 0 gives plain OLS."""
    t = align_to_meta(table, meta)
    pred = t["pred_ols"].to_numpy() * np.exp(np.asarray(resid_hat, dtype=float).ravel() * resid_sd)
    act = actual_mu(meta, obs_ri)
    d = pd.DataFrame({"region": meta["region"].to_numpy(), "pred": pred, "actual": act}).dropna()
    d["ape"] = 100 * (d.pred - d.actual).abs() / d.actual
    d["ae"] = (d.pred - d.actual).abs()
    out = d.groupby("region").agg(MAPE=("ape", "mean"), MAE_MU=("ae", "mean"), days=("ape", "size"))
    out = out.reindex([r for r in REGION_ORDER if r in out.index])
    out.loc["mean_of_regions"] = [out["MAPE"].mean(), out["MAE_MU"].mean(), out["days"].sum()]
    return out.round(2)
