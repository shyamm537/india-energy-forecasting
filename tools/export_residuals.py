"""Exports out-of-sample (rolling back-test) residuals of the v2 daily model for the LSTM.
Final model: gap 2, forecast weather + observed weather of D-2 + festival flags. Two back-tests (no AR / with AR), start 2019-01-01, refit every d2.REFIT_DAYS days.
Resumable: run repeatedly until it prints 'wrote'."""
import sys, os
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import evaluate as ev, load, daily_v2 as d2, festivals

CACHE = os.environ.get("RES_CACHE", "/tmp/res")
os.makedirs(CACHE, exist_ok=True)
obs = load.build_features()
fc = load.build_features(weather_path="weather_features_forecast_lead2.csv")
df = festivals.add_flags(d2.add_lagged_weather(fc, obs, 2), festivals.model_dates())
O2 = [f"o2_{f}" for f in d2.WEATHER]
W = d2.WEATHER + O2 + festivals.FLAGS
runs = {"ols": d2.make_daily(gap=2, weather=W, ar=False), "olsar": d2.make_daily(gap=2, weather=W, ar=True)}
res = {}
for n, fn in runs.items():
    res[n] = ev.backtest(fn, df, "2019-01-01", d2.REFIT_DAYS, os.path.join(CACHE, f"{n}.pkl"), budget=70)
    print(n, "done" if res[n] is not None else "not finished")
if all(v is not None for v in res.values()):
    a, b = res["ols"], res["olsar"]
    out = pd.DataFrame({"energy": a["actual"], "pred_ols": a["forecast"], "pred_olsar": b["forecast"]})
    out["log_actual"] = np.log(out["energy"])
    out["resid_ols"] = out["log_actual"] - np.log(out["pred_ols"])
    out["resid_olsar"] = out["log_actual"] - np.log(out["pred_olsar"])
    out["ar_corr"] = out["resid_ols"] - out["resid_olsar"]
    out = out.reset_index().sort_values(["region", "date"])
    # the named copy says which model the residuals come from; residuals_v2.csv is always the current one
    named = f"residuals_v2_refit{d2.REFIT_DAYS}_festivals.csv"
    for path in (named, "residuals_v2.csv"):
        out.to_csv(path, index=False)
    print("wrote residuals_v2.csv and", named, out.shape, out["date"].min().date(), out["date"].max().date())
    ok = out.dropna()
    for c in ["ols", "olsar"]:
        print(c, "MAPE", round((100 * (ok["pred_" + c] - ok["energy"]).abs() / ok["energy"]).mean(), 3),
              "resid mean", round(ok["resid_" + c].mean(), 5), "sd", round(ok["resid_" + c].std(), 4))
