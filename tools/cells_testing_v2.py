CELLS = [
("md", """# testing_v2: archived weather forecasts against observed weather

Question: how good are the JMA GSM forecasts issued 2 days ahead (Open-Meteo Previous Runs API, `*_previous_day2`) compared with the observed (ERA5) weather, for the five features the daily model uses? Both sets of city files go through the same code (`weather_features.py`: same bases, same city weights).

The forecasts feed the daily demand estimate due 10:00 the day before (CERC, *Indian Electricity Grid Code Regulations, 2023*, Reg 32(2)(h), Table 5)."""),
("code", """import sys, os
sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from load import get_paths, REGIONS
paths = get_paths()
root = os.path.dirname(paths["WEATHER_DATA"])
obs = pd.read_csv(paths["WEATHER_DATA"], index_col=0, parse_dates=True)
fc = pd.read_csv(os.path.join(root, "weather_features_forecast_lead2.csv"), index_col=0, parse_dates=True)
FEATS = ["t_max_w", "cdd_w", "cdd_3d", "precip_w", "rain_share"]
common = obs.index.intersection(fc.index)
print("days in common:", len(common), common.min().date(), "to", common.max().date())
print("days with missing forecast precipitation:", int(fc.loc[common, [f"{r}_precip_w" for r in REGIONS]].isna().any(axis=1).sum()))"""),
("md", """## 1. Accuracy by region and feature

Correlation (r), bias (forecast minus observed) and RMSE over all common days. Daily-mean precipitation is in mm and `rain_share` is the weighted share of the region's cities with rain; `cdd_w` and `cdd_3d` are cooling degree days."""),
("code", """rows = []
for r in REGIONS:
    for f in FEATS:
        c = f"{r}_{f}"
        d = pd.concat([obs.loc[common, c], fc.loc[common, c]], axis=1, keys=["o", "f"]).dropna()
        rows.append({"region": r, "feature": f, "r": d.o.corr(d.f), "bias": (d.f - d.o).mean(),
                     "rmse": np.sqrt(((d.f - d.o) ** 2).mean()), "obs_sd": d.o.std(), "n": len(d)})
acc = pd.DataFrame(rows)
acc.pivot(index="region", columns="feature", values="r").loc[REGIONS, FEATS].round(2)"""),
("code", """acc.assign(rel_rmse=acc.rmse / acc.obs_sd).pivot(index="region", columns="feature", values="rel_rmse").loc[REGIONS, FEATS].round(2)"""),
("code", """acc.pivot(index="region", columns="feature", values="bias").loc[REGIONS, FEATS].round(2)"""),
("md", """`rel_rmse` above is RMSE divided by the standard deviation of the observed feature: 0 is perfect and about 1.4 is as bad as a random forecast with the same spread."""),
("md", """## 2. Forecast against observed, one region per panel (cooling degree days and rainfall)"""),
("code", """fig, ax = plt.subplots(2, 5, figsize=(18, 6.5))
for j, r in enumerate(REGIONS):
    for i, f in enumerate(["cdd_w", "precip_w"]):
        d = pd.concat([obs.loc[common, f"{r}_{f}"], fc.loc[common, f"{r}_{f}"]], axis=1, keys=["o", "f"]).dropna()
        ax[i, j].scatter(d.o, d.f, s=2, alpha=.25)
        m = max(d.o.max(), d.f.max()); ax[i, j].plot([0, m], [0, m], "k", lw=.8)
        ax[i, j].set_title(f"{r}  {f}"); ax[i, j].set_xlabel("observed"); ax[i, j].set_ylabel("forecast")
fig.suptitle("2-day-lead JMA forecast against observed (ERA5), daily regional features")
fig.tight_layout()"""),
("md", """## 3. Does the forecast error depend on the year or the season?"""),
("code", """e = pd.DataFrame({r: (fc.loc[common, f"{r}_cdd_w"] - obs.loc[common, f"{r}_cdd_w"]).abs() for r in REGIONS})
by_year = e.groupby(e.index.year).mean().round(2)
by_year"""),
("code", """by_month = e.groupby(e.index.month).mean().round(2)
by_month"""),
("md", """## 4. The missing precipitation days

Every city file lacks precipitation for 13 Apr 18:00 to 26 Apr 2026 (318 hours, 14 days). The other three variables are complete. The features code keeps these days missing (`min_count=24`), so the daily test skips them instead of treating them as dry."""),
("code", """miss = fc.index[fc[[f"{r}_precip_w" for r in REGIONS]].isna().any(axis=1)]
print(len(miss), "days, first", miss.min().date(), "last", miss.max().date())
miss[(miss < "2026-04-13") | (miss > "2026-04-27")]"""),
("md", """## 6. How much could observed weather from D-2 add?

At the 10:00 D-1 deadline the weather of D-2 is already observed, just like the demand of D-2. Test: add the five observed features of D-2 (`o2_*`) to the daily model (demand known through D-2, per-region OLS, back-test from 2019 with a refit every 7 days), alone and next to the forecast weather. Differences are judged with the paired block bootstrap (30-day blocks), shown as the mean gap in MAPE points (first model minus second, so negative means the first is better), its 95% interval, and the share of resamples where the second model is better."""),
("code", """import pickle
from load import build_features
from evaluate import backtest, evaluate, paired_diff
from daily_v2 import make_daily, add_lagged_weather, WEATHER, REFIT_DAYS
CACHE = os.environ.get("RESULT_CACHE", "/tmp")
obs_df = build_features()
fc_df = build_features(weather_path=os.path.join(root, "weather_features_forecast_lead2.csv"))
O2 = [f"o2_{f}" for f in WEATHER]
df_o = add_lagged_weather(obs_df, obs_df, 2)
df_f = add_lagged_weather(fc_df, obs_df, 2)
runs = {"no weather": (make_daily(weather=[]), df_o),
        "observed weather of D-2 only": (make_daily(weather=O2), df_o),
        "forecast weather only": (make_daily(), df_f),
        "forecast + observed weather of D-2": (make_daily(weather=WEATHER + O2), df_f)}
raw = {}
for n, (fn, d) in runs.items():
    raw[n] = backtest(fn, d, "2019-01-01", REFIT_DAYS, os.path.join(CACHE, "t2_" + n.replace(" ", "_").replace("+", "and") + ".pkl"))
def tab(n):
    r = raw[n]
    ape = (100 * (r.forecast - r.actual).abs() / r.actual).unstack("region")
    return ape.mean()
t = pd.DataFrame({n: tab(n) for n in runs}).T
t["mean_of_regions"] = t.mean(axis=1)
t.round(2)"""),
("code", """pairs = [("observed weather of D-2 only", "no weather"), ("forecast + observed weather of D-2", "forecast weather only"),
         ("forecast weather only", "no weather")]
pd.DataFrame([dict(zip(["gap", "low", "high", "share_second_better"], paired_diff(raw[a], raw[b]))) | {"model": a, "against": b} for a, b in pairs]).set_index(["model", "against"]).round(3)"""),
("md", """**Reading it.** Observed weather of D-2 on its own is worth about 0.06 points (3.62 to 3.55) and the interval excludes zero, so it is a small but detectable gain. Next to the forecast it adds about 0.06 points (3.15 to 3.09) and the interval excludes zero, so it is a real but small gain: the recent observed level corrects some of the forecast's bias. The forecast itself is worth about 0.46 points over no weather. (Runs here use no AR(1) correction.) The model notebook (`03_models_v2.ipynb`) includes the combined version."""),
("md", """## 5. Takeaway

* Temperature features track the observed ones well: correlation 0.90 to 0.97 for `t_max_w`, `cdd_w` and `cdd_3d`. Forecast daily maximum is 0.2 to 1.6 C too cool on average, and cooling degree days are off by -0.35 to +0.24.
* Rainfall is harder: correlation 0.62 to 0.84 for `precip_w` and 0.79 to 0.93 for `rain_share`, with NER weakest.
* Cooling degree day errors peak in March to June in NR and WR, and NR and WR errors grew in 2025 to 2026.
* This is why forecast weather recovers only part of the gain from perfect weather in `03_models_v2.ipynb` (3.15% against 2.81%, and 3.62% with no weather)."""),
]
