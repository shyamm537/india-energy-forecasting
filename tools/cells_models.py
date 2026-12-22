CELLS = [
("md", """# 02 Models: day-ahead back-tests

A running log of every model tried and its result, so the choices in the final report have evidence behind them.

**Setup.** Target = regional daily `EnergyMet` (MU). Day-ahead rolling-origin back-test: the model is refitted every 30 days on all data before that block, then forecasts each day of the block using only energy up to the day before. Error = MAPE (%). The first block is 2019-01-01 (the 371-day lag needs history). Periods: pre-COVID (to Feb 2020), COVID (Mar 2020 to Dec 2021), post-COVID (2022 on), recent (Jul 2022 to Dec 2025).

**Code.** `src/load.py` (feature table), `src/evaluate.py` (harness + leak check), `src/baselines.py`, `src/regression.py`.

**Caveat.** Weather features are *observed* weather. Same-day weather would need a weather forecast in a live day-ahead run, so same-day results are optimistic. Section 2 tests yesterday's weather instead."""),
("code", """import sys
sys.path.insert(0, "../src")
import pandas as pd
import matplotlib.pyplot as plt
from evaluate import evaluate, check_no_leak, yesterday, REGIONS
from baselines import seasonal_naive_364, seasonal_naive_yoy
from regression import make_regression

START = "2019-01-01"
RESULTS = {}

import os, pickle
CACHE = os.environ.get("RESULT_CACHE", "")

def run(name, fn):
    f = os.path.join(CACHE, name.replace("/", "-").replace(" ", "_").replace("'", "") + ".pkl") if CACHE else ""
    if f and os.path.exists(f):
        RESULTS[name] = pickle.load(open(f, "rb"))
    else:
        check_no_leak(fn)
        RESULTS[name] = evaluate(fn, start=START)
        if f:
            pickle.dump(RESULTS[name], open(f, "wb"))
    return RESULTS[name].drop(columns="n_missing_forecasts")"""),
("md", """## 1. Benchmarks (no fitting)"""),
("code", """run("yesterday", yesterday)"""),
("code", """run("seasonal naive lag 364", seasonal_naive_364)"""),
("code", """run("seasonal naive 357/364/371 avg x YoY", seasonal_naive_yoy)"""),
("md", """## 2. Regression: when is the weather measured?

Per-region OLS on log demand. Inputs: log demand at lags 1, 7, 357, 364, 371, log of (mean of 357/364/371 x YoY growth), day-of-week dummies, weighted COVID stay-at-home level, and the 11 weather features. Three variants: no weather, yesterday's weather (available at forecast time), and same-day weather (needs a weather forecast live)."""),
("code", """run("OLS, no weather", make_regression(0.0, weather=False))"""),
("code", """run("OLS, yesterday's weather", make_regression(0.0, weather_shift=1))"""),
("code", """run("OLS, same-day weather", make_regression(0.0, weather_shift=0))"""),
("md", """## 3. Ridge (yesterday's weather)

Features are standardised, so alpha is on a common scale. Larger alpha shrinks all coefficients."""),
("code", """for a in (1.0, 10.0, 100.0):
    run(f"ridge a={a:g}, yesterday's weather", make_regression(a, weather_shift=1))
RESULTS["ridge a=10, yesterday's weather"].drop(columns="n_missing_forecasts")"""),
("md", """## 4. Coefficients (OLS, yesterday's weather, fitted on 2019 onwards)

Standardised coefficients: the change in log demand for a one-standard-deviation rise in the input. t-values use ordinary standard errors, so they overstate precision (daily errors are autocorrelated); use them as a ranking."""),
("code", """from regression import fit_coefficients
coef, tval = fit_coefficients(weather_shift=1)
coef"""),
("code", """tval"""),
("md", """**Reading it.**
- `lag1` dominates everywhere (0.14 to 0.19; t of 50 to 110). Every other lag has an effect 10 to 100 times smaller.
- Day-of-week effects are clear and consistent: Sunday (`dow6`) is lowest, most of all in SR.
- `t_mean_w`, `cdd_w` and `hdd_w` are close to the same information (for WR and SR the heating and cooling bases are equal, so they are exactly collinear with `t_mean_w`). Their individual coefficients are not interpretable, and `cdd_w` / `cdd_3d` have opposite signs for the same reason. Collinearity does not hurt forecasts, but it does mean the t-values here cannot decide what to drop. Section 5 tests that directly."""),
("md", """## 5. Ablations: drop a group of inputs, see what the error does

Same OLS with yesterday's weather (reference: 2.37 mean of regions). A group is worth keeping only if dropping it raises the error."""),
("code", """GROUPS = {
    "drop lag 357/364/371": ["lag357", "lag364", "lag371"],
    "drop all yearly lags (incl. YoY avg)": ["lag357", "lag364", "lag371", "yoy_avg"],
    "drop lag 7": ["lag7"],
    "drop covid_c6": ["covid_c6"],
    "drop t_mean_w": ["t_mean_w"],
    "drop hdd_w + t_spread": ["hdd_w", "t_spread"],
    "drop humidity (wb_w, rh_w)": ["wb_w", "rh_w"],
    "drop rain (precip_w, rain_share)": ["precip_w", "rain_share"],
    "drop cloud_w": ["cloud_w"],
    "drop cdd_3d": ["cdd_3d"],
}
for label, cols in GROUPS.items():
    run("ablation: " + label, make_regression(0.0, weather_shift=1, drop=cols))
base = RESULTS["OLS, yesterday's weather"].loc["mean_of_regions", ["all", "recent"]]
abl = pd.DataFrame({k: v.loc["mean_of_regions", ["all", "recent"]] for k, v in RESULTS.items() if k.startswith("ablation")}).T
abl["change vs full (all)"] = (abl["all"] - base["all"]).round(2)
abl.sort_values("change vs full (all)")"""),
("md", """**What the ablations say (mean of regions, reference 2.37):**
- **Dropping the COVID level makes the model better (2.31), and the gain is all in the COVID period** (2.80 to 2.53; WR 2.28 to 1.76). The reason is probably that yesterday's demand already carries the lockdown effect, and a straight-line effect of the 0-3 level is a poor fit to a jump that only shows at level 3 (report section 6). This is a hypothesis; a level-3 indicator is the obvious thing to try instead.
- **`cdd_3d` is the most useful single weather input** (dropping it costs +0.06), followed by the yearly-lag group (+0.05 for all four together). Dropping only 357/364/371 costs +0.01, so the YoY average carries almost all of that signal.
- **Free to drop:** `t_mean_w`, `hdd_w` + `t_spread`, `cloud_w` (all +0.00), humidity (-0.01) and lag 7 (+0.01). Rain is +0.01.
- Differences of 0.01 are inside noise, so a "drop" only counts when the error doesn't rise. The groups were dropped one at a time. Dropping several together has not been tested."""),
("md", """## 6. Pruned model, and is a gap real or noise?

Per Shyam's decision: drop the COVID level, and the weather inputs that added nothing (`t_mean_w`, `hdd_w`, `t_spread`, `cloud_w`) or got slightly better without them (`wb_w`, `rh_w`). Rain and lag 7 stay for now (+0.01 each).

To judge whether a small gap is noise, `paired_diff` compares two models day by day and builds a 95% interval with a block bootstrap (30-day blocks, because errors on neighbouring days are correlated). If the interval includes 0, the gap is not distinguishable from noise."""),
("code", """from evaluate import backtest, paired_diff
PRUNED_DROP = ["covid_c6", "t_mean_w", "hdd_w", "t_spread", "cloud_w", "wb_w", "rh_w"]
pruned = make_regression(0.0, weather_shift=1, drop=PRUNED_DROP)
run("PRUNED OLS, yesterday's weather", pruned)"""),
("code", """import os, pickle
def bt(name, fn):
    f = os.path.join(CACHE, "bt_" + name.replace(" ", "_").replace("'", "") + ".pkl") if CACHE else ""
    if f and os.path.exists(f):
        return pickle.load(open(f, "rb"))
    r = backtest(fn, start=START)
    if f:
        pickle.dump(r, open(f, "wb"))
    return r

bt_full = bt("full", make_regression(0.0, weather_shift=1))
bt_pruned = bt("pruned", pruned)
bt_norain = bt("pruned_no_rain", make_regression(0.0, weather_shift=1, drop=PRUNED_DROP + ["precip_w", "rain_share"]))
bt_nolag7 = bt("pruned_no_lag7", make_regression(0.0, weather_shift=1, drop=PRUNED_DROP + ["lag7"]))
bt_yday = bt("yesterday", yesterday)
rows = {
    "full -> pruned": paired_diff(bt_full, bt_pruned),
    "pruned -> pruned without rain": paired_diff(bt_pruned, bt_norain),
    "pruned -> pruned without lag 7": paired_diff(bt_pruned, bt_nolag7),
    "yesterday -> pruned": paired_diff(bt_yday, bt_pruned),
}
pd.DataFrame(rows, index=["gap (MAPE pts, + = second better)", "95% low", "95% high", "P(second better)"]).T"""),
("md", """**Is the pruning real or noise?** Paired day-by-day comparison with a block-bootstrap 95% interval (mean gap in MAPE points, positive = second model better):
- Full model to pruned: +0.06 [0.01, 0.13]. A real but small gain, and it comes from the COVID period.
- Pruned to pruned without rain: -0.02 [-0.04, -0.01]. Dropping rain makes it worse, so rain stays. Same for lag 7 (-0.01 [-0.02, -0.005]), which stays.
- Yesterday to pruned: +0.58 [0.52, 0.64]. Clearly real.
So the 0.01 differences from section 5 do matter once errors are compared day by day; they are small but the intervals exclude zero. The intervals assume the back-test days are representative, which they are not for COVID."""),
("md", """## 7. ARIMA-style correction on the OLS residuals

Question: is there autocorrelation left in the pruned model's errors that a time-series model could use? First the diagnostic: autocorrelation of the out-of-sample log errors, `log(actual / forecast)`."""),
("code", """import numpy as np
err = np.log(bt_pruned.actual / bt_pruned.forecast).unstack("region").dropna()
def acf(x, k):
    x = x - x.mean()
    return (x[k:] * x[:-k]).sum() / (x * x).sum()
lags = [1, 2, 3, 7, 14, 28, 364]
pd.DataFrame({r: [acf(err[r].values, k) for k in lags] for r in err}, index=lags).round(2)"""),
("md", """Lag 1 is 0.10 to 0.19 and lag 2 is slightly negative (-0.03 to -0.12); everything beyond is about zero, including the weekly lag (7) and the yearly lag (364). That is a small, short-memory pattern: an AR(1) or AR(2) on the residuals could capture a little of it. A rough ceiling: lag-1 correlation of 0.19 explains under 4% of the error variance, so expect a gain of a few hundredths of a MAPE point, not more.

Method: fit the OLS, then an AR(p) on its training residuals by least squares; forecast = OLS prediction x exp(AR correction from the residuals of the previous days, which are known at forecast time). MA terms are not included because they need maximum-likelihood fitting (`statsmodels`), which isn't installed where these were run."""),
("code", """from regression import make_regression_ar
for p in (1, 2, 7):
    run(f"PRUNED OLS + AR({p}) on residuals", make_regression_ar(p, drop=PRUNED_DROP))"""),
("code", """bt_ar1 = bt("pruned_ar1", make_regression_ar(1, drop=PRUNED_DROP))
bt_ar2 = bt("pruned_ar2", make_regression_ar(2, drop=PRUNED_DROP))
pd.DataFrame({"pruned -> + AR(1)": paired_diff(bt_pruned, bt_ar1), "pruned -> + AR(2)": paired_diff(bt_pruned, bt_ar2)},
             index=["gap (MAPE pts, + = AR better)", "95% low", "95% high", "P(AR better)"]).T"""),
("md", """## 8. p-values for the coefficients (pruned model)

As in R's `summary(lm(...))`: coefficient / standard error = t, and a p-value from it. Two cautions. (1) Ordinary standard errors assume independent errors, which daily demand does not have, so they are too small and the p-values too optimistic. Newey-West (HAC) standard errors allow for autocorrelation up to 7 days and are what `statsmodels` gives with `cov_type="HAC"`. (2) p-values only say a coefficient differs from zero in this sample; they do not say it improves out-of-sample forecasts. The back-test comparisons in sections 5 to 7 answer that question, so use both."""),
("code", """from regression import fit_coefficients_hac
coef_p, t_ols_p, t_hac_p, p_hac = fit_coefficients_hac(weather_shift=1, drop=PRUNED_DROP)
t_hac_p"""),
("code", """p_hac"""),
("code", """print("Share of inputs with p < 0.05, ordinary t vs HAC t (pruned model, all regions):")
print("ordinary:", round(float((t_ols_p.abs() > 1.96).values.mean()), 2), "| HAC:", round(float((t_hac_p.abs() > 1.96).values.mean()), 2))
(t_ols_p.abs() / t_hac_p.abs()).round(2).median()"""),
("md", """**Reading the AR results (section 7):** an AR correction on the residuals helps a little and consistently. Mean MAPE goes from 2.31 to 2.26 with AR(1) (gap +0.044 [0.037, 0.052]) and 2.27 with AR(2). AR(7) gives 2.26 too, so more lags add nothing. AR(1) is the one to keep. The gain is small, as the residual autocorrelation (0.1 to 0.19 at lag 1) predicted.

**Reading the p-values (section 8, HAC):** `lag1`, the day-of-week effects (except Tuesday in NER), `cdd_w` and `cdd_3d` are significant in every region. The yearly lags are mixed: `lag357` is insignificant in 4 of 5 regions, and `lag364`, `lag371` are significant only in some regions. The YoY average is significant in 4 of 5 (p about 0.09 in WR). Rain and `t_max_w` matter in some regions and not others (NER barely responds to any of them except cooling degree days). With collinear inputs a p-value only says whether an input adds anything on top of the others, so a high p-value alone is a reason to test dropping it, not to drop it."""),
("md", """## 9. Follow-ups: stationarity of the residuals, MA terms, COVID level-3 indicator

**Stationarity.** ADF has the null "unit root" (reject = stationary, statistic below -2.86 at 5%); KPSS has the null "stationary" (reject = non-stationary, statistic above 0.463 at 5%). Both are run on the pruned model's out-of-sample log errors."""),
("code", """from diagnostics import adf, kpss, ADF_CRIT, KPSS_CRIT
rows = {}
for r in err:
    t, k = adf(err[r].values)
    rows[r] = {"ADF t-stat": round(t, 1), "ADF lags": k, "KPSS stat": round(kpss(err[r].values), 3)}
print("critical values:  ADF", ADF_CRIT, " KPSS", KPSS_CRIT)
pd.DataFrame(rows)"""),
("md", """**MA terms.** AR(p) and ARMA(p, q) fitted to the OLS residuals with the Hannan-Rissanen two-step method (a long AR gives innovation estimates; then least squares on own lags and lagged innovations). Compared with AR(1) day by day."""),
("code", """for p, q in ((1, 1), (2, 1), (1, 2)):
    run(f"PRUNED OLS + ARMA({p},{q}) on residuals", make_regression_ar(p, drop=PRUNED_DROP, q=q))"""),
("code", """bt_arma11 = bt("pruned_arma11", make_regression_ar(1, drop=PRUNED_DROP, q=1))
bt_arma21 = bt("pruned_arma21", make_regression_ar(2, drop=PRUNED_DROP, q=1))
pd.DataFrame({"AR(1) -> ARMA(1,1)": paired_diff(bt_ar1, bt_arma11), "AR(1) -> ARMA(2,1)": paired_diff(bt_ar1, bt_arma21)},
             index=["gap (MAPE pts, + = ARMA better)", "95% low", "95% high", "P(ARMA better)"]).T"""),
("md", """**COVID level-3 indicator.** Replace the straight-line COVID level by a hinge, `max(level - 2, 0)`: zero unless the region is near full stay-at-home. It was tested against the pruned model (no COVID input) and against the straight-line level."""),
("code", """hinge_drop = [c for c in PRUNED_DROP if c != "covid_c6"] + ["covid_c6"]   # linear level stays dropped
run("PRUNED + COVID hinge (level-3)", make_regression(0.0, weather_shift=1, drop=hinge_drop, covid_hinge=True))
bt_hinge = bt("pruned_hinge", make_regression(0.0, weather_shift=1, drop=hinge_drop, covid_hinge=True))
pd.DataFrame({"pruned -> pruned + hinge": paired_diff(bt_pruned, bt_hinge)},
             index=["gap (MAPE pts, + = hinge better)", "95% low", "95% high", "P(hinge better)"]).T"""),
("md", """**Results of the follow-ups:**
- **Stationarity: the residuals are stationary.** ADF t-statistics are -12 to -37 (5% critical value -2.86), so a unit root is rejected in every region. KPSS statistics are 0.12 to 0.25, below the 5% critical value of 0.463, so stationarity is not rejected. Both tests agree, and the AR fits did not need differencing.
- **MA terms add nothing.** ARMA(1,1) 2.26, ARMA(2,1) and (1,2) 2.27, against AR(1) at 2.26. The paired gaps are -0.002 [-0.007, 0.003] and -0.007 [-0.016, 0.001]: the intervals include zero or are slightly negative, so the extra terms are noise. AR(1) stays. Fitted with Hannan-Rissanen, not maximum likelihood, so a full ML ARIMA could differ slightly, but the gap to AR(1) is too small for that to change the conclusion.
- **The level-3 COVID indicator does not help.** With the hinge the error is 2.36, against 2.31 without any COVID input (gap -0.049 [-0.114, -0.009], so it is worse, and the COVID-period error rises from 2.53 to 2.74). This agrees with the reasoning that lag 1 already carries the lockdown effect, so no COVID input is needed."""),
("md", """## 10. Final model (version 1) and what it forecasts

**Version 1 model:** per-region OLS on log demand, day-ahead, using lags 1, 7, 357, 364, 371, the 357/364/371 average x YoY growth, day-of-week dummies and 5 weather features measured the previous day (`t_max_w`, `cdd_w`, `cdd_3d`, `precip_w`, `rain_share`), plus an AR(1) correction on the residuals. No COVID input, no ridge, no MA terms. Weather forecasts are left for a later version; the same-day-weather result (1.95 for the unpruned OLS) is the best case a perfect forecast could reach."""),
("code", """final = RESULTS["PRUNED OLS + AR(1) on residuals"].drop(columns="n_missing_forecasts")
compare = pd.DataFrame({
    "yesterday": RESULTS["yesterday"].loc[REGIONS + ["mean_of_regions"], "all"],
    "seasonal naive YoY": RESULTS["seasonal naive 357/364/371 avg x YoY"].loc[REGIONS + ["mean_of_regions"], "all"],
    "final model (v1)": final.loc[REGIONS + ["mean_of_regions"], "all"],
})
compare["improvement vs yesterday, %"] = (100 * (1 - compare["final model (v1)"] / compare["yesterday"])).round(0)
print("MAPE %, back-test 2019-01-01 to latest, day-ahead")
compare"""),
("code", """final"""),
("code", """fig, axes = plt.subplots(len(REGIONS), 1, figsize=(11, 11), sharex=True)
zoom = bt_ar1.loc[bt_ar1.index.get_level_values("date") >= "2025-09-01"]
for ax, reg in zip(axes, REGIONS):
    z = zoom.xs(reg, level="region")
    ax.plot(z.index, z.actual, label="actual", lw=1.4)
    ax.plot(z.index, z.forecast, label="day-ahead forecast", lw=1.2, ls="--")
    ax.set_ylabel(f"{reg} (MU)")
axes[0].legend(loc="upper right"); axes[0].set_title("Day-ahead forecast against actual demand, Sept to Dec 2025")
plt.tight_layout()"""),
("code", """e = (100 * (bt_ar1.forecast - bt_ar1.actual).abs() / bt_ar1.actual).unstack("region")
by_month = e.groupby(e.index.month).mean().round(2)
by_month.index.name = "month"
by_month"""),
("md", """## 11. Summary"""),
("code", """periods = ["all", "pre_covid", "covid", "post_covid", "recent"]
summary = pd.DataFrame({k: v.loc["mean_of_regions", periods] for k, v in RESULTS.items()}).T
summary.sort_values("all")"""),
("code", """recent = pd.DataFrame({k: v.loc[REGIONS, "recent"] for k, v in RESULTS.items()}).T
recent.sort_values("NR")"""),
("code", """show = ["yesterday", "seasonal naive 357/364/371 avg x YoY", "OLS, no weather",
        "OLS, yesterday's weather", "OLS, same-day weather"]
recent.loc[show].plot.bar(figsize=(10, 4)); plt.ylabel("MAPE % (2022-07 to 2025-12)"); plt.xticks(rotation=20, ha="right")
plt.title("Recent-period error by region"); plt.tight_layout()"""),
("md", """## Findings so far (mean of 5 regions, MAPE %, back-test from 2019)

- **Best usable model so far: OLS with yesterday's weather, 2.37 (2.31 without the COVID level, section 5).** It beats "yesterday" (2.89) by about 18% and is the honest day-ahead number, because yesterday's weather is known at forecast time.
- **Same-day weather improves it further to 1.95**, but that needs a weather forecast live. That gain (0.42 points) is roughly the ceiling of what a perfect weather forecast could add, so the live result will sit between 1.95 and 2.37.
- **Weather is worth about 0.08 points even when only yesterday's is used** (no weather 2.45 vs 2.37). Most of the benefit comes from today's weather.
- **Ridge does not help.** Alpha 1 matches OLS, alpha 10 and 100 are worse, so shrinkage is not what these models need. Plain OLS is the one to keep for now.
- **Seasonal naive on its own is a weak forecaster** (lag 364: 9.14; averaged with YoY: 5.94). Its value is as an input: the YoY term is one of the regression's features.
- **COVID months are the hardest** for every model (OLS yesterday-weather: 2.80 vs 2.29 pre-COVID).
- **NER is the weakest region** (3.28) and WR/SR the best (1.57, 1.76). NER has the smallest demand and the least weather coverage (81% of its state energy).

**Open next:** coefficients per region to prune lags and weather features, and a weather-forecast stand-in to size the live gap.""")
]
