CELLS = [
("md", """# 03 Models, version 2: demand estimates at the IEGC 2023 deadlines

Version 1 (`02_models.ipynb`) forecast a day ahead using yesterday's demand and the previous day's observed weather. That is not what a grid operator can do: the IEGC 2023 (Regulation 32(2)(h), Table 5) fixes when each demand estimate is due.

| Estimate | Due | Newest demand known | Gap to the day forecast |
|---|---|---|---|
| Daily | 10:00 the previous day | D-2 (D-1 is not over) | 2 days |
| Weekly | first working day of the previous week | the Sunday before that Monday | 8 to 14 days |
| Monthly | 5th of the previous month | 4th of the previous month | about 27 to 58 days |
| Yearly | 30 September of the previous year | 29 September | 94 to 458 days |

**Timing assumption.** The estimate is assumed to be made at 00:00 on D-1, which leaves time for checks before the 10:00 deadline. At that moment demand and observed weather are known through D-2 (the data is daily, so the cut-off cannot be placed more finely), and the weather forecast is the one issued 2 days before day D.

**Source:** Central Electricity Regulatory Commission, *Indian Electricity Grid Code Regulations, 2023* (notification effective 1 Oct 2023), Regulation 32(2)(h), Table 5, demand-estimate timelines. Text: https://www.cercind.gov.in/Regulations/180-Regulations.pdf; overview: Grid-India, *IEGC 2023* presentation (https://cer.iitk.ac.in/assets/downloads/CBP/presentation/Day2/IEGC_2023.pdf).

Each horizon is its own series with its own accuracy. Weather forecasts reach only the daily one; the others lean on the demand history. Errors are MAPE in %: daily estimates on each day, the other three on the period total (week, month, year), which is what the table asks for.

**Code:** `src/daily_v2.py` (daily), `src/festivals.py` (festival flags), `src/horizons.py` (weekly, monthly, yearly), `src/weather_features.py` (weather features from city files), `src/evaluate.py` (back-test harness with a leak check that allows for the 2-day gap)."""),
("md", """**Metric: why MAPE.** Errors are reported as MAPE, the mean of |forecast - actual| / actual in percent. It is the usual measure in load forecasting: in a meta-analysis of short-term load forecasting studies, Hopf, Hartstang and Staake (2023, *Meta-Regression Analysis of Errors in Short-Term Electricity Load Forecasting*, ACM e-Energy '23, arXiv:2305.18550) found that 77.2% of the studies reported MAPE and only 12.7% NRMSE. They note that absolute metrics (MAE, RMSE) cannot be compared across studies because they depend on the scale of the data. The same holds here: the five regions differ a lot in size, and a percentage error lets them sit in one table and be averaged.

*Limits.* MAPE divides by the actual value, so (a) for demand, which is always positive, an under-forecast can cost at most 100% while an over-forecast has no upper limit, so MAPE penalises over-forecasts a little more and slightly favours models that forecast low (for one actual, the same absolute miss up or down costs the same; the asymmetry shows only when comparing, say, a forecast of half the actual with one of double the actual); at our errors of about 3% this effect is negligible; (b) days with low demand weigh more than days with high demand. The mean of the five regions' MAPE treats every region equally whatever its size."""),
("code", """import sys, os, pickle
sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import matplotlib.pyplot as plt
from load import get_paths, load_energy, load_covid_levels, build_features, REGIONS
from evaluate import evaluate, check_no_leak, backtest, paired_diff
from daily_v2 import make_daily, WEATHER, REFIT_DAYS
from horizons import run_horizon, mape_table

paths = get_paths()
energy = load_energy(paths["ENERGY_DATA"])
covid = load_covid_levels(paths["COVID_DATA"], energy)
CACHE = os.environ.get("RESULT_CACHE", "")
BUDGET = float(os.environ["RUN_BUDGET"]) if os.environ.get("RUN_BUDGET") else None
RESULTS = {}

def run(name, fn, df=None, gap=2, start="2019-01-01"):
    f = os.path.join(CACHE, "v2_" + name.replace("/", "-").replace(" ", "_").replace("'", "") + ".pkl") if CACHE else ""
    if f and os.path.exists(f):
        RESULTS[name] = pickle.load(open(f, "rb"))
    else:
        check_no_leak(fn, df=df, gap=gap)
        RESULTS[name] = evaluate(fn, df=df, start=start, step=REFIT_DAYS, cache=(f + ".bt") if f else None, budget=BUDGET)
        if RESULTS[name] is None:
            raise RuntimeError("time budget reached; run the notebook again to continue (results are cached)")
        if f:
            pickle.dump(RESULTS[name], open(f, "wb"))
    return RESULTS[name].drop(columns="n_missing_forecasts")"""),
("md", """## 1. Daily estimate: demand known through D-2

**Baselines under the real timing.** "Yesterday" is not available (D-1 is not over at 10:00). The available naive forecasts are the demand of 2 days earlier and of 7 days earlier.

**Back-test.** The models are refitted every 7 days on all the data known at that point, then forecast each day of the following week. The comparison of refit intervals behind the 7 days is at the end of section 2. The demand of D-1 is not known at the deadline, so each fit also leaves out the day before its first forecast day."""),
("code", """def lag_naive(n):
    def f(train, test):
        full = pd.concat([train, test])["energy"]
        return full.groupby(level="region").shift(n).loc[test.index]
    f.__name__ = f"lag{n}"
    return f

run("naive: demand 2 days earlier", lag_naive(2))"""),
("code", """run("naive: demand 7 days earlier", lag_naive(7))"""),
("md", """**Model with the new timing and no weather.** Per-region OLS on log demand with lags 2, 7, 357, 364, 371, the 357/364/371 average x growth (growth measured to D-2), and day-of-week dummies. COVID inputs stay out (decided in version 1)."""),
("code", """run("no weather", make_daily(weather=[]))"""),
("md", """**Best case: observed weather on the target day.** Not usable live (it needs a perfect weather forecast), but it sizes what forecasts could add."""),
("code", """run("observed same-day weather", make_daily())"""),
("md", """**Best case with the festival flags.** The row above has no festival flags, so it is not like for like with the final model. This row adds the same flags to the same-day weather model: the best case the final model could reach with a perfect weather forecast."""),
("code", """from festivals import FLAGS, add_flags, model_dates
run("observed same-day weather + festival flags", make_daily(weather=WEATHER + FLAGS), df=add_flags(build_features(), model_dates()))"""),
("md", """**Cross-validation inside training.** At every refit the growth window (14, 28, 56 days) and the ridge strength (0 or 10) are chosen by blocked forward cross-validation on the training rows only (last 4 blocks of 90 days, each predicted by a fit on everything before it)."""),
("code", """cv_fn = make_daily(windows=(14, 28, 56), alphas=(0.0, 10.0), cv=True)
run("observed same-day weather, CV", cv_fn)"""),
]
