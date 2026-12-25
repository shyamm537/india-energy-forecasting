CELLS = [
("md", """## Does a Box-Cox transform beat the log?

The daily OLS predicts log demand, and the demand-based inputs (lags, YoY average) are logs too. The log is the Box-Cox transform with lambda = 0, and lambda was never fitted. Test: replace the log by Box-Cox with lambda = 0, 0.25, 0.5, 0.75 and 1 (1 = no transform, plain demand) in the daily model with forecast weather + observed weather of D-2 (before the festival flags were added), everything else equal. The back-test starts in 2019 and refits every 7 days, as in the rest of this notebook. The model copy is `src/boxcox_test.py`."""),
("code", """import sys, os, pickle
sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from load import get_paths, build_features, REGIONS
from evaluate import evaluate, backtest, paired_diff
from daily_v2 import WEATHER, REFIT_DAYS, add_lagged_weather
from boxcox_test import make_daily_bc

BC_CACHE = os.environ.get("BC_CACHE", "/tmp/bc")
os.makedirs(BC_CACHE, exist_ok=True)
_paths = get_paths()
_root = os.path.dirname(_paths["WEATHER_DATA"])
_obs = build_features()
_fc = build_features(weather_path=os.path.join(_root, "weather_features_forecast_lead2.csv"))
df_bc = add_lagged_weather(_fc, _obs, 2)
O2 = [f"o2_{f}" for f in WEATHER]
LAMS = [0, 0.25, 0.5, 0.75, 1.0]
raw_bc = {}
tab_bc = {}
for lam in LAMS:
    fn = make_daily_bc(lam, weather=WEATHER + O2)
    cache = os.path.join(BC_CACHE, f"lam{float(lam)}.pkl")
    raw_bc[lam] = backtest(fn, df_bc, "2019-01-01", REFIT_DAYS, cache)
    tab_bc[lam] = evaluate(fn, df=df_bc, start="2019-01-01", step=REFIT_DAYS, cache=cache)
pd.DataFrame({lam: tab_bc[lam].loc["mean_of_regions"].drop("n_missing_forecasts") for lam in LAMS}).T.rename_axis("lambda")"""),
("code", """pd.DataFrame({lam: tab_bc[lam]["all"].loc[REGIONS] for lam in LAMS}).T.rename_axis("lambda")"""),
("code", """rows = []
for lam in LAMS[1:]:
    g, lo, hi, share = paired_diff(raw_bc[lam], raw_bc[0])
    rows.append({"lambda": lam, "gap vs log": g, "low": lo, "high": hi, "share log better": share})
pd.DataFrame(rows).set_index("lambda")"""),
("md", """**Reading it.** The best lambda is about 0.5 (3.08 against 3.09 for the log), a gain of about 0.01 MAPE points. The paired block-bootstrap interval only just excludes zero at 0.25 and 0.5, and it includes zero at 0.75 and 1; even the untransformed level is within 0.01 of the log. So the choice of transform barely matters for this model, and a fitted lambda is not worth pursuing. The log stays (it is also the natural scale for a percentage error)."""),
]
