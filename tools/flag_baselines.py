"""Reference models rerun with festival flags (7-day refits, back-test from 2019): no weather, observed same-day weather (best case), forecast weather only. Resumable."""
import sys, os
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import evaluate as ev, load, daily_v2 as d2, festivals as fe
CACHE = os.environ.get("FL_CACHE", "/tmp/fl"); os.makedirs(CACHE, exist_ok=True)
obs = load.build_features()
fc = load.build_features(weather_path="weather_features_forecast_lead2.csv")
md = fe.model_dates()
df_obs = fe.add_flags(d2.add_lagged_weather(obs, obs, 2), md)
df_fc = fe.add_flags(d2.add_lagged_weather(fc, obs, 2), md)
O2 = [f"o2_{f}" for f in d2.WEATHER]
runs = {"no weather + flags": (d2.make_daily(gap=2, weather=fe.FLAGS), df_obs),
        "observed same-day weather + flags (best case)": (d2.make_daily(gap=2, weather=d2.WEATHER + fe.FLAGS), df_obs),
        "forecast weather + flags": (d2.make_daily(gap=2, weather=d2.WEATHER + fe.FLAGS), df_fc),
        "forecast + D-2 observed + flags (final)": (d2.make_daily(gap=2, weather=d2.WEATHER + O2 + fe.FLAGS), df_fc)}
res = {}
for n, (fn, d) in runs.items():
    res[n] = ev.backtest(fn, d, "2019-01-01", d2.REFIT_DAYS, os.path.join(CACHE, n.replace(" ", "_").replace("+", "p") + ".pkl"), budget=45)
    if res[n] is None:
        print("not finished:", n); sys.exit()
def mape(r, a=None, b=None):
    r = r.dropna()
    if a: r = r[(r.index.get_level_values("date") >= a) & (r.index.get_level_values("date") <= b)]
    return (100 * (r.forecast - r.actual).abs() / r.actual).groupby("region").mean().mean()
# naive: demand 2 days earlier
e = obs["energy"].unstack("region"); lag2 = e.shift(2).stack().rename("forecast"); act = e.stack().rename("actual")
naive = pd.concat([act, lag2], axis=1).dropna(); naive = naive[naive.index.get_level_values("date") >= "2019-01-01"]
res["naive: demand 2 days earlier"] = naive.swaplevel().sort_index() if naive.index.names[0] == "date" else naive
rows = {n: [mape(r), mape(r, "2025-01-01", "2025-12-31"), mape(r, "2026-01-01", "2026-12-31")] for n, r in res.items()}
print(pd.DataFrame(rows, index=["all (2019 on)", "val 2025", "test 2026"]).T.round(3).to_string())
