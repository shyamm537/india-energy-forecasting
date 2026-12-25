exec(open("../tools/cells_models_v2.py").read())
CELLS += [
("md", """## 2. Daily estimate with archived weather forecasts

The 10:00 deadline on D-1 means the weather forecast for day D is at least a day old when it is used. The archived JMA GSM forecast issued **2 days before** the target day (Open-Meteo Previous Runs API, `*_previous_day2`, 28 cities, 2018 to 2026) is the usable stand-in. JMA GSM is the only model with complete hourly temperature, humidity, precipitation and cloud data for 2018 to 2025. The features are built exactly like the observed ones (same bases, same city weights) by `weather_features.py`.

**Data gap.** Every city file lacks precipitation for 13 Apr 18:00 to 26 Apr 2026 (318 hours; the archive itself is empty there). Those days keep a missing precipitation feature and are skipped by the test; they are not treated as dry."""),
("code", """FC_PATH = os.path.join(os.path.dirname(paths["WEATHER_DATA"]), "weather_features_forecast_lead2.csv")
df_fc = build_features(weather_path=FC_PATH)
run("JMA 2-day-lead forecast weather", make_daily(), df=df_fc)"""),
("md", """**Observed weather from D-2, alone and together with the forecast.** The weather of D-2 is complete at the 10:00 D-1 deadline, like the demand. `testing_v2.ipynb` (section 6) measured what it adds: alone it is worth little (3.62 to 3.55, a gain that is small but clear of noise) because yesterday's weather says little about today's demand once demand through D-2 is in the model, but next to the forecast it gives a small gain that is clearly different from noise in a paired block-bootstrap (3.15 to 3.09). The rows below put it in the model notebook."""),
("code", """from daily_v2 import add_lagged_weather
obs_df = build_features()
O2 = [f"o2_{f}" for f in WEATHER]
df_o2 = add_lagged_weather(obs_df, obs_df, 2)
df_both = add_lagged_weather(df_fc, obs_df, 2)
run("observed weather of D-2 only", make_daily(weather=O2), df=df_o2)"""),
("code", """run("forecast weather + observed weather of D-2", make_daily(weather=WEATHER + O2), df=df_both)"""),
("md", """**AR(1) correction on the residuals: with and without.** Version 1 added an AR(1) term (each day's error corrected by a fraction of an earlier error) and it helped there (2.31 to 2.26), because the newest residual was only 1 day old. Under the real timing the newest known residual is 2 days old and its correlation with today's is weak. The model is run with and without the term, on the same back-test days, and compared with a paired block-bootstrap."""),
("code", """run("forecast weather + observed weather of D-2, with AR(1)", make_daily(weather=WEATHER + O2, ar=True), df=df_both)"""),
("code", """def raw_bt(name, fn, df):
    f = os.path.join(CACHE, "v2_" + name.replace("/", "-").replace(" ", "_").replace("'", "") + ".pkl.bt")
    return backtest(fn, df, "2019-01-01", REFIT_DAYS, f)
a = raw_bt("forecast weather + observed weather of D-2, with AR(1)", make_daily(weather=WEATHER + O2, ar=True), df_both)
b = raw_bt("forecast weather + observed weather of D-2", make_daily(weather=WEATHER + O2), df_both)
g, lo, hi, share = paired_diff(a, b)
print(f"with AR(1) minus without AR(1), MAPE points: {g:.3f}  interval [{lo:.3f}, {hi:.3f}]  share of blocks where no-AR is better: {share:.2f}")
pd.DataFrame({"no AR(1)": RESULTS["forecast weather + observed weather of D-2"].loc[REGIONS + ["mean_of_regions"], "all"],
              "with AR(1)": RESULTS["forecast weather + observed weather of D-2, with AR(1)"].loc[REGIONS + ["mean_of_regions"], "all"]}).round(2)"""),
("md", """The AR(1) term is dropped from the daily model: it is slightly worse, and the difference is clearly different from noise. Every other daily row in this notebook is therefore run without it, except the re-check with festival flags below."""),
("md", """**How often to refit.** The same model is run with refit intervals from 1 day to 90 days, everything else equal and scored on the same days. The features do not depend on the refit date, so `src/refit_test.py` builds them once and only repeats the fit; its 7-day run gives the same forecasts as the back-test above. The second table is the paired block bootstrap: error at each interval minus the error at 7 days, so positive means 7 days is better."""),
("code", """import refit_test
X_final = refit_test.d2.features(df_both, gap=2, weather=WEATHER + O2)

def refit_run(step):
    f = os.path.join(CACHE, f"refit_{step}_0_1.pkl") if CACHE else ""
    if f and os.path.exists(f):
        return pickle.load(open(f, "rb"))
    out = refit_test.backtest_refit(df_both, X_final, step)
    if f:
        pickle.dump(out, open(f, "wb"))
    return out

refits = {s: refit_run(s) for s in [1, 7, 15, 30, 60, 90]}   # the 1-day run takes a few minutes
same = (refits[7].sort_index()["forecast"] / b.sort_index()["forecast"] - 1).abs().max()
print(f"7-day run against the back-test above: largest relative difference {same:.1e}")
pd.DataFrame({s: refit_test.period_mapes(r) for s, r in refits.items()}).T.rename_axis("refit every (days)").round(2)"""),
("code", """refit_test.paired_table(refits, REFIT_DAYS)"""),
("md", """**Reading it.** The error grows steadily with the interval, and every interval longer than 7 days is worse by more than the noise. The gains are small: 3.09 at 7 days against 3.12 at 30 days. Most of the difference is in the COVID period (3.51 against 3.62), probably because demand moved away from its usual pattern and a model fitted weeks earlier went out of date, but the order is the same on the pre-COVID days alone (2.89 against 2.92). Refitting every day would gain another 0.01 for seven times as many fits. The model is refitted every 7 days."""),
("md", """**Festival flags.** The biggest misses that hit several regions at once fall on major festivals, when demand drops well below the forecast. The final step adds 0/1 flags for Diwali, Dussehra, Holi and Pongal: one for the day itself and one for the day after. All regions get the same flags and each region's OLS learns its own effect. The dates come from the central government holiday lists, checked against drikpanchang.com (`config/festivals.csv`, 2018 to 2026).

**How the flags were chosen.** The first test had day-of flags only, for these four and Baisakhi (`src/festival_test.py`). Together they brought the error from 3.09 to 3.01. Baisakhi alone gave no gain, so it was left out. The day-after flags were added once those results showed large misses on the day after Diwali, Holi and Pongal, so their extra gain (3.01 to 2.95) was found on the same days it is measured on."""),
("code", """from festivals import FLAGS, add_flags, model_dates
FEST = "forecast weather + observed weather of D-2 + festival flags"
df_fest = add_flags(df_both, model_dates())
fest_fn = make_daily(weather=WEATHER + O2 + FLAGS)
run(FEST, fest_fn, df=df_fest)"""),
("code", """c = raw_bt(FEST, fest_fn, df_fest)
g, lo, hi, share = paired_diff(b, c)
print(f"without flags minus with flags, MAPE points: {g:.3f}  interval [{lo:.3f}, {hi:.3f}]")
def on(r, when):
    return refit_test.region_mapes(r[r.index.get_level_values("date").isin(when)]).mean()
pd.DataFrame({f: {"MAPE without flags": on(b, when), "MAPE with flags": on(c, when)} for f, when in model_dates().items()}).T.round(2)"""),
("md", """**Do the earlier choices still hold with the flags in?** The AR(1) term and the 30-day refit interval are run again on the final model."""),
("code", """ar_fn = make_daily(weather=WEATHER + O2 + FLAGS, ar=True)
run(FEST + ", with AR(1)", ar_fn, df=df_fest)
f30 = os.path.join(CACHE, "refit_30_festivals.pkl") if CACHE else ""
if f30 and os.path.exists(f30):
    c30 = pickle.load(open(f30, "rb"))
else:
    X_fest = refit_test.d2.features(df_fest, gap=2, weather=WEATHER + O2 + FLAGS)
    c30 = refit_test.backtest_refit(df_fest, X_fest, 30)
others = {"with AR(1)": raw_bt(FEST + ", with AR(1)", ar_fn, df_fest), "refitted every 30 days": c30}
pd.DataFrame({n: [refit_test.region_mapes(r).mean(), *paired_diff(r, c)[:3]] for n, r in others.items()},
             index=["MAPE", "gap to the final model", "low", "high"]).T.round(3)"""),
("md", """**Reading it.** The flags bring the error from 3.09 to 2.95, a larger gain than the D-2 weather or the weekly refit, and every region improves. On the festival days the error falls from about 4 to 11% down to about 2 to 3%, and on the day after Diwali from 12.5 to 3.2%. The flag for the day after Dussehra does not help on that day (3.8 against 3.9). The earlier choices stand: refitting every 30 days is still worse, and AR(1) makes no detectable difference, so it stays out."""),
("md", """### Summary of the daily estimate"""),
("code", """names = ["naive: demand 2 days earlier", "naive: demand 7 days earlier", "no weather",
         "observed weather of D-2 only", "JMA 2-day-lead forecast weather",
         "forecast weather + observed weather of D-2", "forecast weather + observed weather of D-2, with AR(1)", FEST, "observed same-day weather", "observed same-day weather + festival flags",
         "observed same-day weather, CV"]
daily = pd.DataFrame({n: RESULTS[n].loc["mean_of_regions"] for n in names if n in RESULTS}).T.round(2)
daily"""),
("code", """regs = pd.DataFrame({n: RESULTS[n].loc[REGIONS, "all"] for n in names if n in RESULTS}).T.round(2)
regs"""),
("md", """## 3. Weekly, monthly and yearly estimates

These horizons get no weather forecast. Each forecast starts from the newest demand known at the deadline (see the table above) and looks back whole years: the anchor is the average demand on the same weekday 364k days earlier (+/- 7 days), where k is the smallest number of years such that the anchor was already known at the deadline. That anchor is multiplied by recent growth: the last 28 days known at the deadline divided by the same 28 days 364k days earlier. The result is averaged over the 3 latest years. Days under a strong stay-at-home level (smoothed C6 >= 1) are left out of the anchor years, so the 2020 and 2021 lockdowns do not distort later forecasts.

Error is MAPE of the period total (week, month, year). Baseline: the last 28-day level held flat ("persistence"). Back-test starts 2019."""),
("code", """def cached_horizon(kind, w=28):
    f = os.path.join(CACHE, f"h_{kind}_{w}.pkl") if CACHE else ""
    if f and os.path.exists(f):
        return pickle.load(open(f, "rb"))
    out = run_horizon(kind, energy, start="2019-01-01", n_years=3, mask_covid=covid, windows=(w,))
    if f:
        pickle.dump(out, open(f, "wb"))
    return out

H = {}
for kind in ["weekly", "monthly", "yearly"]:
    H[kind] = cached_horizon(kind)
rows = {}
for kind, (units, base) in H.items():
    rows[kind] = {"anchor x growth": mape_table(base, "anchor_x_growth").loc["mean_of_regions"],
                  "anchor x growth, excl. COVID months": mape_table(base, "anchor_x_growth", exclude_covid=True).loc["mean_of_regions"],
                  "persistence (last 28 days)": mape_table(base, "persistence").loc["mean_of_regions"],
                  "periods per region": base.groupby("region").size().mean()}
pd.DataFrame(rows).T.round(2)"""),
("code", """pd.DataFrame({k: mape_table(b, "anchor_x_growth") for k, (u, b) in H.items()})"""),
("md", """### What did not help the long horizons

* **Regression on top of the anchor** (fitting a slope on the log anchor): same or slightly worse.
* **Economic series** (cement, steel, diesel growth, assuming a 2-month publication lag): worse. The anchor already carries the trend.
* **COVID flags as features**: no gain. Masking lockdown days out of the anchor years is what helps.
* **Cross-validation over the growth window** (14, 28, 56 days): no better than a fixed 28 days.
* The yearly series has only about 6 test years per region, so its error is noisy (single region-years run from 0.1% to 15%); read it as a rough level, not a ranking."""),
("code", """chk = {}
for w in [28, 56, 91, 182, 364]:
    chk[w] = {k: mape_table(cached_horizon(k, w)[1], "anchor_x_growth").loc["mean_of_regions"]
              for k in ["weekly", "monthly", "yearly"]}
pd.DataFrame(chk).T.rename_axis("growth window (days)")"""),
("md", """## 4. Findings

Source for all deadlines: CERC, *Indian Electricity Grid Code Regulations, 2023*, Regulation 32(2)(h), Table 5 (demand estimate timelines).

* Under real timing, the naive baseline is 4.25% (demand 2 days earlier), not the 2.89% of version 1 (which used yesterday's demand).
* The model without weather reaches 3.62%. Forecast weather brings it to 3.15%. Perfect same-day weather would give 2.81%, so forecast weather recovers about 0.47 of the 0.80 on offer.
* Adding the observed weather of D-2 to the forecast gives a further small gain (3.09%); on its own it adds a little (3.55%). Cross-validation in training did not change the daily result (observed-weather case 2.81 both ways).
* The AR(1) correction on residuals, which helped in version 1, is slightly worse here (3.10 against 3.09; paired gap 0.015, interval 0.009 to 0.022), because the newest known residual is 2 days old. It is dropped from the daily model.
* Refitting every 7 days beats refitting every 30 days by a small but detectable margin (3.09 against 3.12), with most of the gain during COVID.
* Flags for Diwali, Dussehra, Holi and Pongal (the day and the day after) bring the daily error from 3.09 to 2.95, which is the final daily model. The comparisons above were run without them; the AR(1) and refit choices were re-checked with them and stand.
* Weekly, monthly and yearly totals are estimated within about 5.5%, 5.6% and 6% (about 5% for weeks and 4.7% for months outside COVID), against 6.9%, 10.4% and about 10% for holding the latest level flat.
* Each horizon is its own series, so these accuracies are not comparable with each other.

Next version: an LSTM (version 3)."""),
]
