"""Build the CSV files behind the Tableau Public dashboard. Run from the energy-demand folder: py tools/build_dashboard_csvs.py

Reads the project's own outputs. Growth and heat sensitivity come from weather_normalised_growth.ipynb and heat_sensitivity.ipynb.
dashboard/ holds only percentages and indexes, because visitors can download the data in a Tableau Public workbook.
Daily demand goes to private/forecast_daily_2026.csv: never load that file into Tableau or commit it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard"
PRIVATE = ROOT / "private"
REGIONS = ["NR", "WR", "SR", "ER", "NER"]
ALL = ["India"] + REGIONS
NAMES = {"India": "India", "NR": "North", "WR": "West", "SR": "South", "ER": "East", "NER": "North-East"}
MODELS = {"naive": "Demand 2 days earlier", "pred_standalone": "LSTM alone", "pred_ols": "OLS", "pred_olslstm": "OLS + LSTM"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def save(df, name, folder=OUT):
    if "region_name" not in df:
        df.insert(df.columns.get_loc("region") + 1, "region_name", df.region.map(NAMES))
    df.to_csv(folder / name, index=False)
    print(f"{name}: {len(df)} rows")


def load_demand():
    p = pd.read_csv(ROOT / "POSOCO_data.csv")
    p.index = pd.to_datetime(p.yyyymmdd.astype(str))
    d = pd.DataFrame({r: pd.to_numeric(p[f"{r}: EnergyMet"]) for r in ALL}).asfreq("D")
    return d.where(d > 0)


def load_preds(name):
    """Daily predictions with India added as the sum of the five regions."""
    d = pd.read_csv(ROOT / f"preds_{name}.csv", parse_dates=["date"])
    five = d.groupby("date").region.nunique()
    india = d[d.date.map(five) == 5].groupby("date")[["actual", "pred_ols", "pred_olslstm", "pred_standalone"]].sum().reset_index()
    return pd.concat([d, india.assign(region="India")], ignore_index=True)


def fiscal_label(start, partial):
    return f"{start}-{(start + 1) % 100:02d}" + (" (Apr to 2 Dec)" if partial else "")


def growth_and_heat():
    g = pd.read_csv(ROOT / "growth_by_fy.csv")
    g.insert(2, "fiscal_year_label", [fiscal_label(y, p) for y, p in zip(g.fiscal_year, g.partial_year)])
    save(g.rename(columns={"fiscal_year": "fiscal_year_start"}), "growth_by_fiscal_year.csv")
    h = pd.read_csv(ROOT / "heat_sensitivity_by_fy.csv")
    h["partial_year"] = h.fiscal_year == h.fiscal_year.max()
    h.insert(2, "fiscal_year_label", [fiscal_label(y, p) for y, p in zip(h.fiscal_year, h.partial_year)])
    save(h.rename(columns={"fiscal_year": "fiscal_year_start"}), "heat_sensitivity_by_fiscal_year.csv")


def demand_by_temperature(dem):
    """Mean demand against its yearly level in 1-degree bins, as in the report's hockey-stick plot (section 8)."""
    wx = pd.read_csv(ROOT / "weather_features_daily.csv", parse_dates=["date"]).set_index("date")
    share = dem.loc["2018":"2025", REGIONS].mean()
    temp = pd.DataFrame({r: wx[f"{r}_t_mean_w"] for r in REGIONS})
    temp["India"] = (temp[REGIONS] * (share / share.sum())).sum(axis=1, min_count=5)
    rows = []
    for r in ALL:
        x = np.log(dem[r]).loc["2017":]
        y = x - x.rolling(365, center=True, min_periods=300).mean()
        y = 100 * (y - y.groupby(y.index.dayofweek).transform("mean"))
        y = y[(y.index < "2020-03-01") | (y.index > "2021-12-31")]
        d = pd.DataFrame({"y": y, "t": temp[r]}).dropna()
        b = d.groupby(d.t.round()).y.agg(["mean", "size"])
        rows += [(r, int(t), round(m, 1), int(n)) for t, m, n in b[b["size"] >= 10].itertuples()]
    save(pd.DataFrame(rows, columns=["region", "temp_c", "demand_vs_yearly_level_pct", "days"]), "demand_by_temperature.csv")


def demand_by_month(dem):
    d = dem.loc["2018":"2025"]
    idx = (100 * d.groupby(d.index.month).mean() / d.mean()).round(1)
    rows = [(r, m, MONTHS[m - 1], idx.at[m, r]) for r in ALL for m in range(1, 13)]
    save(pd.DataFrame(rows, columns=["region", "month", "month_name", "demand_index"]), "demand_by_month.csv")


def festival_effect(dem):
    """Festival day against the mean of the same weekday 1 and 2 weeks either side; 2020 and 2021 left out."""
    f = pd.read_csv(ROOT / "config" / "festivals.csv", parse_dates=["date"])
    f = f[f.festival.isin(["diwali", "dussehra", "holi", "pongal"]) & ~f.date.dt.year.isin([2020, 2021])]
    rows = []
    for (fest, g), r in [(x, r) for x in f.groupby("festival") for r in ALL]:
        e = []
        for d in g.date:
            around = [d + pd.Timedelta(days=k) for k in (-14, -7, 7, 14)]
            if d in dem.index and max(around) <= dem.index[-1]:
                e.append(100 * (dem.at[d, r] / dem.loc[around, r].mean() - 1))
        rows.append((r, fest.title(), round(np.mean(e), 1), round(min(e), 1), round(max(e), 1), len(e)))
    save(pd.DataFrame(rows, columns=["region", "festival", "effect_pct", "lowest_year_pct", "highest_year_pct", "years"]), "festival_effect.csv")


def forecast_daily(dem, val, test):
    """2026 daily actual, OLS + LSTM forecast and intervals. Days without a forecast keep the actual and leave the rest blank."""
    days = pd.date_range("2026-01-01", test.date.max())
    rows = []
    for r in ALL:
        v = val[val.region == r]
        err = np.log(v.actual / v.pred_olslstm)
        d = pd.DataFrame({"region": r, "date": days, "actual_mu": dem[r].reindex(days).values})
        d["forecast_mu"] = test[test.region == r].set_index("date").pred_olslstm.reindex(days).values
        for level, a in (("80", 0.10), ("95", 0.025)):
            d[f"lo{level}_mu"] = d.forecast_mu * np.exp(err.quantile(a))
            d[f"hi{level}_mu"] = d.forecast_mu * np.exp(err.quantile(1 - a))
        d["error_pct"] = 100 * (d.forecast_mu / d.actual_mu - 1)
        d["abs_error_pct"] = d.error_pct.abs()
        rows.append(d)
    out = pd.concat(rows).round(2)
    save(out, "forecast_daily_2026.csv", PRIVATE)
    return out


def load_ols_history():
    """Daily OLS predictions from the back-test, with India added as the sum of the five regions."""
    d = pd.read_csv(ROOT / "residuals_v2.csv", parse_dates=["date"]).rename(columns={"energy": "actual"}).dropna(subset=["pred_ols"])
    five = d.groupby("date").region.nunique()
    india = d[d.date.map(five) == 5].groupby("date")[["actual", "pred_ols"]].sum().reset_index()
    return pd.concat([d, india.assign(region="India")], ignore_index=True)


def weekly_means(d, pred):
    """Monday to Sunday means of actual and forecast, full weeks only."""
    g = d.groupby(["region", d.date.dt.to_period("W-SUN").dt.start_time.rename("week")]).agg(
        actual=("actual", "mean"), forecast=(pred, "mean"), n=("actual", "size"))
    return g[g.n == 7].drop(columns="n")


def forecast_weekly(test, ols):
    """Weekly means of the daily 2026 values, 100 = the region's 2026 average, with 80% and 95% intervals.

    The intervals are quantiles of the weekly log errors of the OLS model, 2022 to 2025 (208 weeks a region). OLS + LSTM has only
    51 weeks of its own errors before 2026, too few for the 95% tails."""
    hist = weekly_means(ols[ols.date.between("2022-01-03", "2025-12-28")], "pred_ols")
    err = np.log(hist.actual / hist.forecast)
    rows = []
    for r in ALL:
        g = 100 * weekly_means(test[test.region == r], "pred_olslstm").loc[r] / test[test.region == r].actual.mean()
        g = g.rename(columns={"actual": "actual_index", "forecast": "forecast_index"}).rename_axis("week_start").reset_index()
        for level, a in (("80", 0.10), ("95", 0.025)):
            g[f"lo{level}_index"] = g.forecast_index * np.exp(err[r].quantile(a))
            g[f"hi{level}_index"] = g.forecast_index * np.exp(err[r].quantile(1 - a))
        inside = [g.actual_index.between(g[f"lo{v}_index"], g[f"hi{v}_index"]).mean() for v in ("80", "95")]
        print(f"  {r}: {len(err[r])} error weeks, 2026 coverage 80% {inside[0]:.3f}, 95% {inside[1]:.3f}")
        g.insert(0, "region", r)
        rows.append(g.round(1))
    save(pd.concat(rows), "forecast_weekly_2026.csv")


def model_error(dem, test):
    """2026 error by model, overall and by month, on the days that have a forecast."""
    t = test.copy()
    t["naive"] = [dem.at[d - pd.Timedelta(days=2), r] for d, r in zip(t.date, t.region)]
    long = pd.concat([pd.DataFrame({"region": t.region, "month": t.date.dt.month, "model": lab, "e": 100 * (t[c] / t.actual - 1)}) for c, lab in MODELS.items()])
    long["ape"] = long.e.abs()

    def table(keys):
        return long.groupby(keys, sort=False).agg(mape_pct=("ape", "mean"), bias_pct=("e", "mean"), days=("e", "size")).round(2).reset_index()

    overall = table(["region", "model"])
    overall["model_order"] = overall.model.map({m: i for i, m in enumerate(MODELS.values(), 1)})
    save(overall, "model_error.csv")
    by_month = table(["region", "month", "model"])
    by_month.insert(2, "month_name", [MONTHS[m - 1] for m in by_month.month])
    save(by_month, "model_error_by_month.csv")
    return overall


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    demand, val25, test26 = load_demand(), load_preds("val"), load_preds("test")
    save(pd.DataFrame({"region": ALL, "region_name": [NAMES[r] for r in ALL], "sort_order": range(1, 7)}), "regions.csv")
    growth_and_heat()
    demand_by_temperature(demand)
    demand_by_month(demand)
    festival_effect(demand)
    forecast_daily(demand, val25, test26)
    forecast_weekly(test26, load_ols_history())
    model_error(demand, test26)
