#!/usr/bin/env python3
"""Download 1-day-lead ARCHIVED FORECASTS (Open-Meteo Previous Runs API, model jma_gsm) for every city.

For each hour this is the value the model forecast 24 hours earlier, i.e. what a day-ahead user would have had.
Output files have the same columns as the ERA5 files from fetch_weather.py (time, temperature_2m,
relative_humidity_2m, precipitation, cloud_cover), so the same feature code can read them.

Run from the energy-demand folder:
    py tools\\fetch_forecast_weather.py --test --lead 2    # Delhi, January 2023 only, 2-day lead
    py tools\\fetch_forecast_weather.py               # all cities, 2018-01-01 to 2 days ago -> weather_forecast\\
Attribution: weather data by Open-Meteo.com (CC BY 4.0), JMA GSM model. Free tier is for non-commercial use.
Standard library only.
"""
import argparse
import csv
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
BASE_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover"]
LEAD = "_previous_day1"   # set from --lead in main()
TIMEZONE = "Asia/Kolkata"


def read_cities(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"city": r["city"], "latitude": float(r["latitude"]), "longitude": float(r["longitude"])}
                for r in csv.DictReader(f)]


def fetch_json(url, retries=5, pause=3.0):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "india-energy-forecasting-forecast-fetch"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = pause * (2 ** attempt)
                print(f"  HTTP {e.code}, retrying in {wait:.0f}s ({body})")
                time.sleep(wait)
                continue
            raise SystemExit(f"Open-Meteo returned HTTP {e.code}: {body}")
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                time.sleep(pause * (2 ** attempt))
                continue
            raise SystemExit(f"Could not reach Open-Meteo: {e.reason}")


def year_chunks(start, end):
    """Split [start, end] into calendar-year pieces so each request stays small."""
    s, out = dt.date.fromisoformat(start), []
    e = dt.date.fromisoformat(end)
    while s <= e:
        stop = min(dt.date(s.year, 12, 31), e)
        out.append((s.isoformat(), stop.isoformat()))
        s = stop + dt.timedelta(days=1)
    return out


def fetch_city(city, start, end, model, delay, lead=1):
    suffix = f"_previous_day{lead}"
    rows = []
    for a, b in year_chunks(start, end):
        params = {"latitude": f"{city['latitude']:.4f}", "longitude": f"{city['longitude']:.4f}",
                  "start_date": a, "end_date": b, "models": model, "timezone": TIMEZONE,
                  "hourly": ",".join(v + suffix for v in BASE_VARS)}
        payload = fetch_json(API + "?" + urllib.parse.urlencode(params))
        h = payload.get("hourly") or {}
        need = ["time"] + [v + suffix for v in BASE_VARS]
        if any(k not in h for k in need):
            raise SystemExit(f"Response lacks {[k for k in need if k not in h]}; got keys {sorted(h)}")
        rows += [[h["time"][i]] + [h[v + suffix][i] for v in BASE_VARS] for i in range(len(h["time"]))]
        time.sleep(delay)
    return rows


def problems(rows, start, end):
    out = []
    days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1
    if len(rows) != days * 24:
        out.append(f"expected {days * 24} rows, got {len(rows)}")
    for j, v in enumerate(BASE_VARS, start=1):
        n = sum(1 for r in rows if r[j] is None)
        if n:
            out.append(f"{v}: {n} missing")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities-file", default="config/cities.csv")
    ap.add_argument("--out-dir", default=None, help="default: weather_forecast_lead<N>")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None, help="default: 2 days ago")
    ap.add_argument("--model", default="jma_gsm")
    ap.add_argument("--lead", type=int, default=1, help="forecast lead in days (1 = made 24 h before each hour, 2 = 48 h)")
    ap.add_argument("--cities", nargs="*")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--test", action="store_true", help="Delhi, January 2023, written to a test file")
    a = ap.parse_args(argv)

    end = a.end or (dt.date.today() - dt.timedelta(days=2)).isoformat()
    cities = read_cities(a.cities_file)
    if a.test:
        cities = [c for c in cities if c["city"] == "Delhi"][:1]
        a.start, end = "2023-01-01", "2023-01-31"
    if a.cities:
        cities = [c for c in cities if c["city"] in a.cities]
    out_dir = Path(a.out_dir or f"weather_forecast_lead{a.lead}")
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, c in enumerate(cities, 1):
        path = out_dir / (f"_test_{c['city']}.csv" if a.test else f"{c['city']}.csv")
        if path.exists() and not a.force and not a.test:
            print(f"[{i}/{len(cities)}] {c['city']}: exists, skipping")
            continue
        print(f"[{i}/{len(cities)}] {c['city']} ...", flush=True)
        rows = fetch_city(c, a.start, end, a.model, a.delay, a.lead)
        probs = problems(rows, a.start, end)
        if probs:
            print("  PROBLEMS:", "; ".join(probs))
            failed.append(c["city"])
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time"] + BASE_VARS)
            w.writerows(rows)
        print(f"  wrote {len(rows)} rows -> {path}")
    if failed:
        print("Cities with problems:", ", ".join(failed))
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
