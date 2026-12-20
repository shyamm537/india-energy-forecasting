#!/usr/bin/env python3
"""Download hourly weather for every city in config/cities.csv from Open-Meteo.

Variables: temperature_2m, relative_humidity_2m, precipitation, cloud_cover.
One CSV per city is written to data/weather/<city>.csv, with timestamps in
Indian Standard Time (Asia/Kolkata) so that calendar days match the demand data.

Open-Meteo's free API needs no key but is for non-commercial use under CC BY 4.0.
Attribution: Open-Meteo.com, with data from ERA5 (Copernicus / ECMWF).

Uses only the Python standard library.

Examples
    python scripts/fetch_weather.py --test               # one city, one month
    python scripts/fetch_weather.py                      # all cities, 2017-01-01 to a week ago
    python scripts/fetch_weather.py --cities Delhi Pune  # only these cities
    python scripts/fetch_weather.py --force              # re-download existing files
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

ROOT = Path(__file__).resolve().parents[1]
API = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover"]
TIMEZONE = "Asia/Kolkata"


def read_cities(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"city": r["city"], "region": r["region"],
                 "latitude": float(r["latitude"]), "longitude": float(r["longitude"])}
                for r in csv.DictReader(f)]


def build_url(lat, lon, start, end, model="era5"):
    params = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
              "start_date": start, "end_date": end,
              "hourly": ",".join(VARIABLES), "timezone": TIMEZONE, "models": model}
    return API + "?" + urllib.parse.urlencode(params)


def fetch_json(url, retries=5, pause=2.0):
    """GET a URL and parse JSON, backing off on rate limits (HTTP 429) and server errors."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "india-energy-forecasting-weather-fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp:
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


def to_rows(payload):
    h = payload.get("hourly")
    if not h or "time" not in h:
        raise ValueError(f"Unexpected response (no hourly block): {str(payload)[:200]}")
    missing = [v for v in VARIABLES if v not in h]
    if missing:
        raise ValueError(f"Response lacks variables {missing}; keys are {sorted(h)}")
    return [[h["time"][i]] + [h[v][i] for v in VARIABLES] for i in range(len(h["time"]))]


def check_rows(rows, start, end):
    """Return a list of problems (empty if the data look complete)."""
    problems = []
    days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1
    if len(rows) != days * 24:
        problems.append(f"expected {days * 24} hourly rows, got {len(rows)}")
    for j, v in enumerate(VARIABLES, start=1):
        n_missing = sum(1 for r in rows if r[j] is None)
        if n_missing:
            problems.append(f"{v}: {n_missing} missing values")
    return problems


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time"] + VARIABLES)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities-file", default=str(ROOT / "config" / "cities.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "weather"))
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default=None, help="default: 7 days ago (recent days may be incomplete)")
    ap.add_argument("--cities", nargs="*", help="only these city names")
    ap.add_argument("--model", default="era5", help="Open-Meteo reanalysis model (default era5)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    ap.add_argument("--test", action="store_true", help="one city (Delhi), January 2023 only, written to a test file")
    a = ap.parse_args(argv)

    end = a.end or (dt.date.today() - dt.timedelta(days=7)).isoformat()
    cities = read_cities(a.cities_file)
    if a.test:
        cities = [c for c in cities if c["city"] == "Delhi"][:1]
        a.start, end = "2023-01-01", "2023-01-31"
    elif a.cities:
        wanted = {c.lower() for c in a.cities}
        cities = [c for c in cities if c["city"].lower() in wanted]
    if not cities:
        raise SystemExit("No matching cities.")

    out_dir = Path(a.out_dir)
    failures = []
    for i, c in enumerate(cities):
        dest = out_dir / (f"_test_{c['city']}.csv" if a.test else f"{c['city']}.csv")
        if dest.exists() and not a.force and not a.test:
            print(f"[{i+1}/{len(cities)}] {c['city']}: exists, skipping")
            continue
        print(f"[{i+1}/{len(cities)}] {c['city']} ({c['region']}) {a.start} to {end} ...")
        payload = fetch_json(build_url(c["latitude"], c["longitude"], a.start, end, a.model))
        rows = to_rows(payload)
        problems = check_rows(rows, a.start, end)
        write_csv(dest, rows)
        print(f"  wrote {len(rows)} rows to {dest}" + (f"  PROBLEMS: {'; '.join(problems)}" if problems else "  ok"))
        if problems:
            failures.append(c["city"])
        if i < len(cities) - 1:
            time.sleep(a.delay)
    if failures:
        print("Cities with problems:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
