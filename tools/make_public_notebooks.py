"""Write publishable copies of the notebooks: outputs that show actual daily
Grid-India values (daily demand series, raw rows, daily actual-vs-forecast
tables and plots) are replaced by a note. The working notebooks are not changed.

Usage (from the repository root or the notebooks folder):
    py tools/make_public_notebooks.py [output_dir]
The default output folder is notebooks_public/.
"""
import json
import sys
from pathlib import Path

NOTE = ("[Output hidden: it shows actual daily values from the Grid-India data, which has no stated "
        "licence for redistribution. Run the cell locally with the data file to see it.]")

# notebook -> start of the source of each cell whose outputs are hidden
HIDE = {
    "01_report": [
        'em = raw[[c for c in raw.columns if c.endswith(": EnergyMet"',
        "emv[['NR', 'WR', 'SR', 'ER', 'NER']].head()",
        'fig, ax = plt.subplots(figsize=(11, 4))\nemv[REGIONS].loc["20',
        'direction = pd.DataFrame({"below local median": (extreme < 0',
        'y = emv["NR"].loc["2017":"2025"].interpolate(limit=3).asfreq',
    ],
    "02_models": ["fig, axes = plt.subplots(len(REGIONS), 1, figsize=(11, 11), "],
    "04_lstm": [
        "obs = build_features()\nfc = build_features(weather_path=os.p",
        '# demand by region over time\ndf["energy"].unstack("region").',
        "def export_preds(meta, X_r, Xd_r, X, Xd, outs_resid, outs_st",
    ],
    "residuals": [
        "# example: last 90 test days, OLS + LSTM with the 95% band, ",
        'lo95, hi95 = QS[("OLS + LSTM", "95%")]; lo80, hi80 = QS[("OL',
        'zw = rs.pivot(index="date", columns="region", values="z")[RE',
    ],
    "eda": [
        "energy.head()", "energy", "for col in energy.columns:",
        "fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)\ne",
    ],
    "eda_weekly": ["fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)"],
}
# notebooks copied unchanged (no actual daily values in their outputs)
COPY = ["03_models_v2", "analysis_v2", "checks_lstm", "weather_normalised_growth", "heat_sensitivity", "report"]


def main():
    here = Path(__file__).resolve().parent.parent
    nbdir = here / "notebooks"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "notebooks_public"
    out.mkdir(parents=True, exist_ok=True)
    names = list(HIDE) + [n for n in COPY if (nbdir / f"{n}.ipynb").exists()]
    for name in names:
        nb = json.loads((nbdir / f"{name}.ipynb").read_text(encoding="utf-8"))
        hide = list(HIDE.get(name, []))
        for sig in list(hide):
            for c in nb["cells"]:
                if c["cell_type"] == "code" and "".join(c["source"]).startswith(sig):
                    if sig in ("energy", "energy.head()") and "".join(c["source"]).strip() != sig:
                        continue
                    c["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [NOTE + "\n"]}]
                    hide.remove(sig)
                    break
        if hide:
            raise SystemExit(f"{name}: cells not found for {hide}")
        (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out / f"{name}.ipynb")


if __name__ == "__main__":
    main()
