"""Pre-computes the cached weekly/monthly/yearly runs used by 03_models_v2 (resumable; run until it prints 'done')."""
import sys, os, time, pickle
sys.path.insert(0, "src")
from load import get_paths, load_energy, load_covid_levels
from horizons import run_horizon
cache = os.environ["RESULT_CACHE"]
paths = get_paths(); energy = load_energy(paths["ENERGY_DATA"]); covid = load_covid_levels(paths["COVID_DATA"], energy)
t = time.time(); left = 0
for w in [28, 56, 91, 182, 364]:
    for k in ["weekly", "monthly", "yearly"]:
        f = os.path.join(cache, f"h_{k}_{w}.pkl")
        if os.path.exists(f): continue
        if time.time() - t > 100: left += 1; continue
        pickle.dump(run_horizon(k, energy, start="2019-01-01", n_years=3, mask_covid=covid, windows=(w,)), open(f, "wb"))
print("remaining", left)
