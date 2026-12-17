import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_weather as fw  # noqa: E402


def fake_payload(days, vars_=None, hole=False):
    vars_ = vars_ or fw.VARIABLES
    times = [f"2023-01-{d:02d}T{h:02d}:00" for d in range(1, days + 1) for h in range(24)]
    hourly = {"time": times}
    for v in vars_:
        hourly[v] = [1.0] * len(times)
    if hole:
        hourly[vars_[0]][5] = None
    return {"hourly": hourly}


class FetchWeatherTests(unittest.TestCase):
    def test_cities_file_has_28_valid_rows(self):
        cities = fw.read_cities(Path(__file__).resolve().parents[1] / "config" / "cities.csv")
        self.assertEqual(len(cities), 28)
        for c in cities:
            self.assertTrue(6 < c["latitude"] < 38 and 67 < c["longitude"] < 98, c)

    def test_url_contains_expected_parameters(self):
        u = fw.build_url(28.652, 77.231, "2023-01-01", "2023-01-31")
        for part in ["latitude=28.6520", "timezone=Asia%2FKolkata", "temperature_2m", "cloud_cover", "models=era5"]:
            self.assertIn(part, u)

    def test_complete_month_passes_checks(self):
        rows = fw.to_rows(fake_payload(31))
        self.assertEqual(fw.check_rows(rows, "2023-01-01", "2023-01-31"), [])

    def test_missing_values_and_short_ranges_are_flagged(self):
        rows = fw.to_rows(fake_payload(31, hole=True))
        self.assertTrue(any("missing" in p for p in fw.check_rows(rows, "2023-01-01", "2023-01-31")))
        short = fw.to_rows(fake_payload(30))
        self.assertTrue(any("expected" in p for p in fw.check_rows(short, "2023-01-01", "2023-01-31")))

    def test_missing_variable_raises(self):
        with self.assertRaises(ValueError):
            fw.to_rows(fake_payload(2, vars_=fw.VARIABLES[:2]))


if __name__ == "__main__":
    unittest.main()
