import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import _read_chunked, build_aggregates, energy_balance


class EnergyBalanceTests(unittest.TestCase):
    def test_converts_kw_per_minute_and_wh_per_minute(self):
        result = energy_balance([0.6, 1.2, np.nan], [3, 5, 100], [3, 6, 100], [4, 9, 100])
        self.assertEqual(result["paired_minutes"], 2)
        self.assertAlmostEqual(result["global_active_energy_kwh"], 0.03)
        self.assertAlmostEqual(result["three_submeters_energy_kwh"], 0.03)
        self.assertAlmostEqual(result["unmetered_residual_kwh"], 0.0)
        self.assertTrue(result["residual_nonnegative"])

    def test_rejects_unequal_shapes(self):
        with self.assertRaises(ValueError):
            energy_balance([1], [1, 2], [1], [1])


class AggregationTests(unittest.TestCase):
    def test_gap_missingness_and_energy_conservation(self):
        rows = [
            "16/12/2006;00:00:00;0.600;0.100;240;3;3;3;4",
            "16/12/2006;00:01:00;?;0.100;240;3;3;3;4",
            "16/12/2006;00:03:00;1.200;0.100;240;5;5;6;9",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small-example.txt"
            path.write_text("Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3\n" + "\n".join(rows) + "\n", encoding="utf-8")
            hourly, metrics = _read_chunked(path, chunksize=2)
            self.assertEqual(metrics["rows"], 3)
            self.assertEqual(metrics["missing_by_numeric_column"]["Global_active_power"], 1)
            self.assertEqual(metrics["gap_transitions_over_one_minute"], 1)
            self.assertEqual(metrics["estimated_missing_minute_timestamps"], 1)
            self.assertEqual(metrics["minute_active_valid_minutes"], 2)
            self.assertAlmostEqual(metrics["minute_active_energy_kwh"], 0.03)
            self.assertEqual(int(hourly["active_valid_minutes"].sum()), 2)
            self.assertAlmostEqual(float(hourly["active_energy_kwh"].sum()), 0.03)
            outputs = Path(directory) / "outputs"
            outputs.mkdir()
            tables = build_aggregates(hourly, outputs)
            self.assertEqual(int(tables["daily"]["active_valid_minutes"].sum()), 2)
            self.assertAlmostEqual(float(tables["daily"]["active_energy_kwh"].sum()), 0.03)
            self.assertEqual(len(tables["week"]), 168)


if __name__ == "__main__":
    unittest.main()
