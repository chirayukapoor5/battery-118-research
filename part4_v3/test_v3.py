"""Small fixtures for temporal alignment, feature availability and metrics."""

import unittest

import numpy as np
import pandas as pd

from run_v3 import alternative_targets, choose
from thermal_data import load_features, purge, trajectories
from thermal_models import binary_metrics, cutoffs, tails


class ThermalTests(unittest.TestCase):
    def test_exact_same_rack_day_and_missing_minute(self):
        t = pd.Timestamp("2025-03-01 23:30")
        frame = pd.DataFrame({
            "battery_id": ["118"] * 5, "rack_id": [0, 0, 1, 0, 0],
            "available_at": [t, t + pd.Timedelta(minutes=5), t + pd.Timedelta(minutes=10),
                             t + pd.Timedelta(minutes=15), t + pd.Timedelta(minutes=30)],
            "source_day": ["d1", "d1", "d1", "d2", "d1"],
            "T_mean": [25., 26., 99., 90., 27.], "delta_T_30min": [2., 3., 4., 5., 6.],
        })
        outcomes = trajectories(frame)
        self.assertEqual(outcomes[0, 5], 1)
        self.assertTrue(np.isnan(outcomes[0, 10]))
        self.assertTrue(np.isnan(outcomes[0, 15]))
        self.assertEqual(outcomes[0, 30], 2)
        self.assertEqual(outcomes[1, 30], 3)

    def test_trailing_windows_never_see_future_and_reset(self):
        stamps = pd.date_range("2025-03-01 22:00", periods=131, freq="min")
        frame = pd.DataFrame({"battery_id": "118", "minute_start": stamps,
                              "available_at": stamps + pd.Timedelta(minutes=1),
                              "load_state": "non_low", "valid_count": 4, "positive_count": 2,
                              "negative_count": 1, "mean_current": 4.,
                              "mean_abs_current": np.arange(131.)})
        first = load_features(frame)
        frame.loc[115:, "mean_abs_current"] += 10000
        second = load_features(frame)
        pd.testing.assert_frame_equal(first.iloc[:115], second.iloc[:115])
        self.assertEqual(first.loc[119, "sys_120_abs"], 59.5)
        self.assertTrue(np.isnan(first.loc[120, "sys_120_abs"]))
        gapped = load_features(frame.drop(index=5)).set_index("available_at")
        self.assertTrue(np.isnan(gapped.loc[frame.loc[6, "available_at"], "sys_5_abs"]))

    def test_purge_strict_and_disjoint_tails(self):
        t = pd.Timestamp("2025-03-01 12:00")
        fit = pd.DataFrame({"available_at": [t - pd.Timedelta(minutes=n) for n in (31, 30, 29)]})
        self.assertEqual(purge(fit, pd.DataFrame({"available_at": [t]})).index.tolist(), [0])
        days = pd.date_range(t, periods=6, freq="D")
        prefix = pd.DataFrame({"available_at": days, "source_day": days.strftime("%F")})
        a, b, c = tails(prefix)
        self.assertEqual([list(g.index) for g in (a, b, c)], [[0, 1], [2, 3], [4, 5]])

    def test_metric_and_cutoff_edge_cases(self):
        y = np.array([0, 0])
        result = binary_metrics(y, [0, 0], y, np.array([0., 0.]))
        self.assertEqual(result["f1"], 0)
        self.assertTrue(np.isnan(result["ap"]))
        self.assertEqual(result["brier"], 0)
        self.assertEqual(cutoffs(np.array([False, True]), np.array([.2, .8])), .77)

    def test_path_targets_are_distinct(self):
        hump = np.r_[0, np.ones(20), np.zeros(10)]
        sustained = np.r_[0, np.zeros(20), np.ones(10)]
        values, limits = alternative_targets(np.stack([hump, sustained]), .2)
        np.testing.assert_array_equal(values["last ten minutes above original cutoff"], [0, 1])
        np.testing.assert_array_equal(values["maximum rise"], [1, 1])
        self.assertEqual(limits[3], .2)

    def test_selection_enforces_ap_and_prefers_simplicity(self):
        result = pd.DataFrame([
            ["V2 Extra Trees", .55, .45, .04, .50, 4],
            ["simple", .56, .45, .04, .51, 1],
            ["complex", .57, .45, .04, .52, 6],
            ["failed AP", .90, .90, .04, .49, 1],
        ], columns=["model", "held_f1_mean", "held_f1_min", "held_f1_std", "held_ap_mean", "complexity"])
        self.assertEqual(choose(result), "simple")


if __name__ == "__main__":
    unittest.main()
