"""Focused tests for the supervised forecasting contract."""
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from part4_regression.run import (
    EMBARGO, FEATURES, TEMPERATURES, TemperatureChangeModel, align_split,
    minute_target_bins, score, walk_forward_masks, wins_validation,
)


def reading_fixture(seconds, status="ok"):
    return {
        "timestamp": pd.Timestamp("2025-01-21 10:00") + pd.Timedelta(seconds=seconds),
        "time_status": status,
        **{column: 20.0 for column in TEMPERATURES},
    }


class MinuteBinsTest(unittest.TestCase):
    def test_minute_end_boundary_and_quality_flags(self):
        rows = [reading_fixture(second) for second in range(52, 60)]
        # One channel in one of eight accepted readings contributes 96/(8*96) °C.
        rows[0]["Tmp95"] += 96.0
        rows.append(reading_fixture(60))
        bad_row = reading_fixture(51, status="review")
        bad_row["Tmp0"] = np.inf
        rows.append(bad_row)

        bins = minute_target_bins(pd.DataFrame(rows), rack=2)

        self.assertEqual(list(bins["available_at"]), [pd.Timestamp("2025-01-21 10:01")])
        self.assertEqual(list(bins["sample_count"]), [8])
        self.assertEqual(list(bins["temperature"]), [20.125])
        self.assertEqual(list(bins["rack_id"]), [2])

    def test_one_incomplete_retained_reading_invalidates_minute(self):
        rows = [reading_fixture(second) for second in range(9)]
        rows[0]["Tmp95"] = np.nan
        self.assertTrue(minute_target_bins(pd.DataFrame(rows), rack=2).empty)


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        origin_times = pd.to_datetime(["2025-01-21 10:01", "2025-01-21 10:01", "2025-01-21 10:02"])
        self.origins = pd.DataFrame({"rack_id": [1, 2, 1], "available_at": origin_times, "T_mean": [19.0, 21.0, 20.0]})
        label_times = pd.to_datetime(["2025-01-21 10:06", "2025-01-21 10:07", "2025-01-21 10:07"])
        self.labels = pd.DataFrame({"rack_id": [1, 2, 1], "available_at": label_times, "temperature": [22.0, 24.0, 23.0]})

    def test_exact_time_and_same_rack_lookup_with_gap(self):
        matched, audit = align_split(self.origins, self.labels, None)
        self.assertEqual(matched.index.tolist(), [0, 2])
        self.assertEqual(matched["actual_c"].tolist(), [22.0, 23.0])
        self.assertEqual(matched["persistence"].tolist(), [19.0, 20.0])
        self.assertTrue((matched["target_at"] - matched["available_at"]).eq(pd.Timedelta(minutes=5)).all())
        self.assertEqual(audit["unavailable_labels"], 1)

    def test_cutoff_excludes_a_label_at_the_boundary(self):
        matched, audit = align_split(self.origins, self.labels, pd.Timestamp("2025-01-21 10:07"))
        self.assertEqual(matched.index.tolist(), [0])
        self.assertEqual(audit["boundary_exclusions"], 1)
        self.assertEqual(audit["unavailable_labels"], 1)

    def test_other_origin_at_ten_minutes_cannot_supply_missing_label(self):
        labels = self.labels.copy()
        labels.loc[0, "available_at"] += pd.Timedelta(minutes=5)
        labels.loc[2, "temperature"] = np.inf
        matched, audit = align_split(self.origins, labels, None)
        self.assertTrue(matched.empty)
        self.assertEqual(audit["unavailable_labels"], 3)

    def test_ten_minutes_matches_rack_and_excludes_exact_cutoff(self):
        later = self.labels.copy()
        later["available_at"] += pd.Timedelta(minutes=5)
        later["temperature"] += 1
        labels = pd.concat([self.labels, later], ignore_index=True)
        matched, audit = align_split(
            self.origins, labels, pd.Timestamp("2025-01-21 10:12"), horizon_minutes=10
        )
        self.assertEqual(matched.index.tolist(), [0])
        row = matched.iloc[0]
        self.assertEqual(row["target_at"], pd.Timestamp("2025-01-21 10:11"))
        self.assertEqual((row["rack_id"], row["persistence"], row["actual_c"]), (1, 19, 23))
        self.assertEqual(audit["boundary_exclusions"], 1)
        self.assertEqual(audit["unavailable_labels"], 1)


class ImprovementTest(unittest.TestCase):
    def test_future_labels_purged_and_rack_groups_intact(self):
        times = pd.date_range("2025-01-21", periods=120, freq="min").repeat(2)
        rows = pd.DataFrame({"available_at": times, "target_at": times + pd.Timedelta(minutes=10)})
        folds = list(walk_forward_masks(rows))
        self.assertEqual(len(folds), 2)
        for fit, hold in folds:
            self.assertLess(rows.loc[fit, "target_at"].max(), rows.loc[hold, "available_at"].min() - EMBARGO)
            self.assertTrue(rows.loc[hold].groupby("available_at").size().eq(2).all())
        self.assertFalse((folds[0][1] & folds[1][1]).any())

    def test_change_target_and_prediction_are_relative_to_origin(self):
        x = np.zeros((2, len(FEATURES)))
        x[:, FEATURES.index("T_mean")] = [20, 30]
        model = TemperatureChangeModel()
        model.estimator = Mock()
        model.fit(x, [23, 29])
        np.testing.assert_array_equal(model.estimator.fit.call_args.args[1], [3, -1])
        model.estimator.predict.return_value = np.array([1, -2])
        np.testing.assert_array_equal(model.predict(x), [21, 28])

    def test_selection_needs_temporal_consistency_and_pooled_gains(self):
        blocks = pd.DataFrame({"stage": ["train_walk_forward"] + ["validation"] * 3,
                               "n": [60, 20, 20, 20], "reference_rmse_c": [1.] * 4,
                               "candidate_rmse_c": [.8, .7, .7, 1.1]})
        self.assertTrue(wins_validation(blocks))
        for errors in ([1., .7, .7, 1.1], [.8, .1, 1.01, 1.01], [.8, .9, .9, 2.]):
            self.assertFalse(wins_validation(blocks.assign(candidate_rmse_c=errors)))


class ScoreTest(unittest.TestCase):
    def test_pooled_metrics_and_negative_r_squared(self):
        result = score([1, 3], [3, 1], [2, 2])
        self.assertEqual(result["rmse_c"], 2)
        self.assertEqual(result["r2"], -3)
        self.assertEqual(result["rmse_gain_c"], -1)
        self.assertEqual(result["rmse_improvement_pct"], -100)

    def test_perfect_persistence_and_constant_target(self):
        result = score([1, 1], [2, 2], [1, 1])
        self.assertIsNone(result["rmse_improvement_pct"])
        self.assertIsNone(result["r2"])
        self.assertEqual(result["rmse_gain_c"], -1)

    def test_reject_misaligned_predictions(self):
        with self.assertRaises(ValueError):
            score([1, 2], [1], [1, 2])

    def test_constant_fractional_target_and_nonfinite_forecast(self):
        self.assertIsNone(score([0.1] * 3, [0.] * 3, [0.] * 3)["r2"])
        with self.assertRaises(ValueError):
            score([1], [np.nan], [1])


if __name__ == "__main__":
    unittest.main()
