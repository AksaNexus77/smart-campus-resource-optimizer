"""Unit tests for src/analytics.py (run: python -m unittest tests/test_analytics.py)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

import analytics
import generate_data
from common import DAY_ORDER, EXAM_MONTHS, MAX_CAP


def make_forecast() -> pd.DataFrame:
    hours = np.arange(24)
    predicted = [hour if 8 <= hour < 22 else 0 for hour in hours]
    return pd.DataFrame({
        "Hour": hours,
        "Time": [f"{hour:02d}:00" for hour in hours],
        "Predicted": predicted,
        "Status": ["test"] * 24,
    })


def make_grid() -> pd.DataFrame:
    rows = []
    for day_index, day in enumerate(DAY_ORDER):
        for hour in range(24):
            rows.append({
                "Day": day,
                "Hour": hour,
                "Time": f"{hour:02d}:00",
                "Predicted": hour + day_index * 100,
                "Status": "test",
            })
    return pd.DataFrame(rows)


class DatasetInsightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_data.generate(days=366, seed=42, noise=0.05)

    def test_dataset_summary_reports_known_shape_and_peak(self) -> None:
        summary = analytics.dataset_summary(self.df)
        self.assertEqual(summary["records"], 8784)
        self.assertEqual(summary["peak_day"], "Wednesday")
        self.assertEqual(summary["peak_hour"], 15)
        self.assertGreater(summary["exam_average"], summary["normal_average"])
        self.assertGreater(summary["exam_boost_pct"], 0)

    def test_dataset_summary_rejects_empty_and_incomplete_frames(self) -> None:
        with self.assertRaises(ValueError):
            analytics.dataset_summary(self.df.iloc[0:0])
        with self.assertRaises(ValueError):
            analytics.dataset_summary(self.df.drop(columns=["Hour"]))

    def test_weekday_weekend_returns_expected_groups(self) -> None:
        result = analytics.weekday_weekend(self.df)
        self.assertEqual(set(result.columns), {"Type", "Hour", "Library_Occupancy"})
        self.assertEqual(len(result), 48)
        self.assertEqual(set(result["Type"]), {"Weekday", "Weekend"})
        afternoon = result[result["Hour"] == 14].set_index("Type")["Library_Occupancy"]
        self.assertGreater(afternoon["Weekday"], afternoon["Weekend"])

    def test_monthly_summary_covers_all_months_and_flags_exams(self) -> None:
        result = analytics.monthly_summary(self.df)
        self.assertEqual(result["Month"].tolist(), list(range(1, 13)))
        flagged = set(result.loc[result["Exam"] == "Exam", "Month"])
        self.assertEqual(flagged, EXAM_MONTHS)
        self.assertTrue(result["Library_Occupancy"].between(0, MAX_CAP).all())

    def test_quality_summary_passes_clean_dataset(self) -> None:
        quality = analytics.data_quality_summary(self.df)
        self.assertTrue(quality["passed"])
        self.assertEqual(quality["issues"], [])
        self.assertEqual(quality["rows"], 8784)
        self.assertEqual(quality["months_covered"], 12)

    def test_quality_summary_detects_corruption(self) -> None:
        bad = self.df.head(20).copy()
        bad.loc[0, "Library_Occupancy"] = MAX_CAP + 1
        bad.loc[1, "Library_Occupancy"] = None
        bad.loc[2, "Timestamp"] = bad.loc[3, "Timestamp"]
        bad.loc[4, "Hour"] = 25
        quality = analytics.data_quality_summary(bad)
        self.assertFalse(quality["passed"])
        self.assertTrue({
            "missing_values", "duplicate_timestamps", "invalid_hours", "out_of_range",
        } <= set(quality["issues"]))


class ForecastTableTests(unittest.TestCase):
    def test_quietest_hours_ignore_closed_hours(self) -> None:
        result = analytics.quietest_hours(make_forecast(), 3)
        self.assertEqual(result["Time"].tolist(), ["08:00", "09:00", "10:00"])
        self.assertEqual(list(result.columns), ["Time", "Predicted", "Status"])

    def test_busiest_hours_are_sorted_descending(self) -> None:
        result = analytics.busiest_hours(make_forecast(), 3)
        self.assertEqual(result["Time"].tolist(), ["21:00", "20:00", "19:00"])
        self.assertTrue(result["Predicted"].is_monotonic_decreasing)

    def test_quietest_hours_can_return_all_open_slots(self) -> None:
        result = analytics.quietest_hours(make_forecast(), 99)
        self.assertEqual(len(result), 14)
        self.assertTrue(result["Predicted"].is_monotonic_increasing)

    def test_forecast_helpers_reject_missing_columns(self) -> None:
        with self.assertRaises(ValueError):
            analytics.quietest_hours(pd.DataFrame({"Hour": [8]}))
        with self.assertRaises(ValueError):
            analytics.best_slots(pd.DataFrame({"Day": ["Monday"]}), ["Monday"])

    def test_best_slots_filters_selected_days_and_respects_limit(self) -> None:
        grid = make_grid()
        result = analytics.best_slots(grid, ["Monday", "Tuesday"], limit=20)
        self.assertEqual(len(result), 20)
        self.assertEqual(set(result["Day"]), {"Monday", "Tuesday"})
        self.assertTrue(result["Time"].between("08:00", "21:00").all())
        self.assertTrue(result["Predicted"].is_monotonic_increasing)
        short = analytics.best_slots(grid, ["Monday", "Tuesday"], limit=5)
        self.assertEqual(len(short), 5)
        self.assertTrue(set(short["Day"]) <= {"Monday", "Tuesday"})

    def test_best_slots_returns_empty_frame_for_no_days(self) -> None:
        result = analytics.best_slots(make_grid(), [], limit=8)
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), ["Day", "Time", "Predicted", "Status"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
