"""Unit tests for core modules (run: python tests/test_core.py)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import analytics
import charts
import common
import eda
import generate_data
import train_model


class CommonHelperTests(unittest.TestCase):
    def test_build_features_columns_and_cyclical_encoding(self) -> None:
        X = common.build_features(np.arange(24), 5, 2, 1)
        self.assertEqual(list(X.columns), common.FEATURES)
        self.assertEqual(len(X), 24)
        self.assertAlmostEqual(float(X.loc[0, "Hour_sin"]), 0.0)
        self.assertAlmostEqual(float(X.loc[6, "Hour_sin"]), 1.0)
        self.assertEqual(len(common.build_features(3, 4, 5, 0)), 1)

    def test_calendar_validation(self) -> None:
        common.validate_month(12)
        common.validate_day_inputs(1, 0)
        with self.assertRaises(ValueError):
            common.validate_month(0)
        with self.assertRaises(ValueError):
            common.validate_month(13)
        with self.assertRaises(ValueError):
            common.validate_day_inputs(5, 7)
        with self.assertRaises(ValueError):
            common.forecast_day(None, 7, 5, 0)

    def test_status_thresholds_and_hour_formatting(self) -> None:
        labels = [common.status_short(p).split()[1] for p in (0.1, 0.5, 0.8, 0.95, 1.0)]
        self.assertEqual(labels, ["Quiet", "Moderate", "Busy", "Full", "Full"])
        self.assertTrue(common.status_for(0.5)[1].startswith("#"))
        self.assertEqual(common.fmt_hour(9), "09:00")

    def test_open_hours_keeps_only_study_window(self) -> None:
        frame = pd.DataFrame({"Hour": range(24)})
        kept = common.open_hours(frame)
        self.assertEqual(kept["Hour"].min(), common.OPEN_HOUR)
        self.assertEqual(kept["Hour"].max(), common.CLOSE_HOUR - 1)

    def test_dataset_fingerprint_is_stable_and_sha256_sized(self) -> None:
        fingerprint = common.dataset_fingerprint(common.DATA_PATH)
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(fingerprint, common.dataset_fingerprint(common.DATA_PATH))

    def test_model_payload_validation_rejects_bad_artifacts(self) -> None:
        good = joblib.load(common.MODEL_PATH)
        self.assertIs(common.validate_model_payload(good), good)
        with self.assertRaises(ValueError):
            common.validate_model_payload([])
        with self.assertRaises(ValueError):
            common.validate_model_payload({"model": good["model"]})
        with self.assertRaises(ValueError):
            common.validate_model_payload({**good, "features": ["Wrong"]})
        with self.assertRaises(ValueError):
            common.validate_model_payload({**good, "model": object()})
        with self.assertRaises(ValueError):
            common.validate_model_payload({**good, "metrics": {"mae": 1, "rmse": 2}})
        with self.assertRaises(ValueError):
            common.validate_model_payload({**good, "metrics": {"mae": float("nan"), "rmse": 2, "r2": 0.9}})
        with self.assertRaises(ValueError):
            common.validate_model_payload({**good, "metadata": {"schema_version": 99}})

    def test_prediction_range_and_forecast_shapes(self) -> None:
        payload = common.validate_model_payload(joblib.load(common.MODEL_PATH))
        model = payload["model"]
        X = common.build_features(np.arange(24), 3, 2, 0)
        mean, lo, hi = common.predict_range(model, X)
        self.assertTrue(((lo <= mean) & (mean <= hi)).all())
        self.assertTrue(((mean >= 0) & (mean <= common.MAX_CAP)).all())
        day = common.forecast_day(model, 2, 3, 0)
        week = common.forecast_week(model, 3, 0)
        self.assertEqual(len(day), 24)
        self.assertEqual(len(week), 168)
        self.assertEqual(set(day.columns), {"Hour", "Time", "Predicted", "Low", "High", "Percent", "Status"})


class DataGenerationTests(unittest.TestCase):
    def test_generate_is_deterministic_and_valid(self) -> None:
        first = generate_data.generate(days=14, seed=7, noise=0.05)
        second = generate_data.generate(days=14, seed=7, noise=0.05)
        pd.testing.assert_frame_equal(first, second)
        generate_data.validate_dataset(first)
        self.assertEqual(len(first), 14 * 24)
        stats = generate_data.summarize(first)
        self.assertEqual(stats["rows"], 336)
        self.assertEqual(stats["maximum"], int(first["Library_Occupancy"].max()))

    def test_generate_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            generate_data.generate(days=0)
        with self.assertRaises(ValueError):
            generate_data.generate(noise=-0.1)

    def test_validate_dataset_detects_bad_rows(self) -> None:
        df = generate_data.generate(days=2, seed=1)
        bad = df.copy()
        bad.loc[0, "Library_Occupancy"] = common.MAX_CAP + 10
        with self.assertRaises(ValueError):
            generate_data.validate_dataset(bad)
        bad = df.copy()
        bad.loc[1, "Hour"] = 24
        with self.assertRaises(ValueError):
            generate_data.validate_dataset(bad)
        bad = df.copy()
        bad.loc[2, "Timestamp"] = bad.loc[3, "Timestamp"]
        with self.assertRaises(ValueError):
            generate_data.validate_dataset(bad)
        with self.assertRaises(ValueError):
            generate_data.validate_dataset(df.drop(columns=["Month"]))

    def test_write_dataset_creates_parent_directory(self) -> None:
        df = generate_data.generate(days=3, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_data.write_dataset(df, Path(tmp) / "nested" / "sample.csv")
            self.assertTrue(path.exists())
            loaded = pd.read_csv(path, parse_dates=["Timestamp"])
            self.assertEqual(len(loaded), len(df))


class EdaAndChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_data.generate(days=60, seed=11, noise=0.05)

    def test_data_quality_report_flags_missing_and_out_of_range(self) -> None:
        report = eda.data_quality_report(self.df)
        self.assertEqual(report["rows"], len(self.df))
        self.assertEqual(report["missing_values"], 0)
        bad = self.df.head(5).copy()
        bad.loc[0, "Library_Occupancy"] = None
        bad.loc[1, "Library_Occupancy"] = common.MAX_CAP + 1
        report = eda.data_quality_report(bad)
        self.assertEqual(report["missing_values"], 1)
        self.assertEqual(report["out_of_range"], 1)
        with self.assertRaises(ValueError):
            eda.data_quality_report(bad.drop(columns=["Timestamp"]))

    def test_load_data_missing_and_key_insights(self) -> None:
        with self.assertRaises(FileNotFoundError):
            eda.load_data(ROOT / "does_not_exist.csv")
        insights = eda.key_insights(self.df.assign(
            Day_of_Week=pd.Categorical(self.df["Day_of_Week"], categories=common.DAY_ORDER, ordered=True)
        ))
        self.assertIn(insights["busiest_day"], common.DAY_ORDER)
        self.assertGreater(insights["exam_avg"], 0)

    def test_chart_builders_and_validation(self) -> None:
        weekday = charts.weekday_weekend(analytics.weekday_weekend(self.df))
        monthly = charts.monthly_bars(analytics.monthly_summary(self.df))
        importance = charts.importance_bars(
            pd.DataFrame({"Feature": ["Hour", "Day_Num"], "Importance": [0.7, 0.3]})
        )
        for chart in (weekday, monthly, importance):
            self.assertTrue(chart.to_dict())
        with self.assertRaises(ValueError):
            charts.importance_bars(pd.DataFrame({"Feature": ["Hour"]}))
        with self.assertRaises(ValueError):
            charts.weekday_weekend(pd.DataFrame({"Type": ["Weekday"]}))


class TrainingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_data.generate(days=60, seed=5, noise=0.05)
        cls.X, cls.y = train_model.prepare_features(cls.df)

    def test_prepare_features_and_metrics(self) -> None:
        self.assertEqual(list(self.X.columns), common.FEATURES)
        self.assertEqual(len(self.X), len(self.df))
        scores = train_model.evaluate_predictions(pd.Series([10, 20, 30]), np.array([12.0, 18.0, 30.0]))
        self.assertAlmostEqual(scores["mae"], 4 / 3)
        self.assertAlmostEqual(scores["rmse"], float(np.sqrt(8 / 3)))
        self.assertGreater(scores["r2"], 0.9)

    def test_load_data_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            train_model.load_data(ROOT / "missing.csv")

    def test_chronological_and_time_series_validation(self) -> None:
        holdout = train_model.evaluate_chronological(self.df, self.X, self.y)
        self.assertEqual(set(holdout), {"mae", "rmse", "r2"})
        self.assertTrue(all(np.isfinite(value) for value in holdout.values()))
        cv = train_model.cross_validate_time_series(self.X, self.y, n_splits=2)
        self.assertEqual(cv["folds"], 2)
        self.assertGreaterEqual(cv["mae_std"], 0)
        self.assertEqual(
            set(cv),
            {"folds", "mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "r2_std"},
        )

    def test_save_model_roundtrip_and_metadata(self) -> None:
        model = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=0)
        model.fit(self.X.iloc[:200], self.y.iloc[:200])
        metrics = {"mae": 10.0, "rmse": 12.0, "r2": 0.9}
        metadata = train_model.build_metadata(self.df)
        self.assertEqual(metadata["schema_version"], common.MODEL_SCHEMA_VERSION)
        self.assertEqual(metadata["dataset_rows"], len(self.df))
        with tempfile.TemporaryDirectory() as tmp:
            path = train_model.save_model(model, metrics, Path(tmp) / "model.pkl", metadata=metadata)
            payload = common.validate_model_payload(joblib.load(path))
            self.assertEqual(payload["metrics"], metrics)
            self.assertEqual(payload["metadata"]["dataset_file"], common.DATA_PATH.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
