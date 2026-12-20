"""
Smart Campus Resource Optimizer
Project self-check  —  run:  python tests/test_project.py
-------------------------------------------------------
Verifies that every file is connected and consistent:
  * src/common.py helpers, validation and model-artifact checks behave
  * data CSV, model.pkl, lineage metadata and the feature list agree
  * analytics helpers and chart builders return sensible results
  * the Streamlit app starts, every control works and downloads render
"""

import itertools
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import joblib
import numpy as np
import pandas as pd

import analytics
import charts
from common import (DAY_ORDER, DATA_PATH, EXAM_MONTHS, FEATURES, MAX_CAP,
                    MODEL_PATH, build_features, dataset_fingerprint, forecast_day,
                    forecast_week, predict_range, status_for, status_short,
                    validate_model_payload)

passed = 0


def check(name, condition):
    global passed
    if not condition:
        sys.exit(f"❌  FAILED: {name}")
    passed += 1
    print(f"✅  {name}")


# ── common.py ──────────────────────────────────────────────────────────────────
X = build_features(np.arange(24), 5, 2, 1)
check("build_features returns the model's columns in order", list(X.columns) == FEATURES)
check("build_features handles scalars", len(build_features(3, 4, 5, 0)) == 1)
check("status thresholds", [status_short(p).split()[1] for p in (0.1, 0.5, 0.8, 0.95, 1.0)]
      == ["Quiet", "Moderate", "Busy", "Full", "Full"])
check("status_for returns label + colour", status_for(0.5)[1].startswith("#"))

# ── data + model files ─────────────────────────────────────────────────────────
check("campus_library_data.csv exists", DATA_PATH.exists())
df = pd.read_csv(DATA_PATH)
check("data covers all 12 months", sorted(df["Month"].unique()) == list(range(1, 13)))
check("exam flag matches EXAM_MONTHS", set(df.loc[df.Is_Exam_Week == 1, "Month"]) == EXAM_MONTHS)
check("occupancy within 0..capacity", df["Library_Occupancy"].between(0, MAX_CAP).all())

check("model.pkl exists", MODEL_PATH.exists())
payload = joblib.load(MODEL_PATH)
model = payload["model"]
check("model.pkl feature list == common.FEATURES", payload["features"] == FEATURES)
check("model.pkl stores metrics", {"mae", "rmse", "r2"} <= set(payload["metrics"]))
check("model artifact passes schema validation", validate_model_payload(payload) is payload)
check("model artifact stores lineage metadata",
      {"schema_version", "dataset_sha256", "dataset_rows"} <= set(payload.get("metadata", {})))
check("model metadata matches dataset rows", payload["metadata"]["dataset_rows"] == len(df))
check("model metadata dataset hash matches CSV",
      payload["metadata"]["dataset_sha256"] == dataset_fingerprint())
check("model stores hold-out and cross-validation metrics",
      {"time_split", "cv"} <= set(payload["metrics"]))

# ── predictions ────────────────────────────────────────────────────────────────
mean, lo, hi = predict_range(model, build_features(np.arange(24), 3, 2, 0))
check("low <= mean <= high everywhere", ((lo <= mean) & (mean <= hi)).all())
week = forecast_week(model, 3, 0)
check("weekly grid has 168 rows", len(week) == 168)
check("all predictions within 0..capacity", week["Predicted"].between(0, MAX_CAP).all())
wed3pm = week[(week.Day == "Wednesday") & (week.Hour == 15)].Predicted.iloc[0]
sun3am = week[(week.Day == "Sunday") & (week.Hour == 3)].Predicted.iloc[0]
check("Wednesday 15:00 is far busier than Sunday 03:00", wed3pm > sun3am + 100)
check("exam period is busier than normal",
      forecast_day(model, 2, 5, 1).Predicted.sum() > forecast_day(model, 2, 5, 0).Predicted.sum())
check("weekend quieter than weekday", week[week.Day == "Sunday"].Predicted.mean()
      < week[week.Day == "Wednesday"].Predicted.mean())


def raises_value_error(call):
    try:
        call()
    except ValueError:
        return True
    return False


check("invalid calendar inputs are rejected",
      raises_value_error(lambda: forecast_day(model, 7, 5, 0)))

# ── analytics.py ───────────────────────────────────────────────────────────────
data = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
summary = analytics.dataset_summary(data)
check("analytics summary matches dataset",
      summary["records"] == len(df) and summary["peak_day"] == "Wednesday"
      and summary["peak_hour"] == 15)
check("dataset passes analytics quality checks", analytics.data_quality_summary(data)["passed"])
slots = analytics.best_slots(week, DAY_ORDER[:5], limit=8)
check("best-slot planner returns 8 sorted study slots",
      len(slots) == 8 and slots["Predicted"].is_monotonic_increasing
      and slots["Time"].between("08:00", "21:00").all())

# ── charts.py ──────────────────────────────────────────────────────────────────
fc = forecast_day(model, 2, 5, 1)
both = pd.concat([fc.assign(Series="Exam"), forecast_day(model, 2, 5, 0).assign(Series="Normal")])
importance = pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_})
built = [charts.forecast_chart(fc, 15), charts.week_heatmap(week, "Wednesday", 15),
         charts.exam_vs_normal(both), charts.days_compare(fc.assign(Day="Wednesday")),
         charts.weekday_weekend(analytics.weekday_weekend(data)),
         charts.monthly_bars(analytics.monthly_summary(data)),
         charts.importance_bars(importance)]
check("all chart builders produce valid Altair specs", all(c.to_dict() for c in built))

# ── the Streamlit app ──────────────────────────────────────────────────────────
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    print("⚠️   streamlit not installed — skipping app tests")
else:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    check("app starts without errors", not at.exception and not at.error)
    check("app shows 5 tabs", len(at.tabs) == 5)
    check("app offers forecast and study-plan downloads", len(at.get("download_button")) == 2)
    check("app shows data quality confirmation",
          any("Data quality checks passed" in note.value for note in at.success))
    combos = list(itertools.product([date(2024, 5, 15), date(2024, 7, 21), date(2024, 12, 2)], (0, 14, 23)))
    bad = 0
    for d, h in combos:
        at.date_input(key="sel_date").set_value(d)
        at.slider(key="hour").set_value(h)
        at.run()
        bad += bool(at.exception)
    check(f"app survives {len(combos)} date/hour combinations", bad == 0)
    at.checkbox(key="exam_12").set_value(True).run()
    check("exam checkbox 'what if' works", not at.exception)
    at.multiselect(key="cmp_days").set_value(DAY_ORDER).run()
    check("compare tab with all 7 days works", not at.exception)

print(f"\n🎉  All {passed} checks passed.")
