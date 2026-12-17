"""
Smart Campus Resource Optimizer
Shared configuration + helpers
-------------------------------
Every script (generate_data.py, eda.py, train_model.py, app.py) imports from
this file, so constants and feature engineering are defined ONCE and can never
drift apart between training and the web app.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths (always relative to this file, so scripts run from any folder) ──────
BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "campus_library_data.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

# ── Data settings ─────────────────────────────────────────────────────────────
MAX_CAP     = 300            # library seats
START_DATE  = "2024-01-01"
DAYS        = 366            # full year (2024 is a leap year) -> all 12 months
SEED        = 42
EXAM_MONTHS = {1, 5}         # Jan & May = finals periods in the synthetic data

# ── Calendar ──────────────────────────────────────────────────────────────────
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
DAY_MAP   = {d: i for i, d in enumerate(DAY_ORDER)}

# ── Model settings ────────────────────────────────────────────────────────────
FEATURES = ["Hour", "Hour_sin", "Hour_cos",
            "Month", "Month_sin", "Month_cos",
            "Day_Num", "Is_Exam_Week"]
TARGET = "Library_Occupancy"


def build_features(hour, month, day_num, is_exam) -> pd.DataFrame:
    """Turn raw inputs (scalars or arrays) into the model's feature table.

    Used by BOTH train_model.py and app.py -> no training/serving mismatch.
    Cyclical (sin/cos) encoding makes hour 23 and hour 0 'close' to each other.
    """
    hour, month, day_num, is_exam = np.broadcast_arrays(
        np.atleast_1d(hour), np.atleast_1d(month),
        np.atleast_1d(day_num), np.atleast_1d(is_exam),
    )
    return pd.DataFrame(
        {
            "Hour":         hour,
            "Hour_sin":     np.sin(2 * np.pi * hour / 24),
            "Hour_cos":     np.cos(2 * np.pi * hour / 24),
            "Month":        month,
            "Month_sin":    np.sin(2 * np.pi * month / 12),
            "Month_cos":    np.cos(2 * np.pi * month / 12),
            "Day_Num":      day_num,
            "Is_Exam_Week": is_exam,
        },
        columns=FEATURES,
    )


def status_for(pct: float):
    """Occupancy fraction (0-1) -> (label, colour). Used by the app."""
    if pct < 0.40:
        return "🟢  Quiet — Plenty of seats", "#2ecc71"
    if pct < 0.70:
        return "🟡  Moderate — Getting busy", "#f39c12"
    if pct < 0.90:
        return "🔴  Busy — Limited seats left", "#e74c3c"
    return "🚨  Near Full Capacity!", "#c0392b"
