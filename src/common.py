"""
Smart Campus Resource Optimizer
Shared configuration + helpers  (v3)
-------------------------------------
Every script (src/generate_data.py, src/eda.py, src/train_model.py,
app.py, tests/test_project.py) imports from this file, so constants, feature
engineering and prediction helpers are defined ONCE and can never drift apart.
"""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── Paths (always relative to the project root, so scripts run from any folder)
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
MODEL_DIR   = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"
DATA_PATH   = DATA_DIR / "campus_library_data.csv"
MODEL_PATH  = MODEL_DIR / "model.pkl"

# ── Data settings ─────────────────────────────────────────────────────────────
MAX_CAP     = 300            # library seats
START_DATE  = "2024-01-01"
DAYS        = 366            # full year (2024 is a leap year) -> all 12 months
SEED        = 42
NOISE_STD   = 0.05           # ±5 % random noise in the synthetic data
EXAM_MONTHS = {1, 5}         # Jan & May = finals periods in the synthetic data

# ── App settings ──────────────────────────────────────────────────────────────
TIMEZONE   = "Asia/Karachi"  # used by the app's "Use current time" button
OPEN_HOUR  = 8               # "study hours" used by the best-time finder
CLOSE_HOUR = 22              # (08:00 – 21:59)
VERSION    = "3.0"

# ── Calendar ──────────────────────────────────────────────────────────────────
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
DAY_MAP   = {d: i for i, d in enumerate(DAY_ORDER)}

# ── Model settings ────────────────────────────────────────────────────────────
FEATURES = ["Hour", "Hour_sin", "Hour_cos",
            "Month", "Month_sin", "Month_cos",
            "Day_Num", "Is_Exam_Week"]
TARGET = "Library_Occupancy"
MODEL_SCHEMA_VERSION = 1
REQUIRED_MODEL_KEYS = ("model", "features", "metrics")

# (upper limit of occupancy fraction, short name, icon, long label, colour)
STATUS_LEVELS = [
    (0.40, "Quiet",    "🟢", "Quiet — Plenty of seats",      "#2ecc71"),
    (0.70, "Moderate", "🟡", "Moderate — Getting busy",      "#f39c12"),
    (0.90, "Busy",     "🔴", "Busy — Limited seats left",    "#e74c3c"),
    (1.01, "Full",     "🚨", "Near Full Capacity!",          "#c0392b"),
]


def validate_month(month: int) -> None:
    """Raise ValueError when a calendar month is outside 1..12."""
    if not 1 <= int(month) <= 12:
        raise ValueError(f"month must be between 1 and 12, got {month!r}")


def validate_day_inputs(month: int, day_num: int) -> None:
    """Raise ValueError when month or weekday index is outside calendar bounds."""
    validate_month(month)
    if not 0 <= int(day_num) <= 6:
        raise ValueError(f"day_num must be between 0 (Monday) and 6 (Sunday), got {day_num!r}")


def _level(pct: float) -> tuple[float, str, str, str, str]:
    for level in STATUS_LEVELS:
        if pct < level[0]:
            return level
    return STATUS_LEVELS[-1]


def status_for(pct: float) -> tuple[str, str]:
    """Occupancy fraction (0-1) -> (long label, colour)."""
    _, _, icon, label, color = _level(pct)
    return f"{icon}  {label}", color


def status_short(pct: float) -> str:
    """Occupancy fraction (0-1) -> compact label for tables, e.g. '🟢 Quiet'."""
    _, short, icon, _, _ = _level(pct)
    return f"{icon} {short}"


def fmt_hour(h: int) -> str:
    """Format an hour number as HH:00."""
    return f"{int(h):02d}:00"


def build_features(hour: Any, month: Any, day_num: Any, is_exam: Any) -> pd.DataFrame:
    """Turn raw inputs (scalars or arrays) into the model's feature table.

    Used by train_model.py AND app.py -> no training/serving mismatch.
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


# ── Prediction helpers (used by the app and the tests) ────────────────────────
def predict_range(model: Any, X: pd.DataFrame, low: float = 10, high: float = 90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean prediction plus a low/high band from the spread of the forest's trees.

    Returns three integer arrays clipped to 0..MAX_CAP. The band shows how much
    the individual trees disagree (model uncertainty), not real-world noise.
    """
    arr = X[FEATURES].to_numpy()
    per_tree = np.stack([tree.predict(arr) for tree in model.estimators_])

    def clip(values: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(values), 0, MAX_CAP).astype(int)

    return (clip(per_tree.mean(axis=0)),
            clip(np.percentile(per_tree, low, axis=0)),
            clip(np.percentile(per_tree, high, axis=0)))


def forecast_day(model: Any, day_num: int, month: int, is_exam: Any) -> pd.DataFrame:
    """24-row forecast table for one day: Hour, Time, Predicted, Low, High, Percent, Status."""
    validate_day_inputs(month, day_num)
    hours = np.arange(24)
    mean, lo, hi = predict_range(model, build_features(hours, month, day_num, int(is_exam)))
    df = pd.DataFrame({"Hour": hours, "Predicted": mean, "Low": lo, "High": hi})
    df.insert(1, "Time", df["Hour"].map(fmt_hour))
    df["Percent"] = (df["Predicted"] / MAX_CAP * 100).round(1)
    df["Status"]  = (df["Predicted"] / MAX_CAP).map(status_short)
    return df


def forecast_week(model: Any, month: int, is_exam: Any) -> pd.DataFrame:
    """168-row table (7 days × 24 hours): Day, Hour, Time, Predicted, Status."""
    validate_month(month)
    day_num = np.repeat(np.arange(7), 24)
    hour    = np.tile(np.arange(24), 7)
    mean, _, _ = predict_range(model, build_features(hour, month, day_num, int(is_exam)))
    df = pd.DataFrame({"Day": [DAY_ORDER[d] for d in day_num], "Hour": hour,
                       "Predicted": mean})
    df.insert(2, "Time", df["Hour"].map(fmt_hour))
    df["Status"] = (df["Predicted"] / MAX_CAP).map(status_short)
    return df


def open_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows inside the library's study hours."""
    return df[(df["Hour"] >= OPEN_HOUR) & (df["Hour"] < CLOSE_HOUR)]


# ── Artifact and data helpers ─────────────────────────────────────────────────
def dataset_fingerprint(path: Path = DATA_PATH) -> str:
    """Return the SHA-256 hex digest of the dataset file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_payload(payload: Any) -> dict[str, Any]:
    """Validate a loaded model artifact and return it unchanged.

    Raises ValueError with an actionable message when the artifact is malformed
    or was trained for a different feature schema.
    """
    if not isinstance(payload, dict):
        raise ValueError("model artifact must be a dict with 'model', 'features' and 'metrics'")
    missing = [key for key in REQUIRED_MODEL_KEYS if key not in payload]
    if missing:
        raise ValueError(f"model artifact is missing: {', '.join(missing)}")
    if payload["features"] != FEATURES:
        raise ValueError("model was trained with a different feature list; "
                         "run `python src/train_model.py` again")
    model = payload["model"]
    if not hasattr(model, "predict") or not hasattr(model, "estimators_"):
        raise ValueError("model artifact does not contain a trained RandomForestRegressor")
    metrics = payload["metrics"]
    if not isinstance(metrics, dict) or not {"mae", "rmse", "r2"} <= set(metrics):
        raise ValueError("model artifact metrics are incomplete")
    for key in ("mae", "rmse", "r2"):
        try:
            value = float(metrics[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model metric {key!r} is not numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"model metric {key!r} is not finite")
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get("schema_version") not in (None, MODEL_SCHEMA_VERSION):
        raise ValueError("model artifact schema version is not supported; "
                         "run `python src/train_model.py` again")
    return payload
