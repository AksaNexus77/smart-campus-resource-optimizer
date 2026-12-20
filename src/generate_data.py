"""
Smart Campus Resource Optimizer
Phase 1: Synthetic Data Generator
-----------------------------------
Generates realistic library occupancy data with:
- Daily/hourly patterns (peak hours, quiet hours)
- Exam-period spikes (Jan & May)
- Day-of-week variation
- Random noise (because real data is always messy!)

Run:  python src/generate_data.py                 -> data/campus_library_data.csv
      python src/generate_data.py --days 730 --seed 7 --noise 0.08   (optional)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (DATA_PATH, DAYS, EXAM_MONTHS, MAX_CAP, NOISE_STD, SEED,
                    START_DATE)

# ── Base occupancy by hour (0-23).  Values = fraction of max capacity ─────────
HOURLY_BASE = [
    0.01, 0.01, 0.01, 0.01, 0.01, 0.02,   #  0-5
    0.05, 0.15, 0.35, 0.55, 0.65, 0.70,   #  6-11
    0.60, 0.65, 0.75, 0.80, 0.78, 0.70,   # 12-17
    0.60, 0.65, 0.55, 0.40, 0.20, 0.08,   # 18-23
]

# ── Day-of-week multiplier (Mon=0 … Sun=6) ────────────────────────────────────
DOW_MULT = [1.00, 1.05, 1.10, 1.05, 0.90, 0.50, 0.30]

EXAM_BOOST = 0.25     # +25 % of capacity during exam months

REQUIRED_COLUMNS = [
    "Timestamp", "Day_of_Week", "Hour", "Month", "Is_Exam_Week", "Library_Occupancy",
]


def generate(days: int = DAYS, seed: int = SEED, noise: float = NOISE_STD) -> pd.DataFrame:
    """Build the synthetic dataset (also imported by tests)."""
    if days < 1:
        raise ValueError("days must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(start=START_DATE, periods=days * 24, freq="h")
    hour    = timestamps.hour.to_numpy()
    dow     = timestamps.day_of_week.to_numpy()        # 0 = Monday
    month   = timestamps.month.to_numpy()
    is_exam = np.isin(month, list(EXAM_MONTHS)).astype(int)

    # Combine signals, cap to 0-1, add Gaussian noise, cap again
    pct = np.clip(np.array(HOURLY_BASE)[hour] * np.array(DOW_MULT)[dow]
                  + EXAM_BOOST * is_exam, 0, 1)
    pct = np.clip(pct + rng.normal(0, noise, size=len(pct)), 0, 1)

    return pd.DataFrame({
        "Timestamp":         timestamps,
        "Day_of_Week":       timestamps.day_name(),
        "Hour":              hour,
        "Month":             month,
        "Is_Exam_Week":      is_exam,
        "Library_Occupancy": np.rint(pct * MAX_CAP).astype(int),
    })


def validate_dataset(df: pd.DataFrame) -> None:
    """Raise ValueError when generated data violates quality expectations."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("dataset is empty")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("dataset contains missing values")
    if not df["Timestamp"].is_unique:
        raise ValueError("timestamps must be unique")
    if not df["Hour"].between(0, 23).all():
        raise ValueError("Hour values must be between 0 and 23")
    if not df["Month"].between(1, 12).all():
        raise ValueError("Month values must be between 1 and 12")
    if not df["Is_Exam_Week"].isin([0, 1]).all():
        raise ValueError("Is_Exam_Week must be 0 or 1")
    if not df["Library_Occupancy"].between(0, MAX_CAP).all():
        raise ValueError(f"Library_Occupancy must be between 0 and {MAX_CAP}")


def summarize(df: pd.DataFrame) -> dict[str, object]:
    """Return compact quality/summary statistics for console output."""
    return {
        "rows": int(len(df)),
        "start": df["Timestamp"].min(),
        "end": df["Timestamp"].max(),
        "months": [int(m) for m in sorted(df["Month"].unique())],
        "average": float(df["Library_Occupancy"].mean()),
        "maximum": int(df["Library_Occupancy"].max()),
    }


def write_dataset(df: pd.DataFrame, path: Path = DATA_PATH) -> Path:
    """Validate and write the dataset as CSV, creating parent folders if needed."""
    validate_dataset(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic library occupancy data.")
    parser.add_argument("--days",  type=int,   default=DAYS,      help=f"days of data (default {DAYS})")
    parser.add_argument("--seed",  type=int,   default=SEED,      help=f"random seed (default {SEED})")
    parser.add_argument("--noise", type=float, default=NOISE_STD, help=f"noise std as fraction of capacity (default {NOISE_STD})")
    args = parser.parse_args(argv)

    df = generate(args.days, args.seed, args.noise)
    path = write_dataset(df)
    stats = summarize(df)

    print("✅  Dataset generated:", path.name)
    print(f"    Rows      : {stats['rows']:,}")
    print(f"    Date range: {stats['start']} → {stats['end']}")
    print(f"    Months    : {stats['months']}")
    print(f"    Avg occ.  : {stats['average']:.1f} people")
    print(f"    Max occ.  : {stats['maximum']} people")
    print()
    print(df.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
