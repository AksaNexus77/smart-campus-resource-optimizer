"""
Smart Campus Resource Optimizer
Phase 1: Synthetic Data Generator
-----------------------------------
Generates realistic library occupancy data with:
- Daily/hourly patterns (peak hours, quiet hours)
- Exam-period spikes (Jan & May)
- Day-of-week variation
- Random noise (because real data is always messy!)

Run:  python generate_data.py   ->  campus_library_data.csv
"""

import numpy as np
import pandas as pd

from common import (DATA_PATH, DAYS, EXAM_MONTHS, MAX_CAP, SEED, START_DATE)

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
NOISE_STD  = 0.05     # ±5 % random noise

rng = np.random.default_rng(SEED)

timestamps = pd.date_range(start=START_DATE, periods=DAYS * 24, freq="h")
hour    = timestamps.hour.to_numpy()
dow     = timestamps.dayofweek.to_numpy()          # 0 = Monday
month   = timestamps.month.to_numpy()
is_exam = np.isin(month, list(EXAM_MONTHS)).astype(int)

# Combine signals, cap to 0-1, add Gaussian noise, cap again
pct = np.clip(np.array(HOURLY_BASE)[hour] * np.array(DOW_MULT)[dow]
              + EXAM_BOOST * is_exam, 0, 1)
pct = np.clip(pct + rng.normal(0, NOISE_STD, size=len(pct)), 0, 1)

df = pd.DataFrame({
    "Timestamp":         timestamps,
    "Day_of_Week":       timestamps.day_name(),
    "Hour":              hour,
    "Month":             month,
    "Is_Exam_Week":      is_exam,
    "Library_Occupancy": np.rint(pct * MAX_CAP).astype(int),
})
df.to_csv(DATA_PATH, index=False)

print("✅  Dataset generated:", DATA_PATH.name)
print(f"    Rows      : {len(df):,}")
print(f"    Date range: {df['Timestamp'].min()} → {df['Timestamp'].max()}")
print(f"    Months    : {[int(m) for m in sorted(df['Month'].unique())]}")
print(f"    Avg occ.  : {df['Library_Occupancy'].mean():.1f} people")
print(f"    Max occ.  : {df['Library_Occupancy'].max()} people")
print()
print(df.head(10).to_string(index=False))
