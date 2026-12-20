"""
Smart Campus Resource Optimizer
Analytics helpers for dataset insights and forecast tables
-----------------------------------------------------------
Pure pandas functions kept separate from Streamlit so they can be tested
directly and reused by scripts or notebooks.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from common import EXAM_MONTHS, MAX_CAP, open_hours

OCCUPANCY = "Library_Occupancy"
SLOT_COLUMNS = ["Time", "Predicted", "Status"]
BEST_SLOT_COLUMNS = ["Day", "Time", "Predicted", "Status"]
QUALITY_COLUMNS = ["Timestamp", "Day_of_Week", "Hour", "Month", "Is_Exam_Week", OCCUPANCY]


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str = "dataframe") -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def dataset_summary(df: pd.DataFrame, occ: str = OCCUPANCY) -> dict[str, Any]:
    """Return headline KPIs used by the Insights tab."""
    _require_columns(df, ["Day_of_Week", "Hour", "Is_Exam_Week", occ])
    if df.empty:
        raise ValueError("cannot summarise an empty dataset")

    slot = df.groupby(["Day_of_Week", "Hour"])[occ].mean()
    peak_day, peak_hour = slot.idxmax()
    exam = df.loc[df["Is_Exam_Week"] == 1, occ]
    normal = df.loc[df["Is_Exam_Week"] == 0, occ]
    exam_avg = float(exam.mean()) if len(exam) else float("nan")
    normal_avg = float(normal.mean()) if len(normal) else float("nan")

    return {
        "records": int(len(df)),
        "average_occupancy": float(df[occ].mean()),
        "peak_day": str(peak_day),
        "peak_hour": int(peak_hour),
        "peak_average": float(slot.max()),
        "exam_average": exam_avg,
        "normal_average": normal_avg,
        "exam_delta": exam_avg - normal_avg,
        "exam_boost_pct": (exam_avg / normal_avg - 1) * 100 if normal_avg else float("nan"),
    }


def data_quality_summary(df: pd.DataFrame, occ: str = OCCUPANCY) -> dict[str, Any]:
    """Return lightweight data-quality checks used by the Insights tab."""
    _require_columns(df, QUALITY_COLUMNS)
    if df.empty:
        raise ValueError("cannot assess an empty dataset")

    timestamps = pd.to_datetime(df["Timestamp"], errors="coerce")
    occupancy = df[occ].dropna()
    counts = {
        "missing_values": int(df[QUALITY_COLUMNS].isna().sum().sum()),
        "invalid_timestamps": int(timestamps.isna().sum()),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "invalid_hours": int((~df["Hour"].between(0, 23)).sum()),
        "invalid_months": int((~df["Month"].between(1, 12)).sum()),
        "out_of_range": int((~occupancy.between(0, MAX_CAP)).sum()),
    }
    issues = [name for name, count in counts.items() if count]
    return {
        "rows": int(len(df)),
        "months_covered": int(df["Month"].nunique()),
        **counts,
        "issues": issues,
        "passed": not issues,
    }


def weekday_weekend(df: pd.DataFrame, occ: str = OCCUPANCY) -> pd.DataFrame:
    """Average hourly occupancy split into weekday vs weekend."""
    _require_columns(df, ["Timestamp", "Hour", occ])
    work = df.assign(
        Timestamp=pd.to_datetime(df["Timestamp"]),
    )
    work = work.assign(
        Type=np.where(work["Timestamp"].dt.day_of_week < 5, "Weekday", "Weekend"),
    )
    return work.groupby(["Type", "Hour"])[occ].mean().reset_index()


def monthly_summary(df: pd.DataFrame, occ: str = OCCUPANCY) -> pd.DataFrame:
    """Average occupancy per month, labelled as Exam or Normal."""
    _require_columns(df, ["Month", occ])
    monthly = df.groupby("Month")[occ].mean().reset_index()
    monthly["Exam"] = monthly["Month"].isin(EXAM_MONTHS).map({True: "Exam", False: "Normal"})
    return monthly


def _study_rows(forecast: pd.DataFrame) -> pd.DataFrame:
    _require_columns(forecast, ["Hour", "Time", "Predicted", "Status"], name="forecast")
    return open_hours(forecast)


def quietest_hours(forecast: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the n quietest study hours from a day forecast."""
    rows = _study_rows(forecast)
    return rows.nsmallest(n, "Predicted")[SLOT_COLUMNS].reset_index(drop=True)


def busiest_hours(forecast: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the n busiest hours from a day forecast."""
    rows = _study_rows(forecast)
    return rows.nlargest(n, "Predicted")[SLOT_COLUMNS].reset_index(drop=True)


def best_slots(grid: pd.DataFrame, days: Iterable[str], limit: int = 8) -> pd.DataFrame:
    """Return the quietest study slots in a weekly grid for the selected days."""
    _require_columns(grid, ["Day", "Hour", "Time", "Predicted", "Status"], name="weekly grid")
    selected = [str(day) for day in days]
    subset = open_hours(grid[grid["Day"].isin(selected)])
    if subset.empty:
        return pd.DataFrame(columns=BEST_SLOT_COLUMNS)
    return (
        subset.nsmallest(limit, "Predicted")[BEST_SLOT_COLUMNS]
        .reset_index(drop=True)
    )
