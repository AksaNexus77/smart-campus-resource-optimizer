"""
Smart Campus Resource Optimizer
Chart builders (Altair) used by app.py
---------------------------------------
Each function takes a DataFrame and returns an Altair chart, so the app file
stays short and every chart can be tested or rendered on its own.
"""

from collections.abc import Iterable

import altair as alt
import pandas as pd

from common import DAY_ORDER, MAX_CAP

ACCENT = "#00C49A"
NORMAL = "#5B9BD5"
EXAM = "#E05C5C"
SELECTED = "#F39C12"
BUSY = "#E74C3C"
BUSY_FRACTION = 0.70
_HOUR_LABEL = "(datum.value < 10 ? '0' : '') + datum.value + ':00'"


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _hour_axis(title: str = "Hour of day") -> alt.X:
    return alt.X(
        "Hour:Q",
        scale=alt.Scale(domain=[0, 23]),
        axis=alt.Axis(values=list(range(0, 24, 2)), title=title, labelExpr=_HOUR_LABEL),
    )


def _people(field: str = "Predicted") -> alt.Y:
    return alt.Y(f"{field}:Q", title="People", scale=alt.Scale(domain=[0, MAX_CAP]))


def forecast_chart(fc: pd.DataFrame, hour: int, height: int = 320) -> alt.Chart:
    """24-hour curve with model-range band, selected-hour marker and 70 % line."""
    _require_columns(fc, ["Hour", "Time", "Predicted", "Low", "High", "Status"], "forecast")
    base = alt.Chart(fc).encode(x=_hour_axis())

    band = base.mark_area(opacity=0.22, color=ACCENT).encode(
        y=alt.Y("Low:Q", title="People", scale=alt.Scale(domain=[0, MAX_CAP])),
        y2="High:Q",
    )
    tooltips = [
        alt.Tooltip("Time:N", title="Time"),
        alt.Tooltip("Predicted:Q", title="People", format=".0f"),
    ]
    if "Percent" in fc.columns:
        tooltips.append(alt.Tooltip("Percent:Q", title="% full", format=".1f"))
    tooltips += [
        alt.Tooltip("Low:Q", title="Low", format=".0f"),
        alt.Tooltip("High:Q", title="High", format=".0f"),
        alt.Tooltip("Status:N", title="Status"),
    ]
    line = base.mark_line(
        color=ACCENT,
        strokeWidth=3,
        point=alt.OverlayMarkDef(color=ACCENT, size=45),
    ).encode(y="Predicted:Q", tooltip=tooltips)
    selected = alt.Chart(pd.DataFrame({"Hour": [int(hour)]})).mark_rule(
        color=SELECTED,
        strokeWidth=2,
        strokeDash=[6, 4],
    ).encode(x=alt.X("Hour:Q", scale=alt.Scale(domain=[0, 23])))
    busy = alt.Chart(pd.DataFrame({"y": [MAX_CAP * BUSY_FRACTION]})).mark_rule(
        color=BUSY,
        strokeDash=[2, 4],
        opacity=0.6,
    ).encode(y="y:Q")
    return (band + line + selected + busy).properties(height=height)


def week_heatmap(grid: pd.DataFrame, day_name: str, hour: int, height: int = 330) -> alt.Chart:
    """Day × hour heatmap of predicted people, with the selected slot outlined."""
    _require_columns(grid, ["Day", "Hour", "Time", "Predicted", "Status"], "weekly grid")
    heat = alt.Chart(grid).encode(
        x=alt.X("Hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Day:N", sort=DAY_ORDER, title=None),
    )
    rect = heat.mark_rect(stroke="rgba(0,0,0,.25)").encode(
        color=alt.Color(
            "Predicted:Q",
            title="People",
            scale=alt.Scale(scheme="yelloworangered", domain=[0, MAX_CAP]),
        ),
        tooltip=[
            alt.Tooltip("Day:N", title="Day"),
            alt.Tooltip("Time:N", title="Time"),
            alt.Tooltip("Predicted:Q", title="People", format=".0f"),
            alt.Tooltip("Status:N", title="Status"),
        ],
    )
    text = heat.mark_text(fontSize=9).encode(
        text=alt.Text("Predicted:Q", format=".0f"),
        color=alt.condition(
            alt.datum.Predicted > MAX_CAP * 0.57,
            alt.value("white"),
            alt.value("#222"),
        ),
    )
    pick = alt.Chart(pd.DataFrame({"Day": [day_name], "Hour": [int(hour)]})).mark_rect(
        fill=None,
        stroke=ACCENT,
        strokeWidth=3,
    ).encode(x="Hour:O", y=alt.Y("Day:N", sort=DAY_ORDER))
    return (rect + text + pick).properties(height=height)


def exam_vs_normal(both: pd.DataFrame, height: int = 300) -> alt.Chart:
    """`both` needs a 'Series' column with values Normal / Exam."""
    _require_columns(both, ["Hour", "Time", "Predicted", "Series"], "comparison data")
    return alt.Chart(both).mark_line(strokeWidth=3, point=True).encode(
        x=_hour_axis(),
        y=_people(),
        color=alt.Color(
            "Series:N",
            title="Period",
            scale=alt.Scale(domain=["Normal", "Exam"], range=[NORMAL, EXAM]),
        ),
        tooltip=[
            alt.Tooltip("Series:N", title="Period"),
            alt.Tooltip("Time:N", title="Time"),
            alt.Tooltip("Predicted:Q", title="People", format=".0f"),
        ],
    ).properties(height=height)


def days_compare(days_df: pd.DataFrame, height: int = 300) -> alt.Chart:
    """`days_df` needs a 'Day' column."""
    _require_columns(days_df, ["Day", "Hour", "Time", "Predicted"], "day comparison data")
    return alt.Chart(days_df).mark_line(strokeWidth=3).encode(
        x=_hour_axis(),
        y=_people(),
        color=alt.Color("Day:N", sort=DAY_ORDER, title="Day"),
        tooltip=[
            alt.Tooltip("Day:N", title="Day"),
            alt.Tooltip("Time:N", title="Time"),
            alt.Tooltip("Predicted:Q", title="People", format=".0f"),
        ],
    ).properties(height=height)


def weekday_weekend(wk: pd.DataFrame, occ: str = "Library_Occupancy", height: int = 260) -> alt.Chart:
    """Average occupancy by hour, split into weekday and weekend."""
    _require_columns(wk, ["Type", "Hour", occ], "weekday/weekend data")
    return alt.Chart(wk).mark_line(strokeWidth=3).encode(
        x=alt.X("Hour:Q", title="Hour of day"),
        y=alt.Y(f"{occ}:Q", title="Avg people"),
        color=alt.Color("Type:N", title="Day type"),
        tooltip=[
            alt.Tooltip("Type:N", title="Day type"),
            alt.Tooltip("Hour:Q", title="Hour"),
            alt.Tooltip(f"{occ}:Q", title="Avg people", format=".0f"),
        ],
    ).properties(height=height)


def monthly_bars(mo: pd.DataFrame, occ: str = "Library_Occupancy", height: int = 260) -> alt.Chart:
    """`mo` needs Month, an 'Exam' column (Exam/Normal) and the occupancy column."""
    _require_columns(mo, ["Month", "Exam", occ], "monthly data")
    return alt.Chart(mo).mark_bar().encode(
        x=alt.X("Month:O", title="Month", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{occ}:Q", title="Avg people"),
        color=alt.Color(
            "Exam:N",
            title="Period",
            scale=alt.Scale(domain=["Normal", "Exam"], range=[NORMAL, EXAM]),
        ),
        tooltip=[
            alt.Tooltip("Month:O", title="Month"),
            alt.Tooltip("Exam:N", title="Period"),
            alt.Tooltip(f"{occ}:Q", title="Avg people", format=".0f"),
        ],
    ).properties(height=height)


def importance_bars(imp: pd.DataFrame, height: int = 260) -> alt.Chart:
    """Horizontal bars of random-forest feature importances."""
    _require_columns(imp, ["Feature", "Importance"], "feature importance data")
    return alt.Chart(imp).mark_bar(color=ACCENT).encode(
        x=alt.X("Importance:Q", title="Importance"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=[
            alt.Tooltip("Feature:N", title="Feature"),
            alt.Tooltip("Importance:Q", title="Importance", format=".3f"),
        ],
    ).properties(height=height)
