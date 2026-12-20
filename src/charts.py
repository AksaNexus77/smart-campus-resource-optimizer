"""
Smart Campus Resource Optimizer
Chart builders (Altair) used by app.py
---------------------------------------
Each function takes a DataFrame and returns an Altair chart, so the app file
stays short and every chart can be tested or rendered on its own.
"""

import altair as alt
import pandas as pd

from common import DAY_ORDER, MAX_CAP

ACCENT = "#00C49A"
NORMAL, EXAM = "#5B9BD5", "#E05C5C"
_HOUR_LABEL = "(datum.value < 10 ? '0' : '') + datum.value + ':00'"


def _hour_axis(title="Hour of day"):
    return alt.X("Hour:Q", scale=alt.Scale(domain=[0, 23]),
                 axis=alt.Axis(values=list(range(0, 24, 2)), title=title, labelExpr=_HOUR_LABEL))


def _people(field="Predicted"):
    return alt.Y(f"{field}:Q", title="People", scale=alt.Scale(domain=[0, MAX_CAP]))


def forecast_chart(fc: pd.DataFrame, hour: int, height=320):
    """24-hour curve with model-range band, selected-hour marker and 70 % line."""
    base = alt.Chart(fc).encode(x=_hour_axis())
    band = base.mark_area(opacity=0.22, color=ACCENT).encode(
        y=alt.Y("Low:Q", title="People", scale=alt.Scale(domain=[0, MAX_CAP])), y2="High:Q")
    line = base.mark_line(color=ACCENT, strokeWidth=3,
                          point=alt.OverlayMarkDef(color=ACCENT, size=45)).encode(
        y="Predicted:Q",
        tooltip=[alt.Tooltip("Time:N"), alt.Tooltip("Predicted:Q", title="People"),
                 alt.Tooltip("Low:Q"), alt.Tooltip("High:Q"), alt.Tooltip("Status:N")])
    sel = alt.Chart(pd.DataFrame({"Hour": [hour]})).mark_rule(
        color="#f39c12", strokeWidth=2, strokeDash=[6, 4]).encode(
        x=alt.X("Hour:Q", scale=alt.Scale(domain=[0, 23])))
    busy = alt.Chart(pd.DataFrame({"y": [MAX_CAP * 0.7]})).mark_rule(
        color="#e74c3c", strokeDash=[2, 4], opacity=0.6).encode(y="y:Q")
    return (band + line + sel + busy).properties(height=height)


def week_heatmap(grid: pd.DataFrame, day_name: str, hour: int, height=330):
    """Day × hour heatmap of predicted people, with the selected slot outlined."""
    heat = alt.Chart(grid).encode(
        x=alt.X("Hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Day:N", sort=DAY_ORDER, title=None))
    rect = heat.mark_rect(stroke="rgba(0,0,0,.25)").encode(
        color=alt.Color("Predicted:Q", title="People",
                        scale=alt.Scale(scheme="yelloworangered", domain=[0, MAX_CAP])),
        tooltip=["Day:N", "Time:N", alt.Tooltip("Predicted:Q", title="People"), "Status:N"])
    text = heat.mark_text(fontSize=9).encode(
        text=alt.Text("Predicted:Q", format=".0f"),
        color=alt.condition(alt.datum.Predicted > 170, alt.value("white"), alt.value("#222")))
    pick = alt.Chart(pd.DataFrame({"Day": [day_name], "Hour": [hour]})).mark_rect(
        fill=None, stroke=ACCENT, strokeWidth=3).encode(
        x="Hour:O", y=alt.Y("Day:N", sort=DAY_ORDER))
    return (rect + text + pick).properties(height=height)


def exam_vs_normal(both: pd.DataFrame, height=300):
    """`both` needs a 'Series' column with values Normal / Exam."""
    return alt.Chart(both).mark_line(strokeWidth=3, point=True).encode(
        x=_hour_axis(), y=_people(),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Normal", "Exam"], range=[NORMAL, EXAM])),
        tooltip=["Series:N", "Time:N", alt.Tooltip("Predicted:Q", title="People")]).properties(height=height)


def days_compare(days_df: pd.DataFrame, height=300):
    """`days_df` needs a 'Day' column."""
    return alt.Chart(days_df).mark_line(strokeWidth=3).encode(
        x=_hour_axis(), y=_people(), color=alt.Color("Day:N", sort=DAY_ORDER),
        tooltip=["Day:N", "Time:N", alt.Tooltip("Predicted:Q", title="People")]).properties(height=height)


def weekday_weekend(wk: pd.DataFrame, occ="Library_Occupancy", height=260):
    return alt.Chart(wk).mark_line(strokeWidth=3).encode(
        x=alt.X("Hour:Q", title="Hour of day"), y=alt.Y(f"{occ}:Q", title="Avg people"),
        color="Type:N",
        tooltip=["Type:N", "Hour:Q", alt.Tooltip(f"{occ}:Q", format=".0f")]).properties(height=height)


def monthly_bars(mo: pd.DataFrame, occ="Library_Occupancy", height=260):
    """`mo` needs Month, an 'Exam' column (Exam/Normal) and the occupancy column."""
    return alt.Chart(mo).mark_bar().encode(
        x=alt.X("Month:O", axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{occ}:Q", title="Avg people"),
        color=alt.Color("Exam:N", scale=alt.Scale(domain=["Normal", "Exam"], range=[NORMAL, EXAM])),
        tooltip=["Month:O", "Exam:N", alt.Tooltip(f"{occ}:Q", format=".0f")]).properties(height=height)


def importance_bars(imp: pd.DataFrame, height=260):
    return alt.Chart(imp).mark_bar(color=ACCENT).encode(
        x="Importance:Q", y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".3f")]).properties(height=height)
