"""
Smart Campus Resource Optimizer  ·  v3
Phase 4: Streamlit Web App
----------------------------
Run with:  streamlit run app.py
"""

import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import analytics
import charts
from common import (CLOSE_HOUR, DATA_PATH, DAY_ORDER, EXAM_MONTHS, FEATURES,
                    FIGURES_DIR, MAX_CAP, MODEL_PATH, OPEN_HOUR, TIMEZONE,
                    VERSION, fmt_hour, forecast_day, forecast_week, open_hours,
                    status_for, validate_model_payload)

st.set_page_config(page_title="Smart campus resource optimizer",
                   page_icon=":material/library_books:",
                   layout="wide", initial_sidebar_state="expanded")


# ── Cached loaders ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["Timestamp"]) if DATA_PATH.exists() else None


@st.cache_data(show_spinner=False)
def get_forecast(day_num, month, is_exam, sig):
    return forecast_day(model, day_num, month, is_exam)


@st.cache_data(show_spinner=False)
def get_week(month, is_exam, sig):
    return forecast_week(model, month, is_exam)


def now_local() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(TIMEZONE))
    except Exception:                       # tzdata missing (e.g. some Windows setups)
        return datetime.now()


# ── Load model (with friendly errors) ──────────────────────────────────────────
st.title("Smart campus resource optimizer", icon=":material/library_books:")
st.caption("Find the best time to study — predicted library occupancy, hour by hour.")

try:
    payload = validate_model_payload(load_model())
except FileNotFoundError:
    st.error("⚠️  `models/model.pkl` not found. Run `python src/generate_data.py` then "
             "`python src/train_model.py` first, then restart the app.")
    st.stop()
except ValueError as exc:
    st.error(f"⚠️  `models/model.pkl` cannot be used: {exc}.")
    st.stop()

model     = payload["model"]
metrics   = payload["metrics"]
metadata  = payload.get("metadata") or {}
sig = MODEL_PATH.stat().st_mtime            # busts the cache when the model is retrained

# ── Sidebar ────────────────────────────────────────────────────────────────────
if "sel_date" not in st.session_state:
    _n = now_local()
    st.session_state.sel_date, st.session_state.hour = _n.date(), _n.hour


def use_now():
    n = now_local()
    st.session_state.sel_date, st.session_state.hour = n.date(), n.hour


with st.sidebar:
    st.header("When are you going?", icon=":material/schedule:")
    st.button("Use current time", icon=":material/my_location:", on_click=use_now, width="stretch")
    sel_date = st.date_input("Date", key="sel_date",
                             help="Only the weekday and month matter — the model learned weekly and seasonal patterns.")
    hour = st.slider("Hour of day", 0, 23, key="hour", format="%d:00")
    month, day_num = sel_date.month, sel_date.weekday()
    day_name = DAY_ORDER[day_num]
    is_exam = st.checkbox(
        "Exam period", value=month in EXAM_MONTHS, key=f"exam_{month}",
        help="Turned on automatically for months "
             f"{', '.join(map(str, sorted(EXAM_MONTHS)))} (finals in the training data). Tick it to test 'what if'.")
    with st.container(border=True):
        st.markdown(f"**{day_name}**, {sel_date:%d %B}")
        st.caption(f"Capacity: {MAX_CAP} seats · Study hours {fmt_hour(OPEN_HOUR)}–{fmt_hour(CLOSE_HOUR)}")
        if metrics:
            st.caption(f"Model error: ±{metrics['mae']:.0f} people (MAE) · R² {metrics['r2']:.2f}")

# ── Predictions for the selection ──────────────────────────────────────────────
fc   = get_forecast(day_num, month, bool(is_exam), sig)
row  = fc.iloc[hour]
pred, lo, hi = int(row.Predicted), int(row.Low), int(row.High)
pct  = pred / MAX_CAP
label, _ = status_for(pct)
prev = int(fc.Predicted.iloc[(hour - 1) % 24])
study = open_hours(fc)
quiet = analytics.quietest_hours(fc, 1).iloc[0]

tab_pred, tab_plan, tab_cmp, tab_ins, tab_about = st.tabs(
    [":material/online_prediction: Prediction",
     ":material/calendar_month: Weekly planner",
     ":material/compare_arrows: Compare",
     ":material/insights: Insights",
     ":material/info: About"])

# ═══════════════════════════ TAB 1 · PREDICTION ═══════════════════════════════
with tab_pred:
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.caption(f"{day_name} · {fmt_hour(hour)}" + (" · Exam period" if is_exam else ""))
            st.metric("People expected in the library", pred)
            badge_color = "green" if pct < 0.40 else "orange" if pct < 0.70 else "red"
            st.badge(label.split("  ", 1)[1], color=badge_color)
            st.progress(min(float(pct), 1.0), text=f"{pct * 100:.0f}% of {MAX_CAP} seats")
            st.caption("Busy from 40% · crowded from 70% · near full at 90%")
    with right:
        st.metric("Free seats", f"{MAX_CAP - pred}", help="Capacity minus predicted people",
                  icon=":material/event_seat:", border=True)
        st.metric("Change vs previous hour", f"{pred}", delta=f"{pred - prev:+d} people",
                  delta_color="inverse", icon=":material/swap_vert:", border=True)
        st.metric("Model range", f"{lo} – {hi}",
                  help="10th–90th percentile of the 100 trees' predictions (model uncertainty, not real-world noise).",
                  icon=":material/straighten:", border=True)

    # Advice
    if pct < 0.40:
        st.success(f"Good time to go — plenty of seats ({MAX_CAP - pred} free).",
                   icon=":material/check_circle:")
    else:
        later = study[(study.Hour > hour) & (study.Predicted / MAX_CAP < 0.70)]
        tip = (f" It should ease around **{later.iloc[0].Time}** (~{int(later.iloc[0].Predicted)} people)."
               if len(later) else "")
        msg = (f"{label.split('  ', 1)[1]}. Quietest study hour today: **{quiet['Time']}** "
               f"(~{int(quiet['Predicted'])} people).{tip}")
        if pct < 0.90:
            st.warning(msg, icon=":material/warning:")
        else:
            st.error(msg, icon=":material/error:")

    # 24-hour chart
    st.subheader("Predicted occupancy through the day", icon=":material/show_chart:")
    st.altair_chart(
        charts.forecast_chart(fc, hour),
        alt="Predicted library occupancy through the day, with the selected hour and model range",
    )
    st.caption("Orange dashed line = selected hour · red dotted line = 70 % (getting busy) · "
               "shaded band = model range.")

    # Best / busiest times
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(f"Quietest hours ({fmt_hour(OPEN_HOUR)}–{fmt_hour(CLOSE_HOUR)})",
                     icon=":material/eco:")
        st.dataframe(
            analytics.quietest_hours(fc, 3).rename(columns={"Predicted": "People"}),
            hide_index=True,
            alt="Three quietest study hours",
        )
    with c2:
        st.subheader("Busiest hours", icon=":material/local_fire_department:")
        st.dataframe(
            analytics.busiest_hours(fc, 3).rename(columns={"Predicted": "People"}),
            hide_index=True,
            alt="Three busiest study hours",
        )

    st.download_button("Download this day's forecast (CSV)",
                       fc[["Hour", "Time", "Predicted", "Low", "High", "Percent", "Status"]].to_csv(index=False),
                       file_name=f"forecast_{day_name.lower()}_month{month:02d}.csv", mime="text/csv",
                       icon=":material/download:")

# ═══════════════════════════ TAB 2 · WEEKLY PLANNER ═══════════════════════════
with tab_plan:
    st.subheader(f"Whole week at a glance — month {month}{' · Exam period' if is_exam else ''}",
                 icon=":material/calendar_month:")
    grid = get_week(month, bool(is_exam), sig)
    st.altair_chart(
        charts.week_heatmap(grid, day_name, hour),
        alt="Weekly library occupancy heatmap with the selected slot outlined",
    )
    st.caption("Green outline = your selected slot.")

    st.subheader("Best slots to study this week", icon=":material/eco:")
    days_pick = st.multiselect("Days you can study", DAY_ORDER, default=DAY_ORDER[:5])
    best = analytics.best_slots(grid, days_pick, limit=8)
    if len(best):
        st.dataframe(
            best.rename(columns={"Predicted": "People"}),
            hide_index=True,
            alt="Eight best study slots for selected days",
        )
        exam_suffix = "exam" if is_exam else "normal"
        st.download_button(
            "Download study plan (CSV)",
            best[["Day", "Time", "Predicted", "Status"]].to_csv(index=False),
            file_name=f"study_plan_month{month:02d}_{exam_suffix}.csv",
            mime="text/csv",
            icon=":material/download:",
            key="download_plan",
        )
    else:
        st.info("Pick at least one day.")

# ═══════════════════════════ TAB 3 · COMPARE ══════════════════════════════════
with tab_cmp:
    st.subheader(f"Exam period vs normal — {day_name}, month {month}",
                 icon=":material/compare_arrows:")
    f_norm, f_exam = (get_forecast(day_num, month, flag, sig) for flag in (False, True))
    both = pd.concat([f_norm.assign(Series="Normal"), f_exam.assign(Series="Exam")])
    st.altair_chart(
        charts.exam_vs_normal(both),
        alt="Normal and exam-period occupancy comparison for the selected day",
    )
    a, b, c = st.columns(3)
    a.metric(f"Normal at {fmt_hour(hour)}", int(f_norm.Predicted[hour]), border=True)
    b.metric(f"Exam at {fmt_hour(hour)}", int(f_exam.Predicted[hour]),
             delta=f"{int(f_exam.Predicted[hour] - f_norm.Predicted[hour]):+d}", delta_color="inverse",
             border=True)
    c.metric("Exam peak", f"{fmt_hour(int(f_exam.Predicted.idxmax()))} · {int(f_exam.Predicted.max())}",
             border=True)

    st.subheader("Compare days of the week", icon=":material/date_range:")
    pick_days = st.multiselect("Days", DAY_ORDER, default=["Monday", "Wednesday", "Saturday"],
                               key="cmp_days")
    if pick_days:
        days_df = pd.concat([get_forecast(DAY_ORDER.index(d), month, bool(is_exam), sig).assign(Day=d)
                             for d in pick_days])
        st.altair_chart(
            charts.days_compare(days_df),
            alt="Predicted occupancy comparison for selected days",
        )

# ═══════════════════════════ TAB 4 · INSIGHTS ═════════════════════════════════
with tab_ins:
    data = load_data()
    if data is None:
        st.info("`data/campus_library_data.csv` not found — run `python src/generate_data.py` to see insights.")
    else:
        summary = analytics.dataset_summary(data)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Records", f"{summary['records']:,}", border=True)
        k2.metric("Average occupancy", f"{summary['average_occupancy']:.0f}", border=True)
        k3.metric("Busiest slot",
                  f"{summary['peak_day'][:3]} {fmt_hour(summary['peak_hour'])}",
                  f"{summary['peak_average']:.0f} avg", border=True)
        k4.metric("Exam boost", f"+{summary['exam_boost_pct']:.0f}%",
                  f"{summary['exam_delta']:+.0f} people", border=True)

        quality = analytics.data_quality_summary(data)
        if quality["passed"]:
            st.success(
                f"Data quality checks passed — {quality['rows']:,} hourly rows across "
                f"{quality['months_covered']} months, no missing, duplicate or out-of-range records.",
                icon=":material/verified:",
            )
        else:
            details = ", ".join(
                f"{name.replace('_', ' ')} ({quality[name]})" for name in quality["issues"]
            )
            st.warning(f"Data quality issues detected: {details}.", icon=":material/warning:")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.subheader("Weekday vs weekend, by hour")
            st.altair_chart(
                charts.weekday_weekend(analytics.weekday_weekend(data)),
                alt="Average weekday and weekend occupancy by hour",
            )
        with g2:
            st.subheader("Average occupancy per month")
            st.altair_chart(
                charts.monthly_bars(analytics.monthly_summary(data)),
                alt="Average library occupancy by month, grouped by exam period",
            )

        with st.expander("Static charts generated by eda.py", icon=":material/image:"):
            imgs = [("eda_heatmap.png", "Hour × day heatmap"), ("eda_exam_vs_normal.png", "Exam vs normal"),
                    ("eda_boxplot.png", "Distribution per day"), ("eda_monthly.png", "Monthly average")]
            img_cols = st.columns(2)
            for i, (name, cap) in enumerate(imgs):
                if (FIGURES_DIR / name).exists():
                    with img_cols[i % 2]:
                        st.image(
                            str(FIGURES_DIR / name),
                            caption=cap,
                            alt=f"Static chart: {cap}",
                            width="stretch",
                        )
        with st.expander("Raw data preview", icon=":material/table:"):
            st.dataframe(
                data.head(200),
                hide_index=True,
                alt="Preview of the first 200 campus library records",
            )

# ═══════════════════════════ TAB 5 · ABOUT ════════════════════════════════════
with tab_about:
    st.subheader("How it works", icon=":material/lightbulb:")
    st.markdown(
        "A **Random Forest** (100 trees) learned from one year of synthetic hourly occupancy data. "
        "Inputs are the hour, weekday, month and an exam-period flag; hour and month are also encoded "
        "as sine/cosine so 23:00 and 00:00 count as neighbours. The shaded band on the forecast shows "
        "how much the individual trees disagree.")
    if metrics:
        st.subheader("Accuracy", icon=":material/track_changes:")
        ts = metrics.get("time_split")
        cv = metrics.get("cv")
        rows = [{"Test": "Random 80/20 split", "MAE": metrics["mae"], "RMSE": metrics["rmse"], "R²": metrics["r2"]}]
        if ts:
            rows.append({"Test": "Chronological (last 20 % of dates)", "MAE": ts["mae"], "RMSE": ts["rmse"], "R²": ts["r2"]})
        if cv:
            rows.append({"Test": f"Time-series CV ({cv['folds']}-fold mean)",
                         "MAE": cv["mae_mean"], "RMSE": cv["rmse_mean"], "R²": cv["r2_mean"]})
        st.dataframe(
            pd.DataFrame(rows).round(2),
            hide_index=True,
            alt="Model accuracy metrics",
        )
        if cv:
            st.caption(f"Cross-validation spread: MAE ±{cv['mae_std']:.2f} · "
                       f"RMSE ±{cv['rmse_std']:.2f} · R² ±{cv['r2_std']:.4f}.")
        st.caption("The data has ±5 % (≈15 people) built-in noise, so an RMSE near 15 is close to the best possible.")
        if metadata:
            details = []
            if metadata.get("trained_at_utc"):
                details.append(f"trained {str(metadata['trained_at_utc'])[:10]}")
            if metadata.get("sklearn_version"):
                details.append(f"scikit-learn {metadata['sklearn_version']}")
            if metadata.get("dataset_rows"):
                details.append(f"{int(metadata['dataset_rows']):,} training rows")
            if metadata.get("dataset_sha256"):
                details.append(f"data SHA-256 {str(metadata['dataset_sha256'])[:12]}…")
            if details:
                st.caption("Model artifact: " + " · ".join(details))
    st.subheader("What the model pays attention to", icon=":material/query_stats:")
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
    st.altair_chart(
        charts.importance_bars(imp),
        alt="Model feature importance ranked from most to least influential",
    )
    st.subheader("Limitations", icon=":material/warning:")
    st.markdown("- The data is **synthetic**: it shows the method works, not how a real library behaves.\n"
                "- Exam periods are whole months (Jan & May) in the training data.\n"
                "- The year is ignored — only weekday, hour and month are used.\n"
                "- Public holidays and special events are not modelled.")

st.space("small")
st.caption(f"v{VERSION} · KPIT Python & Scikit-Learn Course · "
           "RandomForestRegressor · #SmartCampus")
