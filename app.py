"""
Smart Campus Resource Optimizer  ·  v3
Phase 4: Streamlit Web App
----------------------------
Run with:  streamlit run app.py
"""

from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import charts
from common import (BASE_DIR, CLOSE_HOUR, DATA_PATH, DAY_ORDER, EXAM_MONTHS,
                    FEATURES, MAX_CAP, MODEL_PATH, OPEN_HOUR, TIMEZONE, VERSION,
                    fmt_hour, forecast_day, forecast_week, open_hours, status_for)

st.set_page_config(page_title="Smart Campus Resource Optimizer", page_icon="📚",
                   layout="wide", initial_sidebar_state="expanded")

# ── Styling (works in light AND dark theme) ────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .card { border: 1px solid rgba(128,128,128,.28); border-radius: 16px;
            padding: 22px 24px; background: rgba(128,128,128,.07); }
    .when { font-size: .95rem; opacity: .7; letter-spacing: .04em; text-transform: uppercase; }
    .big-number { font-size: 4.2rem; font-weight: 800; line-height: 1.05; color: #00C49A; }
    .sub { opacity: .7; font-size: .92rem; margin-bottom: 10px; }
    .badge { display: inline-block; padding: 6px 18px; border-radius: 20px;
             font-weight: 600; font-size: 1rem; margin: 6px 0 16px 0; }
    .bar { position: relative; height: 20px; border-radius: 10px;
           background: rgba(128,128,128,.28); overflow: hidden; }
    .fill { height: 100%; border-radius: 10px; }
    .tick { position: absolute; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,.55); }
    .legend { display: flex; justify-content: space-between; font-size: .75rem;
              opacity: .6; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)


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
st.title("📚 Smart Campus Resource Optimizer")
st.caption("Find the best time to study — predicted library occupancy, hour by hour.")

try:
    payload = load_model()
except FileNotFoundError:
    st.error("⚠️  `model.pkl` not found. Run `python generate_data.py` then "
             "`python train_model.py` first, then restart the app.")
    st.stop()

model   = payload["model"]
metrics = payload.get("metrics", {})
if payload.get("features") != FEATURES:
    st.error("⚠️  `model.pkl` was trained with a different feature list. "
             "Run `python train_model.py` again.")
    st.stop()
sig = MODEL_PATH.stat().st_mtime            # busts the cache when the model is retrained

# ── Sidebar ────────────────────────────────────────────────────────────────────
if "sel_date" not in st.session_state:
    _n = now_local()
    st.session_state.sel_date, st.session_state.hour = _n.date(), _n.hour


def use_now():
    n = now_local()
    st.session_state.sel_date, st.session_state.hour = n.date(), n.hour


with st.sidebar:
    st.header("🎛️ When are you going?")
    st.button("⏱️  Use current time", on_click=use_now)
    sel_date = st.date_input("Date", key="sel_date",
                             help="Only the weekday and month matter — the model learned weekly and seasonal patterns.")
    hour = st.slider("Hour of day", 0, 23, key="hour", format="%d:00")
    month, day_num = sel_date.month, sel_date.weekday()
    day_name = DAY_ORDER[day_num]
    is_exam = st.checkbox(
        "📝  Exam period", value=month in EXAM_MONTHS, key=f"exam_{month}",
        help="Turned on automatically for months "
             f"{', '.join(map(str, sorted(EXAM_MONTHS)))} (finals in the training data). Tick it to test 'what if'.")
    st.divider()
    st.markdown(f"**{day_name}**, {sel_date:%d %B}")
    st.caption(f"Capacity: {MAX_CAP} seats · Study hours {fmt_hour(OPEN_HOUR)}–{fmt_hour(CLOSE_HOUR)}")
    if metrics:
        st.caption(f"Model error: ±{metrics['mae']:.0f} people (MAE) · R² {metrics['r2']:.2f}")

# ── Predictions for the selection ──────────────────────────────────────────────
fc   = get_forecast(day_num, month, bool(is_exam), sig)
row  = fc.iloc[hour]
pred, lo, hi = int(row.Predicted), int(row.Low), int(row.High)
pct  = pred / MAX_CAP
label, color = status_for(pct)
prev = int(fc.Predicted.iloc[(hour - 1) % 24])
study = open_hours(fc)
quiet = study.loc[study.Predicted.idxmin()]

tab_pred, tab_plan, tab_cmp, tab_ins, tab_about = st.tabs(
    ["🎯 Prediction", "🗓️ Weekly planner", "⚖️ Compare", "📊 Insights", "ℹ️ About"])

# ═══════════════════════════ TAB 1 · PREDICTION ═══════════════════════════════
with tab_pred:
    left, right = st.columns([3, 2], gap="large")
    with left:
        bar = (f'<div class="bar"><div class="fill" style="width:{pct*100:.1f}%;background:{color}"></div>'
               + "".join(f'<div class="tick" style="left:{t}%"></div>' for t in (40, 70, 90))
               + '</div><div class="legend"><span>0</span><span>40%</span><span>70%</span>'
                 f'<span>90%</span><span>{MAX_CAP}</span></div>')
        st.markdown(
            f'<div class="card"><div class="when">{day_name} · {fmt_hour(hour)}'
            f'{" · exam period" if is_exam else ""}</div>'
            f'<div class="big-number">{pred}</div><div class="sub">people expected in the library</div>'
            f'<span class="badge" style="background:{color}26;color:{color};border:1.5px solid {color}">{label}</span>'
            f'{bar}</div>', unsafe_allow_html=True)
    with right:
        st.metric("Free seats", f"{MAX_CAP - pred}", help="Capacity minus predicted people")
        st.metric("Change vs previous hour", f"{pred}", delta=f"{pred - prev:+d} people",
                  delta_color="inverse")
        st.metric("Model range", f"{lo} – {hi}",
                  help="10th–90th percentile of the 100 trees' predictions (model uncertainty, not real-world noise).")

    # Advice
    if pct < 0.40:
        st.success(f"✅ Good time to go — plenty of seats ({MAX_CAP - pred} free).")
    else:
        later = study[(study.Hour > hour) & (study.Predicted / MAX_CAP < 0.70)]
        tip = (f" It should ease around **{later.iloc[0].Time}** (~{int(later.iloc[0].Predicted)} people)."
               if len(later) else "")
        msg = (f"{label.split('  ', 1)[1]}. Quietest study hour today: **{quiet.Time}** "
               f"(~{int(quiet.Predicted)} people).{tip}")
        (st.warning if pct < 0.90 else st.error)(msg)

    # 24-hour chart
    st.subheader("Predicted occupancy through the day")
    st.altair_chart(
        charts.forecast_chart(fc, hour),
        alt="Predicted library occupancy through the day, with the selected hour and model range",
    )
    st.caption("Orange dashed line = selected hour · red dotted line = 70 % (getting busy) · "
               "shaded band = model range.")

    # Best / busiest times
    c1, c2 = st.columns(2, gap="large")
    cols = {"Time": "Time", "Predicted": "People", "Status": "Status"}
    with c1:
        st.markdown(f"**🌿 Quietest hours** ({fmt_hour(OPEN_HOUR)}–{fmt_hour(CLOSE_HOUR)})")
        st.dataframe(
            study.nsmallest(3, "Predicted")[list(cols)].rename(columns=cols),
            hide_index=True,
            alt="Three quietest study hours",
        )
    with c2:
        st.markdown("**🔥 Busiest hours**")
        st.dataframe(
            study.nlargest(3, "Predicted")[list(cols)].rename(columns=cols),
            hide_index=True,
            alt="Three busiest study hours",
        )

    st.download_button("⬇️  Download this day's forecast (CSV)",
                       fc[["Hour", "Time", "Predicted", "Low", "High", "Percent", "Status"]].to_csv(index=False),
                       file_name=f"forecast_{day_name.lower()}_month{month:02d}.csv", mime="text/csv")

# ═══════════════════════════ TAB 2 · WEEKLY PLANNER ═══════════════════════════
with tab_plan:
    st.subheader(f"Whole week at a glance — month {month}{' · exam period' if is_exam else ''}")
    grid = get_week(month, bool(is_exam), sig)
    st.altair_chart(
        charts.week_heatmap(grid, day_name, hour),
        alt="Weekly library occupancy heatmap with the selected slot outlined",
    )
    st.caption("Green outline = your selected slot.")

    st.subheader("🌿 Best slots to study this week")
    days_pick = st.multiselect("Days you can study", DAY_ORDER, default=DAY_ORDER[:5])
    best = open_hours(grid[grid.Day.isin(days_pick)])
    if len(best):
        best = best.nsmallest(8, "Predicted")[["Day", "Time", "Predicted", "Status"]]
        st.dataframe(
            best.rename(columns={"Predicted": "People"}),
            hide_index=True,
            alt="Eight best study slots for selected days",
        )
    else:
        st.info("Pick at least one day.")

# ═══════════════════════════ TAB 3 · COMPARE ══════════════════════════════════
with tab_cmp:
    st.subheader(f"Exam period vs normal — {day_name}, month {month}")
    f_norm, f_exam = (get_forecast(day_num, month, flag, sig) for flag in (False, True))
    both = pd.concat([f_norm.assign(Series="Normal"), f_exam.assign(Series="Exam")])
    st.altair_chart(
        charts.exam_vs_normal(both),
        alt="Normal and exam-period occupancy comparison for the selected day",
    )
    a, b, c = st.columns(3)
    a.metric(f"Normal at {fmt_hour(hour)}", int(f_norm.Predicted[hour]))
    b.metric(f"Exam at {fmt_hour(hour)}", int(f_exam.Predicted[hour]),
             delta=f"{int(f_exam.Predicted[hour] - f_norm.Predicted[hour]):+d}", delta_color="inverse")
    c.metric("Exam peak", f"{fmt_hour(int(f_exam.Predicted.idxmax()))} · {int(f_exam.Predicted.max())}")

    st.subheader("Compare days of the week")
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
        st.info("`campus_library_data.csv` not found — run `python generate_data.py` to see insights.")
    else:
        occ = "Library_Occupancy"
        slot = data.groupby(["Day_of_Week", "Hour"])[occ].mean()
        peak_day, peak_hour = slot.idxmax()
        exam_avg, norm_avg = (data[data.Is_Exam_Week == f][occ].mean() for f in (1, 0))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Records", f"{len(data):,}")
        k2.metric("Average occupancy", f"{data[occ].mean():.0f}")
        k3.metric("Busiest slot", f"{peak_day[:3]} {fmt_hour(peak_hour)}", f"{slot.max():.0f} avg")
        k4.metric("Exam boost", f"+{(exam_avg / norm_avg - 1) * 100:.0f}%", f"{exam_avg - norm_avg:+.0f} people")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Weekday vs weekend, by hour**")
            wk = data.assign(
                Type=np.where(
                    data.Timestamp.dt.day_of_week < 5,
                    "Weekday",
                    "Weekend",
                )
            )
            wk = wk.groupby(["Type", "Hour"])[occ].mean().reset_index()
            st.altair_chart(
                charts.weekday_weekend(wk),
                alt="Average weekday and weekend occupancy by hour",
            )
        with g2:
            st.markdown("**Average occupancy per month**")
            mo = data.groupby("Month")[occ].mean().reset_index()
            mo["Exam"] = mo.Month.isin(EXAM_MONTHS).map({True: "Exam", False: "Normal"})
            st.altair_chart(
                charts.monthly_bars(mo),
                alt="Average library occupancy by month, grouped by exam period",
            )

        with st.expander("🖼️ Static charts generated by eda.py"):
            imgs = [("eda_heatmap.png", "Hour × day heatmap"), ("eda_exam_vs_normal.png", "Exam vs normal"),
                    ("eda_boxplot.png", "Distribution per day"), ("eda_monthly.png", "Monthly average")]
            for name, cap in imgs:
                if (BASE_DIR / name).exists():
                    st.image(
                        str(BASE_DIR / name),
                        caption=cap,
                        alt=f"Static chart: {cap}",
                    )
        with st.expander("🗃️ Raw data preview"):
            st.dataframe(
                data.head(200),
                hide_index=True,
                alt="Preview of the first 200 campus library records",
            )

# ═══════════════════════════ TAB 5 · ABOUT ════════════════════════════════════
with tab_about:
    st.subheader("How it works")
    st.markdown(
        "A **Random Forest** (100 trees) learned from one year of synthetic hourly occupancy data. "
        "Inputs are the hour, weekday, month and an exam-period flag; hour and month are also encoded "
        "as sine/cosine so 23:00 and 00:00 count as neighbours. The shaded band on the forecast shows "
        "how much the individual trees disagree.")
    if metrics:
        st.subheader("Accuracy")
        ts = metrics.get("time_split")
        rows = [{"Test": "Random 80/20 split", "MAE": metrics["mae"], "RMSE": metrics["rmse"], "R²": metrics["r2"]}]
        if ts:
            rows.append({"Test": "Chronological (last 20 % of dates)", "MAE": ts["mae"], "RMSE": ts["rmse"], "R²": ts["r2"]})
        st.dataframe(
            pd.DataFrame(rows).round(2),
            hide_index=True,
            alt="Model accuracy metrics",
        )
        st.caption("The data has ±5 % (≈15 people) built-in noise, so an RMSE near 15 is close to the best possible.")
    st.subheader("What the model pays attention to")
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
    st.altair_chart(
        charts.importance_bars(imp),
        alt="Model feature importance ranked from most to least influential",
    )
    st.subheader("Limitations")
    st.markdown("- The data is **synthetic**: it shows the method works, not how a real library behaves.\n"
                "- Exam periods are whole months (Jan & May) in the training data.\n"
                "- The year is ignored — only weekday, hour and month are used.\n"
                "- Public holidays and special events are not modelled.")

st.divider()
st.caption(f"v{VERSION} · Built for IEEE AWKUM · KPIT Python & Scikit-Learn Course · "
           "RandomForestRegressor · #SmartCampus")
