"""
Smart Campus Resource Optimizer
Phase 4: Streamlit Web App
----------------------------
Run with:  streamlit run app.py
"""

import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Campus Resource Optimizer",
    page_icon="📚",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    .big-metric {
        font-size: 3.5rem;
        font-weight: 700;
        color: #00C49A;
        text-align: center;
        line-height: 1.1;
    }
    .metric-label {
        text-align: center;
        color: #888;
        font-size: 0.9rem;
        margin-top: -6px;
    }
    .status-badge {
        text-align: center;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
    }
    .stSlider > div > div > div > div { background: #00C49A !important; }
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    payload  = load_model()
    model    = payload["model"]
    features = payload["features"]
    model_ok = True
except FileNotFoundError:
    model_ok = False

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📚 Smart Campus Resource Optimizer")
st.caption("Predict library occupancy in real time · Built with Python & Scikit-Learn")
st.divider()

if not model_ok:
    st.error("⚠️  `model.pkl` not found. Run `python train_model.py` first, then restart the app.")
    st.stop()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🎛️  Prediction Controls")

    day_name = st.selectbox(
        "Day of Week",
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
        index=1,
    )
    hour = st.slider("Hour of Day (24h)", min_value=0, max_value=23, value=14,
                     format="%d:00")
    month = st.slider("Month", min_value=1, max_value=12, value=5,
                      format="Month %d")
    is_exam = st.checkbox("📝  Exam Week?", value=False)
    st.divider()
    st.markdown("**Max Library Capacity:** 300 seats")

# ── Build feature vector ───────────────────────────────────────────────────────
DAY_MAP = {
    "Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,
    "Friday":4,"Saturday":5,"Sunday":6
}
day_num   = DAY_MAP[day_name]
hour_sin  = np.sin(2 * np.pi * hour  / 24)
hour_cos  = np.cos(2 * np.pi * hour  / 24)
month_sin = np.sin(2 * np.pi * month / 12)
month_cos = np.cos(2 * np.pi * month / 12)

X_input = np.array([[hour, hour_sin, hour_cos,
                      month, month_sin, month_cos,
                      day_num, int(is_exam)]])

prediction = int(round(model.predict(X_input)[0]))
prediction = max(0, min(prediction, 300))
pct        = prediction / 300

# ── Status label ──────────────────────────────────────────────────────────────
if pct < 0.40:
    status, color = "🟢  Quiet — Plenty of seats", "#2ecc71"
elif pct < 0.70:
    status, color = "🟡  Moderate — Getting busy", "#f39c12"
elif pct < 0.90:
    status, color = "🔴  Busy — Limited seats left", "#e74c3c"
else:
    status, color = "🚨  Near Full Capacity!", "#c0392b"

# ── Main result ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown(f'<div class="big-metric">{prediction}</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Predicted people in library</div>',
                unsafe_allow_html=True)

st.markdown(
    f'<div style="text-align:center;margin:12px 0;">'
    f'<span class="status-badge" style="background:{color}22;color:{color};border:1.5px solid {color};">'
    f'{status}</span></div>',
    unsafe_allow_html=True
)

# ── Capacity gauge ────────────────────────────────────────────────────────────
st.markdown("#### Capacity Gauge")
fig, ax = plt.subplots(figsize=(8, 1.1))
fig.patch.set_alpha(0)
ax.set_facecolor("none")
ax.barh(0, 300, color="#2a2a2a", height=0.5, edgecolor="none")
bar_color = "#2ecc71" if pct < 0.4 else ("#f39c12" if pct < 0.7 else "#e74c3c")
ax.barh(0, prediction, color=bar_color, height=0.5, edgecolor="none")
ax.set_xlim(0, 300)
ax.set_ylim(-0.5, 0.5)
ax.axis("off")
ax.text(prediction + 4, 0, f"{pct*100:.0f}%", va="center",
        color="white", fontsize=12, fontweight="bold")
plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

st.divider()

# ── 24-hour forecast ──────────────────────────────────────────────────────────
st.markdown("#### 📈 Predicted Occupancy Throughout the Day")

hours_all = np.arange(24)
preds_all = []
for h in hours_all:
    hs = np.sin(2 * np.pi * h / 24)
    hc = np.cos(2 * np.pi * h / 24)
    x  = np.array([[h, hs, hc, month, month_sin, month_cos, day_num, int(is_exam)]])
    preds_all.append(int(round(model.predict(x)[0])))

fig2, ax2 = plt.subplots(figsize=(10, 3.5))
fig2.patch.set_facecolor("#0e1117")
ax2.set_facecolor("#0e1117")
ax2.fill_between(hours_all, preds_all, alpha=0.25, color="#00C49A")
ax2.plot(hours_all, preds_all, color="#00C49A", linewidth=2.5, marker="o",
         markersize=4)
ax2.axvline(hour, color="#f39c12", linewidth=1.5, linestyle="--", label=f"Selected: {hour:02d}:00")
ax2.set_xlim(0, 23)
ax2.set_ylim(0, 320)
ax2.set_xticks(hours_all)
ax2.set_xticklabels([f"{h:02d}:00" for h in hours_all], rotation=45,
                    fontsize=7, color="white")
ax2.set_ylabel("Occupancy", color="white", fontsize=10)
ax2.tick_params(colors="white")
for spine in ax2.spines.values():
    spine.set_edgecolor("#333")
ax2.legend(fontsize=10, facecolor="#1a1a2e", labelcolor="white", edgecolor="#333")
ax2.grid(True, alpha=0.15, color="white")
plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built for IEEE AWKUM · KPIT Python & Scikit-Learn Course · "
    "RandomForestRegressor · #SmartCampus"
)
