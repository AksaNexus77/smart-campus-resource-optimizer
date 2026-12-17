"""
Smart Campus Resource Optimizer
Phase 4: Streamlit Web App
----------------------------
Run with:  streamlit run app.py
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from common import (DAY_MAP, DAY_ORDER, EXAM_MONTHS, MAX_CAP, MODEL_PATH,
                    build_features, status_for)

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
        font-size: 3.5rem; font-weight: 700; color: #00C49A;
        text-align: center; line-height: 1.1;
    }
    .metric-label {
        text-align: center; color: #888; font-size: 0.9rem; margin-top: -6px;
    }
    .status-badge {
        text-align: center; padding: 6px 18px; border-radius: 20px;
        font-weight: 600; font-size: 1rem; display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📚 Smart Campus Resource Optimizer")
st.caption("Predict library occupancy in real time · Built with Python & Scikit-Learn")
st.divider()

try:
    payload = load_model()
except FileNotFoundError:
    st.error("⚠️  `model.pkl` not found. Run `python generate_data.py` then "
             "`python train_model.py` first, then restart the app.")
    st.stop()

model    = payload["model"]
features = payload["features"]
metrics  = payload.get("metrics", {})

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🎛️  Prediction Controls")
    day_name = st.selectbox("Day of Week", DAY_ORDER, index=1)
    hour  = st.slider("Hour of Day (24h)", 0, 23, 14, format="%d:00")
    month = st.slider("Month", 1, 12, 5, format="Month %d")
    is_exam = st.checkbox(
        "📝  Exam Week?", value=False,
        help="The training data treats months "
             f"{', '.join(map(str, sorted(EXAM_MONTHS)))} as exam periods.",
    )
    st.divider()
    st.markdown(f"**Max Library Capacity:** {MAX_CAP} seats")
    if metrics:
        st.caption(f"Model error on test data: ±{metrics['mae']:.0f} people (MAE) · "
                   f"R² {metrics['r2']:.2f}")

# ── Predict (one batch call covers the selected hour AND the 24h curve) ───────
day_num = DAY_MAP[day_name]
hours_all = np.arange(24)
X_all = build_features(hours_all, month, day_num, int(is_exam))[features]
preds_all = np.clip(np.rint(model.predict(X_all)), 0, MAX_CAP).astype(int)

prediction = int(preds_all[hour])
pct = prediction / MAX_CAP
status, color = status_for(pct)

# ── Main result ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown(f'<div class="big-metric">{prediction}</div>', unsafe_allow_html=True)
    st.markdown('<div class="metric-label">Predicted people in library</div>',
                unsafe_allow_html=True)

st.markdown(
    f'<div style="text-align:center;margin:12px 0;">'
    f'<span class="status-badge" style="background:{color}22;color:{color};'
    f'border:1.5px solid {color};">{status}</span></div>',
    unsafe_allow_html=True,
)

# ── Capacity gauge ────────────────────────────────────────────────────────────
st.markdown("#### Capacity Gauge")
fig, ax = plt.subplots(figsize=(8, 1.1))
fig.patch.set_alpha(0)
ax.set_facecolor("none")
ax.barh(0, MAX_CAP, color="#2a2a2a", height=0.5, edgecolor="none")
ax.barh(0, prediction, color=color, height=0.5, edgecolor="none")
ax.set_xlim(0, MAX_CAP)
ax.set_ylim(-0.5, 0.5)
ax.axis("off")
inside = pct > 0.85                      # keep the label visible near 100 %
ax.text(prediction - 4 if inside else prediction + 4, 0, f"{pct * 100:.0f}%",
        va="center", ha="right" if inside else "left",
        color="white", fontsize=12, fontweight="bold")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.divider()

# ── 24-hour forecast ──────────────────────────────────────────────────────────
st.markdown("#### 📈 Predicted Occupancy Throughout the Day")

fig2, ax2 = plt.subplots(figsize=(10, 3.5))
fig2.patch.set_facecolor("#0e1117")
ax2.set_facecolor("#0e1117")
ax2.fill_between(hours_all, preds_all, alpha=0.25, color="#00C49A")
ax2.plot(hours_all, preds_all, color="#00C49A", linewidth=2.5, marker="o", markersize=4)
ax2.axvline(hour, color="#f39c12", linewidth=1.5, linestyle="--",
            label=f"Selected: {hour:02d}:00")
ax2.set_xlim(0, 23)
ax2.set_ylim(0, MAX_CAP * 1.07)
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
st.pyplot(fig2)
plt.close(fig2)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built for IEEE AWKUM · KPIT Python & Scikit-Learn Course · "
    "RandomForestRegressor · #SmartCampus"
)
