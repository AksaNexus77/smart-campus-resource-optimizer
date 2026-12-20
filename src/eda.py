"""
Smart Campus Resource Optimizer
Phase 2: Exploratory Data Analysis (EDA)
-----------------------------------------
Generates 4 plots saved as PNG files:
  1. Heatmap  — occupancy by Hour × Day of Week
  2. Line plot — average occupancy across the day (exam vs normal period)
  3. Box plot  — occupancy distribution per day of week
  4. Bar plot  — average occupancy per month (exam months highlighted)

Run:  python src/eda.py   (needs data/campus_library_data.csv from src/generate_data.py)
"""

import sys

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

from common import DATA_PATH, DAY_ORDER, EXAM_MONTHS, FIGURES_DIR

# ── Load data ──────────────────────────────────────────────────────────────────
if not DATA_PATH.exists():
    sys.exit("❌  data/campus_library_data.csv not found. Run `python src/generate_data.py` first.")

df = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
print(f"✅  Loaded {len(df):,} rows")
df["Day_of_Week"] = pd.Categorical(df["Day_of_Week"], categories=DAY_ORDER, ordered=True)

sns.set_theme(style="darkgrid", palette="muted")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 — Heatmap: Hour × Day of Week
# ══════════════════════════════════════════════════════════════════════════════
pivot = (
    df.groupby(["Day_of_Week", "Hour"], observed=True)["Library_Occupancy"]
    .mean()
    .unstack(level="Hour")
)

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(
    pivot, ax=ax, cmap="YlOrRd", linewidths=0.4, linecolor="#111",
    annot=True, fmt=".0f", annot_kws={"size": 7},
    cbar_kws={"label": "Avg Occupancy (people)"},
)
ax.set_title("Library Occupancy Heatmap  |  Hour of Day × Day of Week",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Hour of Day (24-hour)", fontsize=11)
ax.set_ylabel("Day of Week", fontsize=11)
ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "eda_heatmap.png", dpi=150)
plt.close()
print("✅  Saved: eda_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# Plot 2 — Line: Avg hourly occupancy (exam vs normal)
# ══════════════════════════════════════════════════════════════════════════════
hourly = (
    df.groupby(["Is_Exam_Week", "Hour"])["Library_Occupancy"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(12, 5))
for flag, label, color in [(0, "Normal Period", "#5B9BD5"), (1, "Exam Period", "#E05C5C")]:
    sub = hourly[hourly["Is_Exam_Week"] == flag]
    ax.plot(sub["Hour"], sub["Library_Occupancy"],
            marker="o", linewidth=2.5, color=color, label=label)
    ax.fill_between(sub["Hour"], sub["Library_Occupancy"], alpha=0.12, color=color)

ax.set_title("Average Hourly Occupancy — Exam Period vs Normal Period",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Hour of Day", fontsize=11)
ax.set_ylabel("Avg Occupancy (people)", fontsize=11)
ax.set_xlim(-0.5, 23.5)
ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
ax.legend(fontsize=11)
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "eda_exam_vs_normal.png", dpi=150)
plt.close()
print("✅  Saved: eda_exam_vs_normal.png")

# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 — Box: Occupancy distribution per day
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(
    data=df, x="Day_of_Week", y="Library_Occupancy", hue="Day_of_Week",
    legend=False, ax=ax, palette="coolwarm", order=DAY_ORDER, hue_order=DAY_ORDER,
    width=0.55, flierprops={"marker": ".", "markersize": 3, "alpha": 0.3},
)
ax.set_title("Occupancy Distribution by Day of Week",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Day of Week", fontsize=11)
ax.set_ylabel("Library Occupancy (people)", fontsize=11)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "eda_boxplot.png", dpi=150)
plt.close()
print("✅  Saved: eda_boxplot.png")

# ══════════════════════════════════════════════════════════════════════════════
# Plot 4 — Bar: Average occupancy per month (exam months highlighted)
# ══════════════════════════════════════════════════════════════════════════════
monthly = df.groupby("Month")["Library_Occupancy"].mean()
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(monthly.index, monthly.values,
              color=["#E05C5C" if m in EXAM_MONTHS else "#5B9BD5" for m in monthly.index])
ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_title("Average Occupancy per Month  (red = exam months)",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Month", fontsize=11)
ax.set_ylabel("Avg Occupancy (people)", fontsize=11)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "eda_monthly.png", dpi=150)
plt.close()
print("✅  Saved: eda_monthly.png")

# ── Quick stats ────────────────────────────────────────────────────────────────
print("\n── Key Insights ──────────────────────────────────────────────────────")
busiest = (df.groupby(["Day_of_Week", "Hour"], observed=True)["Library_Occupancy"]
             .mean().idxmax())
print(f"  Busiest slot : {busiest[0]} at {busiest[1]:02d}:00")
exam_avg   = df[df["Is_Exam_Week"] == 1]["Library_Occupancy"].mean()
normal_avg = df[df["Is_Exam_Week"] == 0]["Library_Occupancy"].mean()
print(f"  Exam avg     : {exam_avg:.1f}  |  Normal avg: {normal_avg:.1f}")
print(f"  Exam boost   : +{exam_avg - normal_avg:.1f} people "
      f"({(exam_avg / normal_avg - 1) * 100:.1f}%)")
