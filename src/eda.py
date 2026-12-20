"""
Smart Campus Resource Optimizer
Phase 2: Exploratory Data Analysis (EDA)
-----------------------------------------
Generates 4 plots saved as PNG files in figures/:
  1. Heatmap  — occupancy by Hour × Day of Week
  2. Line plot — average occupancy across the day (exam vs normal period)
  3. Box plot  — occupancy distribution per day of week
  4. Bar plot  — average occupancy per month (exam months highlighted)

Run:  python src/eda.py   (needs data/campus_library_data.csv from src/generate_data.py)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

from common import DATA_PATH, DAY_ORDER, EXAM_MONTHS, FIGURES_DIR, MAX_CAP

REQUIRED_COLUMNS = [
    "Timestamp", "Day_of_Week", "Hour", "Month", "Is_Exam_Week", "Library_Occupancy",
]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned dataset and order the weekday column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "data/campus_library_data.csv not found. Run `python src/generate_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    df["Day_of_Week"] = pd.Categorical(df["Day_of_Week"], categories=DAY_ORDER, ordered=True)
    return df


def configure_style() -> None:
    """Apply a consistent Matplotlib/Seaborn visual theme."""
    sns.set_theme(style="darkgrid", palette="muted")


def data_quality_report(df: pd.DataFrame) -> dict[str, int]:
    """Return basic quality counts used before plotting."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {', '.join(missing)}")
    occupancy = df["Library_Occupancy"]
    return {
        "rows": int(len(df)),
        "missing_values": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
        "duplicate_timestamps": int(df["Timestamp"].duplicated().sum()),
        "out_of_range": int((occupancy.notna() & ~occupancy.between(0, MAX_CAP)).sum()),
    }


def _save(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = out_dir / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✅  Saved: {filename}")
    return path


def plot_heatmap(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot 1 — Heatmap: Hour × Day of Week."""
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
    return _save(fig, out_dir, "eda_heatmap.png")


def plot_exam_vs_normal(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot 2 — Line: average hourly occupancy (exam vs normal)."""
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
    return _save(fig, out_dir, "eda_exam_vs_normal.png")


def plot_boxplot(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot 3 — Box plot: occupancy distribution per weekday."""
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
    return _save(fig, out_dir, "eda_boxplot.png")


def plot_monthly(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot 4 — Bar: average occupancy per month (exam months highlighted)."""
    monthly = df.groupby("Month")["Library_Occupancy"].mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(
        monthly.index,
        monthly.values,
        color=["#E05C5C" if m in EXAM_MONTHS else "#5B9BD5" for m in monthly.index],
    )
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Average Occupancy per Month  (red = exam months)",
                 fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Avg Occupancy (people)", fontsize=11)
    return _save(fig, out_dir, "eda_monthly.png")


def key_insights(df: pd.DataFrame) -> dict[str, object]:
    """Compute the headline findings printed after the EDA run."""
    busiest = (
        df.groupby(["Day_of_Week", "Hour"], observed=True)["Library_Occupancy"]
        .mean()
        .idxmax()
    )
    exam_avg = float(df.loc[df["Is_Exam_Week"] == 1, "Library_Occupancy"].mean())
    normal_avg = float(df.loc[df["Is_Exam_Week"] == 0, "Library_Occupancy"].mean())
    return {
        "busiest_day": str(busiest[0]),
        "busiest_hour": int(busiest[1]),
        "exam_avg": exam_avg,
        "normal_avg": normal_avg,
        "exam_boost_abs": exam_avg - normal_avg,
        "exam_boost_pct": (exam_avg / normal_avg - 1) * 100 if normal_avg else float("nan"),
    }


def main() -> int:
    try:
        df = load_data()
    except FileNotFoundError as exc:
        raise SystemExit(f"❌  {exc}") from exc

    report = data_quality_report(df)
    print(f"✅  Loaded {report['rows']:,} rows")
    print(f"    Quality  : {report['missing_values']} missing · "
          f"{report['duplicate_timestamps']} duplicate timestamps · "
          f"{report['out_of_range']} out of range")
    configure_style()
    for plot in (plot_heatmap, plot_exam_vs_normal, plot_boxplot, plot_monthly):
        plot(df)

    insights = key_insights(df)
    print("\n── Key Insights ──────────────────────────────────────────────────────")
    print(f"  Busiest slot : {insights['busiest_day']} at {insights['busiest_hour']:02d}:00")
    print(f"  Exam avg     : {insights['exam_avg']:.1f}  |  Normal avg: {insights['normal_avg']:.1f}")
    print(f"  Exam boost   : +{insights['exam_boost_abs']:.1f} people "
          f"({insights['exam_boost_pct']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
