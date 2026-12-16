"""
Smart Campus Resource Optimizer
Phase 3: Model Training & Evaluation
--------------------------------------
Steps:
  1. Feature engineering
  2. Train/test split (80/20)
  3. Train RandomForestRegressor
  4. Evaluate with MAE, RMSE, R²
  5. Save model → model.pkl
  6. Plot feature importances
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 1. Load data ───────────────────────────────────────────────────────────────
df = pd.read_csv("campus_library_data.csv", parse_dates=["Timestamp"])
print(f"✅  Loaded {len(df):,} rows")

# ── 2. Feature engineering ─────────────────────────────────────────────────────
DAY_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6
}
df["Day_Num"] = df["Day_of_Week"].map(DAY_MAP)

# Cyclical encoding for hour & month  (avoids 0/23 discontinuity)
df["Hour_sin"]  = np.sin(2 * np.pi * df["Hour"]  / 24)
df["Hour_cos"]  = np.cos(2 * np.pi * df["Hour"]  / 24)
df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

FEATURES = ["Hour", "Hour_sin", "Hour_cos",
            "Month", "Month_sin", "Month_cos",
            "Day_Num", "Is_Exam_Week"]
TARGET   = "Library_Occupancy"

X = df[FEATURES]
y = df[TARGET]

# ── 3. Train / test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, shuffle=True
)
print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── 4. Train model ─────────────────────────────────────────────────────────────
print("\n⚙️   Training RandomForestRegressor …")
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
print("✅  Training complete!")

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\n── Evaluation Results ─────────────────────────────────────────────────")
print(f"  MAE  (Mean Absolute Error)  : {mae:.2f}  people")
print(f"  RMSE (Root Mean Sq. Error)  : {rmse:.2f} people")
print(f"  R²   (Goodness of Fit)      : {r2:.4f}  (1.0 = perfect)")

# ── 6. Save model ──────────────────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "features": FEATURES}, f)
print("\n✅  Model saved: model.pkl")

# ── 7. Feature importance plot ─────────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#E05C5C" if imp == importances.max() else "#5B9BD5" for imp in importances]
importances.plot(kind="barh", ax=ax, color=colors, edgecolor="none")
ax.set_title("🌲  Feature Importances — RandomForest", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score", fontsize=11)
ax.axvline(x=0, color="white", linewidth=0.5)
for spine in ax.spines.values():
    spine.set_visible(False)
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=150)
plt.close()
print("✅  Saved: feature_importances.png")

# ── 8. Actual vs Predicted sample ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
sample_idx = range(200)
ax.plot(list(sample_idx), y_test.iloc[:200].values, label="Actual",  color="#5B9BD5", linewidth=1.5)
ax.plot(list(sample_idx), y_pred[:200],              label="Predicted", color="#E05C5C",
        linewidth=1.5, linestyle="--")
ax.set_title("🔍  Actual vs Predicted — First 200 Test Samples", fontsize=13, fontweight="bold")
ax.set_xlabel("Sample Index", fontsize=11)
ax.set_ylabel("Library Occupancy", fontsize=11)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()
print("✅  Saved: actual_vs_predicted.png")
