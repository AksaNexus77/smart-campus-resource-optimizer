"""
Smart Campus Resource Optimizer
Phase 3: Model Training & Evaluation
--------------------------------------
Steps:
  1. Feature engineering (shared with the app via common.build_features)
  2. Train/test split (80/20)
  3. Train RandomForestRegressor
  4. Evaluate with MAE, RMSE, R²  (random split AND a stricter chronological split)
  5. Save model + metrics -> model.pkl
  6. Plot feature importances + actual vs predicted

Run:  python src/train_model.py   (needs data/campus_library_data.csv)
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from common import (DATA_PATH, DAY_MAP, FEATURES, FIGURES_DIR, MODEL_DIR,
                    MODEL_PATH, SEED, TARGET, build_features)

# ── 1. Load data ───────────────────────────────────────────────────────────────
if not DATA_PATH.exists():
    sys.exit("❌  data/campus_library_data.csv not found. Run `python src/generate_data.py` first.")

df = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
print(f"✅  Loaded {len(df):,} rows")

# ── 2. Feature engineering ─────────────────────────────────────────────────────
X = build_features(df["Hour"], df["Month"],
                   df["Day_of_Week"].map(DAY_MAP), df["Is_Exam_Week"])
y = df[TARGET]

# ── 3. Train / test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, shuffle=True
)
print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── 4. Train model ─────────────────────────────────────────────────────────────
print("\n⚙️   Training RandomForestRegressor …")
model = RandomForestRegressor(
    n_estimators=100, max_depth=12, min_samples_leaf=4,
    random_state=SEED, n_jobs=-1,
)
model.fit(X_train, y_train)
print("✅  Training complete!")

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2   = r2_score(y_test, y_pred)

print("\n── Evaluation Results ─────────────────────────────────────────────────")
print(f"  MAE  (Mean Absolute Error)  : {mae:.2f}  people")
print(f"  RMSE (Root Mean Sq. Error)  : {rmse:.2f} people")
print(f"  R²   (Goodness of Fit)      : {r2:.4f}  (1.0 = perfect)")

# ── 5b. Stricter check: train on the first 80 % of the YEAR, test on the last 20 % ──
# (a random split lets the test set share near-identical rows with training data;
#  a chronological split shows how the model copes with genuinely later dates)
cut = int(len(df) * 0.80)
model_t = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=4,
                                random_state=SEED, n_jobs=-1).fit(X.iloc[:cut], y.iloc[:cut])
pred_t = model_t.predict(X.iloc[cut:])
t_mae  = mean_absolute_error(y.iloc[cut:], pred_t)
t_rmse = float(np.sqrt(mean_squared_error(y.iloc[cut:], pred_t)))
t_r2   = r2_score(y.iloc[cut:], pred_t)
print("\n── Chronological hold-out (last 20 % of dates) ───────────────────────")
print(f"  MAE {t_mae:.2f}  |  RMSE {t_rmse:.2f}  |  R² {t_r2:.4f}")

# ── 6. Save model (compressed) + metrics for the app ───────────────────────────
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {"model": model, "features": FEATURES,
     "metrics": {"mae": float(mae), "rmse": rmse, "r2": float(r2),
                 "n_train": len(X_train), "n_test": len(X_test),
                 "time_split": {"mae": float(t_mae), "rmse": t_rmse, "r2": float(t_r2)}}},
    MODEL_PATH, compress=3,
)
print(f"\n✅  Model saved: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")

# ── 7. Feature importance plot ─────────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#E05C5C" if imp == importances.max() else "#5B9BD5" for imp in importances]
importances.plot(kind="barh", ax=ax, color=colors, edgecolor="none")
ax.set_title("Feature Importances — RandomForest", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score", fontsize=11)
for spine in ax.spines.values():
    spine.set_visible(False)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "feature_importances.png", dpi=150)
plt.close()
print("✅  Saved: feature_importances.png")

# ── 8. Actual vs Predicted sample ──────────────────────────────────────────────
n = min(200, len(y_test))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(n), y_test.iloc[:n].values, label="Actual", color="#5B9BD5", linewidth=1.5)
ax.plot(range(n), y_pred[:n], label="Predicted", color="#E05C5C",
        linewidth=1.5, linestyle="--")
ax.set_title(f"Actual vs Predicted — First {n} Test Samples", fontsize=13, fontweight="bold")
ax.set_xlabel("Sample Index", fontsize=11)
ax.set_ylabel("Library Occupancy", fontsize=11)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
plt.close()
print("✅  Saved: actual_vs_predicted.png")
