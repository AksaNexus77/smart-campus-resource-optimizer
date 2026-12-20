"""
Smart Campus Resource Optimizer
Phase 3: Model Training & Evaluation
--------------------------------------
Steps:
  1. Feature engineering (shared with the app via src/common.build_features)
  2. Train/test split (80/20)
  3. Train RandomForestRegressor
  4. Evaluate with MAE, RMSE, R²  (random split AND a stricter chronological split)
  5. Save model + metrics -> models/model.pkl
  6. Plot feature importances + actual vs predicted -> figures/

Run:  python src/train_model.py   (needs data/campus_library_data.csv)
"""

from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split

from common import (DATA_PATH, DAY_MAP, FEATURES, FIGURES_DIR, MODEL_DIR,
                    MODEL_PATH, MODEL_SCHEMA_VERSION, SEED, TARGET, VERSION,
                    build_features, dataset_fingerprint)

RF_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 12,
    "min_samples_leaf": 4,
    "n_jobs": -1,
}
REQUIRED_COLUMNS = ["Hour", "Month", "Day_of_Week", "Is_Exam_Week", TARGET]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the training dataset, raising a clear error when it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "data/campus_library_data.csv not found. Run `python src/generate_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"training data is missing columns: {', '.join(missing)}")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the model feature matrix and target vector."""
    X = build_features(df["Hour"], df["Month"], df["Day_of_Week"].map(DAY_MAP), df["Is_Exam_Week"])
    y = df[TARGET]
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.20, random_state: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a reproducible random train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=True)


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = SEED) -> RandomForestRegressor:
    """Fit a RandomForestRegressor with the project defaults."""
    model = RandomForestRegressor(random_state=random_state, **RF_PARAMS)
    model.fit(X_train, y_train)
    return model


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE and R² for model predictions."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_chronological(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, cut_fraction: float = 0.80
) -> dict[str, float]:
    """Train on the earliest rows and evaluate on the latest hold-out rows."""
    cut = int(len(df) * cut_fraction)
    model = train_random_forest(X.iloc[:cut], y.iloc[:cut])
    prediction = model.predict(X.iloc[cut:])
    return evaluate_predictions(y.iloc[cut:], prediction)


def cross_validate_time_series(
    X: pd.DataFrame, y: pd.Series, n_splits: int = 5, random_state: int = SEED
) -> dict[str, float]:
    """Expanding-window time-series cross-validation on chronological rows."""
    splitter = TimeSeriesSplit(n_splits=n_splits)
    scores: list[dict[str, float]] = []
    for train_idx, test_idx in splitter.split(X):
        model = train_random_forest(X.iloc[train_idx], y.iloc[train_idx], random_state=random_state)
        prediction = model.predict(X.iloc[test_idx])
        scores.append(evaluate_predictions(y.iloc[test_idx], prediction))
    return {
        "folds": n_splits,
        "mae_mean": float(np.mean([score["mae"] for score in scores])),
        "mae_std": float(np.std([score["mae"] for score in scores])),
        "rmse_mean": float(np.mean([score["rmse"] for score in scores])),
        "rmse_std": float(np.std([score["rmse"] for score in scores])),
        "r2_mean": float(np.mean([score["r2"] for score in scores])),
        "r2_std": float(np.std([score["r2"] for score in scores])),
    }


def build_metadata(
    df: pd.DataFrame | None = None, data_path: Path = DATA_PATH
) -> dict[str, Any]:
    """Describe how the artifact was produced so runs can be audited later."""
    data_path = Path(data_path)
    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "app_version": VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_file": data_path.name,
        "dataset_sha256": dataset_fingerprint(data_path) if data_path.exists() else None,
        "dataset_rows": int(len(df)) if df is not None else None,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "seed": SEED,
        "rf_params": dict(RF_PARAMS),
    }


def save_model(
    model: RandomForestRegressor,
    metrics: dict[str, Any],
    path: Path = MODEL_PATH,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist the model, feature schema, metrics and metadata in a compressed artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "features": FEATURES,
        "metrics": metrics,
        "metadata": metadata if metadata is not None else build_metadata(),
    }
    joblib.dump(payload, path, compress=3)
    return path


def plot_feature_importances(
    model: RandomForestRegressor, out_dir: Path = FIGURES_DIR
) -> Path:
    """Save a horizontal bar chart of feature importances."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#E05C5C" if imp == importances.max() else "#5B9BD5" for imp in importances]
    importances.plot(kind="barh", ax=ax, color=colors, edgecolor="none")
    ax.set_title("Feature Importances — RandomForest", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score", fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    path = out_dir / "feature_importances.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("✅  Saved: feature_importances.png")
    return path


def plot_actual_vs_predicted(
    y_test: pd.Series, y_pred: np.ndarray, out_dir: Path = FIGURES_DIR, n: int = 200
) -> Path:
    """Save a line chart comparing actual and predicted values for test samples."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(n, len(y_test))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(n), y_test.iloc[:n].values, label="Actual", color="#5B9BD5", linewidth=1.5)
    ax.plot(range(n), y_pred[:n], label="Predicted", color="#E05C5C",
            linewidth=1.5, linestyle="--")
    ax.set_title(f"Actual vs Predicted — First {n} Test Samples", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sample Index", fontsize=11)
    ax.set_ylabel("Library Occupancy", fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "actual_vs_predicted.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("✅  Saved: actual_vs_predicted.png")
    return path


def main() -> int:
    try:
        df = load_data()
    except FileNotFoundError as exc:
        raise SystemExit(f"❌  {exc}") from exc

    print(f"✅  Loaded {len(df):,} rows")
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    print("\n⚙️   Training RandomForestRegressor …")
    model = train_random_forest(X_train, y_train)
    print("✅  Training complete!")

    y_pred = model.predict(X_test)
    scores = evaluate_predictions(y_test, y_pred)
    print("\n── Evaluation Results ─────────────────────────────────────────────────")
    print(f"  MAE  (Mean Absolute Error)  : {scores['mae']:.2f}  people")
    print(f"  RMSE (Root Mean Sq. Error)  : {scores['rmse']:.2f} people")
    print(f"  R²   (Goodness of Fit)      : {scores['r2']:.4f}  (1.0 = perfect)")

    # Stricter check: train on the first 80 % of the year, test on the last 20 %.
    # A random split lets the test set share near-identical rows with training data;
    # a chronological split shows how the model copes with genuinely later dates.
    time_split = evaluate_chronological(df, X, y)
    print("\n── Chronological hold-out (last 20 % of dates) ───────────────────────")
    print(f"  MAE {time_split['mae']:.2f}  |  RMSE {time_split['rmse']:.2f}  |  R² {time_split['r2']:.4f}")

    print("\n── Time-series cross-validation (5 expanding folds) ──────────────────")
    cv = cross_validate_time_series(X, y)
    print(f"  MAE {cv['mae_mean']:.2f} ± {cv['mae_std']:.2f}  |  "
          f"RMSE {cv['rmse_mean']:.2f} ± {cv['rmse_std']:.2f}  |  "
          f"R² {cv['r2_mean']:.4f} ± {cv['r2_std']:.4f}")

    metrics = {
        **scores,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "time_split": time_split,
        "cv": cv,
    }
    metadata = build_metadata(df)
    path = save_model(model, metrics, metadata=metadata)
    print(f"\n✅  Model saved: {path.name} ({path.stat().st_size / 1024:.0f} KB)")
    print(f"    Dataset SHA-256: {metadata['dataset_sha256'][:16]}…")

    plot_feature_importances(model)
    plot_actual_vs_predicted(y_test, y_pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
