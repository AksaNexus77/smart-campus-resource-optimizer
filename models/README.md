# Model Artifact — `model.pkl`

`models/model.pkl` is the trained occupancy model consumed by `app.py`.
It is a compressed Joblib artifact produced by `src/train_model.py`.

## Artifact schema

| Key | Type | Purpose |
|-----|------|---------|
| `model` | `RandomForestRegressor` | Fitted 100-tree scikit-learn regressor |
| `features` | `list[str]` | Ordered feature list; must match `src/common.py::FEATURES` |
| `metrics` | `dict` | Random-split scores plus chronological hold-out and 5-fold CV results |
| `metadata` | `dict` | Lineage: schema version, app version, training timestamp, dataset hash/rows, library versions, seed, hyperparameters |

Required keys and metric fields are enforced by `common.validate_model_payload()`.
The app refuses to start with a malformed, incompatible or stale-schema artifact
and shows an actionable error instead.

## Problem framing

- **Task:** predict hourly library occupancy (people, 0–300 seats).
- **Inputs (8 features):** `Hour`, `Hour_sin`, `Hour_cos`, `Month`, `Month_sin`,
  `Month_cos`, `Day_Num`, `Is_Exam_Week`.
- **Target:** `Library_Occupancy`.
- **Training data:** `data/campus_library_data.csv` — 8,784 synthetic hourly rows
  covering all of 2024 (366 days × 24 hours).
- **Model:** `RandomForestRegressor(n_estimators=100, max_depth=12,
  min_samples_leaf=4, n_jobs=-1, random_state=42)`.

## Evaluation

Metrics stored in the current artifact (`trained_at_utc`: 2026-12-20):

| Validation scheme | MAE (people) | RMSE (people) | R² |
|-------------------|--------------|---------------|----|
| Random 80/20 split (7,027 train / 1,757 test) | 11.56 | 14.77 | 0.9736 |
| Chronological hold-out (first 80 % → last 20 % of dates) | 10.96 | 14.09 | 0.9731 |
| 5-fold expanding-window time-series CV (mean ± std) | 14.07 ± 5.15 | 17.58 ± 5.81 | 0.9576 ± 0.0275 |

The synthetic generator adds ±5 % of capacity (≈15 people) Gaussian noise, so an
RMSE near 15 is close to the irreducible noise floor for this dataset.

## Lineage fields

`metadata` in the shipped artifact records:

- `schema_version`: `1` (checked by `common.validate_model_payload`)
- `app_version`: `3.0`
- `dataset_file`: `campus_library_data.csv`
- `dataset_rows`: `8784`
- `dataset_sha256`: SHA-256 of the CSV at training time
- `trained_at_utc`, `sklearn_version`, `python_version`, `seed`, `rf_params`

If the dataset changes, retrain so the stored hash and metrics stay in sync:

```bash
python src/generate_data.py
python src/train_model.py
```

## Loading safely

```python
import joblib
from common import MODEL_PATH, validate_model_payload

payload = validate_model_payload(joblib.load(MODEL_PATH))
model = payload["model"]
metrics = payload["metrics"]
metadata = payload["metadata"]
```

## Intended use and limitations

- **Intended use:** coursework demo and study-planning UI on synthetic data.
- **Not intended for:** real capacity decisions, safety planning or staffing.
- The data is synthetic; exam periods are whole months (January and May); the
  model ignores year, holidays and special events; the tree-spread band reflects
  model uncertainty, not real-world noise.
- See the root `README.md` for the full workflow and limitations.
