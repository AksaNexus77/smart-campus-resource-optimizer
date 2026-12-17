# 📚 Smart Campus Resource Optimizer

> **AI-powered library occupancy predictor** built with Python, Scikit-Learn & Streamlit.
> Developed as part of the **KPIT Python & Data Science Course** at **IEEE AWKUM**.

---

## 🎯 What It Does

Predicts how many students will be in the campus library at any given hour, using a **Random Forest Regressor** trained on one full year (366 days × 24 hours) of synthetic occupancy data.

Users can interact with a **live Streamlit web app** — adjust the hour, day, month, and exam-week toggle, and instantly get a prediction with a colour-coded capacity gauge and a 24-hour forecast curve.

---

## 🗂️ Project Structure

```
smart-campus-optimizer/
│
├── common.py             # Shared config + feature engineering (used by ALL scripts)
├── generate_data.py      # Phase 1 — Synthetic dataset generator
├── eda.py                # Phase 2 — EDA: heatmap, line plot, boxplot
├── train_model.py        # Phase 3 — Model training + evaluation + model.pkl
├── app.py                # Phase 4 — Streamlit interactive web app
│
├── .streamlit/config.toml    # Dark theme (the app's charts are drawn for dark)
├── requirements.txt
│
├── campus_library_data.csv   # Generated dataset (8,784 rows)
├── model.pkl                 # Saved model + feature list + test metrics
│
├── eda_heatmap.png
├── eda_exam_vs_normal.png
├── eda_boxplot.png
├── feature_importances.png
├── actual_vs_predicted.png
│
└── README.md
```

### How the files connect

```
common.py  ──►  generate_data.py ──► campus_library_data.csv
(constants,                              │
 build_features,                         ├──► eda.py ──► 3 EDA charts
 status_for)                             │
     │                                   └──► train_model.py ──► model.pkl + 2 charts
     │                                                              │
     └──────────────────────────────────────────────────────────────┴──► app.py
```

`common.py` is the single source of truth for capacity (300), exam months, day order, the feature list and `build_features()`. Training and the web app call the **same** function, so they can never disagree.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run in order
```bash
# Generate synthetic data
python generate_data.py

# Explore the data (saves 3 PNG charts)
python eda.py

# Train the model (saves model.pkl + 2 evaluation charts)
python train_model.py

# Launch the web app
streamlit run app.py
```

The ready-made `campus_library_data.csv` and `model.pkl` are included, so you can run `streamlit run app.py` straight away.

---

## 🧠 Data Science Lifecycle Applied

| Phase | Script | Key Skill |
|-------|--------|-----------|
| 1 — Data Generation | `generate_data.py` | `pandas`, `numpy`, statistical noise |
| 2 — EDA | `eda.py` | `seaborn` heatmaps, `matplotlib` |
| 3 — Modelling | `train_model.py` | `RandomForestRegressor`, MAE/RMSE/R² |
| 4 — Deployment | `app.py` | `Streamlit`, interactive sliders |

---

## 📊 Model Performance (80/20 random split, 1,757 test rows)

| Metric | Value |
|--------|-------|
| MAE    | ~11.6 people |
| RMSE   | ~14.8 people |
| R²     | ~0.97 |

The data contains ±5 % (≈15 people) random noise by design, so an RMSE near 15 is about the best any model can reach — the model has learned the pattern, not the noise.

---

## 🔑 Key Features of the Model

- **Cyclical encoding** for hour and month (sin/cos) to capture time continuity
- **Exam-period flag** (+25 % of capacity in January and May)
- **Day-of-week numerics** (Wednesday = peak, Sunday = lowest)
- **RandomForestRegressor** with 100 trees, depth 12
- Top drivers: hour of day, then day of week, then exam flag (see `feature_importances.png`)

### Key insights from the EDA
- Busiest slot: **Wednesday at 15:00**
- Exam periods average ~173 people vs ~99 normally (about +75 %)
- Weekends are far quieter; Sunday is the lowest day

---

## 🆕 What's New in This Version

**Bugs fixed**
- **Month slider mismatch:** the old dataset covered only Jan–Jun (180 days) but the app let you pick months 1–12, so months 7–12 were pure guesses. Data now covers all 12 months (366 days).
- **Wrong README numbers:** the old "MAE ~6 / RMSE ~9" did not match what the code produces (about 11 / 14). Metrics are now measured and saved into `model.pkl`.
- **Wrong README claim:** "Tuesday = peak" is now "Wednesday = peak" (matches the data).
- **Scikit-learn warning in the app:** the model was trained on named columns but the app fed it a bare array. Both now use `build_features()`.
- **Emoji boxes in charts:** emoji in plot titles rendered as empty squares in Matplotlib; removed.
- **Seaborn deprecation warning** in the boxplot (`palette` without `hue`) fixed.
- **Unused code removed:** unused `matplotlib.patches` import, unused `ACCENT` and `features` variables, dead CSS rule.
- Exam months were labelled "weeks" but cover whole months; charts now say "Exam Period".
- README author placeholder `[Your Name]` replaced.

**Improvements**
- New `common.py` shared by every script (see "How the files connect").
- Scripts find their files relative to their own folder, so they run from any directory, and give a clear message if the CSV or model is missing.
- `generate_data.py` is fully vectorised (instant instead of a 4,000-iteration loop).
- `model.pkl` is saved with `joblib` compression: ~2 MB instead of ~7 MB.
- App predicts the 24-hour curve in one batch call instead of 24 separate calls, and shows the model's test error in the sidebar.
- Gauge label stays visible near 100 %; capacity and status colours come from one place.
- `.streamlit/config.toml` forces the dark theme the charts are designed for.
- `requirements.txt` now lists `joblib` and a realistic `streamlit>=1.40` (the old `>=1.57` pin was unnecessarily strict).

---

## ⚠️ Limitations

- The data is **synthetic**, so results show the method works, not how a real library behaves.
- Train/test rows are shuffled randomly, so test rows have near-twins in the training set; real deployment should be tested on later dates only.
- Month only matters through the exam flag, so the month features carry almost no signal.

---

## 🔮 Future Improvements

- [ ] Connect to real university badge/access system APIs
- [ ] Add seat-level breakdown (study rooms, silent zone, café area)
- [ ] Deploy to Streamlit Cloud for public access
- [ ] Add email/SMS alerts when library nears full capacity

---

## 🏷️ Tags

`#Python` `#MachineLearning` `#Streamlit` `#ScikitLearn` `#KPIT` `#IEEEAWKUM` `#SmartCampus` `#DataScience`

---

*Built by Akbar Ali · IEEE AWKUM Member · KPIT Python & AI Course*
