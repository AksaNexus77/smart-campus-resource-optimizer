# 📚 Smart Campus Resource Optimizer  ·  v3.0

> **AI-powered library occupancy predictor** built with Python, Scikit-Learn & Streamlit.
> Developed as part of the **KPIT Python & Data Science Course**.

Pick a date and hour and instantly see how busy the campus library will be — then find the quietest time to study.

---

## ✨ Features

| Tab | What you get |
|-----|--------------|
| 🎯 **Prediction** | Big predicted-people card, colour status badge, capacity bar with 40/70/90 % marks, free seats, change vs previous hour, smart advice ("it should ease around 17:00"), 24-hour forecast with a model-range band, quietest / busiest hours, CSV download |
| 🗓️ **Weekly planner** | Day × hour heatmap of the whole week, your slot outlined, "best slots to study this week" for the days you choose, and a **CSV study-plan download** |
| ⚖️ **Compare** | Exam period vs normal side by side, plus a multi-day comparison |
| 📊 **Insights** | Live KPIs, a **data-quality confirmation banner**, weekday vs weekend and monthly charts, static EDA charts, raw data preview |
| ℹ️ **About** | Accuracy across random, chronological and **time-series cross-validation** tests, model lineage, feature importances, limitations |

**UX touches:** date picker (weekday and month filled in automatically), **⏱️ Use current time** button (Asia/Karachi), exam period switches on automatically in exam months (and can be toggled for "what if"), works in light and dark themes, interactive tooltips on every chart, and friendly errors if `models/model.pkl` is missing, malformed or trained with an incompatible feature schema.

---

## 🗂️ Project Structure

```
smart-campus-optimizer/
│
├── app.py                    # Phase 4 — Streamlit web app (5 tabs)
│
├── src/
│   ├── common.py             # Shared config, feature engineering, validation, prediction helpers
│   ├── analytics.py          # Dataset insights, quality checks and forecast-table helpers
│   ├── charts.py             # Altair chart builders used by the app
│   ├── generate_data.py      # Phase 1 — Synthetic dataset generator (--days/--seed/--noise)
│   ├── eda.py                # Phase 2 — EDA: quality report + 4 static charts
│   └── train_model.py        # Phase 3 — Training, hold-out/CV evaluation, model.pkl + 2 charts
│
├── tests/
│   ├── test_analytics.py     # 12 unit tests for analytics helpers
│   ├── test_core.py          # 18 unit tests for common, data, EDA, charts, training
│   ├── test_project.py       # 34 integration checks incl. the running Streamlit app
│   └── run_all.py            # Runs all unit tests + the project self-check
│
├── data/
│   ├── README.md             # Dataset dictionary and generation notes
│   └── campus_library_data.csv   # Generated dataset (8,784 rows, full leap year)
│
├── models/
│   ├── README.md             # Model card, metrics and artifact schema
│   └── model.pkl             # Saved model + features + metrics + lineage metadata
│
├── figures/
│   ├── README.md             # Chart catalog and regeneration steps
│   ├── eda_heatmap.png       eda_exam_vs_normal.png
│   ├── eda_boxplot.png       eda_monthly.png
│   └── feature_importances.png   actual_vs_predicted.png
│
├── .github/
│   └── workflows/ci.yml      # CI test matrix (Python 3.11–3.13)
├── .streamlit/
│   └── config.toml           # Accent colour + headless-friendly server defaults
├── .gitignore
├── pyproject.toml            # Ruff + pytest tooling configuration
├── requirements.txt
└── README.md
```

### How the files connect

```
src/common.py ─┬─► src/generate_data.py ─► data/campus_library_data.csv ─┬─► src/eda.py ─► figures/eda_*.png
(constants,    │                                                        ├─► src/train_model.py ─► models/model.pkl
 features,     │                                                        │                       └─► figures/*.png
 validation,   │                                                        └─► src/analytics.py ──┐
 forecasts)    └───────────────────────────────────────────────────────────────────────────────┼─► app.py ◄── src/charts.py
                                                                                                │
tests/run_all.py ─► tests/test_analytics.py · tests/test_core.py · tests/test_project.py ───────┘
```

`src/common.py` is the single source of truth. Training and the app call the **same** `build_features()`, and `validate_model_payload()` checks the artifact schema, feature list, metrics and lineage metadata before the app renders. The training artifact records the dataset SHA-256, row count, library versions and random seed so a model can be traced back to its inputs.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

python src/generate_data.py     # 1. synthetic data (deterministic, validated)
python src/eda.py               # 2. quality report + EDA charts
python src/train_model.py       # 3. train, evaluate (hold-out + 5-fold CV), save model
python tests/run_all.py         # 4. 30 unit tests + 34 integration checks
streamlit run app.py            # 5. launch the app
```

The ready-made data, model and charts are included, so `streamlit run app.py` works straight away. CI runs the same test runner on Python 3.11, 3.12 and 3.13 via `.github/workflows/ci.yml`.

---

## 📚 Documentation

- [`data/README.md`](data/README.md) — dataset dictionary, generation model and quality expectations
- [`models/README.md`](models/README.md) — model card, evaluation metrics, artifact schema, loading snippet and limitations
- [`figures/README.md`](figures/README.md) — static chart catalog, visual conventions and regeneration commands

---

## 🧠 Data Science Lifecycle Applied

| Phase | Script | Key Skill |
|-------|--------|-----------|
| 1 — Data Generation | `src/generate_data.py` | `pandas`, `numpy`, statistical noise, dataset validation |
| 2 — EDA | `src/eda.py` | `seaborn`, `matplotlib`, data-quality reporting |
| 3 — Modelling | `src/train_model.py` | `RandomForestRegressor`, MAE/RMSE/R², chronological hold-out, expanding-window CV, model lineage |
| 4 — Deployment | `app.py`, `src/analytics.py`, `src/charts.py` | `Streamlit`, `Altair`, schema-validated artifacts, CSV exports |
| 5 — Quality | `tests/`, `.github/workflows/ci.yml` | 30 unit tests, 34 integration checks, CI matrix |

---

## 📊 Model Performance

| Test | MAE (people) | RMSE (people) | R² |
|------|--------------|---------------|----|
| Random 80/20 split (1,757 test rows) | 11.56 | 14.77 | 0.9736 |
| Chronological (train on first 80 % of the year, test on the last 20 %) | 10.96 | 14.09 | 0.9731 |
| 5-fold expanding-window time-series CV (mean ± std) | 14.07 ± 5.15 | 17.58 ± 5.81 | 0.9576 ± 0.0275 |

The data has ±5 % (≈15 people) random noise by design, so an RMSE near 15 is about the best any model can reach. Full details and the artifact schema are in [`models/README.md`](models/README.md).

### Key insights from the EDA
- Busiest slot: **Wednesday at 15:00**
- Exam months average ~173 people vs ~99 normally (about +75 %)
- Weekends are far quieter; Sunday is the lowest day
- Hour of day is the strongest feature, then day of week, then the exam flag

---

## 🆕 What's New

### Engineering hardening (v3.0 refresh)
- New `src/analytics.py`: pure-pandas dataset summary, data-quality checks, quietest/busiest hours and best-slot helpers, covered by unit tests
- Model artifacts now include **lineage metadata** (schema version, dataset SHA-256/rows, training timestamp, library versions, seed, hyperparameters) and are validated before the app starts
- `src/train_model.py` adds **5-fold expanding-window time-series cross-validation** alongside the random split and chronological hold-out; the model card documents all three
- `src/generate_data.py`, `src/eda.py` and `src/train_model.py` are decomposed into tested, reusable functions with input/quality validation; fixed a pandas deprecation and a missing-value double-count in the EDA quality report
- Test suite expanded to **30 unit tests + 34 integration checks** with a single `tests/run_all.py` entry point, plus GitHub Actions CI (Python 3.11–3.13) and `pyproject.toml` tooling config
- App improvements: model-schema error handling, data-quality status banner in Insights, CSV download for the weekly study plan, CV scores and artifact lineage in About, headless-friendly Streamlit defaults
- Documentation split into focused dataset, model and figures guides

### v3.0 — new UI/UX and features
- App redesigned: wide layout, 5 tabs, hero card, capacity bar, metrics, smart advice, light/dark friendly
- Date picker + "Use current time" button + automatic exam flag
- **Model range band** (10th–90th percentile of the 100 trees) on the forecast
- **Weekly planner** heatmap and best-slots finder, **Compare** tab, **Insights** tab, **About** tab
- CSV download of the day's forecast
- Interactive Altair charts (tooltips) replace static Matplotlib images in the app
- New `src/charts.py` (chart code) and `tests/test_project.py` (automated checks)
- `src/eda.py` adds a monthly chart; `src/train_model.py` adds a **chronological hold-out** test and stores more metrics
- `src/generate_data.py` can be configured: `python src/generate_data.py --days 730 --seed 7 --noise 0.08`
- `src/common.py` gains forecast helpers, study hours, timezone and a version number

### v2.0 — bug fixes and refactor
- Fixed the month mismatch (old data covered Jan–Jun only; now all 12 months, 366 days)
- Corrected README metrics and the "Tuesday = peak" claim; removed emoji boxes from charts; fixed warnings
- Added `common.py` shared by every script; compressed `model.pkl` (~2 MB)

---

## ⚠️ Limitations

- The data is **synthetic**, so results show the method works, not how a real library behaves.
- Exam periods are whole months (January and May) in the training data.
- Only weekday, hour and month are used — the year, public holidays and special events are not modelled.
- The "model range" shows disagreement between trees, not real-world noise (which is about ±15 people).

---

## 🔮 Future Improvements

- [ ] Connect to real university badge/access system APIs
- [ ] Seat-level breakdown (study rooms, silent zone, café area)
- [ ] Deploy to Streamlit Community Cloud for public access
- [ ] Email/SMS alerts when the library nears full capacity
- [ ] Holiday and event calendar as extra features

---

## 🏷️ Tags

`#Python` `#MachineLearning` `#Streamlit` `#ScikitLearn` `#Altair` `#KPIT` `#SmartCampus` `#DataScience`

---

*Built by Akbar Ali · KPIT Python & AI Course*
