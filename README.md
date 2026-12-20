# 📚 Smart Campus Resource Optimizer  ·  v3.0

> **AI-powered library occupancy predictor** built with Python, Scikit-Learn & Streamlit.
> Developed as part of the **KPIT Python & Data Science Course**.

Pick a date and hour and instantly see how busy the campus library will be — then find the quietest time to study.

---

## ✨ Features

| Tab | What you get |
|-----|--------------|
| 🎯 **Prediction** | Big predicted-people card, colour status badge, capacity bar with 40/70/90 % marks, free seats, change vs previous hour, smart advice ("it should ease around 17:00"), 24-hour forecast with a model-range band, quietest / busiest hours, CSV download |
| 🗓️ **Weekly planner** | Day × hour heatmap of the whole week, your slot outlined, "best slots to study this week" for the days you choose |
| ⚖️ **Compare** | Exam period vs normal side by side, plus a multi-day comparison |
| 📊 **Insights** | Live KPIs and charts from the dataset (weekday vs weekend, monthly average, exam boost) and the static EDA charts |
| ℹ️ **About** | Accuracy (random **and** chronological test), feature importances, limitations |

**UX touches:** date picker (weekday and month filled in automatically), **⏱️ Use current time** button (Asia/Karachi), exam period switches on automatically in exam months (and can be toggled for "what if"), works in light and dark themes, interactive tooltips on every chart, friendly errors if `models/model.pkl` is missing or out of date.

---

## 🗂️ Project Structure

```
smart-campus-optimizer/
│
├── app.py                    # Phase 4 — Streamlit web app (5 tabs)
│
├── src/
│   ├── common.py             # Shared config, feature engineering, prediction helpers
│   ├── charts.py             # Altair chart builders used by the app
│   ├── generate_data.py      # Phase 1 — Synthetic dataset generator (--days/--seed/--noise)
│   ├── eda.py                # Phase 2 — EDA: 4 static charts
│   └── train_model.py        # Phase 3 — Training + evaluation + model.pkl
│
├── tests/
│   └── test_project.py       # Self-check: 23 tests incl. the running app
│
├── data/
│   └── campus_library_data.csv   # Generated dataset (8,784 rows)
│
├── models/
│   └── model.pkl                 # Saved model + feature list + test metrics
│
├── figures/
│   ├── eda_heatmap.png   eda_exam_vs_normal.png   eda_boxplot.png   eda_monthly.png
│   └── feature_importances.png   actual_vs_predicted.png
│
├── .streamlit/
│   └── config.toml           # Accent colour
├── .gitignore
├── requirements.txt
└── README.md
```

### How the files connect

```
src/common.py ─► src/generate_data.py ─► data/campus_library_data.csv ─┬─► src/eda.py ─► figures/ (4 EDA charts) ─┐
(constants,                                                             └─► src/train_model.py ─► models/model.pkl ─┤
 build_features,                                                                                                  ▼
 predict/forecast helpers) ───────────────────────────────────────────────────────────────────────────►  app.py ◄── src/charts.py
                                                                                                                   ▲
                                                                     tests/test_project.py ────────────────────────┘ (checks everything)
```

`src/common.py` is the single source of truth. Training and the app call the **same** `build_features()`, and the app refuses to run if `models/model.pkl` was trained with a different feature list.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

python src/generate_data.py     # 1. synthetic data
python src/eda.py               # 2. EDA charts
python src/train_model.py       # 3. train + save model
python tests/test_project.py    # 4. (optional) check everything is connected
streamlit run app.py            # 5. launch the app
```

The ready-made data, model and charts are included, so `streamlit run app.py` works straight away.

---

## 🧠 Data Science Lifecycle Applied

| Phase | Script | Key Skill |
|-------|--------|-----------|
| 1 — Data Generation | `src/generate_data.py` | `pandas`, `numpy`, statistical noise |
| 2 — EDA | `src/eda.py` | `seaborn`, `matplotlib` |
| 3 — Modelling | `src/train_model.py` | `RandomForestRegressor`, MAE/RMSE/R² |
| 4 — Deployment | `app.py`, `src/charts.py` | `Streamlit`, `Altair` |
| 5 — Quality | `tests/test_project.py` | automated self-checks |

---

## 📊 Model Performance

| Test | MAE | RMSE | R² |
|------|-----|------|----|
| Random 80/20 split (1,757 rows) | 11.6 | 14.8 | 0.97 |
| Chronological (train on first 80 % of the year, test on the last 20 %) | 11.0 | 14.1 | 0.97 |

The data has ±5 % (≈15 people) random noise by design, so an RMSE near 15 is about the best any model can reach.

### Key insights from the EDA
- Busiest slot: **Wednesday at 15:00**
- Exam months average ~173 people vs ~99 normally (about +75 %)
- Weekends are far quieter; Sunday is the lowest day
- Hour of day is the strongest feature, then day of week, then the exam flag

---

## 🆕 What's New

### v3.0 — new UI/UX and features
- App redesigned: wide layout, 5 tabs, hero card, capacity bar, metrics, smart advice, light/dark friendly
- Date picker + "Use current time" button + automatic exam flag
- **Model range band** (10th–90th percentile of the 100 trees) on the forecast
- **Weekly planner** heatmap and best-slots finder, **Compare** tab, **Insights** tab, **About** tab
- CSV download of the day's forecast
- Interactive Altair charts (tooltips) replace static Matplotlib images in the app
- New `src/charts.py` (chart code) and `tests/test_project.py` (23 automated checks)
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
