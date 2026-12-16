# 📚 Smart Campus Resource Optimizer

> **AI-powered library occupancy predictor** built with Python, Scikit-Learn & Streamlit.  
> Developed as part of the **KPIT Python & Data Science Course** at **IEEE AWKUM**.

---

## 🎯 What It Does

Predicts how many students will be in the campus library at any given hour, using a **Random Forest Regressor** trained on 6 months of synthetic occupancy data.

Users can interact with a **live Streamlit web app** — adjust the hour, day, month, and exam-week toggle, and instantly get a prediction with a colour-coded capacity gauge.

---

## 🗂️ Project Structure

```
smart-campus-optimizer/
│
├── generate_data.py      # Phase 1 — Synthetic dataset generator
├── eda.py                # Phase 2 — EDA: heatmaps, line plots, boxplots
├── train_model.py        # Phase 3 — Model training + evaluation + model.pkl
├── app.py                # Phase 4 — Streamlit interactive web app
│
├── campus_library_data.csv   # Generated dataset (180 days × 24 hours)
├── model.pkl                 # Saved RandomForestRegressor
│
├── eda_heatmap.png
├── eda_exam_vs_normal.png
├── eda_boxplot.png
├── feature_importances.png
├── actual_vs_predicted.png
│
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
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

---

## 🧠 Data Science Lifecycle Applied

| Phase | Script | Key Skill |
|-------|--------|-----------|
| 1 — Data Generation | `generate_data.py` | `pandas`, `numpy`, statistical noise |
| 2 — EDA | `eda.py` | `seaborn` heatmaps, `matplotlib` |
| 3 — Modelling | `train_model.py` | `RandomForestRegressor`, MAE/RMSE/R² |
| 4 — Deployment | `app.py` | `Streamlit`, interactive sliders |

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| MAE    | ~6 people |
| RMSE   | ~9 people |
| R²     | ~0.97 |

---

## 🔑 Key Features of the Model

- **Cyclical encoding** for hour and month (sin/cos) to capture time continuity
- **Exam-week flag** (+25% occupancy boost)
- **Day-of-week numerics** (Tuesday = peak, Sunday = low)
- **RandomForestRegressor** with 100 trees, depth 12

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

*Built by [Your Name] · IEEE AWKUM Member · KPIT Python & AI Course 2024*
