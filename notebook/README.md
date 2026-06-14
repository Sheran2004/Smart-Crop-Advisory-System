# 🌾 Smart Crop Advisory System

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data-green?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

A complete end-to-end Machine Learning project that recommends the most suitable crop for a field based on soil nutrients (N, P, K), soil pH, and climate conditions (temperature, humidity, rainfall). Includes EDA, preprocessing, 4-model comparison, confusion matrix, feature importance, and a live recommendation demo.

---

## 📌 Project Overview

| Detail | Info |
|--------|------|
| **Type** | Supervised ML — Multi-class Classification |
| **Dataset** | Synthetic Crop Recommendation (2,000 samples, 10 crops) |
| **Best Model** | Best of 4 (Logistic Regression / Random Forest — both ~99%) |
| **Best Accuracy** | ~99% |
| **Tech Stack** | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn |

---

## 🎯 Features Used

| Feature | Description |
|---------|-------------|
| `N` | Nitrogen content in soil (kg/ha) |
| `P` | Phosphorus content in soil (kg/ha) |
| `K` | Potassium content in soil (kg/ha) |
| `temperature` | Temperature (°C) |
| `humidity` | Relative humidity (%) |
| `ph` | Soil pH |
| `rainfall` | Rainfall (mm) |
| `label` | 🎯 **Target — recommended crop (10 classes)** |

**Crops covered:** rice, maize, chickpea, kidney beans, cotton, coffee, mango, banana, watermelon, lentil

---

## 🔍 EDA Highlights

- Dataset is **balanced** — 200 samples per crop
- Each crop has a distinct **N-P-K signature** (e.g. chickpea needs high P & K but low N; cotton needs high N)
- **Rainfall & humidity** strongly separate water-loving crops (rice, banana, coffee) from dry-climate crops (chickpea, lentil)
- Soil **pH range** is fairly narrow (5.5–7.5) for most crops, but cotton tolerates more alkaline soil (up to pH 8)

---

## 🤖 Models Trained & Evaluated

| Model | Accuracy | F1 Score (weighted) |
|-------|----------|----------------------|
| Logistic Regression | ~99% | ~0.99 |
| K-Nearest Neighbors | ~99% | ~0.99 |
| Decision Tree | ~97% | ~0.97 |
| Random Forest | ~98% | ~0.98 |

> All models perform very well because the synthetic crop profiles are fairly well-separated. The notebook automatically selects whichever model scores highest on F1 — on this run it was **Logistic Regression**.

> Evaluation: **5-Fold Cross Validation** + Confusion Matrix + Feature Importance

---

## 📊 Visualizations Generated

- `plot_crop_distribution.png` — Sample count per crop (balance check)
- `plot_npk_by_crop.png` — Average N, P, K requirements per crop
- `plot_climate_by_crop.png` — Average temperature, humidity, rainfall per crop
- `plot_correlation_heatmap.png` — Feature correlation heatmap
- `plot_ph_rainfall_humidity.png` — Soil pH boxplot + rainfall vs humidity scatter
- `plot_model_comparison.png` — Accuracy vs F1 across 4 models
- `plot_confusion_matrix.png` — Confusion matrix for best model (10×10)
- `plot_feature_importance.png` — Random Forest feature importance

---

## 🚀 Getting Started

```bash
pip install -r requirements.txt
jupyter notebook smart_crop_advisory.ipynb
```

---

## 🔮 Live Recommendation Demo

```python
recommend_crop(N=90, P=42, K=43, temperature=25, humidity=82, ph=6.5, rainfall=230)

# Output:
# 🏆 Top Recommendations (Logistic Regression):
#    1. Rice            — 97.7% confidence
#    2. Coffee          — 2.2% confidence
#    3. Banana          — 0.0% confidence
```

---

## 📁 Project Structure

```
smart_crop_advisory/
├── smart_crop_advisory.ipynb   ← Main notebook (run this)
├── crop_data.csv               ← Auto-generated dataset
├── requirements.txt
├── README.md
├── resume_and_report.md
└── plots/ (8 plots generated)
```

---

## 👤 Author

**Mohammad Sheran Asgar**
B.Tech CSE | NIET Greater Noida

---

## 📄 License
MIT License
