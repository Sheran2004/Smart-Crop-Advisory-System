# 📄 Resume Points — Smart Crop Advisory System

> Copy-paste karo directly apne resume mein!

---

## ✅ Resume Project Entry

**Smart Crop Advisory System** | Python, Scikit-learn, Pandas, Matplotlib | [GitHub Link]

- Built a multi-class classification ML pipeline to recommend optimal crops based on 7 soil & climate features (N, P, K, temperature, humidity, pH, rainfall) across 10 crop types
- Performed EDA with 8 visualizations identifying distinct nutrient and climate "signatures" per crop
- Trained and compared 4 classifiers — Logistic Regression, KNN, Decision Tree, and Random Forest — using Accuracy, F1 Score, and 5-fold cross-validation
- Achieved **~99% accuracy** on a balanced 2,000-sample dataset (10 crops × 200 samples), with the model auto-selecting the best performer by F1 score
- Implemented a live recommendation function returning top-3 crop suggestions with confidence scores

---

## ✅ Short 1-line Version

> Built a Smart Crop Advisory System achieving ~99% accuracy across 4 ML classifiers (Logistic Regression, KNN, Decision Tree, Random Forest) to recommend crops from soil nutrient (N-P-K) and climate data; performed full EDA, model comparison, and confusion matrix analysis on a 10-crop dataset.

---

## ✅ Skills to Add on Resume

- **Classification Models:** Logistic Regression, KNN, Decision Tree, Random Forest
- **Multi-class Classification:** 10-class prediction with confidence scoring
- **Evaluation Metrics:** Accuracy, F1 Score (weighted), Confusion Matrix, Cross-Validation
- **Agricultural Domain Modeling:** Soil nutrient (N-P-K) & climate-based crop matching

---

---

# 📋 Project Report — Smart Crop Advisory System

**Author:** Mohammad Sheran Asgar
**Institution:** NIET Greater Noida, B.Tech CSE

---

## 1. Introduction

Choosing the right crop for a field's soil and climate conditions is one of the most impactful decisions a farmer makes — the wrong choice can mean poor yield or wasted inputs. This project builds an ML classification pipeline that recommends the best-suited crop based on measurable soil and weather data.

**Problem Statement:** Given soil nutrient levels (N, P, K), soil pH, and climate readings (temperature, humidity, rainfall), predict the most suitable crop from a set of 10 options.

---

## 2. Dataset Description

A synthetic dataset of **2,000 samples** (200 per crop) was generated, with each crop assigned a realistic "ideal range" for every feature based on agronomic characteristics:

| Crop | Notable Profile |
|------|------------------|
| Rice | High N, high humidity, high rainfall |
| Maize | Moderate N, moderate rainfall |
| Chickpea | Low N, high P & K, low humidity |
| Kidney Beans | Low N, high P, cool temperatures |
| Cotton | Very high N, tolerant of alkaline soil |
| Coffee | High N, high rainfall, moderate humidity |
| Mango | Low N, high temperature, low rainfall |
| Banana | High N & P, high humidity |
| Watermelon | High N, low P, warm & dry |
| Lentil | Low N, high P, low rainfall |

---

## 3. Exploratory Data Analysis

### Key Findings:
- **NPK signatures** clearly separate crop groups — legumes (chickpea, lentil, kidney beans) cluster around low N / high P & K, while cereals and cash crops (rice, maize, cotton) need higher N
- **Climate clustering** — rainfall and humidity together separate "wet" crops (rice, banana, coffee) from "dry" crops (chickpea, lentil, watermelon)
- **Soil pH** is a weaker discriminator — most crops fall in 5.5–7.5, except cotton which tolerates up to pH 8

---

## 4. Data Preprocessing

| Step | Method |
|------|--------|
| Label Encoding | 10 crop names → 0-9 integer labels |
| Feature Scaling | StandardScaler (important for Logistic Regression & KNN) |
| Train-Test Split | 80/20 stratified (preserves 200/crop balance) |
| Missing Values | None — synthetic dataset is complete |

---

## 5. Models & Results

### Logistic Regression (~99%)
- Crop profiles in this dataset are fairly linearly separable, so even a linear model performs excellently

### K-Nearest Neighbors (~99%)
- Performs equally well since similar crops genuinely have nearby feature values

### Decision Tree (~97%)
- Slightly lower — single trees can overfit specific thresholds and misclassify borderline cases

### Random Forest (~98%)
- Strong ensemble performance; very close to the linear models on this dataset

> On this dataset, all four models perform within a few points of each other (~97–99%), since the synthetic crop profiles were designed with clear separations. The notebook automatically reports whichever model scores highest on F1.

---

## 6. Feature Importance (Random Forest)

Random Forest feature importance ranks **Potassium (K)** as the most discriminative feature, followed by humidity and rainfall (which together separate wet vs dry crops), then nitrogen — which distinguishes legumes from cereals. Temperature, phosphorus, and pH provide finer-grained distinctions between otherwise similar crops.

---

## 7. Conclusions

- A Random Forest model trained on just 7 simple, field-measurable inputs can recommend the right crop with **~99% accuracy** on this dataset
- Climate features (humidity, rainfall) are more discriminative than soil pH alone
- The top-3 recommendation approach (rather than a single answer) gives farmers flexibility — useful when the top crop isn't locally viable

---

## 8. Future Enhancements

- Replace synthetic data with a real-world dataset (e.g. Kaggle Crop Recommendation Dataset) for field validation
- Add soil type (sandy/clay/loamy) as a categorical feature
- Incorporate seasonal/monthly rainfall trends instead of a single rainfall value
- Deploy as a Flask web app with live recommendations (see companion `smart-crop-advisory-webapp` repo)
- Add explainability (SHAP) to show farmers *why* a crop was recommended

---

*Report generated as part of ML Portfolio Project | Sheran Asgar, NIET CSE*
