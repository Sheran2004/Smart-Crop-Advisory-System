# 🌾 Almanac — Smart Crop Advisory System (Flask Web App)

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?style=for-the-badge&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)

A **live ML web application** that recommends the best crop to grow based on soil nutrients (N, P, K), climate conditions (temperature, humidity, rainfall), and soil pH. A Random Forest classifier trained on 2,000 field samples across 10 crops returns the top recommendation plus two alternatives with confidence scores.

---

## 🎯 What it does

1. Farmer/user enters: Nitrogen, Phosphorus, Potassium (kg/ha), temperature (°C), humidity (%), soil pH, and rainfall (mm)
2. Clicks **"Recommend a crop"**
3. Flask backend loads the Random Forest model + scaler, scales inputs, and predicts
4. Displays:
   - Top recommended crop with confidence %
   - A short agronomic note about that crop
   - Top-2 alternative crops with their confidence scores

---

## 🖥️ Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python, Flask |
| ML Model | Random Forest Classifier |
| Frontend | HTML, CSS (custom "field notebook" theme) |
| Model Storage | Pickle (`.pkl`) |

---

## 📊 Dataset & Model

The dataset covers **10 crops** — rice, maize, chickpea, kidney beans, cotton, coffee, mango, banana, watermelon, and lentil — each with realistic ranges for:

| Feature | Description |
|---------|-------------|
| N | Nitrogen content in soil (kg/ha) |
| P | Phosphorus content in soil (kg/ha) |
| K | Potassium content in soil (kg/ha) |
| temp | Temperature (°C) |
| humidity | Relative humidity (%) |
| ph | Soil pH |
| rainfall | Rainfall (mm) |

**Model:** Random Forest Classifier — **98.8% accuracy** on held-out test data.

---

## 📁 Project Structure

```
crop_advisory_webapp/
├── app.py                  ← Flask application
├── train_model.py          ← Generates dataset, trains model, saves .pkl
├── requirements.txt
├── model/
│   ├── crop_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── crop_data.csv
├── templates/
│   └── index.html
└── static/
    └── style.css            ← "Almanac" field-notebook theme
```

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python train_model.py     # optional — .pkl already included
python app.py
```

Open in browser:
```
http://127.0.0.1:5002
```

> Runs on port **5002** — different from the House Price (5000) and Churn (5001) apps, so all three can run together.

---

## 🔌 API Endpoint (Bonus)

```bash
POST /api/predict
Content-Type: application/json

{
  "n": 90, "p": 42, "k": 43,
  "temp": 25, "humidity": 82,
  "ph": 6.5, "rainfall": 230
}
```

**Response:**
```json
{
  "success": true,
  "recommended_crop": "rice",
  "confidence": 100.0,
  "top_3": [
    {"crop": "rice", "confidence": 100.0},
    {"crop": "watermelon", "confidence": 0.0},
    {"crop": "mango", "confidence": 0.0}
  ]
}
```

---

## 🌐 Deployment

Deploy for free on **Render**, **Railway**, or **PythonAnywhere** — same as the other two apps.

---

## 👤 Author

**Mohammad Sheran Asgar**
B.Tech CSE | NIET Greater Noida

---

## 📄 License
MIT License
