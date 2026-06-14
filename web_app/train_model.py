"""
Train Smart Crop Advisory Model and save as .pkl
Generates a realistic crop recommendation dataset based on
N, P, K, temperature, humidity, pH, and rainfall — trains a
Random Forest classifier to recommend the best crop.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

print("🔄 Generating dataset...")

np.random.seed(42)

# Each crop has a typical "ideal" range for N, P, K, temperature,
# humidity, pH and rainfall. We sample around these centers with
# noise to create realistic, separable data.
CROP_PROFILES = {
    'rice':       {'N': (80, 120), 'P': (40, 60),  'K': (35, 45), 'temp': (22, 28), 'humidity': (75, 90), 'ph': (5.5, 6.8), 'rainfall': (180, 300)},
    'maize':      {'N': (70, 100), 'P': (35, 60),  'K': (15, 25), 'temp': (20, 27), 'humidity': (55, 75), 'ph': (5.8, 7.0), 'rainfall': (60, 110)},
    'chickpea':   {'N': (20, 45),  'P': (55, 80),  'K': (75, 90), 'temp': (17, 24), 'humidity': (15, 25), 'ph': (6.0, 7.5), 'rainfall': (60, 100)},
    'kidneybeans':{'N': (15, 40),  'P': (55, 80),  'K': (15, 25), 'temp': (15, 22), 'humidity': (18, 25), 'ph': (5.5, 6.5), 'rainfall': (60, 110)},
    'cotton':     {'N': (100, 140),'P': (35, 60),  'K': (15, 25), 'temp': (22, 30), 'humidity': (70, 85), 'ph': (5.8, 8.0), 'rainfall': (60, 110)},
    'coffee':     {'N': (90, 120), 'P': (15, 35),  'K': (25, 35), 'temp': (22, 28), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (150, 220)},
    'mango':      {'N': (15, 40),  'P': (15, 40),  'K': (25, 35), 'temp': (27, 35), 'humidity': (45, 60), 'ph': (5.5, 7.0), 'rainfall': (80, 110)},
    'banana':     {'N': (90, 120), 'P': (70, 95),  'K': (45, 55), 'temp': (25, 30), 'humidity': (75, 85), 'ph': (5.8, 6.8), 'rainfall': (90, 130)},
    'watermelon': {'N': (90, 120), 'P': (10, 20),  'K': (45, 55), 'temp': (24, 30), 'humidity': (60, 75), 'ph': (5.8, 6.8), 'rainfall': (40, 60)},
    'lentil':     {'N': (15, 40),  'P': (55, 75),  'K': (15, 25), 'temp': (18, 26), 'humidity': (60, 70), 'ph': (6.0, 7.5), 'rainfall': (40, 60)},
}

CROP_LIST = list(CROP_PROFILES.keys())
n_per_crop = 200

rows = []
for crop, ranges in CROP_PROFILES.items():
    for _ in range(n_per_crop):
        row = {}
        for feature, (lo, hi) in ranges.items():
            # sample within range, with a little gaussian noise for overlap
            mean = (lo + hi) / 2
            std = (hi - lo) / 3
            val = np.random.normal(mean, std)
            row[feature] = val
        row['label'] = crop
        rows.append(row)

df = pd.DataFrame(rows)

# Clip to realistic bounds
df['N']        = df['N'].clip(0, 150)
df['P']        = df['P'].clip(0, 150)
df['K']        = df['K'].clip(0, 210)
df['temp']     = df['temp'].clip(5, 45)
df['humidity'] = df['humidity'].clip(10, 100)
df['ph']       = df['ph'].clip(3.5, 9.5)
df['rainfall'] = df['rainfall'].clip(15, 320)

# Round for readability
df = df.round({'N': 1, 'P': 1, 'K': 1, 'temp': 1, 'humidity': 1, 'ph': 2, 'rainfall': 1})

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"✅ Dataset generated: {df.shape}")
print(f"   Crops: {len(CROP_LIST)} -> {CROP_LIST}")

# ---- Encode labels ----
le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['label'])

FEATURE_COLS = ['N', 'P', 'K', 'temp', 'humidity', 'ph', 'rainfall']
X = df[FEATURE_COLS].copy()
y = df['label_enc']

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ---- Scale ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ---- Train Random Forest ----
print("🔄 Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
model.fit(X_train_scaled, y_train)

# ---- Evaluate ----
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average='weighted')

print(f"✅ Model trained!")
print(f"   Accuracy: {acc*100:.2f}%")
print(f"   F1 Score (weighted): {f1:.4f}")

# ---- Save model, scaler, label encoder ----
with open('model/crop_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('model/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

df.drop(columns=['label_enc']).to_csv('model/crop_data.csv', index=False)

print("\n✅ Saved: model/crop_model.pkl")
print("✅ Saved: model/scaler.pkl")
print("✅ Saved: model/label_encoder.pkl")
print("✅ Saved: model/crop_data.csv")
print("\n🎉 Ready to use in Flask app!")
