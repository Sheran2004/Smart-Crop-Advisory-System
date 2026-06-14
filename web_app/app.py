"""
Smart Crop Advisory System - Flask Web Application
Author: Mohammad Sheran Asgar
"""

from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# ---- Load trained model, scaler, label encoder ----
with open('model/crop_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('model/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

FEATURE_COLS = ['N', 'P', 'K', 'temp', 'humidity', 'ph', 'rainfall']

# Crop -> short advisory note shown alongside the prediction
CROP_NOTES = {
    'rice':        'Needs standing water and high humidity. Best in clay/loamy soil with good irrigation.',
    'maize':       'Prefers well-drained loamy soil and moderate rainfall. Sensitive to waterlogging.',
    'chickpea':    'A cool-season legume — grows well in low humidity with minimal irrigation.',
    'kidneybeans': 'Prefers cooler temperatures and slightly acidic soil. Avoid excess moisture.',
    'cotton':      'Needs a long frost-free period, high temperature, and moderate rainfall.',
    'coffee':      'Grows best in shaded, humid conditions with consistent rainfall.',
    'mango':       'Tolerates heat well; needs a dry spell before flowering for good yield.',
    'banana':      'Requires high humidity, warm temperatures, and rich, well-drained soil.',
    'watermelon':  'Needs warm temperatures, sandy soil, and moderate watering.',
    'lentil':      'A hardy winter crop — does well with low rainfall and moderate temperatures.',
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.form
        values = [
            float(form['n']),
            float(form['p']),
            float(form['k']),
            float(form['temp']),
            float(form['humidity']),
            float(form['ph']),
            float(form['rainfall']),
        ]

        features = pd.DataFrame([values], columns=FEATURE_COLS)
        features_scaled = scaler.transform(features)

        # Top-3 predictions with confidence
        probs = model.predict_proba(features_scaled)[0]
        top3_idx = probs.argsort()[::-1][:3]
        top3 = [
            {
                'crop': label_encoder.inverse_transform([idx])[0],
                'confidence': round(float(probs[idx]) * 100, 1)
            }
            for idx in top3_idx
        ]

        top_crop = top3[0]['crop']

        result = {
            'crop': top_crop,
            'confidence': top3[0]['confidence'],
            'note': CROP_NOTES.get(top_crop, ''),
            'alternatives': top3[1:]
        }

        return render_template('index.html', result=result, form_data=form)

    except Exception as e:
        return render_template('index.html', error=str(e))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint for predictions"""
    try:
        data = request.get_json()
        values = [
            float(data['n']), float(data['p']), float(data['k']),
            float(data['temp']), float(data['humidity']),
            float(data['ph']), float(data['rainfall']),
        ]

        features = pd.DataFrame([values], columns=FEATURE_COLS)
        features_scaled = scaler.transform(features)

        probs = model.predict_proba(features_scaled)[0]
        top3_idx = probs.argsort()[::-1][:3]
        top3 = [
            {
                'crop': label_encoder.inverse_transform([idx])[0],
                'confidence': round(float(probs[idx]) * 100, 2)
            }
            for idx in top3_idx
        ]

        return jsonify({
            'success': True,
            'recommended_crop': top3[0]['crop'],
            'confidence': top3[0]['confidence'],
            'top_3': top3
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5002))
    app.run(debug=False, host='0.0.0.0', port=port)
