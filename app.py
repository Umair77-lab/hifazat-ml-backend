from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # CORS enabled for Chrome and mobile testing

# Load Milk machine learning artifacts
model = joblib.load('hifazat_model.pkl')
scaler = joblib.load('hifazat_scaler.pkl')
encoder = joblib.load('hifazat_encoder.pkl')

# Load Water machine learning artifacts (including water_scaler.pkl!)
water_model = joblib.load('water_severity_model.pkl')
water_purity_model = joblib.load('water_purity_model.pkl')
water_scaler = joblib.load('water_scaler.pkl')
water_encoder = joblib.load('water_label_encoder.pkl')


def run_water_prediction(data):
    # Extract the 3 water features in exact trained order: Temperature_C, TDS_Raw, Turbidity_Raw
    features = np.array([[
        float(data.get('Temperature_C', 14.38)),
        float(data.get('TDS_Raw', 0)),
        float(data.get('Turbidity_Raw', 0))
    ]])

    # Scale features using water_scaler.pkl to match Colab training!
    scaled_features = water_scaler.transform(features)

    pred_idx = water_model.predict(scaled_features)[0]
    probabilities = water_model.predict_proba(scaled_features)[0]

    severity_label = str(water_encoder.inverse_transform([pred_idx])[0]).strip()
    confidence = float(np.max(probabilities) * 100)
    purity = round(float(water_purity_model.predict(scaled_features)[0]), 1)

    # Map ML label to Flutter's expected lowercase UI severity ('safe', 'caution', 'unsafe')
    label_lower = severity_label.lower()
    if label_lower == 'safe':
        frontend_severity = 'safe'
    elif label_lower == 'caution':
        frontend_severity = 'caution'
    else:
        frontend_severity = 'unsafe'

    return jsonify({
        'status': 'success',
        'sample_type': 'Water',
        'severity': frontend_severity,
        'ml_label': severity_label,
        'confidence': round(confidence, 1),
        'purity_percent': purity
    })


@app.route('/predict_water', methods=['POST'])
def predict_water():
    try:
        data = request.json or {}
        return run_water_prediction(data)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json or {}

        # Allow /predict to also handle Water if sample_type is passed as 'Water'
        if str(data.get('sample_type', '')).strip().lower() == 'water':
            return run_water_prediction(data)

        # Extract Milk features in exact trained order
        features = np.array([[
            float(data.get('pH_Raw', 6.7)),
            float(data.get('TDS_Raw', 0)),
            float(data.get('Turbidity_Raw', 0)),
            float(data.get('Color_R', 0)),
            float(data.get('Color_G', 0)),
            float(data.get('Color_B', 0)),
            float(data.get('Temperature_C', 25.0)),
            float(data.get('MQ135_Raw', 0)),
            float(data.get('MQ3_Raw', 0))
        ]])

        # Scale features and run Milk prediction
        scaled_features = scaler.transform(features)
        pred_idx = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]

        severity_label = encoder.inverse_transform([pred_idx])[0]
        confidence = float(np.max(probabilities) * 100)

        # Map ML label to Flutter's expected UI Severity
        if severity_label == 'Safe':
            frontend_severity = 'safe'
            purity = 98
        elif severity_label == 'Water Diluted':
            frontend_severity = 'caution'  # Triggers Yellow Warning in App
            purity = 75
        else:  # Chemically Adulterated / Powder (highly unsafe)
            frontend_severity = 'unsafe'   # Triggers Red Alert in App
            purity = 10

        return jsonify({
            'status': 'success',
            'sample_type': 'Milk',
            'severity': frontend_severity,
            'ml_label': severity_label,
            'confidence': round(confidence, 1),
            'purity_percent': purity
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
