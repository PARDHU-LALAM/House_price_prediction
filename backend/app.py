"""
app.py - Flask REST API for House Price Prediction
"""

import os
import pickle
import logging

from flask import Flask, request, jsonify
from flask_cors import CORS

from utils import validate_inputs, prepare_features, format_price, price_category

# ──────────────────────────────────────────────
# App Setup
# ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow all origins (tighten in production)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Load Model & Scaler
# ──────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    logger.info("✅ Model and scaler loaded successfully.")
except FileNotFoundError as e:
    logger.error(
        f"❌ {e}\n"
        "Run  python model_training/train_model.py  first to generate the model files."
    )
    model  = None
    scaler = None


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "endpoints": {
            "predict": "POST /predict",
            "health":  "GET  /health",
        }
    })


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_ready": model is not None
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict house price.

    Expected JSON body:
    {
        "area":           1800,
        "bedrooms":       3,
        "bathrooms":      2,
        "floors":         2,
        "year_built":     2005,
        "garage":         1,
        "location_score": 7
    }
    """
    if model is None or scaler is None:
        return jsonify({
            "success": False,
            "error": "Model not loaded. Please train the model first."
        }), 503

    # Parse JSON
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Invalid or empty JSON body."}), 400

    # Validate
    is_valid, error_msg = validate_inputs(data)
    if not is_valid:
        return jsonify({"success": False, "error": error_msg}), 422

    # Prepare features → scale → predict
    try:
        features        = prepare_features(data)
        features_scaled = scaler.transform(features)
        raw_price       = model.predict(features_scaled)[0]

        price_info = format_price(raw_price)
        category   = price_category(raw_price)

        logger.info(f"Prediction: {price_info['formatted']} | Category: {category}")

        return jsonify({
            "success":  True,
            "price":    price_info,
            "category": category,
            "inputs":   data,
        })

    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/features", methods=["GET"])
def feature_info():
    """Return accepted feature names and their valid ranges."""
    from utils import VALIDATION_RULES
    return jsonify({"features": VALIDATION_RULES})


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
