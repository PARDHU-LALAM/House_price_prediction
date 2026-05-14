"""
utils.py - Helper functions for the House Price Prediction backend
"""

import numpy as np
from datetime import datetime

# Feature order must match training order
FEATURE_NAMES = [
    "area",
    "bedrooms",
    "bathrooms",
    "floors",
    "house_age",
    "garage",
    "location_score",
]

CURRENT_YEAR = datetime.now().year

# ──────────────────────────────────────────────
# Validation rules
# ──────────────────────────────────────────────
VALIDATION_RULES = {
    "area":           {"min": 300,  "max": 10000, "label": "Area (sq ft)"},
    "bedrooms":       {"min": 1,    "max": 10,    "label": "Bedrooms"},
    "bathrooms":      {"min": 1,    "max": 8,     "label": "Bathrooms"},
    "floors":         {"min": 1,    "max": 5,     "label": "Floors"},
    "year_built":     {"min": 1900, "max": CURRENT_YEAR, "label": "Year Built"},
    "garage":         {"min": 0,    "max": 5,     "label": "Garage Spaces"},
    "location_score": {"min": 1,    "max": 10,    "label": "Location Score"},
}


def validate_inputs(data: dict) -> tuple[bool, str]:
    """
    Validate incoming request data.
    Returns (is_valid: bool, error_message: str).
    """
    required_fields = list(VALIDATION_RULES.keys())

    # Check all required fields are present
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: '{field}'"

    # Type + range checks
    for field, rules in VALIDATION_RULES.items():
        raw = data[field]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return False, f"'{rules['label']}' must be a number."

        if value < rules["min"] or value > rules["max"]:
            return (
                False,
                f"'{rules['label']}' must be between {rules['min']} and {rules['max']}.",
            )

    # Logical checks
    if float(data["bathrooms"]) > float(data["bedrooms"]) * 2:
        return False, "Bathrooms count seems unusually high relative to bedrooms."

    return True, ""


def prepare_features(data: dict) -> np.ndarray:
    """
    Convert raw request data into the scaled-ready feature vector.
    Returns a 2-D numpy array of shape (1, n_features).
    """
    house_age = CURRENT_YEAR - int(data["year_built"])

    features = [
        float(data["area"]),
        float(data["bedrooms"]),
        float(data["bathrooms"]),
        float(data["floors"]),
        float(house_age),
        float(data["garage"]),
        float(data["location_score"]),
    ]

    return np.array(features).reshape(1, -1)


def format_indian_currency(amount):
    amount = int(amount)
    s = str(amount)

    if len(s) <= 3:
        return "₹" + s

    last3 = s[-3:]
    rest = s[:-3]

    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]

    if rest:
        parts.insert(0, rest)

    return "₹" + ",".join(parts + [last3])


def format_price(price: float) -> dict:
    return {
        "raw": round(price, 2),
        "formatted": format_indian_currency(price),
        "range_low": format_indian_currency(price * 0.92),
        "range_high": format_indian_currency(price * 1.08),
    }


def price_category(price: float) -> str:
    """Return a human-readable price segment label."""
    if price < 150_000:
        return "Budget"
    elif price < 300_000:
        return "Mid-Range"
    elif price < 500_000:
        return "Premium"
    elif price < 750_000:
        return "Luxury"
    else:
        return "Ultra-Luxury"
