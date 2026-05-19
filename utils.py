"""
utils.py
--------
Shared utility functions for crop prediction and input handling.
"""

import os
import numpy as np
import joblib

MODEL_DIR = "models"


def load_artifacts():
    """Load model, scaler, label encoder and evaluation summary from disk."""
    model   = joblib.load(os.path.join(MODEL_DIR, "crop_model.pkl"))
    scaler  = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    le      = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    summary = joblib.load(os.path.join(MODEL_DIR, "eval_summary.pkl"))
    return model, scaler, le, summary


def predict_crop(model, scaler, le, N, P, K, temperature, humidity, ph, rainfall):
    """
    Predict the best crop and return top-3 crops with confidence scores.

    Returns
    -------
    best_crop : str
    top3      : list of (crop_name, confidence_pct) sorted descending
    """
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    scaled   = scaler.transform(features)

    proba          = model.predict_proba(scaled)[0]
    sorted_indices = np.argsort(proba)[::-1]
    top3_indices   = sorted_indices[:3]

    top3 = [
        (le.inverse_transform([idx])[0], round(proba[idx] * 100, 2))
        for idx in top3_indices
    ]
    best_crop = top3[0][0]
    return best_crop, top3


def get_soil_insight(crop, N, P, K, ph):
    """
    Returns a soil-focused insight string for the predicted crop.
    """
    insights = []

    if N > 120:
        insights.append(f"high nitrogen ({N} mg/kg) favours leafy crops like {crop}")
    elif N > 60:
        insights.append(f"moderate nitrogen ({N} mg/kg) is balanced for {crop}")
    else:
        insights.append(f"low nitrogen ({N} mg/kg) — consider urea application before sowing")

    if P > 100:
        insights.append(f"phosphorus ({P} mg/kg) is rich — good for root development")
    elif P > 40:
        insights.append(f"phosphorus ({P} mg/kg) is adequate for {crop}")
    else:
        insights.append(f"phosphorus ({P} mg/kg) is low — apply DAP fertiliser")

    if K > 100:
        insights.append(f"potassium ({K} mg/kg) is high — helps disease resistance")
    else:
        insights.append(f"potassium ({K} mg/kg) is moderate — MOP can be added if needed")

    if 5.5 <= ph <= 7.0:
        insights.append(f"soil pH {ph:.1f} is ideal — nutrient absorption will be optimal")
    elif ph < 5.5:
        insights.append(f"soil pH {ph:.1f} is acidic — apply agricultural lime to correct")
    else:
        insights.append(f"soil pH {ph:.1f} is alkaline — gypsum or sulfur amendment advised")

    return (
        f"Soil analysis indicates **{crop}** is a strong match. "
        + "; ".join(insights) + "."
    )


def validate_inputs(N, P, K, temperature, humidity, ph, rainfall):
    """
    Validates all input ranges. Returns (is_valid: bool, errors: list).
    """
    errors = []
    if not (0 <= N <= 200):          errors.append("Nitrogen (N) must be 0–200 mg/kg")
    if not (0 <= P <= 200):          errors.append("Phosphorus (P) must be 0–200 mg/kg")
    if not (0 <= K <= 200):          errors.append("Potassium (K) must be 0–200 mg/kg")
    if not (0 <= temperature <= 50): errors.append("Temperature must be 0–50 °C")
    if not (0 <= humidity <= 100):   errors.append("Humidity must be 0–100%")
    if not (0 <= ph <= 14):          errors.append("Soil pH must be 0–14")
    if not (0 <= rainfall <= 4000):  errors.append("Rainfall must be 0–4000 mm")
    return (len(errors) == 0, errors)