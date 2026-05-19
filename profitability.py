"""
profitability.py
----------------
AI-based profitability scoring for crops.
"""

import numpy as np

CROP_REFERENCE = {
    "rice":        {"price": 2183,  "yield": 4.0},
    "maize":       {"price": 1962,  "yield": 5.5},
    "jute":        {"price": 4500,  "yield": 2.5},
    "cotton":      {"price": 6620,  "yield": 2.0},
    "coconut":     {"price": 3100,  "yield": 8.0},
    "papaya":      {"price": 1200,  "yield": 25.0},
    "orange":      {"price": 3200,  "yield": 10.0},
    "apple":       {"price": 8000,  "yield": 12.0},
    "muskmelon":   {"price": 1500,  "yield": 15.0},
    "watermelon":  {"price": 900,   "yield": 30.0},
    "grapes":      {"price": 5500,  "yield": 18.0},
    "mango":       {"price": 4000,  "yield": 10.0},
    "banana":      {"price": 1800,  "yield": 35.0},
    "pomegranate": {"price": 6000,  "yield": 12.0},
    "lentil":      {"price": 5500,  "yield": 1.5},
    "blackgram":   {"price": 4300,  "yield": 1.2},
    "mungbean":    {"price": 7200,  "yield": 1.0},
    "mothbeans":   {"price": 4000,  "yield": 0.9},
    "pigeonpeas":  {"price": 5200,  "yield": 1.5},
    "kidneybeans": {"price": 6500,  "yield": 1.8},
    "chickpea":    {"price": 4200,  "yield": 1.4},
    "coffee":      {"price": 17000, "yield": 1.0},
}

_ALL_PRICES = [v["price"] for v in CROP_REFERENCE.values()]
_ALL_YIELDS = [v["yield"]  for v in CROP_REFERENCE.values()]
_PRICE_MIN, _PRICE_MAX = min(_ALL_PRICES), max(_ALL_PRICES)
_YIELD_MIN, _YIELD_MAX = min(_ALL_YIELDS),  max(_ALL_YIELDS)


def _normalise(value, vmin, vmax):
    if vmax == vmin:
        return 0.5
    return (value - vmin) / (vmax - vmin)


def _rainfall_suitability(crop, rainfall):
    RAINFALL_RANGE = {
        "rice":        (150, 300), "maize":      (60,  110), "jute":        (150, 250),
        "cotton":      (50,  110), "coconut":    (150, 250), "papaya":      (100, 150),
        "orange":      (75,  150), "apple":      (100, 200), "muskmelon":   (40,  80),
        "watermelon":  (40,  80),  "grapes":     (50,  100), "mango":       (75,  150),
        "banana":      (100, 200), "pomegranate":(50,  75),  "lentil":      (30,  70),
        "blackgram":   (60,  75),  "mungbean":   (60,  75),  "mothbeans":   (40,  65),
        "pigeonpeas":  (60,  100), "kidneybeans":(70,  110), "chickpea":    (30,  65),
        "coffee":      (150, 250),
    }
    rng = RAINFALL_RANGE.get(crop, (50, 200))
    lo, hi = rng
    if lo <= rainfall <= hi:
        return 1.0
    elif rainfall < lo:
        return max(0.0, 1.0 - (lo - rainfall) / lo)
    else:
        return max(0.0, 1.0 - (rainfall - hi) / hi)


def _temperature_suitability(crop, temperature):
    TEMP_RANGE = {
        "rice":        (22, 32), "maize":      (18, 30), "jute":        (25, 35),
        "cotton":      (21, 35), "coconut":    (25, 35), "papaya":      (22, 30),
        "orange":      (15, 30), "apple":      (10, 25), "muskmelon":   (25, 35),
        "watermelon":  (25, 35), "grapes":     (15, 30), "mango":       (24, 35),
        "banana":      (20, 35), "pomegranate":(18, 35), "lentil":      (15, 25),
        "blackgram":   (25, 35), "mungbean":   (25, 35), "mothbeans":   (25, 35),
        "pigeonpeas":  (18, 30), "kidneybeans":(16, 24), "chickpea":    (10, 25),
        "coffee":      (15, 28),
    }
    rng = TEMP_RANGE.get(crop, (15, 35))
    lo, hi = rng
    if lo <= temperature <= hi:
        return 1.0
    elif temperature < lo:
        return max(0.0, 1.0 - (lo - temperature) / 10)
    else:
        return max(0.0, 1.0 - (temperature - hi) / 10)


def compute_profitability(top3_crops, temperature, rainfall):
    records = []
    for crop, conf_pct in top3_crops:
        crop_lower  = crop.lower()
        ref         = CROP_REFERENCE.get(crop_lower, {"price": 3000, "yield": 3.0})

        conf_score  = conf_pct / 100.0
        price_score = _normalise(ref["price"], _PRICE_MIN, _PRICE_MAX)
        yield_score = _normalise(ref["yield"],  _YIELD_MIN,  _YIELD_MAX)
        rain_score  = _rainfall_suitability(crop_lower, rainfall)
        temp_score  = _temperature_suitability(crop_lower, temperature)

        score = (
            0.35 * conf_score
            + 0.30 * price_score
            + 0.15 * yield_score
            + 0.12 * rain_score
            + 0.08 * temp_score
        )

        records.append({
            "Crop":               crop,
            "Confidence (%)":     conf_pct,
            "Market Price Score": round(price_score * 100, 1),
            "Yield Score":        round(yield_score  * 100, 1),
            "Rainfall Fit (%)":   round(rain_score   * 100, 1),
            "Temp Fit (%)":       round(temp_score   * 100, 1),
            "Profitability Score":round(score * 100, 2),
        })

    records.sort(key=lambda x: x["Profitability Score"], reverse=True)
    return records


def get_all_crops_profitability(model, scaler, le, N, P, K, temperature, humidity, ph, rainfall):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    scaled   = scaler.transform(features)
    proba    = model.predict_proba(scaled)[0]
    classes  = le.classes_

    all_scores = []
    for idx, crop in enumerate(classes):
        conf_pct   = round(proba[idx] * 100, 2)
        crop_lower = crop.lower()
        ref        = CROP_REFERENCE.get(crop_lower, {"price": 3000, "yield": 3.0})

        conf_score  = proba[idx]
        price_score = _normalise(ref["price"], _PRICE_MIN, _PRICE_MAX)
        yield_score = _normalise(ref["yield"],  _YIELD_MIN,  _YIELD_MAX)
        rain_score  = _rainfall_suitability(crop_lower, rainfall)
        temp_score  = _temperature_suitability(crop_lower, temperature)

        score = (
            0.35 * conf_score
            + 0.30 * price_score
            + 0.15 * yield_score
            + 0.12 * rain_score
            + 0.08 * temp_score
        )

        all_scores.append({
            "Crop":               crop,
            "Confidence (%)":     conf_pct,
            "Market Price Score": round(price_score * 100, 1),
            "Yield Score":        round(yield_score  * 100, 1),
            "Rainfall Fit (%)":   round(rain_score   * 100, 1),
            "Temp Fit (%)":       round(temp_score   * 100, 1),
            "Profitability Score":round(score * 100, 2),
        })

    all_scores.sort(key=lambda x: x["Profitability Score"], reverse=True)
    return all_scores