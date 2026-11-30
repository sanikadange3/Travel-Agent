# TravelAI Production Models: Directory & Integration Guide

This directory (`travelai_ml/production_models/`) contains **only the best production-ready models** promoted across all evaluation gates, along with their metadata and easy-to-use Python client.

---

## 1. Production Model Locations

| Model | Subfolder | Model Artifact Path | Type / Algorithm |
| :--- | :--- | :--- | :--- |
| **Crowd Model** | `crowd/` | `travelai_ml/production_models/crowd/model.joblib` | HistGradientBoosting + LightGBM Regressor |
| **Delay Model** | `delay/` | `travelai_ml/production_models/delay/model.joblib` | XGBoost + LightGBM Quantile (p50, p90) |
| **Road ETA Model** | `eta/` | `travelai_ml/production_models/eta/model.joblib` | HistGradientBoosting + LightGBM Quantile |
| **Safety Model** | `safety/` | `travelai_ml/production_models/safety/model.joblib` | HistGradientBoosting Monotonic Regressor |
| **Last-Mile Model** | `lastmile/` | `travelai_ml/production_models/lastmile/model.joblib` | RandomForest + LightGBM Quantile |
| **Ranker Model** | `ranker/` | `travelai_ml/production_models/ranker/metadata.json` | Multi-Attribute Commuter Utility Formula |
| **Fare Calculator** | `fare/` | `travelai_ml/production_models/fare/metadata.json` | Deterministic Bus/Metro/Train/Auto/Cab Formula |
| **Multilingual Adapters**| `pretrained/`| `travelai_ml/production_models/pretrained/metadata.json`| Whisper (ASR), IndicTrans2, FastPitch (TTS), LLM |

---

## 2. How to Integrate (Two Methods)

### Method A: Direct Python Import (Zero Network Overhead)
You can directly import `TravelAIClient` in your agent code or backend service:

```python
from travelai_ml.production_models.client import TravelAIClient

client = TravelAIClient()

# 1. Predict Public Transit Crowd
crowd = client.predict_crowd(
    city="pune",
    route_id="PUN:12",
    departure_time="2026-11-20T08:30:00+05:30"
)
# Returns: {'crowd_level': 'Low', 'load_pct': 39.4, 'seat_chance': 0.89, 'confidence': 0.98}

# 2. Predict Transit Delay
delay = client.predict_delay(
    city="pune",
    mode="bus",
    route_id="PUN:12",
    from_stop_id="PUN:S1",
    to_stop_id="PUN:S2",
    scheduled_travel_min=25.0
)
# Returns: {'delay_p50_min': 3.36, 'delay_p90_min': 6.20, 'p_on_time': 0.63}

# 3. Correct Raw Road API ETA
road_eta = client.predict_road_eta(
    city="pune",
    vehicle="auto",
    origin=(18.5204, 73.8567),
    destination=(18.5500, 73.8900),
    distance_km=6.5,
    api_eta_min=18.0
)
# Returns: {'eta_p50_min': 19.63, 'eta_p90_min': 24.54}

# 4. Predict Pedestrian Safety Score
safety = client.predict_safety(
    city="pune",
    lat=18.5286,
    lon=73.8745,
    time="2026-11-20T21:30:00+05:30"
)
# Returns: {'safety_score': 0.84, 'factors': {'lighting': 0.20, 'activity': 1.00, 'police_distance': 0.84}}

# 5. Predict Auto/Cab Wait Time & Availability
lastmile = client.predict_lastmile(
    city="mumbai",
    lat=19.1197,
    lon=72.8468,
    mode="auto"
)
# Returns: {'wait_p50_min': 6.29, 'wait_p90_min': 12.50, 'availability_prob': 0.96}

# 6. Calculate Dynamic Transit Fare
fare = client.calculate_fare(
    city="pune",
    mode="bus",
    distance_km=6.0
)
# Returns: {'fare_inr': 15.0, 'breakdown': {'base': 5.0, 'distance': 10.0, 'night_surcharge': 0.0}}

# 7. Rank Multiple Travel Journey Options
ranked = client.rank_journeys(candidates=[
    {"journey_id": "J1", "time_min": 25, "cost_inr": 20, "crowd_score": 0.3, "safety_score": 0.9, "walk_m": 150, "p_on_time": 0.95},
    {"journey_id": "J2", "time_min": 18, "cost_inr": 90, "crowd_score": 0.1, "safety_score": 0.8, "walk_m": 400, "p_on_time": 0.85}
])
# Returns: {'ranked_list': [{'journey_id': 'J1', 'personal_score': 74.5}, ...]}

# 8. Natural Language Travel Intent Extraction (English / Marathi / Hindi)
parsed = client.extract_intent("Cheapest way from Hinjewadi to Swargate before 9 am")
# Returns: {'intent': 'plan_journey', 'entities': {'origin': 'Hinjewadi', 'destination': 'Swargate', 'deadline': '09:00'}}

# 9. Multilingual Translation (IndicTrans2)
trans = client.translate("Hello, how are you?", source_lang="en", target_lang="mr")
```

---

### Method B: REST API via HTTP
If your agents or frontend call the models over HTTP, start the FastAPI serving app:

```bash
uvicorn travelai_ml.serving.app:app --host 0.0.0.0 --port 8000
```

And send `POST` requests to:
- `http://localhost:8000/predict/crowd`
- `http://localhost:8000/predict/delay`
- `http://localhost:8000/predict/eta`
- `http://localhost:8000/predict/safety`
- `http://localhost:8000/predict/lastmile`
- `http://localhost:8000/predict/rank`
- `http://localhost:8000/predict/fare`
- `http://localhost:8000/asr`
- `http://localhost:8000/translate`
- `http://localhost:8000/tts`
- `http://localhost:8000/llm/extract`
