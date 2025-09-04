import json
import os
from pathlib import Path
import numpy as np
import joblib
import pandas as pd
import streamlit as st
import requests
import pickle
import firebase_admin
from collections import defaultdict

from firebase_admin import credentials, initialize_app, db
# from backend.utils import fertilizer_advice, irrigation_advice, top_k_preds

st.set_page_config(page_title="AI Crop Recommender", layout="wide")

# -----------------------------
# Paths & Globals
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIREBASE = ROOT / "firebase"

# Fallback single-model feature order (if needed)
FEATURES_PATH = MODELS_DIR / "feature_columns.json"
FEATURES = None
if FEATURES_PATH.exists():
    FEATURES = json.load(open(FEATURES_PATH))

# -----------------------------
# Crop Reasons (22 crops)
# -----------------------------
CROP_REASONS = {
    "rice": [
        "Grows well in warm and humid areas with plenty of rainfall or irrigation.",
        "Prefers slightly acidic to neutral soil (pH ~5.5–7).",
        "Thrives in temperatures around 20–35°C."
    ],
    "maize": [
        "Performs best in fertile, well-drained soils.",
        "Needs warm temperatures and moderate rainfall.",
        "Benefits from good nitrogen availability."
    ],
    "chickpea": [
        "Suited to dry, cool seasons with low to moderate rainfall.",
        "Prefers well-drained loamy or sandy soils.",
        "Tolerates drier conditions and needs less irrigation."
    ],
    "kidneybeans": [
        "Grows in fertile, well-drained soil with organic matter.",
        "Prefers mild climate and moderate rainfall.",
        "Sensitive to waterlogging; good drainage helps."
    ],
    "pigeonpeas": [
        "Adapted to warm climates and longer seasons.",
        "Drought-tolerant; manages in moderate rainfall.",
        "Can grow in relatively poor soils."
    ],
    "mothbeans": [
        "Drought-resistant, ideal for arid and hot regions.",
        "Prefers sandy to loamy soils with good drainage.",
        "Short duration crop suitable for low rainfall."
    ],
    "mungbean": [
        "Grows well in warm climates with moderate rainfall.",
        "Prefers sandy loam with good drainage.",
        "Short duration and fits well between seasons."
    ],
    "blackgram": [
        "Best in warm, humid climates with moderate rainfall.",
        "Prefers loamy soils with some moisture retention.",
        "Tolerates a range of soils if drainage is adequate."
    ],
    "lentil": [
        "Thrives in cool, dry climates with low to moderate rainfall.",
        "Prefers well-drained loamy soils.",
        "Tolerates slightly alkaline soils."
    ],
    "pomegranate": [
        "Well-suited to semi-arid regions with low humidity.",
        "Prefers well-drained sandy or loamy soils.",
        "Handles heat and dry spells; too much water can harm."
    ],
    "banana": [
        "Tropical crop needing warm temperatures and high humidity.",
        "Requires deep, fertile, well-drained soil plus steady water.",
        "Sensitive to strong winds and waterlogging."
    ],
    "mango": [
        "Suited to tropical/subtropical climates with warm temps.",
        "Needs well-drained soil; tolerates some dry spells.",
        "Dry periods aid flowering and fruit quality."
    ],
    "grapes": [
        "Prefer warm, dry climates with ample sunshine.",
        "Grow best in well-drained sandy/loamy soils.",
        "Excess humidity/rain can reduce fruit quality."
    ],
    "watermelon": [
        "Loves heat and full sun with sandy loam soils.",
        "Needs moderate water and good drainage.",
        "Warm conditions promote sweetness and yield."
    ],
    "muskmelon": [
        "Thrives in hot, relatively dry conditions.",
        "Prefers well-drained sandy soils with low humidity.",
        "Moderate irrigation improves fruit set and sweetness."
    ],
    "apple": [
        "Requires cool climates and winter chill for fruiting.",
        "Prefers well-drained loamy soil.",
        "Moderate rainfall and cool temps help quality."
    ],
    "orange": [
        "Best in warm subtropical climates.",
        "Needs fertile, well-drained soil and sunlight.",
        "Moderate, well-distributed rainfall aids sweetness."
    ],
    "papaya": [
        "Grows in tropical/subtropical climates with warmth year-round.",
        "Needs fertile, well-drained soil with organic matter.",
        "Regular irrigation without waterlogging is key."
    ],
    "coconut": [
        "Ideal for coastal tropical zones with high humidity.",
        "Prefers sandy/loamy, well-drained soils.",
        "High rainfall or assured irrigation supports yield."
    ],
    "cotton": [
        "Hot climate crop needing long sunny days.",
        "Deep, well-drained black soils or sandy loams are ideal.",
        "Moderate rainfall; too much water harms fiber quality."
    ],
    "jute": [
        "Thrives in hot, humid climates with heavy rainfall.",
        "Prefers fertile alluvial soils with good water retention.",
        "Well suited to river basin regions."
    ],
    "coffee": [
        "Best in tropical highlands with mild temperatures (15–25°C).",
        "Needs fertile, well-drained soils and partial shade.",
        "Steady, moderate rainfall supports growth and bean quality."
    ]
}

# -----------------------------
# Soil type ➜ Approx NPK (no sensor)
# -----------------------------
SOIL_NPK_MAP = {
    "Sandy":     {"N": 40, "P": 30, "K": 150},
    "Loamy":     {"N": 60, "P": 50, "K": 200},
    "Clayey":    {"N": 50, "P": 40, "K": 180},
    "Black":     {"N": 70, "P": 60, "K": 250},
    "Red":       {"N": 45, "P": 35, "K": 170},
    "Laterite":  {"N": 35, "P": 25, "K": 160},
    "Alluvial":  {"N": 65, "P": 55, "K": 220},
}

# -----------------------------
# Firebase init (Admin SDK)
# -----------------------------
if not len(firebase_admin._apps):
    cred = credentials.Certificate(str(FIREBASE / "serviceAccountKey.json"))
    initialize_app(cred, {
        'databaseURL': os.environ.get('FIREBASE_DATABASE_URL', 'https://soil-recommendation-default-rtdb.asia-southeast1.firebasedatabase.app/')
    })

# -----------------------------
# Load multiple models if present, else fallback
# Each pkl should contain: (model, scaler_or_None, label_encoder)
# -----------------------------
def load_models():
    models = {}
    names = ["RandomForest", "XGBoost", "SVM", "MLP"]
    for name in names:
        p = MODELS_DIR / f"{name}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                models[name] = pickle.load(f)
    # Fallback to single-model file if ensemble absent
    if not models:
        single = MODELS_DIR / "crop_model.pkl"
        if single.exists():
            try:
                m = joblib.load(single)
                # allow (model-only) or (model, scaler, le)
                if isinstance(m, tuple) and len(m) == 3:
                    models["SingleModel"] = m
                else:
                    # no scaler/le — we will handle label names from prediction output
                    models["SingleModel"] = (m, None, None)
            except Exception:
                pass
    return models

MODELS = load_models()
if not MODELS:
    st.error("No models found. Place RandomForest.pkl/XGBoost.pkl/SVM.pkl/MLP.pkl in models/ (saved as (model, scaler_or_None, label_encoder)), or provide crop_model.pkl.")
    st.stop()

# -----------------------------
# Weather helpers (OpenWeather)
# -----------------------------
OWM_KEY = os.environ.get('OPENWEATHER_API_KEY', '0f221cd0b774a6aa4684f8bb2138c126')

def geocode_city(city_name: str):
    try:
        url = f'https://api.openweathermap.org/geo/1.0/direct?q={city_name}&limit=1&appid={OWM_KEY}'
        r = requests.get(url, timeout=10); r.raise_for_status()
        data = r.json()
        if data:
            return float(data[0]['lat']), float(data[0]['lon'])
    except Exception as e:
        st.warning('Geocoding failed: ' + str(e))
    return None, None

# -----------------------------
# Rainfall: Historical (Open-Meteo ERA5)
# -----------------------------
import datetime as dt
import requests
import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data(ttl=6*3600)  # cache for 6 hours
def rainfall_feature_historic(lat: float, lon: float, 
                              mode: str = "last_90d", 
                              season: str = "kharif"):
    today = dt.date.today()
    last_available = today - dt.timedelta(days=5)  # Open-Meteo lags by a few days

    if mode.startswith("last_"):
        days = int(mode.split("_")[1].replace("d", ""))
        start = today - dt.timedelta(days=days)
        end = last_available
    else:
        year = today.year
        if season.lower() == "kharif":
            start, end = dt.date(year, 6, 1), dt.date(year, 9, 30)
            if today < start:  # before June, so use last year's Kharif
                start, end = dt.date(year-1, 6, 1), dt.date(year-1, 9, 30)

        elif season.lower() == "rabi":
            # Current year and last year overlap
            if today.month in (1, 2, 3):  # ongoing Rabi
                start, end = dt.date(year-1, 11, 1), dt.date(year, 3, 31)
            elif today.month >= 11:  # Rabi starting this year
                start, end = dt.date(year, 11, 1), dt.date(year+1, 3, 31)
            else:  # before Nov → use last year's Rabi
                start, end = dt.date(year-1, 11, 1), dt.date(year, 3, 31)

        else:  # Zaid
            start, end = dt.date(year, 4, 1), dt.date(year, 6, 15)
            if today < start:
                start, end = dt.date(year-1, 4, 1), dt.date(year-1, 6, 15)

        # ✅ clamp end date
        if end > last_available:
            end = last_available
        if start > end:
            start = end

    url = (
        "https://archive-api.open-meteo.com/v1/era5"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start.isoformat()}&end_date={end.isoformat()}"
        "&daily=precipitation_sum&timezone=auto"
    )

    try:
        r = requests.get(url, timeout=12); r.raise_for_status()
        d = r.json().get("daily", {})
        dates, prcp = d.get("time", []), d.get("precipitation_sum", [])
        if not dates or not prcp:
            return None, None
        df = pd.DataFrame({"date": pd.to_datetime(dates), "rain_mm": prcp}).set_index("date")
        total_mm = float(np.nansum(df["rain_mm"].values))
        return round(total_mm, 2), df
    except Exception as e:
        st.warning(f"Rainfall fetch failed: {e}")
        return None, None


# -----------------------------
# Sidebar: Device & Location
# -----------------------------
st.sidebar.header("Device")
DEVICE_ID = st.sidebar.text_input("ESP8266 Chip ID", value=os.environ.get('DEVICE_ID', '5550064'))
REF_PATH = f"/devices/{DEVICE_ID}/readings"

# -----------------------------
# Sidebar: Location + Rainfall
# -----------------------------
st.sidebar.header("Location (for rainfall)")
use_city = st.sidebar.checkbox("Use city name", value=True)
if use_city:
    city = st.sidebar.text_input("City (e.g., Hubli, IN)", value="Hubli,IN")
    lat_res, lon_res = geocode_city(city)
else:
    lat_res = st.sidebar.number_input("Latitude", value=19.0760, format="%.6f")
    lon_res = st.sidebar.number_input("Longitude", value=72.8777, format="%.6f")

rainfall_manual = st.sidebar.number_input("Rainfall (mm) - manual fallback", value=150.0)

# Rainfall source selection
st.sidebar.header("Rainfall Source")
hist_mode = st.sidebar.selectbox("Aggregation window", ["last_30d", "last_60d", "last_90d", "season"], index=2)
season_choice = "kharif"
if hist_mode == "season":
    season_choice = st.sidebar.selectbox("Season (India)", ["kharif", "rabi", "zaid"], index=0)

# NPK source selection (no NPK sensor)
st.sidebar.header("NPK Source")
use_soil_type = st.sidebar.checkbox("Use Soil Type → NPK (recommended)", value=True)
soil_type = None
if use_soil_type:
    soil_type = st.sidebar.selectbox("Soil Type", list(SOIL_NPK_MAP.keys()), index=1)  # Loamy default
else:
    st.sidebar.caption("Enter manual NPK values:")
    N_manual = st.sidebar.number_input("N (Nitrogen)", value=60.0)
    P_manual = st.sidebar.number_input("P (Phosphorus)", value=50.0)
    K_manual = st.sidebar.number_input("K (Potassium)", value=200.0)

# pH manual (from sensor or lab report; we take from Firebase if present)
ph_manual = st.sidebar.number_input("pH (fallback)", value=6.5)

# -----------------------------
# Layout
# -----------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.title("🌾 AI Crop Recommendation Dashboard")

    # Fetch latest readings
    ref = db.reference(REF_PATH)
    snapshot = ref.order_by_key().limit_to_last(200).get() or {}

    if snapshot:
        df = pd.DataFrame(snapshot).T
        # attempt to convert index keys to datetime
        try:
            df.index = pd.to_datetime(df.index.astype(int), unit='ms')
        except Exception:
            df.index = pd.to_datetime(df.index, unit='s', errors='coerce')
        df.sort_index(inplace=True)

        st.subheader("Live Sensors")
        latest = df.iloc[-1].to_dict()
        st.write({
            k: float(latest[k]) if k in latest and isinstance(latest[k], (int, float)) else latest.get(k)
            for k in ["temperature", "humidity", "soil_moisture", "ph", "N", "P", "K"]
        })

        st.subheader("Trends")

        if not df.empty:
            chart_cols = [c for c in ["soil_moisture", "temperature", "humidity"] if c in df.columns]

            if chart_cols:
                # Convert to numeric just in case Firebase sends strings
                df[chart_cols] = df[chart_cols].apply(pd.to_numeric, errors="coerce")

                # If timestamp column exists, set it as index
                if "timestamp" in df.columns:
                    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
                    df = df.set_index("timestamp")

                st.line_chart(df[chart_cols])
            else:
                st.info("No trend data available.")
        else:
            st.warning("No data found in Firebase.")

    else:
        st.info("No device data yet; using manual/estimated inputs.")
        latest = {}

    # Rainfall
    rainfall = rainfall_manual
    rain_df = None
    if lat_res is not None and lon_res is not None:
        rainfall_hist, rain_df = rainfall_feature_historic(float(lat_res), float(lon_res),
                                                        mode=hist_mode, season=season_choice)
        if rainfall_hist is not None:
            rainfall = rainfall_hist

    # Display location + rainfall
    st.write(f"**Location:** {lat_res}, {lon_res}  **Rainfall (mm):** {rainfall} (source: {hist_mode})")

    # Optional rainfall trend chart
    if rain_df is not None and not rain_df.empty:
        st.line_chart(rain_df["rain_mm"])


    # Build features (NPK from soil type or manual; override if Firebase has valid values)
    if use_soil_type:
        npk = SOIL_NPK_MAP[soil_type]
        N = float(latest.get('N', npk["N"])) if latest.get('N', -1) >= 0 else npk["N"]
        P = float(latest.get('P', npk["P"])) if latest.get('P', -1) >= 0 else npk["P"]
        K = float(latest.get('K', npk["K"])) if latest.get('K', -1) >= 0 else npk["K"]
    else:
        N = float(latest.get('N', N_manual)) if latest.get('N', -1) >= 0 else N_manual
        P = float(latest.get('P', P_manual)) if latest.get('P', -1) >= 0 else P_manual
        K = float(latest.get('K', K_manual)) if latest.get('K', -1) >= 0 else K_manual

    temperature = float(latest.get('temperature', 25.0))
    humidity = float(latest.get('humidity', 60.0))
    ph_val = float(latest.get('ph', ph_manual))

    # Display location + rainfall
    st.write(f"**Location:** {lat_res}, {lon_res}  **Rainfall (mm):** {rainfall}")

    # Feature order
    feature_names = FEATURES if FEATURES else ["N","P","K","temperature","humidity","ph","rainfall"]
    feature_row = [N, P, K, temperature, humidity, ph_val, rainfall]
    X = np.array([[feature_row[feature_names.index(c)] for c in feature_names]])

    # -----------------------------
    # Predict with all models
    # -----------------------------
    per_model_pred = {}
    per_model_prob_for_pred = {}
    # Build a common set of class names based on the first model with a label encoder
    ref_classes = None

    for name, obj in MODELS.items():
        model, scaler, le = obj if isinstance(obj, tuple) and len(obj) == 3 else (obj, None, None)
        X_proc = scaler.transform(X) if scaler is not None else X

        # Predict probabilities if available; else make a pseudo-probability
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_proc)[0]
            # handle label encoder classes
            if le is not None:
                classes = list(le.classes_)
            elif hasattr(model, "classes_"):
                classes = list(model.classes_)
            else:
                classes = []
            pred_idx = int(np.argmax(proba))
            pred_label = classes[pred_idx] if classes else str(model.predict(X_proc)[0])
        else:
            pred_label = str(model.predict(X_proc)[0])
            classes = [pred_label]
            proba = np.array([1.0])

        per_model_pred[name] = (pred_label, classes, proba)
        if ref_classes is None and classes:
            ref_classes = classes

    # If we never found a ref class order, build from all seen labels
    if ref_classes is None:
        ref_set = set()
        for _, (pred_label, classes, _) in per_model_pred.items():
            if classes:
                ref_set.update(classes)
            else:
                ref_set.add(pred_label)
        ref_classes = sorted(ref_set)

    # -----------------------------
    # Ensemble: average probabilities (align by class name)
    # -----------------------------
    agg_probs = np.zeros(len(ref_classes), dtype=float)
    count_models_with_probs = 0

    for name, (pred_label, classes, proba) in per_model_pred.items():
        if classes and len(proba) == len(classes):
            # map to ref order
            vec = np.zeros(len(ref_classes), dtype=float)
            idx_map = {c: i for i, c in enumerate(ref_classes)}
            for i, c in enumerate(classes):
                if c in idx_map:
                    vec[idx_map[c]] = float(proba[i])
            agg_probs += vec
            count_models_with_probs += 1
        else:
            # no proba; treat as 1.0 on predicted label
            idx = ref_classes.index(pred_label) if pred_label in ref_classes else None
            if idx is not None:
                onehot = np.zeros(len(ref_classes), dtype=float)
                onehot[idx] = 1.0
                agg_probs += onehot
                count_models_with_probs += 1

    if count_models_with_probs > 0:
        ensemble_probs = agg_probs / count_models_with_probs
    else:
        ensemble_probs = agg_probs

    ens_idx = int(np.argmax(ensemble_probs))
    ensemble_crop = ref_classes[ens_idx]

    # -----------------------------
    # UI: Per-model confidence & Ensemble results
    # -----------------------------
    st.subheader("📊 Model Confidences")
    conf_rows = []
    for name, (pred_label, classes, proba) in per_model_pred.items():
        if classes and len(proba) == len(classes) and ensemble_crop in classes:
            conf = float(proba[classes.index(ensemble_crop)])
        else:
            conf = 1.0 if pred_label == ensemble_crop else 0.0
        conf_rows.append({"Model": name, "Confidence in chosen crop": conf})
    conf_df = pd.DataFrame(conf_rows).set_index("Model")
    st.bar_chart(conf_df)

    # Ensemble recommendation
    st.success(f"✅ Recommended crop (ensemble): **{ensemble_crop}**")

    # Top-5 from ensemble
    top_order = np.argsort(ensemble_probs)[::-1][:5]
    top5 = [(ref_classes[i], float(ensemble_probs[i])) for i in top_order]
    st.write("Top-5 crops (ensemble):")
    st.table(pd.DataFrame(top5, columns=["Crop", "Probability"]))

    # Reasons for the chosen crop
    st.markdown("### 🌿 Why this crop?")
    reasons = CROP_REASONS.get(ensemble_crop, [])
    if reasons:
        for r in reasons:
            st.write(f"- {r}")
    else:
        st.write("- Reasoning not available yet for this crop.")

# with col2:
#     st.subheader("Advice")
#     sm = float(latest.get('soil_moisture', 0)) if latest else 0
#     st.write("**Irrigation:**", irrigation_advice(sm))

#     # Use the actual values fed to the model for nutrient advice
#     N_val, P_val, K_val = float(N), float(P), float(K)
#     adv = fertilizer_advice(ensemble_crop, N_val, P_val, K_val)
#     for a in adv:
#         st.write("• ", a)

st.caption("Prototype: For field use, calibrate sensors, validate locally, and tune thresholds/models.")
