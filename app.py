"""
IR Prediction Backend — Flask API
Loads your actual trained models:
  - models/xgb_model.pkl   (XGBoost)
  - models/dl_model.h5     (Keras/TF Deep Learning)
  - models/scaler.pkl      (StandardScaler)
 
Feature order (16 features, matches your NHANES training pipeline):
  0  age
  1  sex           (1=male, 0=female)
  2  waist_cm
  3  weight_kg
  4  bmi
  5  height_cm
  6  diet_score    (1=very poor → 5=healthy)
  7  fastfood_freq (1=rarely → 5=often)
  8  postmeal_sleep(1=never → 5=always)
  9  fatigue       (1=rarely → 5=frequently)
  10 smoking       (1=never, 2=former, 3=current)
  11 alcohol       (1=none, 2=1-7, 3=8-14, 4=15+)
  12 fatty_liver   (1=no, 2=yes)
  13 stress        (1=low → 5=high)
  14 age2          (age repeated — matches training)
  15 exercise      (1=sedentary, 3=light, 5=active)
"""
 
from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")
 
app = Flask(__name__)
 
# ── Load models once at startup ─────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
 
print("Loading models...")
 
scaler = joblib.load(os.path.join(MODELS, "scaler.pkl"))
print("  ✓ scaler.pkl loaded")
 
xgb_model = joblib.load(os.path.join(MODELS, "xgb_model.pkl"))
print("  ✓ xgb_model.pkl loaded")
 
try:
    from tensorflow.keras.models import load_model
    dl_model = load_model(os.path.join(MODELS, "dl_model.h5"))
    DL_AVAILABLE = True
    print("  ✓ dl_model.h5 loaded")
except Exception as e:
    DL_AVAILABLE = False
    print(f"  ⚠ dl_model.h5 could not load: {e}")
    print("    Predictions will use XGBoost only.")
 
print("Models ready.\n")
 
# ── Helper: build feature vector ─────────────────────────────────────────────
def build_features(data):
    """
    Accepts the JSON payload from the frontend and returns
    a (1, 16) numpy array ready for scaler.transform().
    """
    age     = float(data["age"])
    sex     = float(data["sex"])          # 1=male, 0=female
    waist   = float(data["waist"])
    weight  = float(data["weight"])
    height  = float(data["height"])
    bmi     = weight / ((height / 100) ** 2)
    diet    = float(data["diet"])
    ff      = float(data["fastfood"])
    pm      = float(data["postmeal"])
    fat     = float(data["fatigue"])
    smoke   = float(data["smoking"])
    alc     = float(data["alcohol"])
    fl      = float(data["fattyliver"])
    stress  = float(data["stress"])
    ex      = float(data["exercise"])
 
    raw = np.array([[
        age, sex, waist, weight, bmi, height,
        diet, ff, pm, fat,
        smoke, alc, fl, stress,
        age,   # feature 14 = age repeated (matches training)
        ex
    ]], dtype=np.float64)
 
    return raw, bmi
 
 
# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")
 
 
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
 
        # Validate required fields
        required = ["age","sex","waist","weight","height",
                    "diet","fastfood","postmeal","fatigue",
                    "smoking","alcohol","fattyliver","stress","exercise"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400
 
        raw, bmi = build_features(data)
 
        # Scale using your actual scaler
        X = scaler.transform(raw)
 
        # ── XGBoost prediction ────────────────────────────────────────────
        xgb_prob = float(xgb_model.predict_proba(X)[0][1])
 
        # ── DL prediction (if available) ──────────────────────────────────
        if DL_AVAILABLE:
            dl_raw = dl_model.predict(X, verbose=0)
            # Handle both sigmoid output (1,1) and softmax (1,2)
            if dl_raw.shape[-1] == 1:
                dl_prob = float(dl_raw[0][0])
            else:
                dl_prob = float(dl_raw[0][1])
 
            # Ensemble: 60% XGBoost + 40% DL
            final_prob = 0.60 * xgb_prob + 0.40 * dl_prob
            model_used = "XGBoost + Deep Learning ensemble"
        else:
            dl_prob = None
            final_prob = xgb_prob
            model_used = "XGBoost"
 
        final_prob = float(np.clip(final_prob, 0.03, 0.97))
 
        return jsonify({
            "probability":  round(final_prob, 4),
            "percent":      round(final_prob * 100, 1),
            "risk":         "high" if final_prob >= 0.65 else "moderate" if final_prob >= 0.35 else "low",
            "xgb_prob":     round(xgb_prob, 4),
            "dl_prob":      round(dl_prob, 4) if dl_prob is not None else None,
            "bmi_calc":     round(bmi, 1),
            "model_used":   model_used,
        })
 
    except Exception as e:
        return jsonify({"error": str(e)}), 500
 
 
@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "xgb_loaded":   True,
        "dl_loaded":    DL_AVAILABLE,
        "scaler_loaded":True,
        "features":     int(scaler.n_features_in_),
    })
 
 
# ── Run ───────────────────────────────────────────────────────────────────────
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
