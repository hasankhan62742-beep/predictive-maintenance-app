from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import json
import os
import numpy as np

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rul_xgb_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_cols.pkl")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# ---- App setup ----
app = FastAPI(title="Turbofan Engine RUL Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load model + feature list ----
model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURES_PATH)

# ---- Friendly labels + realistic min/max for sliders ----
SENSOR_INFO = {
    "setting_1": {"label": "Altitude Setting", "min": -0.01, "max": 0.01, "mean": 0.0},
    "setting_2": {"label": "Mach Setting", "min": -0.001, "max": 0.001, "mean": 0.0},
    "setting_3": {"label": "Throttle Resolver Angle", "min": 100.0, "max": 100.0, "mean": 100.0},
    "s_2": {"label": "LPC Outlet Temp (T24)", "min": 640.0, "max": 645.0, "mean": 642.0},
    "s_3": {"label": "HPC Outlet Temp (T30)", "min": 1570.0, "max": 1620.0, "mean": 1590.0},
    "s_4": {"label": "LPT Outlet Temp (T50)", "min": 1380.0, "max": 1430.0, "mean": 1400.0},
    "s_6": {"label": "Bypass Duct Pressure (P15)", "min": 21.0, "max": 21.7, "mean": 21.6},
    "s_7": {"label": "HPC Outlet Pressure (P30)", "min": 549.0, "max": 556.0, "mean": 553.0},
    "s_8": {"label": "Physical Fan Speed (Nf)", "min": 2385.0, "max": 2390.0, "mean": 2388.0},
    "s_9": {"label": "Physical Core Speed (Nc)", "min": 9020.0, "max": 9245.0, "mean": 9060.0},
    "s_11": {"label": "Static Pressure HPC Outlet (Ps30)", "min": 46.0, "max": 48.5, "mean": 47.5},
    "s_12": {"label": "Fuel Flow Ratio (phi)", "min": 518.0, "max": 523.0, "mean": 521.0},
    "s_13": {"label": "Corrected Fan Speed (NRf)", "min": 2387.0, "max": 2391.0, "mean": 2388.0},
    "s_14": {"label": "Corrected Core Speed (NRc)", "min": 8100.0, "max": 8300.0, "mean": 8140.0},
    "s_15": {"label": "Bypass Ratio (BPR)", "min": 8.3, "max": 8.6, "mean": 8.44},
    "s_17": {"label": "Bleed Enthalpy", "min": 390.0, "max": 400.0, "mean": 393.0},
    "s_20": {"label": "HPT Coolant Bleed", "min": 38.0, "max": 39.5, "mean": 38.8},
    "s_21": {"label": "LPT Coolant Bleed", "min": 22.9, "max": 23.8, "mean": 23.3},
}


class SensorInput(BaseModel):
    values: dict


def health_status(rul: float):
    if rul > 60:
        return {"label": "Safe", "level": "safe"}
    elif rul > 30:
        return {"label": "Warning", "level": "warning"}
    else:
        return {"label": "Critical", "level": "critical"}


@app.get("/api/schema")
def get_schema():
    """List of features in order, with labels + slider ranges."""
    fields = []
    for col in feature_cols:
        info = SENSOR_INFO.get(col, {"label": col, "min": 0, "max": 1, "mean": 0.5})
        fields.append({
            "key": col,
            "label": info["label"],
            "min": info["min"],
            "max": info["max"],
            "mean": info["mean"],
        })
    return {"fields": fields}


@app.post("/api/predict")
def predict(payload: SensorInput):
    try:
        row = [float(payload.values[c]) for c in feature_cols]
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing sensor value: {e}")

    X = np.array(row).reshape(1, -1)
    rul = float(model.predict(X)[0])
    rul = max(0.0, rul)

    return {
        "rul": round(rul, 1),
        "rul_capped_max": 125,
        "status": health_status(rul),
    }


@app.get("/api/model-info")
def model_info():
    return {
        "model": "XGBoost Regressor",
        "dataset": "NASA C-MAPSS Turbofan Degradation (FD001)",
        "validation_r2": 0.797,
        "validation_mae": 13.36,
        "features_used": len(feature_cols),
    }


# ---- Serve the frontend ----
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))