import os
import traceback
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from feature_extractor import ekstrak_fitur_100hz

app = FastAPI(title="BP Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXPECTED_COLUMNS = [
    'rata2_sinyal', 'std_sinyal', 'skewness', 'kurtosis',
    'vpg_max', 'vpg_min', 'rasio_vpg', 'apg_max', 'apg_min', 'rasio_apg',
    'energi_fft', 'pw_25', 'pw_50', 'pw_75',
    'rise_time', 'decay_time', 'rasio_waktu',
    'Sex', 'Usia', 'Heart_Rate'
]

# =========================================================
# LAZY LOAD MODEL (tidak crash saat import)
# =========================================================
_models = None

def get_models():
    global _models
    if _models is None:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        sbp_path = os.path.join(BASE_DIR, "model_sbp_praktis.pkl")
        dbp_path = os.path.join(BASE_DIR, "model_dbp_praktis.pkl")
        if not os.path.exists(sbp_path):
            raise FileNotFoundError(f"File tidak ditemukan: {sbp_path}. Isi folder: {os.listdir(BASE_DIR)}")
        if not os.path.exists(dbp_path):
            raise FileNotFoundError(f"File tidak ditemukan: {dbp_path}")
        _models = (joblib.load(sbp_path), joblib.load(dbp_path))
    return _models

class PredictRequest(BaseModel):
    raw_ppg: List[float]
    age: int
    sex: int
    hr: int

class PredictResponse(BaseModel):
    sbp: int
    dbp: int
    hr: int

@app.get("/")
def root():
    try:
        model_sbp, model_dbp = get_models()
        return {"status": "ok", "message": "BP Prediction API is running", "model_loaded": True}
    except Exception as e:
        return {"status": "error", "detail": str(e), "traceback": traceback.format_exc()}

@app.get("/debug")
def debug():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    files = os.listdir(BASE_DIR)
    return {"base_dir": BASE_DIR, "files": files}

@app.post("/api/predict", response_model=PredictResponse)
def predict_bp(request: PredictRequest):
    try:
        model_sbp, model_dbp = get_models()
        if len(request.raw_ppg) != 1000:
            raise HTTPException(status_code=400, detail="raw_ppg harus 1000 sampel")
        sinyal = np.array(request.raw_ppg)
        fitur_dict = ekstrak_fitur_100hz(sinyal, fs=100)
        fitur_dict['Usia'] = request.age
        fitur_dict['Sex'] = request.sex
        fitur_dict['Heart_Rate'] = request.hr
        X_input = np.array([[fitur_dict[col] for col in EXPECTED_COLUMNS]])
        sbp_pred = model_sbp.predict(X_input)[0]
        dbp_pred = model_dbp.predict(X_input)[0]
        return PredictResponse(
            sbp=int(round(sbp_pred)),
            dbp=int(round(dbp_pred)),
            hr=request.hr
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{str(e)} | TRACEBACK: {traceback.format_exc()}")

handler = app
