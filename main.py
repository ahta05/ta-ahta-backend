
import os
import json
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from feature_extractor import ekstrak_fitur_100hz

# =========================================================
# SETUP FASTAPI
# =========================================================
app = FastAPI(title="BP Prediction API", version="1.0.0")

# CORS - izinkan frontend Vercel akses API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Untuk production, ganti dengan domain Vercel kamu
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# LOAD MODEL ML
# =========================================================
print("🔄 Loading model ML...")
model_sbp = joblib.load("model_sbp_praktis.pkl")
model_dbp = joblib.load("model_dbp_praktis.pkl")
print("✅ Model berhasil dimuat")

# =========================================================
# LOAD/SAVE CALIBRATION OFFSET
# =========================================================
CALIBRATION_FILE = "calibration.json"

def load_calibration():
    if os.path.exists(CALIBRATION_FILE):
        with open(CALIBRATION_FILE, 'r') as f:
            return json.load(f)
    return {"offset_sbp": 0.0, "offset_dbp": 0.0}

def save_calibration(data):
    with open(CALIBRATION_FILE, 'w') as f:
        json.dump(data, f)

# =========================================================
# REQUEST/RESPONSE MODELS
# =========================================================
class PredictRequest(BaseModel):
    raw_ppg: List[float]  # Array 1000 sampel (10 detik @ 100Hz)
    age: int
    sex: int  # 0 = Female, 1 = Male
    hr: int   # Heart Rate dari ESP32

class PredictResponse(BaseModel):
    sbp: int
    dbp: int
    sbp_calibrated: int
    dbp_calibrated: int
    hr: int
    spo2: Optional[float] = None
    pi: Optional[float] = None

class CalibrateRequest(BaseModel):
    sbp_manset: int
    dbp_manset: int

class CalibrateResponse(BaseModel):
    offset_sbp: float
    offset_dbp: float
    message: str

# =========================================================
# ENDPOINTS
# =========================================================

@app.get("/")
def root():
    return {"status": "ok", "message": "BP Prediction API is running"}

@app.post("/api/predict", response_model=PredictResponse)
def predict_bp(request: PredictRequest):
    try:
        # 1. Validasi input
        if len(request.raw_ppg) != 1000:
            raise HTTPException(status_code=400, detail="raw_ppg harus berisi 1000 sampel (10 detik @ 100Hz)")
        
        # 2. Ekstrak fitur dari raw PPG
        sinyal = np.array(request.raw_ppg)
        fitur_dict = ekstrak_fitur_100hz(sinyal, fs=100)
        
        # 3. Tambah fitur demografi (age, sex, hr)
        fitur_dict['Usia'] = request.age
        fitur_dict['Sex'] = request.sex
        fitur_dict['Heart_Rate'] = request.hr
        
        # 4. Konversi ke DataFrame (1 baris)
        import pandas as pd
        X_input = pd.DataFrame([fitur_dict])
        
        # 5. Pastikan kolom sesuai dengan yang dipakai saat training
        expected_columns = [
            'rata2_sinyal', 'std_sinyal', 'skewness', 'kurtosis',
            'vpg_max', 'vpg_min', 'rasio_vpg', 'apg_max', 'apg_min', 'rasio_apg',
            'energi_fft', 'pw_25', 'pw_50', 'pw_75',
            'rise_time', 'decay_time', 'rasio_waktu',
            'Sex', 'Usia', 'Heart_Rate'
        ]
        X_input = X_input[expected_columns]
        
        # 6. Prediksi SBP & DBP
        sbp_pred = model_sbp.predict(X_input)[0]
        dbp_pred = model_dbp.predict(X_input)[0]
        
        # 7. Apply calibration offset
        calibration = load_calibration()
        sbp_calibrated = sbp_pred + calibration['offset_sbp']
        dbp_calibrated = dbp_pred + calibration['offset_dbp']
        
        # 8. Return hasil
        return PredictResponse(
            sbp=int(round(sbp_pred)),
            dbp=int(round(dbp_pred)),
            sbp_calibrated=int(round(sbp_calibrated)),
            dbp_calibrated=int(round(dbp_calibrated)),
            hr=request.hr
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/calibrate", response_model=CalibrateResponse)
def calibrate(request: CalibrateRequest):
    try:
        # Hitung offset berdasarkan nilai manset vs prediksi terakhir
        # (Untuk simplicity, kita asumsikan prediksi terakhir adalah rata-rata dataset)
        # Di implementasi nyata, kamu bisa simpan prediksi terakhir dan hitung offset dari situ
        
        # Untuk sekarang, kita set offset manual
        # Nanti bisa diubah jadi: offset = manset_value - last_prediction
        offset_sbp = request.sbp_manset - 120  # 120 = rata-rata SBP dataset
        offset_dbp = request.dbp_manset - 80   # 80 = rata-rata DBP dataset
        
        calibration = {
            "offset_sbp": offset_sbp,
            "offset_dbp": offset_dbp
        }
        save_calibration(calibration)
        
        return CalibrateResponse(
            offset_sbp=offset_sbp,
            offset_dbp=offset_dbp,
            message="Kalibrasi berhasil disimpan"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/calibration")
def get_calibration():
    calibration = load_calibration()
    return calibration

# =========================================================
# RUN SERVER (untuk testing lokal)
# =========================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
