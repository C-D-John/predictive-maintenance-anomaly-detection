from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

from feature_engineering import create_features


app = FastAPI()


# --------------------------------------------------
# ML-Artefakte beim Start der API laden
# --------------------------------------------------

model = joblib.load("results/final_model.pkl")
scaler = joblib.load("results/scaler.pkl")
model_features = joblib.load("results/model_features.pkl")
threshold = joblib.load("results/anomaly_threshold.pkl")


# --------------------------------------------------
# Datenmodelle
# --------------------------------------------------

class Measurement(BaseModel):
    time_in_cycles: int
    sensor_4: float
    sensor_7: float
    sensor_8: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_21: float


class EngineHistory(BaseModel):
    engine_id: int
    measurements: list[Measurement]


# --------------------------------------------------
# Endpoints
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Predictive Maintenance API läuft"
    }


@app.post("/predict")
def predict(data: EngineHistory):

    # ----------------------------------------------
    # 1. Historie prüfen
    # ----------------------------------------------

    if len(data.measurements) < 11:
        raise HTTPException(
            status_code=400,
            detail="Mindestens 11 Messungen werden benötigt."
        )

    # ----------------------------------------------
    # 2. Request -> DataFrame
    # ----------------------------------------------

    df = pd.DataFrame([
        measurement.model_dump()
        for measurement in data.measurements
    ])

    # ----------------------------------------------
    # 3. Feature Engineering
    # ----------------------------------------------

    df = create_features(df)

    # Aktuellster Motorzustand
    latest = df.iloc[[-1]]

    # ----------------------------------------------
    # 4. Prüfen, ob alle Modellfeatures existieren
    # ----------------------------------------------

    missing_features = [
        feature
        for feature in model_features
        if feature not in latest.columns
    ]

    if missing_features:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Modellfeatures fehlen.",
                "missing_features": missing_features
            }
        )

    # ----------------------------------------------
    # 5. Features auswählen
    # ----------------------------------------------

    X = latest[model_features]

    # ----------------------------------------------
    # 6. Skalieren
    # ----------------------------------------------

    X_scaled = scaler.transform(X)

    # ----------------------------------------------
    # 7. Isolation Forest
    # ----------------------------------------------

    anomaly_score = model.decision_function(
        X_scaled
    )[0]

    # ----------------------------------------------
    # 8. Wartungsentscheidung
    # ----------------------------------------------

    maintenance_required = (
        anomaly_score < threshold
    )

    # ----------------------------------------------
    # 9. Response
    # ----------------------------------------------

    return {
        "engine_id": data.engine_id,
        "time_in_cycles": int(
            latest["time_in_cycles"].iloc[0]
        ),
        "anomaly_score": float(anomaly_score),
        "threshold": float(threshold),
        "maintenance_required": bool(
            maintenance_required
        )
    }