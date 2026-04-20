from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "purchase_intent_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

app = FastAPI(title="Customer Journey AI Model", version="1.0.0")

class SessionInput(BaseModel):
    Administrative: int
    Administrative_Duration: float
    Informational: int
    Informational_Duration: float
    ProductRelated: int
    ProductRelated_Duration: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run train_model.py first.")
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}

@app.get("/metrics")
def metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {"message": "No metrics found. Run training first."}

@app.post("/predict")
def predict(session: SessionInput):
    try:
        model = load_model()
        df = pd.DataFrame([session.model_dump()])
        pred = int(model.predict(df)[0])
        prob = float(model.predict_proba(df)[0][1])
        return {
            "prediction": pred,
            "purchase_intent_probability": round(prob, 4)
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")
