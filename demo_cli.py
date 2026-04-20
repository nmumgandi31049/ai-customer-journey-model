from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "purchase_intent_model.joblib"
SAMPLE_PATH = BASE_DIR / "sample_request.json"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run train_model.py first.")
    model = joblib.load(MODEL_PATH)
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    df = pd.DataFrame([sample])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    print({"prediction": pred, "purchase_intent_probability": round(prob, 4)})

if __name__ == "__main__":
    main()
