#!/usr/bin/env python3
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict, List
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

MODEL_PATH = Path("model_joblib.pkl")
COLUMNS_PATH = Path("input_columns.json")

app = FastAPI(title="House Prices Predictor API", version="1.0.0")

# Load at startup
if not MODEL_PATH.exists() or not COLUMNS_PATH.exists():
    raise RuntimeError("Model files not found. Run `python train_and_eval.py` first.")
pipe = joblib.load(MODEL_PATH)
expected_cols = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))

class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]

class PredictResponse(BaseModel):
    predictions: List[float]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # Turn list of dicts into DataFrame
    df = pd.DataFrame(req.records)
    # Ensure required columns
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan
    df = df[expected_cols]
    preds = pipe.predict(df)
    return {"predictions": preds.tolist()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=True)