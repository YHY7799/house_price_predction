#!/usr/bin/env python3
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

MODEL_PATH = Path("model_joblib.pkl")
COLUMNS_PATH = Path("input_columns.json")

st.set_page_config(page_title="House Prices Predictor", layout="centered")
st.title("🏠 House Prices — Linear Regression (Baseline)")

# Check for model files
if not MODEL_PATH.exists() or not COLUMNS_PATH.exists():
    st.error("Model files not found. Please run `python train_and_eval.py` first to create `model_joblib.pkl` and `input_columns.json`.")
    st.stop()

# Load model and expected columns
pipe = joblib.load(MODEL_PATH)
expected_cols = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))

st.markdown("""
Upload a CSV containing **the same feature columns as the Kaggle test.csv** (order doesn't matter).
We'll add any missing columns as empty (NaN) before predicting.
""")

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)

    # Ensure required columns
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan
    # Keep only expected columns (extra columns ignored)
    df = df[expected_cols]

    st.write("Preview of input data:")
    st.dataframe(df.head())

    if st.button("Predict"):
        preds = pipe.predict(df)
        out = df.copy()
        out["Predicted_SalePrice"] = preds

        st.success("Predictions complete!")
        st.write(out[["Predicted_SalePrice"]].head())

        # Download
        csv_bytes = out[["Predicted_SalePrice"]].to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")
else:
    st.info("Waiting for a CSV upload.")