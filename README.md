This project is an end-to-end baseline for the Kaggle dataset House Prices: Advanced Regression Techniques.

It:

Cleans data (missing values, categorical encoding)

Scales features (numeric standardization)

Trains a Linear Regression model in a scikit-learn Pipeline

Evaluates with MSE and R²

Saves model artifacts for inference

Optionally creates a Kaggle-style submission file

Provides Streamlit and FastAPI apps for predictions

1) Setup
Install dependencies:
pip install -r requirements.txt
Dataset:
Download the Kaggle dataset and place train.csv (and optionally test.csv) in a folder, or keep the original ZIP.

2) Training & Evaluation
Run:
python train_and_eval.py --make-submission

This:

Loads train.csv

Splits into train/validation

Builds a preprocessing + model pipeline

Fits Linear Regression

Prints MSE & R²

Saves:

model_joblib.pkl (pipeline)

input_columns.json (expected features)

submission.csv (optional)

3) Streamlit App
Launch:
streamlit run streamlit_app.py

Upload a CSV with the same features as Kaggle test.csv
Predictions shown on screen & downloadable as CSV.
