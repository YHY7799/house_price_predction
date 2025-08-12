#!/usr/bin/env python3
"""
Train & evaluate a baseline model for
"House Prices - Advanced Regression Techniques" (Kaggle).

What it does:
- Loads train.csv (and optionally test.csv) from a data directory or zip.
- Cleans data: imputes missing values, encodes categoricals.
- Feature scaling: standardizes numeric features.
- Trains Linear Regression.
- Evaluates with MSE and R^2 on a validation split.
- Saves fitted pipeline to model_joblib.pkl and expected input columns to input_columns.json.
- If test.csv is found, writes a submission.csv with predictions.

Usage examples:
  python train_and_eval.py --data-dir ./house-prices-advanced-regression-techniques
  python train_and_eval.py --zip ./house-prices-advanced-regression-techniques.zip
"""
import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def find_data_paths(data_dir: Path):
    """
    Returns paths to train.csv and test.csv in the given directory (or subdir),
    or (None, None) if not found.
    """
    candidates = [
        data_dir,
        data_dir / "house-prices-advanced-regression-techniques",
    ]
    for c in candidates:
        train_p = c / "train.csv"
        test_p = c / "test.csv"
        if train_p.exists():
            return train_p, (test_p if test_p.exists() else None)
    return None, None


def extract_zip(zip_path: Path, extract_to: Path):
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_to)
    return extract_to


def ensure_data(args):
    """
    Figures out where train.csv/test.csv are:
    - If --data-dir is provided, use it.
    - If --zip is provided, extract to a temp folder next to the zip.
    - Otherwise, try current dir.
    """
    if args.data_dir:
        data_dir = Path(args.data_dir).resolve()
    elif args.zip:
        zip_path = Path(args.zip).resolve()
        data_dir = zip_path.parent / f"{zip_path.stem}_extracted"
        data_dir.mkdir(exist_ok=True)
        extract_zip(zip_path, data_dir)
    else:
        data_dir = Path(".").resolve()

    train_p, test_p = find_data_paths(data_dir)
    if not train_p:
        raise FileNotFoundError(
            f"Could not find train.csv in {data_dir} (or expected subfolder). "
            "Pass --data-dir or --zip pointing to the Kaggle dataset."
        )
    return train_p, test_p


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = LinearRegression()

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None, help="Folder containing train.csv/test.csv")
    parser.add_argument("--zip", type=str, default=None, help="ZIP file containing the dataset")
    parser.add_argument("--target", type=str, default="SalePrice", help="Target column name")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--out-model", type=str, default="model_joblib.pkl", help="Output model filename")
    parser.add_argument("--out-columns", type=str, default="input_columns.json", help="File to save expected input columns")
    parser.add_argument("--make-submission", action="store_true", help="If test.csv exists, write submission.csv")
    args = parser.parse_args()

    train_p, test_p = ensure_data(args)

    # Load training data
    df = pd.read_csv(train_p)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in {train_p}")
    y = df[args.target].copy()
    X = df.drop(columns=[args.target]).copy()

    # Save expected input columns for later inference
    expected_input_columns = X.columns.tolist()
    with open(args.out_columns, "w", encoding="utf-8") as f:
        json.dump(expected_input_columns, f, ensure_ascii=False, indent=2)

    # Build pipeline
    pipe = build_pipeline(X)

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    # Fit
    pipe.fit(X_train, y_train)

    # Evaluate
    preds = pipe.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    print("=== Evaluation on validation split ===")
    print(f"Samples: train={len(X_train)}, val={len(X_val)}")
    print(f"MSE: {mse:.4f}")
    print(f"R^2: {r2:.4f}")

    # Save model
    joblib.dump(pipe, args.out_model)
    print(f"Saved model to: {args.out_model}")
    print(f"Saved expected columns to: {args.out_columns}")

    # Optional: create a Kaggle-style submission if test.csv is present
    if args.make-submission and test_p and test_p.exists():
        test_df = pd.read_csv(test_p)
        # Ensure required columns exist (add missing as NaN)
        for col in expected_input_columns:
            if col not in test_df.columns:
                test_df[col] = np.nan
        test_df = test_df[expected_input_columns]

        test_preds = pipe.predict(test_df)
        sub = pd.DataFrame({
            "Id": test_df["Id"] if "Id" in test_df.columns else np.arange(1, len(test_df) + 1),
            "SalePrice": test_preds
        })
        sub_path = "submission.csv"
        sub.to_csv(sub_path, index=False)
        print(f"Wrote predictions to: {sub_path}")


if __name__ == "__main__":
    main()