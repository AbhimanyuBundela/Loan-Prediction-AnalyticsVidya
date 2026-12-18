"""Train the legacy loan-prediction model and export Kaggle-style predictions.

Expected root-level inputs:
  train.csv - 12 columns, no header; final column is Loan_Status (Y/N).
  test.csv  - 11 columns, no header.
  id.csv    - test identifiers, one per row.

Output:
  results2.csv - Loan_ID,Loan_Status
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


FEATURE_COLUMNS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]
TRAIN_COLUMNS = FEATURE_COLUMNS + ["Loan_Status"]
NUMERIC_COLUMNS = [
    "Dependents",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
CATEGORICAL_COLUMNS = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area",
]


def load_inputs():
    train_path = Path("train.csv")
    test_path = Path("test.csv")
    ids_path = Path("id.csv")

    for path in (train_path, test_path, ids_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    train = pd.read_csv(train_path, header=None, names=TRAIN_COLUMNS)
    test = pd.read_csv(test_path, header=None, names=FEATURE_COLUMNS)
    ids = pd.read_csv(ids_path, header=None, dtype=str).iloc[:, 0].astype(str)

    if len(test) != len(ids):
        raise ValueError(
            f"test.csv has {len(test)} rows but id.csv has {len(ids)} identifiers."
        )
    if train.empty or test.empty:
        raise ValueError("Training and test CSV files must both contain data rows.")

    return train, test, ids


def prepare_features(train, test):
    """Apply the same numeric cleanup, imputation and one-hot encoding to both sets."""
    train_features = train[FEATURE_COLUMNS].copy()
    test_features = test[FEATURE_COLUMNS].copy()

    combined = pd.concat(
        [train_features, test_features],
        ignore_index=True,
    )

    # The original competition data represents Dependents values such as "3+".
    combined["Dependents"] = combined["Dependents"].replace(r"\+$", "", regex=True)

    for column in NUMERIC_COLUMNS:
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
        median = combined[column].median()
        combined[column] = combined[column].fillna(0 if pd.isna(median) else median)

    for column in CATEGORICAL_COLUMNS:
        combined[column] = combined[column].fillna("__MISSING__").astype(str)

    encoded = pd.get_dummies(combined, columns=CATEGORICAL_COLUMNS, dtype=np.float32)
    encoded = encoded.astype(np.float32)

    train_matrix = encoded.iloc[: len(train)].to_numpy()
    test_matrix = encoded.iloc[len(train) :].to_numpy()
    return train_matrix, test_matrix


def encode_labels(values):
    labels = values.astype(str).str.strip().str.upper()
    mapping = {"Y": 1, "N": 0, "1": 1, "0": 0}
    encoded = labels.map(mapping)

    if encoded.isna().any():
        invalid = sorted(labels[encoded.isna()].unique().tolist())
        raise ValueError(f"Unexpected Loan_Status values: {invalid}")

    return encoded.astype(np.float32).to_numpy()


def main():
    train, test, ids = load_inputs()
    train_matrix, test_matrix = prepare_features(train, test)
    labels = encode_labels(train["Loan_Status"])

    training_data = xgb.DMatrix(train_matrix, label=labels)
    prediction_data = xgb.DMatrix(test_matrix)

    parameters = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "eta": 0.1,
        "gamma": 1,
        "min_child_weight": 4,
        "max_depth": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.5,
        "max_delta_step": 20,
    }

    model = xgb.train(parameters, training_data, num_boost_round=800)
    probabilities = model.predict(prediction_data)
    predictions = np.where(probabilities >= 0.5, "Y", "N")

    output = pd.DataFrame(
        {"Loan_ID": ids.to_numpy(), "Loan_Status": predictions}
    )
    output.to_csv("results2.csv", index=False)
    print(f"Wrote {len(output)} predictions to results2.csv")


if __name__ == "__main__":
    main()
