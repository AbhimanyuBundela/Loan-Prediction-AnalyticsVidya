# Loan Prediction — Analytics Vidhya

A machine-learning experiment for the Analytics Vidhya Loan Prediction practice problem.

The original project reported a public leaderboard accuracy of **81.125%**. This is a historical result, not a reproducible benchmark until the original data split and validation procedure are independently recreated.

## Dataset

The scripts expect local CSV files in the repository root:

- `train.csv` — 12 columns, no header; final column is `Loan_Status` (`Y`/`N`).
- `test.csv` — 11 feature columns, no header.
- `id.csv` — test identifiers, one per row.

The dataset is not redistributed here. Obtain it from the original Analytics Vidhya competition source and verify its usage terms before sharing or republishing it.

## Model and preprocessing

- `xgb.py` — prepares numeric and categorical features, trains an XGBoost binary classifier, and writes predictions to `results2.csv`.
- `clean.py` and `clean1.py` — retained legacy preprocessing utilities. The main model script now performs its own consistent preprocessing and does not depend on those scripts' intermediate output files.
- `requirements.txt` — Python package constraints.
- `tests/` — small synthetic-data tests for preprocessing and label encoding.

The model uses one-hot encoding for categorical features, median imputation for numeric features, and maps `Y`/`N` labels to binary values. Train and test data are encoded together so their feature columns remain aligned.

## Setup

Use Python 3.10 or newer in an isolated environment:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the three input CSV files in the repository root, then run:

```bash
python xgb.py
```

The script validates that the test row count matches the identifier count and writes `results2.csv` with `Loan_ID,Loan_Status` columns.

## Tests

Run the synthetic preprocessing tests without requiring the original competition dataset:

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

This remains a legacy competition experiment, not a production credit decision system. It has not been validated for real lending use, fairness, calibration, data drift or regulatory compliance. Before comparing model quality, add a documented stratified validation split and report suitable classification metrics. Do not use these predictions to make real-world lending decisions.
