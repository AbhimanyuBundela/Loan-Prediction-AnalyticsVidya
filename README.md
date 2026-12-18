# Loan Prediction — Analytics Vidhya

A legacy machine-learning experiment for the Analytics Vidhya Loan Prediction practice problem.

The original project reports a public leaderboard accuracy of **81.125%**. Treat this as a historical self-reported result, not a reproducible benchmark until the original data split, preprocessing and dependency versions are restored.

## Dataset

The scripts expect local CSV files in the repository root:

- `train.csv` — training rows, expected without a header by `xgb.py`.
- `test.csv` — test rows, expected without a header by `xgb.py`.
- `id.csv` — test identifiers, one per line.

The dataset is not redistributed or described as a clean, versioned benchmark here. Obtain it from the original Analytics Vidhya competition source and verify its usage terms before sharing or republishing it.

## Scripts

- `xgb.py` — trains an XGBoost binary classifier and writes predictions to `results2.csv`.
- `clean.py` and `clean1.py` — legacy data-cleaning/preprocessing scripts. Confirm their output filenames and processing order before using them in a pipeline.

## Current limitations

This is an older experiment and is not currently a reproducible modern Python package:

- There is no pinned dependency file or documented Python environment.
- `xgb.py` uses the removed/deprecated `np.float` alias in newer NumPy versions.
- The script reads the raw `train.csv` and `test.csv` files directly; preprocessing scripts must be reconciled with that input path before assuming their output is used.
- Categorical values and missing data need explicit, consistent preprocessing for modern XGBoost workflows.
- Evaluation should use a documented validation split and metrics, rather than relying only on a leaderboard score.

## Running

Do not assume the original script works with current package versions. First create an isolated Python environment, install compatible pandas, NumPy and XGBoost versions, place the expected CSV inputs in the repository root, and inspect/update preprocessing before running:

```bash
python xgb.py
```

The script is intended to write `results2.csv` in the working directory.

## Modernization roadmap

1. Define a reproducible environment and dependency versions.
2. Build one preprocessing pipeline shared by training and inference.
3. Handle missing values and categorical columns explicitly.
4. Use a stratified validation split and report accuracy, precision, recall, F1 and ROC-AUC where appropriate.
5. Replace the legacy prediction/export code with a deterministic, tested pipeline.
