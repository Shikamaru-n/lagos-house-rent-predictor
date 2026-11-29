# Data

The data file isn't in this repo. Download it from Kaggle before training or running the data tests.

## Getting rent.csv

1. Open the Kaggle dataset [Investigating Housing Prices in Lagos, Nigeria](https://www.kaggle.com/datasets/thedevastator/investigating-housing-prices-in-lagos-nigeria).

2. Download `rent.csv`.

3. Put it in this folder, so the path from the repo root is `data/rent.csv`.

The copy used here has 9,853 rows and four columns: `Price`, `Pid`, `Property_name` and `Address`.

The date of the listings is unknown.

## What uses it

- `python src/clean.py` reads it and writes `data/rent_clean.csv`.
- `python src/train.py` reads it, retrains the model and rewrites `models/model.joblib` and `reports/`.
- The notebook reads it from `data/rent.csv`.
- A few tests read it. Without the file they're skipped, and the rest still run.

The app doesn't need this file. It reads everything from `models/model.joblib`.

Both `rent.csv` and `rent_clean.csv` are listed in `.gitignore`.
