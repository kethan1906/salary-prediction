# Salary Prediction System

A supervised regression project that predicts salary from age, gender, education level, job title and years of experience. It covers the full workflow: data cleaning, exploratory analysis, feature engineering, a three-model comparison with cross-validation and `GridSearchCV`, held-out evaluation, feature-importance analysis, model persistence, and a small Flask web app with a JSON API.

## Problem

Salary data is messy: labels are inconsistent, rows are duplicated and job titles are high-cardinality. This project builds a reproducible pipeline that cleans the data, trains and compares models honestly (no train/test leakage), and serves predictions with input validation and warnings when a request falls outside the training data.

## Features

- **Data cleaning** – normalises column names and labels, drops rows without a salary, drops implausible salaries, and removes exact duplicates *before* the train/test split.
- **Feature engineering** inside the saved pipeline – `Experience_Squared`, `Career_Stage` and a `Title_Level` seniority bucket derived from job-title keywords.
- **Preprocessing** – median imputation and scaling for numeric columns, ordered encoding for education, one-hot encoding for categorical columns, with rare job titles grouped.
- **Model comparison** – Linear Regression, Random Forest and Gradient Boosting, each scored with 5-fold CV and tuned with `GridSearchCV`; the lowest tuned CV RMSE is selected.
- **Evaluation** – one-time held-out test, bootstrap confidence intervals, a mean-predictor baseline, a grouped-CV robustness check and permutation importance.
- **Web app and API** – Flask form plus `/api/predict`, `/api/options` and `/api/health`, with validation and training-range warnings.
- **Tests** – 30 pytest tests covering cleaning, features, training, prediction and the API.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Data | pandas, NumPy |
| Machine learning | scikit-learn, joblib |
| Plots | matplotlib |
| Web | Flask, HTML, CSS, JavaScript |
| Testing | pytest |

## Dataset

`data/raw/Salary_Data.csv` – 6,704 rows, 6 columns (`Age, Gender, Education Level, Job Title, Years of Experience, Salary`). The CSV is not committed to this repository; download it as described in [Installation](#installation).

- **Source:** the public Kaggle dataset *Salary_Data* by **mohithsairamreddy** – https://www.kaggle.com/datasets/mohithsairamreddy/salary-data. Its page describes the data as collected from surveys, job-posting sites and other public sources.
- **Salary units** are not clearly documented (values look annual), so this project treats salaries as relative "dataset units".
- See `data/README.md` for provenance notes.

### Data quality

| Issue | Handling |
| --- | --- |
| 4,912 of 6,704 rows are exact duplicates | Dropped before the train/test split so identical rows cannot appear on both sides |
| 5 rows without a salary | Dropped |
| 4 salaries of 350–579 (next lowest is 25,000) | Dropped as implausible (< 10,000) |
| Inconsistent education labels ("Bachelor's" vs "Bachelor's Degree", "phD") | Normalised to High School / Bachelor's / Master's / PhD |
| 1 row with missing education | Kept; imputed inside the pipeline |
| 192 distinct job titles, most with few rows | Rare titles grouped (< 5 rows) plus a title-seniority feature |

Result: **1,783 clean unique rows** (1,426 train / 357 test). Counts are in `reports/data_cleaning.json`.

## How It Works

```text
raw CSV -> clean (labels, missing, implausible, de-duplicate) -> 80/20 split (random_state=42)
saved scikit-learn Pipeline:
  feature engineering (Experience_Squared, Career_Stage, Title_Level)
  -> numeric: median impute + scale | education: ordered encoding
     gender / seniority / career stage: one-hot | job title: one-hot, rare titles grouped
  -> model
for each of Linear Regression / Random Forest / Gradient Boosting:
  5-fold shuffled CV with fixed settings, then GridSearchCV on the same folds
lowest tuned CV RMSE wins -> evaluated once on the held-out test split
-> permutation importance, bootstrap confidence intervals, figures, saved model + metadata
```

Because feature engineering is part of the saved pipeline, prediction takes the raw columns and cannot drift from training.

## Results

Produced by `python -m src.train`; full figures are in `reports/metrics.json`.

5-fold CV on the 1,426 training rows (mean):

| Model | RMSE, fixed settings | RMSE, tuned | MAE (tuned) | R² (tuned) |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 18,105 | 18,105 | 13,141 | 0.874 |
| Random Forest | 15,978 | 14,962 | 9,959 | 0.914 |
| **Gradient Boosting (selected)** | 16,906 | **14,441** | **9,551** | **0.920** |

Selected settings: `learning_rate=0.2, max_depth=4, min_samples_leaf=1, n_estimators=300`.

Held-out test set (357 rows, used once):

| Metric | Value | 95% bootstrap CI |
| --- | ---: | --- |
| RMSE | 14,942 | 12,602 – 17,219 |
| MAE | 9,398 | |
| R² | 0.918 | 0.887 – 0.942 |

A mean-predictor baseline scores RMSE 52,068 and R² 0.000 on the same rows.

**Stricter check:** 19% of test rows share identical features with a training row, so the selected model was also scored with grouped 5-fold CV (identical-feature rows kept together): RMSE 15,827, R² 0.904. Treat roughly R² 0.90 as the conservative estimate.

The numbers above were produced with scikit-learn 1.8.0. Other library versions can shift the Gradient Boosting scores slightly (a run with scikit-learn 1.9.1 gave test RMSE 14,689, MAE 9,294, R² 0.920) without changing the conclusions.

**Permutation importance** (test set, RMSE increase when a column is shuffled): Years_of_Experience 48.8k, Job_Title 20.2k, Age 7.2k, Education_Level 3.2k, Gender 0.1k. Age and experience are strongly correlated (r = 0.94), so importance is shared between them.

![Feature importance](reports/figures/feature_importance.png)

**EDA highlights** (`python -m src.eda`, figures in `reports/figures/`): salary correlates with years of experience (r = 0.82) and age (0.77). Median salary rises with education (High School 35k, Bachelor's 80k, Master's 127k, PhD 170k) and with title seniority. These are descriptive statistics, not causal effects.

| | |
| --- | --- |
| ![Salary vs experience](reports/figures/salary_vs_experience.png) | ![Salary by education](reports/figures/salary_by_education.png) |
| ![Model comparison](reports/figures/model_comparison.png) | ![Predicted vs actual](reports/figures/predicted_vs_actual.png) |

## Screenshots

| Web interface | Prediction result |
| --- | --- |
| ![Salary predictor interface](screenshots/salary-predictor-interface.png) | ![Salary prediction result](screenshots/salary-prediction-result.png) |

Test run:

![Tests passed](screenshots/tests-passed.png)

## Project Structure

```text
salary-prediction/
├── app.py                  # Flask web app and JSON API
├── requirements.txt
├── data/
│   ├── README.md           # dataset source and quality notes
│   └── raw/                # place Salary_Data.csv here (not committed)
├── models/                 # generated by training (git-ignored)
├── reports/                # metrics.json, model_comparison.csv, feature_importance.csv,
│   └── figures/            # data_cleaning.json, eda_summary.json and PNG figures
├── screenshots/
├── src/
│   ├── config.py           # paths, split settings, column roles
│   ├── data_loader.py      # loading and cleaning
│   ├── feature_engineering.py
│   ├── preprocessing.py    # ColumnTransformer
│   ├── models.py           # candidate models and tuning grids
│   ├── train.py            # training, tuning, evaluation, persistence
│   ├── eda.py              # data-quality report and EDA figures
│   ├── reporting.py        # matplotlib figures
│   ├── model_loader.py
│   └── predict.py          # validation and prediction (also a CLI)
├── static/                 # app.js, style.css
├── templates/index.html
└── tests/test_salary.py
```

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/kethan1906/salary-prediction.git
cd salary-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `Salary_Data.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mohithsairamreddy/salary-data) and save it as `data/raw/Salary_Data.csv`. Training, EDA and most tests need this file.

## Usage

```bash
python -m src.eda      # data-quality report and EDA figures (seconds)
python -m src.train    # tune, compare, evaluate and save the model (about a minute)
python app.py          # web app at http://127.0.0.1:5000
pytest                 # run the test suite (about 30 s)
```

`models/` is generated and git-ignored, so run `python -m src.train` before starting the app. The saved `.joblib` file is tied to the scikit-learn version recorded in `models/model_metadata.json`; retrain after upgrading, and only load model files you trained yourself.

Command-line prediction:

```bash
python -m src.predict --age 32 --gender Male --education "Master's" --job-title "Data Scientist" --years 6
```

The app reads `HOST`, `PORT` and `FLASK_DEBUG` from the environment (defaults: `127.0.0.1`, `5000`, off).

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check, returns `{"status": "ok"}` |
| `GET` | `/api/options` | Known genders, education levels, job titles and training ranges |
| `POST` | `/api/predict` | Predict a salary |

Example request body for `/api/predict`:

```json
{
  "Age": 32,
  "Gender": "Male",
  "Education_Level": "Master's",
  "Job_Title": "Data Analyst",
  "Years_of_Experience": 5
}
```

Example response:

```json
{
  "model": "gradient_boosting",
  "predicted_salary": 106878.4,
  "typical_error_mae": 9294.09,
  "warnings": []
}
```

Invalid input returns HTTP 400 with an `error` message; if no trained model exists, the prediction endpoints return HTTP 503.

## Development Status

**Completed.** Data cleaning, EDA, model comparison and tuning, evaluation, the saved pipeline, the web app and the API are implemented; the tests cover cleaning, features, training, prediction and the API. The dataset is not included in this repository: download it as described in [data/README.md](data/README.md) and run `python -m src.train` before starting the app.

## Limitations

- The data are a public, partly duplicated file of unclear provenance; results show the pipeline works on this data, not that it predicts real-world pay.
- Salary units are unclear; no currency or period is claimed.
- Job titles not seen in training are handled approximately (seniority keywords, experience and age), and the app warns in that case. Inputs outside the training ranges are extrapolation.
- Near-identical rows make even the held-out score somewhat optimistic (see the grouped-CV check above).

## Author

**SRINIKETHAN** – [@kethan1906](https://github.com/kethan1906)
