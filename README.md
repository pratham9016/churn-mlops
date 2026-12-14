# Telecom Churn MLOps Service

**Live demo:** https://pratham9016.github.io/churn-mlops/

![CI](https://github.com/pratham9016/churn-mlops/actions/workflows/ci.yml/badge.svg)

A FastAPI service that predicts telecom customer churn, with tests, CI, Docker and monitoring.
This is my independent rebuild of an IDS 472 class project (team of 5): I reimplemented the
modeling and added the production engineering (API, tests, CI, Docker, monitoring).

## Results (held-out test set, 1,409 customers)

| Metric (churn class) | Class project (Decision Tree) | This rebuild (Logistic Regression) |
|---|---|---|
| Recall | 0.54 | **0.78** |
| Precision | 0.63 | 0.50 |
| F1 | 0.58 | 0.61 |

Recall rose because the model uses class weights and no longer encodes `customerID`.
Precision fell as the model flags more customers; for churn, missing a leaver usually costs more
than an unneeded retention offer. The decision threshold is configurable (`CHURN_THRESHOLD`).

## What changed vs. the class project
- Removed `customerID` from the features (it had been one-hot encoded into 13,600+ columns).
- One sklearn `Pipeline` (preprocessing + model), so training and serving use identical steps.
- Model chosen by 5-fold stratified CV on the training set, then evaluated once on a hold-out set.
- Class imbalance handled with class weights; judged on recall, F1 and PR-AUC, not accuracy.

## API
`POST /predict`, `POST /feedback`, `GET /health`. Inputs are validated with Pydantic, and invalid
requests return HTTP 422.

## Screenshots
![Prediction](docs/predict.png)
![Input validation](docs/validation_error.png)
![Monitoring dashboard](docs/dashboard.png)
![Drift and cost](docs/dashboard_drift.png)

## Run it
```bash
pip install -r requirements-dev.txt && pip install -e .
# download "Telco Customer Churn" from Kaggle into data/raw/
python -m churn.train
pytest -q && ruff check .
uvicorn app.main:app --reload        # docs at http://localhost:8000/docs
streamlit run monitoring/dashboard.py
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

## Monitoring
Streamlit dashboard: p50/p95 latency, estimated cost per 1,000 requests, and feature drift
(KS test on tenure and MonthlyCharges vs. the training sample).
The demo traffic was synthetic, so drift is expected to be flagged.

## Stack
Python, scikit-learn, FastAPI, Pydantic, pytest, ruff, Docker, GitHub Actions, Streamlit, SQLite.