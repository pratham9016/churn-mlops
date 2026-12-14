# Telecom Churn MLOps Service

Independent rebuild and productionization of an IDS 472 class project (team of 5).
This repo is my own implementation: fixed preprocessing, a tested FastAPI service, Docker, CI, and monitoring.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e .
# put WA_Fn-UseC_-Telco-Customer-Churn.csv (Kaggle) into data/raw/
python -m churn.train                                  # saves models/model.joblib
pytest -q && ruff check .
uvicorn app.main:app --reload                          # http://localhost:8000/docs
```
Monitoring: `pip install -r requirements-monitoring.txt && streamlit run monitoring/dashboard.py`

Docker: `docker build -t churn-api . && docker run -p 8000:8000 churn-api`

## Results
_Fill in from models/metrics.json after training (CV table + hold-out metrics)._

## What changed vs. the class project
- Removed `customerID` from features (it was one-hot encoded into 13,600+ columns).
- Single sklearn Pipeline (no train/serve skew); model chosen by stratified 5-fold CV, not train-set scores.
- Class imbalance handled with class weights; evaluated on recall, F1 and PR-AUC.
