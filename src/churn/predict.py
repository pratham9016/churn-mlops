"""Inference helpers shared by the API and tests."""
from pathlib import Path

import joblib
import pandas as pd

from churn.config import FEATURES, churn_threshold, model_path


def load_model(path: str | Path | None = None):
    path = Path(path or model_path())
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m churn.train` first.")
    return joblib.load(path)


def risk_level(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


def predict(model, records: list[dict]) -> list[dict]:
    df = pd.DataFrame(records)[FEATURES]
    proba = model.predict_proba(df)[:, 1]
    threshold = churn_threshold()
    return [
        {
            "churn_probability": float(p),
            "churn_prediction": bool(p >= threshold),
            "risk_level": risk_level(float(p)),
        }
        for p in proba
    ]
