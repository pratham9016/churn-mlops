import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from churn.features import build_pipeline

CATEGORIES = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}


def make_synthetic(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(v, n) for c, v in CATEGORIES.items()})
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 72, n)
    df["MonthlyCharges"] = rng.uniform(20, 120, n).round(2)
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2)
    df[TARGET] = ((df["tenure"] < 12) ^ (rng.random(n) < 0.2)).astype(int)
    return df


@pytest.fixture
def raw_customer() -> dict:
    return {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.5, "TotalCharges": 447.5,
    }


@pytest.fixture(scope="session")
def trained_model():
    df = make_synthetic()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return build_pipeline(LogisticRegression(max_iter=500)).fit(X, df[TARGET]), X


@pytest.fixture(scope="session")
def api_env(tmp_path_factory, trained_model):
    """Point the API at a tiny model + temp DB so tests need no real data."""
    model, X = trained_model
    d = tmp_path_factory.mktemp("artifacts")
    joblib.dump(model, d / "model.joblib")
    X.to_csv(d / "reference_sample.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(d / "model.joblib"))
    mp.setenv("REFERENCE_PATH", str(d / "reference_sample.csv"))
    mp.setenv("LOG_DB_PATH", str(d / "predictions.db"))
    yield d
    mp.undo()
