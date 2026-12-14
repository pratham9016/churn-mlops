"""Central configuration: paths, column groups, constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TARGET = "Churn"
ID_COL = "customerID"  # identifier, not a feature

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Paths are read at call time so tests / Docker can override them with env vars.
def model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", MODEL_DIR / "model.joblib"))


def reference_path() -> Path:
    return Path(os.getenv("REFERENCE_PATH", MODEL_DIR / "reference_sample.csv"))


def log_db_path() -> Path:
    return Path(os.getenv("LOG_DB_PATH", ROOT / "logs" / "predictions.db"))


def churn_threshold() -> float:
    return float(os.getenv("CHURN_THRESHOLD", "0.5"))
