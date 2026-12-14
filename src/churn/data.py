"""Load, validate and clean the Telco churn data."""
from pathlib import Path

import pandas as pd

from churn.config import FEATURES, ID_COL, RAW_DATA_PATH, TARGET


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or RAW_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Telco Customer Churn CSV from Kaggle "
            "and place it in data/raw/."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the ID column, fix TotalCharges, encode the target as 0/1."""
    df = df.copy()
    df = df.drop(columns=[ID_COL], errors="ignore")
    # TotalCharges has blank strings for brand-new customers (tenure == 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the schema is wrong."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[FEATURES].isna().any().any():
        raise ValueError("Unexpected missing values in feature columns")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES], df[TARGET]
