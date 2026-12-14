import pandas as pd
import pytest

from churn.config import FEATURES, ID_COL, TARGET
from churn.data import clean, validate
from tests.conftest import make_synthetic


def test_clean_drops_id_and_fixes_types():
    df = make_synthetic(20)
    df[ID_COL] = [f"id{i}" for i in range(20)]
    df["TotalCharges"] = df["TotalCharges"].astype(str)
    df.loc[0, "TotalCharges"] = " "  # blank string like the real dataset
    df[TARGET] = df[TARGET].map({1: "Yes", 0: "No"})
    out = clean(df)
    assert ID_COL not in out.columns
    assert pd.api.types.is_numeric_dtype(out["TotalCharges"])
    assert out.loc[0, "TotalCharges"] == 0.0
    assert set(out[TARGET].unique()) <= {0, 1}


def test_validate_raises_on_missing_column():
    df = make_synthetic(10).drop(columns=["tenure"])
    with pytest.raises(ValueError, match="tenure"):
        validate(df)


def test_validate_passes_on_good_data():
    validate(make_synthetic(10)[FEATURES])
