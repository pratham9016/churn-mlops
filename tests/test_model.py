import pandas as pd

from churn.predict import predict


def test_predict_proba_shape_and_range(trained_model):
    model, X = trained_model
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_helper_output_keys(trained_model, raw_customer):
    model, _ = trained_model
    out = predict(model, [raw_customer])
    assert len(out) == 1
    assert set(out[0]) == {"churn_probability", "churn_prediction", "risk_level"}
    assert 0 <= out[0]["churn_probability"] <= 1


def test_unseen_category_does_not_crash(trained_model, raw_customer):
    model, _ = trained_model
    raw_customer["PaymentMethod"] = "Crypto"  # unseen at training time
    assert len(predict(model, [raw_customer])) == 1


def test_pipeline_rejects_nothing_but_needs_all_columns(trained_model, raw_customer):
    model, _ = trained_model
    df = pd.DataFrame([raw_customer]).drop(columns=["tenure"])
    try:
        model.predict_proba(df)
        raised = False
    except Exception:
        raised = True
    assert raised
