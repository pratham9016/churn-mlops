import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(api_env):
    from app.main import app

    with TestClient(app) as c:  # triggers the lifespan (model load + DB init)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client, raw_customer):
    r = client.post("/predict", json=raw_customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["prediction_id"]


def test_predict_rejects_bad_category(client, raw_customer):
    raw_customer["Contract"] = "Lifetime"
    assert client.post("/predict", json=raw_customer).status_code == 422


def test_predict_rejects_negative_tenure(client, raw_customer):
    raw_customer["tenure"] = -3
    assert client.post("/predict", json=raw_customer).status_code == 422


def test_predict_rejects_extra_field(client, raw_customer):
    raw_customer["favorite_color"] = "blue"
    assert client.post("/predict", json=raw_customer).status_code == 422


def test_feedback_flow(client, raw_customer):
    pid = client.post("/predict", json=raw_customer).json()["prediction_id"]
    ok = client.post("/feedback", json={"prediction_id": pid, "actual_churn": True})
    assert ok.status_code == 200
    missing = client.post("/feedback", json={"prediction_id": "nope", "actual_churn": False})
    assert missing.status_code == 404
