"""FastAPI service: /health, /predict, /feedback."""
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from app import store
from app.schemas import (
    CustomerFeatures,
    FeedbackRequest,
    FeedbackResponse,
    PredictionResponse,
)
from churn.predict import load_model, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()  # fail fast at startup if the model is missing
    store.init_db()
    yield


app = FastAPI(title="Telecom Churn Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": getattr(app.state, "model", None) is not None}


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(customer: CustomerFeatures, request: Request):
    start = time.perf_counter()
    features = customer.model_dump()
    # sklearn inference is CPU-bound -> run in a worker thread so the event loop stays free
    result = (await run_in_threadpool(predict, request.app.state.model, [features]))[0]
    latency_ms = (time.perf_counter() - start) * 1000
    pid = str(uuid.uuid4())
    await run_in_threadpool(
        store.log_prediction, pid, features, result["churn_probability"],
        result["churn_prediction"], latency_ms,
    )
    return PredictionResponse(prediction_id=pid, **result)


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback_endpoint(body: FeedbackRequest):
    if not await run_in_threadpool(store.prediction_exists, body.prediction_id):
        raise HTTPException(status_code=404, detail="Unknown prediction_id")
    await run_in_threadpool(store.log_feedback, body.prediction_id, body.actual_churn)
    return FeedbackResponse(status="recorded")
