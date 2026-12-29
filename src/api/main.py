import time
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/best_model.joblib")

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

REQUEST_COUNT = Counter(
    "heart_api_requests_total",
    "Total HTTP requests to the heart disease API",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "heart_api_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"],
)
PREDICTION_COUNT = Counter(
    "heart_api_predictions_total",
    "Predicted heart disease classes",
    ["prediction"],
)

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")
model = None


class HeartFeatures(BaseModel):
    age: float = Field(..., ge=1, le=120)
    sex: float = Field(..., ge=0, le=1)
    cp: float = Field(..., ge=0, le=4)
    trestbps: float = Field(..., ge=50, le=260)
    chol: float = Field(..., ge=80, le=700)
    fbs: float = Field(..., ge=0, le=1)
    restecg: float = Field(..., ge=0, le=2)
    thalach: float = Field(..., ge=40, le=260)
    exang: float = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0, le=10)
    slope: float = Field(..., ge=0, le=3)
    ca: float = Field(..., ge=0, le=4)
    thal: float = Field(..., ge=0, le=7)


@app.on_event("startup")
def load_model() -> None:
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    REQUEST_COUNT.labels(endpoint="/health", method="GET", status="200").inc()
    return {"status": "ok", "model_loaded": str(model is not None).lower()}


@app.post("/predict")
def predict(payload: HeartFeatures) -> dict[str, object]:
    start = time.perf_counter()
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        row = pd.DataFrame([[getattr(payload, col) for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        pred = int(model.predict(row)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(row)[0][1])

        PREDICTION_COUNT.labels(prediction=str(pred)).inc()
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="200").inc()
        return {
            "prediction": pred,
            "label": "heart_disease_present" if pred == 1 else "no_heart_disease",
            "probability": probability,
        }
    except HTTPException as exc:
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status=str(exc.status_code)).inc()
        raise
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="500").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
