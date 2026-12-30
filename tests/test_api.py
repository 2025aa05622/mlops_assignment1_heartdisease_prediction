import pytest
from fastapi.testclient import TestClient
import src.api.main as api_main


class _DummyModel:
    def predict(self, X):
        # Return one dummy prediction per row
        return [0 for _ in range(len(X))]

    def predict_proba(self, X):
        # Include if your endpoint calls predict_proba for risk scores
        return [[0.85, 0.15] for _ in range(len(X))]


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Prevent startup from failing when models/best_model.joblib is absent in CI
    dummy_artifact = tmp_path / "best_model.joblib"
    dummy_artifact.write_bytes(b"dummy")

    monkeypatch.setattr(api_main, "MODEL_PATH", dummy_artifact)
    if hasattr(api_main, "joblib"):
        monkeypatch.setattr(api_main.joblib, "load", lambda _path: _DummyModel())

    # Extra safety: if load_model still runs directly, keep it as a no-op
    monkeypatch.setattr(api_main.app.router, "on_startup", [])
    monkeypatch.setattr(api_main, "model", _DummyModel())

    with TestClient(api_main.app) as test_client:
        # Re-assert after lifespan in case startup overwrote api_main.model
        monkeypatch.setattr(api_main, "model", _DummyModel())
        yield test_client


def test_api_health_predict_and_metrics(client):
    health = client.get("/health")
    assert health.status_code == 200

    # Replace keys/values with your Pydantic schema fields for heart disease
    dummy_payload = {
        "age": 54,
        "sex": 1,
        "cp": 0,
        "trestbps": 130,
        "chol": 246,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.2,
        "slope": 1,
        "ca": 0,
        "thal": 2,
    }

    pred = client.post("/predict", json=dummy_payload)
    assert pred.status_code == 200

    metrics = client.get("/metrics")
    assert metrics.status_code == 200