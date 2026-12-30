import numpy as np
from fastapi.testclient import TestClient
import src.api.main as api_main


class _DummyModel:
    def predict(self, df):
        return np.ones(len(df), dtype=int)

    def predict_proba(self, df):
        return np.tile([0.2, 0.8], (len(df), 1))


def test_api_health_predict_and_metrics(monkeypatch):
    monkeypatch.setattr(api_main, "model", _DummyModel())

    with TestClient(api_main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        payload = {
            "age": 58,
            "sex": 1,
            "cp": 4,
            "trestbps": 150,
            "chol": 283,
            "fbs": 1,
            "restecg": 2,
            "thalach": 162,
            "exang": 0,
            "oldpeak": 1.0,
            "slope": 1,
            "ca": 0,
            "thal": 3,
        }
        pred = client.post("/predict", json=payload)
        assert pred.status_code == 200
        body = pred.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["probability"] <= 1.0

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "heart_api_requests_total" in metrics.text
        assert "heart_api_predictions_total" in metrics.text