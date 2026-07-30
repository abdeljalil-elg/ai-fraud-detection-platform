"""FastAPI integration tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fraud_detection.api.dependencies import (
    check_database,
    get_current_subject,
    get_model_info_service,
    get_prediction_service,
)
from fraud_detection.api.main import create_app
from fraud_detection.application.services import PredictionService
from tests.conftest import FakeModelInfoService, FakePredictor, InMemoryPredictionRepository


def test_api_health_predict_and_model_info() -> None:
    """The API should serve health, prediction, and model metadata endpoints."""

    app = create_app()
    app.dependency_overrides[check_database] = lambda: "ok"
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.dependency_overrides[get_prediction_service] = lambda: PredictionService(
        predictor=FakePredictor(),
        repository=InMemoryPredictionRepository(),
    )
    app.dependency_overrides[get_model_info_service] = FakeModelInfoService

    client = TestClient(app)
    health = client.get("/health")
    prediction = client.post(
        "/predict",
        json={"features": {"amount": 25.0}, "include_explanations": True},
        headers={"Authorization": "Bearer test"},
    )
    model_info = client.get("/model_info", headers={"Authorization": "Bearer test"})
    batch = client.post(
        "/predict_batch",
        json={"records": [{"amount": 25.0}, {"amount": 100.0}], "include_explanations": False},
        headers={"Authorization": "Bearer test"},
    )

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert prediction.status_code == 200
    assert prediction.json()["probability"] == 0.91
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2
    assert model_info.status_code == 200
    assert model_info.json()["version"] == "test-version"


def test_api_auth_token() -> None:
    """Login route should issue a bearer token for configured credentials."""

    client = TestClient(create_app())

    response = client.post("/auth/token", json={"username": "admin", "password": "change-me"})

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]


def test_api_rejects_invalid_credentials() -> None:
    """Login route should reject wrong credentials."""

    client = TestClient(create_app())

    response = client.post("/auth/token", json={"username": "admin", "password": "wrong"})

    assert response.status_code == 401
