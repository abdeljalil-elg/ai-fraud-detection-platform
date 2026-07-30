"""Tests for application prediction service."""

from __future__ import annotations

from tests.conftest import FakePredictor, InMemoryPredictionRepository

from fraud_detection.application.services import PredictionService


def test_prediction_service_persists_prediction() -> None:
    """Prediction service should persist every prediction result."""

    repository = InMemoryPredictionRepository()
    service = PredictionService(predictor=FakePredictor(), repository=repository)

    result = service.predict({"amount": 10.0})

    assert result.prediction == 1
    assert len(repository.records) == 1
    assert repository.records[0].probability == 0.91
