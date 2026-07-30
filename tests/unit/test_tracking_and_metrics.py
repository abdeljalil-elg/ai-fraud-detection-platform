"""Tests for tracking and metrics adapters."""

from __future__ import annotations

from fraud_detection.config.settings import MLflowSettings
from fraud_detection.infrastructure.mlflow_tracker import MLflowExperimentTracker
from fraud_detection.monitoring.metrics import record_prediction, render_prometheus_metrics


def test_mlflow_tracker_skips_when_disabled() -> None:
    """Disabled MLflow tracking should be a no-op."""

    tracker = MLflowExperimentTracker(MLflowSettings(enabled=False))

    tracker.log_run("model", {"param": 1}, {"metric": 0.5})


def test_prometheus_metrics_response_contains_counter() -> None:
    """Metrics endpoint renderer should expose prediction counters."""

    record_prediction(prediction=1, model_version="v1")
    response = render_prometheus_metrics()

    assert response.media_type == "text/plain; version=0.0.4; charset=utf-8"
    assert b"fraud_predictions_total" in response.body
