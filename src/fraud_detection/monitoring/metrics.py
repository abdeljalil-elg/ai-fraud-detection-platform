"""Prometheus metrics used by the FastAPI service."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

PREDICTION_COUNTER = Counter(
    "fraud_predictions_total",
    "Total fraud prediction requests",
    labelnames=("prediction", "model_version"),
)
PREDICTION_LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "Latency for fraud prediction requests",
)
PREDICTION_BATCH_SIZE = Histogram(
    "fraud_prediction_batch_size",
    "Number of records submitted to batch prediction requests",
    buckets=(1, 5, 10, 25, 50, 100, 500, 1000),
)


def record_prediction(prediction: int, model_version: str) -> None:
    """Record one prediction event."""

    PREDICTION_COUNTER.labels(prediction=str(prediction), model_version=model_version).inc()


def render_prometheus_metrics() -> Response:
    """Render all Prometheus metrics as a Starlette response."""

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
