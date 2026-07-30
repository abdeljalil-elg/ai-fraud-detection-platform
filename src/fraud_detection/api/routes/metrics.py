"""Metrics route."""

from __future__ import annotations

from fastapi import APIRouter
from starlette.responses import Response

from fraud_detection.monitoring.metrics import render_prometheus_metrics

router = APIRouter(tags=["metrics"])


@router.get("/metrics", response_class=Response)
def metrics() -> Response:
    """Return Prometheus metrics."""

    return render_prometheus_metrics()
