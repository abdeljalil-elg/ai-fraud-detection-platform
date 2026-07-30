"""Health check routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from fraud_detection.api.dependencies import check_database, get_settings
from fraud_detection.api.schemas import HealthResponse
from fraud_detection.config.settings import AppSettings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: AppSettings = Depends(get_settings), database: str = Depends(check_database)) -> HealthResponse:
    """Return service health status."""

    return HealthResponse(status="ok", database=database, environment=settings.environment)
