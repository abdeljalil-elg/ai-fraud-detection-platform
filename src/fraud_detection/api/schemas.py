"""Pydantic schemas for the public HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    """Credentials submitted to obtain a JWT."""

    username: str
    password: str


class TokenResponse(BaseModel):
    """JWT response payload."""

    access_token: str
    token_type: str = "bearer"


class PredictionPayload(BaseModel):
    """Single transaction prediction request."""

    features: dict[str, Any] = Field(..., min_length=1)
    include_explanations: bool = True


class BatchPredictionPayload(BaseModel):
    """Batch transaction prediction request."""

    records: list[dict[str, Any]] = Field(..., min_length=1)
    include_explanations: bool = False


class PredictionResponse(BaseModel):
    """Fraud prediction response."""

    request_id: str
    prediction: int
    probability: float
    model_version: str
    explanations: dict[str, Any]
    created_at: datetime


class BatchPredictionResponse(BaseModel):
    """Batch fraud prediction response."""

    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
    database: str
    environment: str


class ModelInfoResponse(BaseModel):
    """Model metadata response."""

    model_config = ConfigDict(from_attributes=True)

    version: str
    model_name: str
    artifact_path: str
    metrics: dict[str, float]
    feature_names: list[str]
    target_column: str
    created_at: datetime
    is_active: bool


class ModelVersionsResponse(BaseModel):
    """Known model versions response."""

    versions: list[ModelInfoResponse]
