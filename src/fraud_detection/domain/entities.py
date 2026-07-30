"""Domain entities independent from web, database, or ML frameworks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

from fraud_detection.common.utils import utc_now


@dataclass(frozen=True, slots=True)
class PredictionRequest:
    """A normalized request for a single fraud prediction."""

    features: dict[str, Any]
    request_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Prediction result returned by the application layer."""

    request_id: str
    prediction: int
    probability: float
    model_version: str
    explanations: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class BatchPredictionResult:
    """Prediction result for a batch inference call."""

    results: list[PredictionResult]


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Metadata describing a trained model artifact."""

    version: str
    model_name: str
    artifact_path: str
    metrics: dict[str, float]
    feature_names: list[str]
    target_column: str
    created_at: datetime = field(default_factory=utc_now)
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """Persistable prediction history entry."""

    request_id: str
    model_version: str
    payload: dict[str, Any]
    prediction: int
    probability: float
    explanations: dict[str, Any]
    created_at: datetime = field(default_factory=utc_now)
