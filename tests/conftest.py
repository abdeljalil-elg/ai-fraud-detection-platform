"""Shared pytest fixtures."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from fraud_detection.config.settings import AppSettings
from fraud_detection.domain.entities import ModelMetadata, PredictionRequest, PredictionResult


@pytest.fixture()
def sample_dataframe() -> pd.DataFrame:
    """Return a small labeled transaction dataset."""

    return pd.DataFrame(
        {
            "amount": [12.0, 500.0, 42.5, 900.0, 18.5, 250.0],
            "hour": [10, 2, 14, 3, 18, 23],
            "day_of_week": [1, 5, 2, 6, 0, 4],
            "country": ["US", "NG", "GB", "RU", "CA", "US"],
            "merchant_category": ["grocery", "luxury", "fuel", "gaming", "grocery", "travel"],
            "is_fraud": [0, 1, 0, 1, 0, 1],
        }
    )


@pytest.fixture()
def settings(tmp_path: Path) -> AppSettings:
    """Return isolated application settings for tests."""

    return AppSettings(
        database={"url": f"sqlite:///{tmp_path / 'test.db'}"},
        ml={"model_dir": tmp_path / "models", "optimize_trials": 1, "cv_folds": 2},
        api={"jwt_secret_key": "test-secret", "username": "admin", "password": "secret"},
        mlflow={"enabled": False},
    )


@dataclass
class InMemoryPredictionRepository:
    """In-memory repository for service tests."""

    records: list[Any] = field(default_factory=list)

    def save(self, record: Any) -> None:
        """Save a prediction record in memory."""

        self.records.append(record)

    def list_recent(self, limit: int = 100) -> list[Any]:
        """Return recent in-memory records."""

        return list(reversed(self.records[-limit:]))


class FakePredictor:
    """Deterministic predictor used by API and service tests."""

    def predict(
        self,
        request: PredictionRequest,
        include_explanations: bool = True,
    ) -> PredictionResult:
        """Return a stable prediction result."""

        return PredictionResult(
            request_id=request.request_id,
            prediction=1,
            probability=0.91,
            model_version="test-version",
            explanations={"method": "test"} if include_explanations else {},
        )


class FakeModelInfoService:
    """Model metadata service used by API tests."""

    def latest(self) -> ModelMetadata:
        """Return active model metadata."""

        return ModelMetadata(
            version="test-version",
            model_name="logistic_regression",
            artifact_path="/tmp/model.joblib",
            metrics={"roc_auc": 0.9},
            feature_names=["amount"],
            target_column="is_fraud",
        )

    def list_versions(self) -> list[ModelMetadata]:
        """Return known versions."""

        return [self.latest()]
