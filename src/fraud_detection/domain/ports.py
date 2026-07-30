"""Protocol definitions for clean architecture boundaries."""

from __future__ import annotations

from typing import Any, Protocol

from fraud_detection.domain.entities import ModelMetadata, PredictionRecord


class PredictionRepository(Protocol):
    """Persistence boundary for prediction history."""

    def save(self, record: PredictionRecord) -> None:
        """Persist a prediction record."""

    def list_recent(self, limit: int = 100) -> list[PredictionRecord]:
        """Return recent predictions, newest first."""


class ModelVersionRepository(Protocol):
    """Persistence boundary for model version metadata."""

    def save(self, metadata: ModelMetadata) -> None:
        """Persist model version metadata."""

    def latest(self) -> ModelMetadata | None:
        """Return the latest active model metadata, if available."""

    def list_all(self) -> list[ModelMetadata]:
        """Return all known model versions."""


class ModelRegistry(Protocol):
    """Artifact boundary for trained ML models."""

    def save(self, model: Any, metadata: ModelMetadata) -> ModelMetadata:
        """Save a model artifact and metadata."""

    def load_latest(self) -> tuple[Any, ModelMetadata]:
        """Load the latest active model and metadata."""

    def latest_metadata(self) -> ModelMetadata:
        """Return metadata for the latest active model."""


class ExperimentTracker(Protocol):
    """Experiment tracking boundary used by training."""

    def log_run(
        self,
        model_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        artifacts: list[str] | None = None,
    ) -> None:
        """Record one experiment run."""
