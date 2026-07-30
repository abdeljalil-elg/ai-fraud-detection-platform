"""Application services for prediction and model metadata use cases."""

from __future__ import annotations

from typing import Protocol

from fraud_detection.domain.entities import ModelMetadata, PredictionRecord, PredictionRequest, PredictionResult
from fraud_detection.domain.ports import ModelRegistry, ModelVersionRepository, PredictionRepository


class Predictor(Protocol):
    """Runtime prediction boundary consumed by application services."""

    def predict(
        self,
        request: PredictionRequest,
        include_explanations: bool = True,
    ) -> PredictionResult:
        """Generate one prediction result."""


class PredictionService:
    """Coordinate fraud predictions and persistence."""

    def __init__(self, predictor: Predictor, repository: PredictionRepository) -> None:
        self._predictor = predictor
        self._repository = repository

    def predict(self, features: dict[str, object], include_explanations: bool = True) -> PredictionResult:
        """Predict one transaction and persist the outcome."""

        request = PredictionRequest(features=dict(features))
        result = self._predictor.predict(request, include_explanations=include_explanations)
        self._repository.save(
            PredictionRecord(
                request_id=result.request_id,
                model_version=result.model_version,
                payload=request.features,
                prediction=result.prediction,
                probability=result.probability,
                explanations=result.explanations,
                created_at=result.created_at,
            )
        )
        return result

    def predict_batch(
        self,
        records: list[dict[str, object]],
        include_explanations: bool = False,
    ) -> list[PredictionResult]:
        """Predict a list of transactions and persist each outcome."""

        return [
            self.predict(features=record, include_explanations=include_explanations)
            for record in records
        ]


class ModelInfoService:
    """Read model metadata from artifact storage and database metadata."""

    def __init__(
        self,
        registry: ModelRegistry,
        repository: ModelVersionRepository | None = None,
    ) -> None:
        self._registry = registry
        self._repository = repository

    def latest(self) -> ModelMetadata:
        """Return the latest model metadata."""

        if self._repository is not None:
            metadata = self._repository.latest()
            if metadata is not None:
                return metadata
        return self._registry.latest_metadata()

    def list_versions(self) -> list[ModelMetadata]:
        """Return known model versions."""

        if self._repository is None:
            return [self._registry.latest_metadata()]
        return self._repository.list_all()
